"""Unified FD-HCFM Model wrapping Codec, ZCA/Jacobian Calibration, Speaker Encoder, and Block-Causal DiT."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from fd_hcfm.backbones.x_voice.weight_loader import WeightLoadReport, load_xvoice_backbone_weights
from fd_hcfm.calibration.zca import ZCAWhitening
from fd_hcfm.codec.mimi_wrapper import MimiCodecWrapper
from fd_hcfm.config import ModelConfig
from fd_hcfm.losses.joint_loss import FDHCFMLoss, LossBreakdown
from fd_hcfm.models.block_causal_dit import BlockCausalDiT
from fd_hcfm.models.conditioning import (
    corrupt_hybrid_targets,
    sample_causal_forcing_timesteps,
)
from fd_hcfm.models.speaker_encoder import SpeakerEncoder


class FDHCFMModel(nn.Module):
    """Full-Duplex Hierarchical Codec Flow Matching (FD-HCFM) end-to-end model."""

    def __init__(
        self,
        cfg: ModelConfig,
        text_vocab_size: int,
        codec: MimiCodecWrapper | None = None,
        zca: ZCAWhitening | None = None,
        speaker_encoder: SpeakerEncoder | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.text_vocab_size = text_vocab_size

        # Stage 1: Frozen Causal Codec & Offline Calibration
        self.codec = codec if codec is not None else MimiCodecWrapper(cfg.codec)
        stats_path = Path(cfg.calibration.stats_path)
        if zca is not None:
            self.zca = zca
        elif stats_path.exists():
            self.zca = ZCAWhitening.load(stats_path)
        else:
            raise FileNotFoundError(
                f"Calibration file not found: {stats_path}. Run the codec calibration step first."
            )

        # Stage 2: Frozen Speaker Verification Encoder
        self.speaker_encoder = (
            speaker_encoder if speaker_encoder is not None else SpeakerEncoder(cfg.speaker_encoder)
        )

        # Stage 3 & 4: Trainable Block-Causal DiT (X-Voice backbone + Triple Heads)
        self.dit = BlockCausalDiT(cfg=cfg, text_vocab_size=text_vocab_size)

        # Joint Loss (Eq. 25)
        self.loss_fn = FDHCFMLoss(
            lambda_sem=cfg.lambda_sem,
            lambda_text=cfg.lambda_text,
            eps_stab=cfg.ctmc_eps_stab,
        )

    def init_from_xvoice(
        self,
        ckpt_path: str | Path | None = None,
        use_ema: bool = True,
    ) -> WeightLoadReport:
        """Load pretrained X-Voice DiT weights into `self.dit` for fine-tuning."""
        bb = self.cfg.backbone
        return load_xvoice_backbone_weights(
            target_model=self.dit,
            ckpt_path=ckpt_path or bb.xvoice_local_path,
            repo_id=bb.xvoice_repo_id,
            weights_file=bb.xvoice_weights_file,
            use_ema=use_ema,
        )

    def trainable_parameters(self):
        """Yield only trainable parameters (Block-Causal DiT, keeping Mimi & Speaker Enc frozen)."""
        return (parameter for parameter in self.dit.parameters() if parameter.requires_grad)

    def configure_training_stage(self, stage: int) -> None:
        """Train the DiT in both stages; enable Qwen adapters only in Stage 2."""
        if stage not in (1, 2):
            raise ValueError(f"Training stage must be 1 or 2, got {stage}.")
        for parameter in self.dit.parameters():
            parameter.requires_grad_(True)
        if stage == 1:
            for parameter in self.dit.audio_to_qwen.parameters():
                parameter.requires_grad_(False)
            for parameter in self.dit.llm_context_proj.parameters():
                parameter.requires_grad_(False)
            for block in self.dit.transformer_blocks:
                if block.context_attention is not None:
                    for parameter in block.context_attention.parameters():
                        parameter.requires_grad_(False)

    def load_calibration(self, stats_path: str | Path) -> None:
        loaded = ZCAWhitening.load(stats_path, map_location=self.zca.mean.device)
        self.zca.mean.copy_(loaded.mean)
        self.zca.zca_forward.copy_(loaded.zca_forward)
        self.zca.zca_inverse.copy_(loaded.zca_inverse)
        self.zca.jacobian_weights.copy_(loaded.jacobian_weights)

    @torch.no_grad()
    def extract_stream_latents(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `[B, 1, T]` audio -> `(c_sem [B, L], r_tilde [B, L, D])`."""
        latents = self.codec.encode_factorized(wav)
        r_tilde = self.zca.whiten(latents.r_ac)
        return latents.c_sem, r_tilde

    def extract_batch_latents(
        self,
        batch: dict[str, Any],
        stream: str,
        wav: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Use cached Mimi codes/residuals when available, otherwise encode the waveform."""
        codes_key = f"{stream}_c_sem"
        residual_key = f"{stream}_r_ac"
        has_codes = codes_key in batch
        has_residual = residual_key in batch
        if has_codes != has_residual:
            raise ValueError(f"Cached Mimi stream '{stream}' must include codes and residuals.")
        if not has_codes:
            return self.extract_stream_latents(wav)

        metadata = batch.get("mimi_cache_metadata")
        if not isinstance(metadata, dict):
            raise ValueError("Cached Mimi batches must include codec metadata.")
        expected_metadata = {
            "backend": self.codec.backend_name,
            "sample_rate": self.codec.sample_rate,
            "downsample_factor": self.codec.downsample_factor,
            "latent_dim": self.codec.latent_dim,
            "semantic_codebook_size": self.codec.codebook_size,
        }
        if any(metadata.get(key) != value for key, value in expected_metadata.items()):
            raise ValueError(
                f"Cached Mimi stream '{stream}' was generated with a different codec "
                "configuration than the active model."
            )
        device = next(self.dit.parameters()).device
        c_sem = batch[codes_key].to(device=device, dtype=torch.long)
        r_ac = batch[residual_key].to(device=device, dtype=torch.float32)
        if (
            c_sem.ndim != 2
            or r_ac.ndim != 3
            or r_ac.shape[:2] != c_sem.shape
            or r_ac.shape[-1] != self.codec.latent_dim
        ):
            raise ValueError(
                f"Cached Mimi stream '{stream}' must have shapes [B, L] and "
                f"[B, L, {self.codec.latent_dim}]."
            )
        return c_sem, self.zca.whiten(r_ac)

    def training_step(
        self,
        batch: dict[str, Any],
        chunk_level_forcing: bool = False,
        context_dropout_prob: float = 0.0,
        require_llm_context: bool = False,
    ) -> LossBreakdown:
        """Execute a single-pass training forward and compute composite loss (Section 5.4).

        Expected batch keys (produced by the full-duplex dataset):
          - `agent_wav`: `[B, 1, T_agent]`
          - `user_wav`: `[B, 1, T_user]`
          - `ref_wav`: `[B, 1, T_ref]` (3-10 s speaker prompt)
          - `text_tokens`: `[B, L]` frame-aligned inner-monologue tokens (1-2 frames ahead)
          - `lang_ids`: `[B, L]` or `[B]` language indices
          - `frame_mask`: `[B, L]` bool valid conversational frames (optional)
          - `prepend_ref_frames`: bool (optional; if True, prepends ref latents at t=1)
        """
        device = next(self.dit.parameters()).device
        if not 0.0 <= context_dropout_prob <= 1.0:
            raise ValueError(
                f"context_dropout_prob must be in [0, 1], got {context_dropout_prob}."
            )
        agent_wav = batch["agent_wav"].to(device)
        user_wav = batch["user_wav"].to(device)
        ref_wav = batch["ref_wav"].to(device)
        text_tokens = batch["text_tokens"].to(device)
        lang_ids = batch["lang_ids"].to(device) if "lang_ids" in batch else None
        llm_context = batch.get("llm_context")
        llm_context_mask = batch.get("llm_context_mask")
        if llm_context is not None:
            llm_context = llm_context.to(device)
            llm_context_mask = (
                llm_context_mask.to(device) if llm_context_mask is not None else None
            )
        if require_llm_context:
            if llm_context is None:
                raise ValueError(
                    "This training stage requires precomputed LLM context. "
                    "Add 'llm_context_path' to each manifest record."
                )
            if llm_context_mask is None:
                raise ValueError("Required LLM context must include a context mask.")
            if not llm_context_mask.any(dim=1).all():
                raise ValueError(
                    "Every training example must include at least one valid LLM context token."
                )
        frame_mask = batch.get("frame_mask")
        if frame_mask is not None:
            frame_mask = frame_mask.to(device)

        with torch.no_grad():
            c_agent_clean, r_agent_tilde = self.extract_batch_latents(
                batch, "agent", agent_wav
            )
            if "_user_sem_latents" in batch and "_user_ac_latents" in batch:
                u_sem = batch["_user_sem_latents"].to(device)
                u_ac = batch["_user_ac_latents"].to(device)
            else:
                u_sem, u_ac = self.extract_batch_latents(batch, "user", user_wav)
            if ref_wav.shape[-1] > 0:
                speaker_emb = self.speaker_encoder(ref_wav, sample_rate=self.codec.sample_rate)
                ref_presence = batch.get("ref_mask")
                if ref_presence is not None:
                    speaker_emb = speaker_emb * ref_presence.to(device).any(
                        dim=1, keepdim=True
                    ).to(speaker_emb.dtype)
            else:
                speaker_emb = torch.zeros(
                    (ref_wav.shape[0], self.cfg.speaker_encoder.embedding_dim),
                    device=device,
                    dtype=torch.float32,
                )

            B, L_conv = c_agent_clean.shape
            # Align text_tokens and frame_mask to codec frame count L_conv
            if text_tokens.shape[1] != L_conv:
                if text_tokens.shape[1] > L_conv:
                    text_tokens = text_tokens[:, :L_conv]
                else:
                    text_tokens = torch.nn.functional.pad(
                        text_tokens, (0, L_conv - text_tokens.shape[1]), value=-100
                    )
            if lang_ids is not None and lang_ids.ndim == 2 and lang_ids.shape[1] != L_conv:
                if lang_ids.shape[1] > L_conv:
                    lang_ids = lang_ids[:, :L_conv]
                else:
                    lang_ids = torch.nn.functional.pad(
                        lang_ids, (0, L_conv - lang_ids.shape[1]), value=len(self.cfg.languages)
                    )
            if frame_mask is None:
                frame_mask = torch.ones((B, L_conv), device=device, dtype=torch.bool)
            elif frame_mask.shape[1] != L_conv:
                if frame_mask.shape[1] > L_conv:
                    frame_mask = frame_mask[:, :L_conv]
                else:
                    frame_mask = torch.nn.functional.pad(
                        frame_mask, (0, L_conv - frame_mask.shape[1]), value=False
                    )

            # Optional reference prompt prepending at negative indices (Sec 3.2.1)
            ref_len = 0
            if batch.get("prepend_ref_frames", False):
                c_ref, r_ref_tilde = self.extract_batch_latents(
                    batch, "ref", ref_wav
                )
                ref_len = c_ref.shape[1]
                u_ref_sem = torch.full_like(c_ref, self.dit.conditioning.null_user_sem_id)
                u_ref_ac = torch.zeros_like(r_ref_tilde)
                u_sem = torch.cat([u_ref_sem, u_sem], dim=1)
                u_ac = torch.cat([u_ref_ac, u_ac], dim=1)
                c_agent_clean = torch.cat([c_ref, c_agent_clean], dim=1)
                r_agent_tilde = torch.cat([r_ref_tilde, r_agent_tilde], dim=1)
                text_tokens = torch.cat(
                    [torch.full((B, ref_len), -100, device=device, dtype=text_tokens.dtype), text_tokens],
                    dim=1,
                )
                if lang_ids is not None and lang_ids.ndim == 2:
                    lang_ids = torch.cat(
                        [torch.full((B, ref_len), len(self.cfg.languages), device=device, dtype=lang_ids.dtype), lang_ids],
                        dim=1,
                    )
                ref_mask = batch.get("ref_mask")
                if ref_mask is not None:
                    ref_mask = ref_mask.to(device)[:, :ref_len]
                    if ref_mask.shape[1] < ref_len:
                        ref_mask = torch.nn.functional.pad(ref_mask, (0, ref_len - ref_mask.shape[1]), value=True)
                else:
                    ref_mask = torch.ones((B, ref_len), device=device, dtype=torch.bool)
                pad_mask = torch.cat([ref_mask, frame_mask], dim=1)
                loss_valid_mask = torch.cat([torch.zeros((B, ref_len), device=device, dtype=torch.bool), frame_mask], dim=1)
            else:
                pad_mask = frame_mask
                loss_valid_mask = frame_mask

            total_len = c_agent_clean.shape[1]
            # Eq. (21): Independent per-frame (or per-chunk) timesteps
            t = sample_causal_forcing_timesteps(
                batch_size=B,
                seq_len=total_len,
                device=device,
                dtype=r_agent_tilde.dtype,
                chunk_size=self.cfg.chunk_size,
                chunk_level=chunk_level_forcing,
                ref_len=ref_len,
            )
            # Eqs. (16)-(17): Coupled absorbing-state masking & OT continuous interpolation
            corrupted = corrupt_hybrid_targets(
                c_clean=c_agent_clean,
                r_tilde_clean=r_agent_tilde,
                t=t,
                mask_token_id=self.dit.semantic_vocab_size,
            )
            # CFG conditioning dropout (p_drop = 0.15, Section 5.4)
            drop_cond_mask = torch.rand(B, device=device) < self.cfg.cfg_drop_prob
            if llm_context_mask is not None and context_dropout_prob > 0.0:
                context_drop_mask = (
                    torch.rand(B, device=device) < context_dropout_prob
                )
                llm_context_mask = llm_context_mask & ~context_drop_mask.unsqueeze(1)
            if ref_len > 0:
                ref_drop = drop_cond_mask.unsqueeze(1) & (
                    torch.arange(total_len, device=device).unsqueeze(0) < ref_len
                )
                corrupted.c_noisy = torch.where(
                    ref_drop,
                    torch.full_like(corrupted.c_noisy, self.dit.conditioning.null_user_sem_id),
                    corrupted.c_noisy,
                )
                corrupted.x_noisy = torch.where(
                    ref_drop.unsqueeze(-1),
                    torch.zeros_like(corrupted.x_noisy),
                    corrupted.x_noisy,
                )

        # Single forward pass through Block-Causal DiT + Triple Heads
        outputs = self.dit(
            u_sem=u_sem,
            u_ac=u_ac,
            c_agent=corrupted.c_noisy,
            x_agent=corrupted.x_noisy,
            t=corrupted.t,
            speaker_emb=speaker_emb,
            lang_ids=lang_ids,
            pad_mask=pad_mask,
            drop_cond_mask=drop_cond_mask,
            ref_len=ref_len,
            llm_context=llm_context,
            llm_context_mask=llm_context_mask,
        )

        return self.loss_fn(
            text_logits=outputs.text_logits,
            semantic_logits=outputs.semantic_logits,
            velocity_pred=outputs.velocity,
            text_targets=text_tokens,
            semantic_targets=c_agent_clean,
            velocity_targets=corrupted.target_velocity,
            t=corrupted.t,
            semantic_mask_indicator=corrupted.mask_indicator,
            jacobian_weights=self.zca.jacobian_weights,
            valid_frame_mask=loss_valid_mask,
        )
