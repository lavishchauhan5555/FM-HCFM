"""Frozen Kyutai Mimi Causal Codec Wrapper (Stage 1, Eqs. 1-4).

Supports three backends:
1. ``moshi``: Kyutai's native streaming ``MimiModel`` from ``kyutai-labs/moshi``.
2. ``transformers``: HuggingFace ``transformers.MimiModel`` (``kyutai/mimi``).
3. ``mock``: Deterministic causal strided-conv codec with exact (24 kHz, 12.5 Hz, D=512, V=2048)
   tensor shapes for fast offline unit tests without downloading weights.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import torch
import torch.nn as nn

from fd_hcfm.audio.io import pad_to_frame_multiple
from fd_hcfm.config import CodecConfig
from fd_hcfm.constants import (
    CODEC_DOWNSAMPLE_FACTOR,
    CODEC_LATENT_DIM,
    FRAME_RATE_HZ,
    NUM_RVQ_CODEBOOKS,
    SAMPLE_RATE,
    SEMANTIC_CODEBOOK_SIZE,
)


@dataclass
class MimiFactorizedLatents:
    """Factorized codec representation per Eq. (2)-(4)."""

    z1: torch.Tensor     # [B, L, D] continuous unquantized encoder latent
    c_sem: torch.Tensor  # [B, L] int64 semantic codebook tokens c^(1) in {0, ..., V-1}
    e_sem: torch.Tensor  # [B, L, D] semantic quantized vectors e^(1) = Lookup_1(c^(1))
    r_ac: torch.Tensor   # [B, L, D] continuous acoustic residual r_ac = z1 - e^(1)


class _CausalMockMimi(nn.Module):
    """Lightweight causal mock codec matching Mimi's exact dimensions and causality."""

    def __init__(
        self,
        latent_dim: int = CODEC_LATENT_DIM,
        codebook_size: int = SEMANTIC_CODEBOOK_SIZE,
        downsample_factor: int = CODEC_DOWNSAMPLE_FACTOR,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.codebook_size = codebook_size
        self.downsample_factor = downsample_factor
        # Causal strided encoder: kernel_size = stride = 1920 -> strictly zero future lookahead
        self.encoder = nn.Conv1d(1, latent_dim, kernel_size=downsample_factor, stride=downsample_factor, bias=False)
        self.decoder = nn.ConvTranspose1d(
            latent_dim, 1, kernel_size=downsample_factor, stride=downsample_factor, bias=False
        )
        self.semantic_codebook = nn.Embedding(codebook_size, latent_dim)
        with torch.no_grad():
            # Deterministic orthonormal-like projection so ZCA / Jacobian tests are meaningful
            nn.init.orthogonal_(self.encoder.weight.view(latent_dim, -1))
            self.encoder.weight.mul_(4.0)
            nn.init.orthogonal_(self.decoder.weight.view(latent_dim, -1))
            self.decoder.weight.mul_(0.25)
            nn.init.normal_(self.semantic_codebook.weight, std=0.2)

    def encode_unquantized(self, wav: torch.Tensor) -> torch.Tensor:
        # wav: [B, 1, T] -> [B, D, L]
        return self.encoder(wav)

    def quantize_semantic(self, z1_bdt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # z1_bdt: [B, D, L]
        z1 = z1_bdt.transpose(1, 2)  # [B, L, D]
        cb = self.semantic_codebook.weight  # [V, D]
        # Nearest-neighbor L2 lookup (Eq. 2)
        dist = (
            z1.pow(2).sum(dim=-1, keepdim=True)
            - 2.0 * torch.matmul(z1, cb.t())
            + cb.pow(2).sum(dim=-1).unsqueeze(0).unsqueeze(0)
        )
        c_sem = dist.argmin(dim=-1)  # [B, L]
        e_sem = self.semantic_codebook(c_sem)  # [B, L, D]
        return c_sem, e_sem.transpose(1, 2)

    def lookup_semantic(self, c_sem: torch.Tensor) -> torch.Tensor:
        return self.semantic_codebook(c_sem)  # [B, L, D]

    def decode_latent(self, z_hat_bdt: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.decoder(z_hat_bdt))


class MimiCodecWrapper(nn.Module):
    """Unified frozen Mimi causal codec interface for Stage 1-5 of FD-HCFM."""

    def __init__(self, cfg: CodecConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or CodecConfig()
        self.sample_rate = self.cfg.sample_rate or SAMPLE_RATE
        self.downsample_factor = self.cfg.downsample_factor or CODEC_DOWNSAMPLE_FACTOR
        self.frame_rate = self.cfg.frame_rate or FRAME_RATE_HZ
        self.latent_dim = self.cfg.latent_dim or CODEC_LATENT_DIM
        self.codebook_size = self.cfg.semantic_codebook_size or SEMANTIC_CODEBOOK_SIZE
        self.num_quantizers = self.cfg.num_quantizers or NUM_RVQ_CODEBOOKS

        self.backend_name, self._codec = self._load_backend(self.cfg)
        if self.cfg.freeze:
            self.eval()
            for p in self.parameters():
                p.requires_grad_(False)

        self._streaming_active = False
        self._hf_enc_past_kv = None
        self._hf_dec_past_kv = None

    @staticmethod
    def _load_backend(cfg: CodecConfig) -> tuple[str, nn.Module]:
        backend = cfg.backend.lower()
        errors: list[str] = []

        if backend in ("auto", "moshi"):
            try:
                from moshi.models import loaders as moshi_loaders

                if cfg.local_weights_path:
                    model = moshi_loaders.get_mimi(cfg.local_weights_path, device="cpu")
                else:
                    from huggingface_hub import hf_hub_download

                    mimi_path = hf_hub_download(cfg.moshi_repo_id, moshi_loaders.MIMI_NAME)
                    model = moshi_loaders.get_mimi(mimi_path, device="cpu")
                model.set_num_codebooks(cfg.num_quantizers)
                return "moshi", model
            except Exception as exc:
                if backend == "moshi":
                    raise RuntimeError(
                        f"Failed to load Mimi via 'moshi' backend ({cfg.moshi_repo_id}): {exc}"
                    ) from exc
                errors.append(f"moshi: {exc}")

        if backend in ("auto", "transformers"):
            try:
                from transformers import MimiModel as HFMimiModel

                source = cfg.local_weights_path or cfg.repo_id
                model = HFMimiModel.from_pretrained(source)
                return "transformers", model
            except Exception as exc:
                if backend == "transformers":
                    raise RuntimeError(
                        f"Failed to load Mimi via 'transformers' backend ({cfg.repo_id}): {exc}"
                    ) from exc
                errors.append(f"transformers: {exc}")

        if backend == "mock":
            return "mock", _CausalMockMimi(
                latent_dim=cfg.latent_dim,
                codebook_size=cfg.semantic_codebook_size,
                downsample_factor=cfg.downsample_factor,
            )

        if backend == "auto":
            details = "; ".join(errors)
            raise RuntimeError(
                "Could not load pretrained Mimi. Install/configure moshi or transformers, "
                "or select backend='mock' explicitly for tests. " + details
            )
        raise ValueError(f"Unsupported codec backend: {cfg.backend}")

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def _prepare_waveform(self, wav: torch.Tensor) -> torch.Tensor:
        if wav.ndim == 1:
            wav = wav.unsqueeze(0).unsqueeze(0)
        elif wav.ndim == 2:
            wav = wav.unsqueeze(1)
        elif wav.ndim != 3:
            raise ValueError(f"Expected waveform of shape [T], [B, T], or [B, 1, T], got {wav.shape}")
        wav, _ = pad_to_frame_multiple(wav, self.downsample_factor)
        return wav.to(device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def encode_unquantized(self, wav: torch.Tensor) -> torch.Tensor:
        """Encode `[B, 1, T]` audio -> `[B, L, D]` continuous unquantized latent Z_1."""
        wav = self._prepare_waveform(wav)
        if self.backend_name == "moshi":
            z1_bdt = self._codec._encode_to_unquantized_latent(wav)
        elif self.backend_name == "transformers":
            emb = self._codec.encoder(wav)
            if getattr(self._codec, "encoder_transformer", None) is not None:
                tr_out = self._codec.encoder_transformer(
                    emb.transpose(1, 2),
                    past_key_values=self._hf_enc_past_kv if self._streaming_active else None,
                    use_cache=self._streaming_active,
                )
                hidden = tr_out[0] if isinstance(tr_out, tuple) else tr_out.last_hidden_state
                if self._streaming_active and hasattr(tr_out, "past_key_values"):
                    self._hf_enc_past_kv = tr_out.past_key_values
                emb = hidden.transpose(1, 2)
            if getattr(self._codec, "downsample", None) is not None:
                emb = self._codec.downsample(emb)
            z1_bdt = emb
        else:
            z1_bdt = self._codec.encode_unquantized(wav)
        return z1_bdt.transpose(1, 2).contiguous()  # [B, L, D]

    @torch.no_grad()
    def quantize_semantic(self, z1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize `[B, L, D]` latent with semantic codebook q=1 -> (c^(1) [B, L], e^(1) [B, L, D])."""
        z1_bdt = z1.transpose(1, 2).contiguous()
        if self.backend_name == "moshi":
            c_sem_b1l = self._codec.quantizer.rvq_first.encode(z1_bdt)  # [B, 1, L]
            e_sem_bdt = self._codec.quantizer.rvq_first.decode(c_sem_b1l)
            return c_sem_b1l[:, 0, :].long(), e_sem_bdt.transpose(1, 2).contiguous()
        if self.backend_name == "transformers":
            rvq_sem = self._codec.quantizer.semantic_residual_vector_quantizer
            codes = rvq_sem.encode(z1_bdt)  # [1, B, L] or [B, 1, L]
            if codes.shape[0] == 1 and codes.shape[1] == z1.shape[0]:
                c_sem = codes[0]
                e_sem_bdt = rvq_sem.decode(codes)
            else:
                c_sem = codes[:, 0, :]
                e_sem_bdt = rvq_sem.decode(codes)
            return c_sem.long(), e_sem_bdt.transpose(1, 2).contiguous()
        c_sem, e_sem_bdt = self._codec.quantize_semantic(z1_bdt)
        return c_sem.long(), e_sem_bdt.transpose(1, 2).contiguous()

    @torch.no_grad()
    def lookup_semantic(self, c_sem: torch.Tensor) -> torch.Tensor:
        """Lookup semantic embedding `e^(1) = Lookup_1(c^(1))` for `[B, L]` tokens -> `[B, L, D]`."""
        c_sem = c_sem.clamp(0, self.codebook_size - 1).long().to(self.device)
        if self.backend_name == "moshi":
            e_sem_bdt = self._codec.quantizer.rvq_first.decode(c_sem.unsqueeze(1))
            return e_sem_bdt.transpose(1, 2).contiguous()
        if self.backend_name == "transformers":
            rvq_sem = self._codec.quantizer.semantic_residual_vector_quantizer
            # HF RVQ expects [num_q, B, L]
            try:
                e_sem_bdt = rvq_sem.decode(c_sem.unsqueeze(0))
            except Exception:
                e_sem_bdt = rvq_sem.decode(c_sem.unsqueeze(1))
            return e_sem_bdt.transpose(1, 2).contiguous()
        return self._codec.lookup_semantic(c_sem)

    @torch.no_grad()
    def encode_factorized(self, wav: torch.Tensor) -> MimiFactorizedLatents:
        """Full Stage 1 factorized encoding: Z_1 = E(y), c^(1), e^(1), r_ac = Z_1 - e^(1)."""
        z1 = self.encode_unquantized(wav)
        c_sem, e_sem = self.quantize_semantic(z1)
        r_ac = z1 - e_sem
        return MimiFactorizedLatents(z1=z1, c_sem=c_sem, e_sem=e_sem, r_ac=r_ac)

    def decode_from_latent(self, z_hat: torch.Tensor) -> torch.Tensor:
        """Decode continuous `[B, L, D]` latent `e^(1) + r_hat` into `[B, 1, T]` waveform.

        Note: Intentionally does NOT wrap in `@torch.no_grad()` so callers can optionally
        inspect decoder outputs or run finite differences without surprises; wrap externally
        with `torch.no_grad()` during calibration/inference.
        """
        z_hat_bdt = z_hat.transpose(1, 2).contiguous().to(device=self.device, dtype=torch.float32)
        if self.backend_name == "moshi":
            emb = self._codec._to_encoder_framerate(z_hat_bdt)
            if self._codec.decoder_transformer is not None:
                state = self._codec._streaming_state
                if state is None:
                    (emb,) = self._codec.decoder_transformer(emb)
                else:
                    (emb,) = state.graphed_tr_dec(emb)
            if self._codec._streaming_state is None:
                wav = self._codec.decoder(emb)
            else:
                wav = self._codec._streaming_state.graphed_decoder(emb).clone()
            return wav
        if self.backend_name == "transformers":
            emb = z_hat_bdt
            if getattr(self._codec, "upsample", None) is not None:
                emb = self._codec.upsample(emb)
            if getattr(self._codec, "decoder_transformer", None) is not None:
                tr_out = self._codec.decoder_transformer(
                    emb.transpose(1, 2),
                    past_key_values=self._hf_dec_past_kv if self._streaming_active else None,
                    use_cache=self._streaming_active,
                )
                hidden = tr_out[0] if isinstance(tr_out, tuple) else tr_out.last_hidden_state
                if self._streaming_active and hasattr(tr_out, "past_key_values"):
                    self._hf_dec_past_kv = tr_out.past_key_values
                emb = hidden.transpose(1, 2)
            return self._codec.decoder(emb)
        return self._codec.decode_latent(z_hat_bdt)

    @torch.no_grad()
    def decode_from_components(self, c_sem: torch.Tensor, r_ac: torch.Tensor) -> torch.Tensor:
        """Decode `[B, L]` semantic tokens + `[B, L, D]` unwhitened acoustic residual -> `[B, 1, T]`."""
        e_sem = self.lookup_semantic(c_sem)
        return self.decode_from_latent(e_sem + r_ac)

    @contextmanager
    def streaming(self, batch_size: int = 1) -> Iterator[None]:
        """Enable causal streaming state for 80 ms (1920-sample) tick-by-tick encode/decode."""
        self._streaming_active = True
        self._hf_enc_past_kv = None
        self._hf_dec_past_kv = None
        if self.backend_name == "moshi":
            with self._codec.streaming(batch_size):
                try:
                    yield
                finally:
                    self._streaming_active = False
        else:
            try:
                yield
            finally:
                self._streaming_active = False
                self._hf_enc_past_kv = None
                self._hf_dec_past_kv = None
