"""End-to-End Single-Pass Full-Duplex Training Pipeline.

Features:
  - Single forward + backward pass per batch (Section 5.4)
  - Causal Diffusion Forcing with i.i.d. per-frame (or per-chunk) timesteps
  - Frozen Mimi codec, ZCA stats, and Speaker Encoder; fine-tunes Block-Causal DiT (X-Voice)
  - Cosine warmup LR schedule, gradient accumulation, grad clipping, mixed precision, and EMA
  - Optional Accelerate integration when installed, with clean PyTorch fallback
"""

from __future__ import annotations

import copy
import csv
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from fd_hcfm.config import FDHCFMConfig
from fd_hcfm.models.fd_hcfm import FDHCFMModel
from fd_hcfm.training.llm_context import FrozenQwenAudioBridge


class EMAModel:
    """Exponential Moving Average tracker over trainable DiT parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.9999) -> None:
        self.decay = decay
        self.shadow: dict[str, torch.Tensor] = {
            name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        d = self.decay
        for name, p in model.named_parameters():
            if not p.requires_grad or name not in self.shadow:
                continue
            self.shadow[name].mul_(d).add_(p.detach(), alpha=1.0 - d)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.cpu() for k, v in self.shadow.items()}

    def load_state_dict(self, state_dict: dict[str, torch.Tensor], device: torch.device) -> None:
        for k, v in state_dict.items():
            if k in self.shadow:
                self.shadow[k] = v.to(device=device, dtype=self.shadow[k].dtype)

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        for name, p in model.named_parameters():
            if name in self.shadow:
                p.copy_(self.shadow[name].to(device=p.device, dtype=p.dtype))


class FDHCFMTrainer:
    """Orchestrates single-pass full-duplex model training."""

    def __init__(
        self,
        model: FDHCFMModel,
        cfg: FDHCFMConfig,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.tcfg = cfg.training
        self.use_llm_per_sample = self.tcfg.uses_llm_per_sample
        self.require_llm_context = self.tcfg.requires_llm_context
        if self.tcfg.llm_response_loss_weight < 0:
            raise ValueError("llm_response_loss_weight must be non-negative.")
        self.train_loader = train_loader
        self.val_loader = val_loader

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model.to(self.device)
        self.model.configure_training_stage(self.tcfg.stage)
        # Keep frozen encoders in eval mode always
        self.model.codec.eval()
        self.model.speaker_encoder.eval()

        self.llm_audio_bridge: FrozenQwenAudioBridge | None = None
        if self.use_llm_per_sample:
            if min(
                self.tcfg.llm_max_prompt_tokens,
                self.tcfg.llm_max_new_tokens,
                self.tcfg.llm_max_context_tokens,
            ) <= 0:
                raise ValueError("Qwen prompt, generation, and context token limits must be positive.")
            self.llm_audio_bridge = FrozenQwenAudioBridge(
                model_id=cfg.inference.llm_model_id,
                device=self.tcfg.llm_device,
                context_dim=self.model.cfg.llm_context_dim,
                max_prompt_tokens=self.tcfg.llm_max_prompt_tokens,
                max_new_tokens=self.tcfg.llm_max_new_tokens,
                max_context_tokens=self.tcfg.llm_max_context_tokens,
            )

        self.optimizer = self._build_optimizer()
        self.ema = (
            EMAModel(self.model.dit, decay=self.tcfg.ema_decay) if self.tcfg.use_ema else None
        )

        self.amp_dtype = self._resolve_amp_dtype(self.tcfg.mixed_precision, self.device)
        self.use_scaler = self.amp_dtype == torch.float16 and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_scaler)

        self.global_step = 0
        self.output_dir = Path(self.tcfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_csv = self.output_dir / "metrics.csv"

        if self.tcfg.resume_checkpoint:
            self.load_checkpoint(self.tcfg.resume_checkpoint)

    @staticmethod
    def _resolve_amp_dtype(mp: str, device: torch.device) -> torch.dtype | None:
        if device.type != "cuda" or mp == "no":
            return None
        if mp == "bf16":
            return torch.bfloat16
        if mp == "fp16":
            return torch.float16
        return None

    def _compute_lr(self, step: int) -> float:
        warmup = max(1, self.tcfg.warmup_steps)
        if step < warmup:
            return self.tcfg.learning_rate * float(step + 1) / float(warmup)
        progress = min(
            1.0,
            float(step - warmup) / float(max(1, self.tcfg.max_steps - warmup)),
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.tcfg.min_learning_rate + cosine * (
            self.tcfg.learning_rate - self.tcfg.min_learning_rate
        )

    def _build_optimizer(self) -> torch.optim.AdamW:
        """Use a higher learning rate for new LLM-context layers than the pretrained trunk."""
        if self.tcfg.learning_rate <= 0 or self.tcfg.context_learning_rate <= 0:
            raise ValueError("Training and context learning rates must be positive.")
        backbone_scale = float(self.tcfg.backbone_lr_scale)
        context_scale = self.tcfg.context_learning_rate / self.tcfg.learning_rate
        context_params = []
        backbone_params = []
        head_params = []
        for name, param in self.model.dit.named_parameters():
            if not param.requires_grad:
                continue
            if (
                name.startswith("audio_to_qwen.")
                or name == "llm_context_proj.weight"
                or ".context_attention." in name
            ):
                context_params.append(param)
            elif name.startswith(("transformer_blocks.", "norm_out.", "conditioning.time_embed.")):
                backbone_params.append(param)
            else:
                head_params.append(param)

        param_groups = []
        if context_params:
            param_groups.append(
                {"params": context_params, "lr": self.tcfg.learning_rate * context_scale,
                 "lr_scale": context_scale}
            )
        if backbone_params:
            param_groups.append(
                {
                    "params": backbone_params,
                    "lr": self.tcfg.learning_rate * backbone_scale,
                    "lr_scale": backbone_scale,
                }
            )
        if head_params:
            param_groups.append(
                {
                    "params": head_params,
                    "lr": self.tcfg.learning_rate,
                    "lr_scale": 1.0,
                }
            )
        if not param_groups:
            raise ValueError(f"Training stage {self.tcfg.stage} has no trainable parameters.")
        return torch.optim.AdamW(param_groups, weight_decay=self.tcfg.weight_decay, betas=(0.9, 0.95))

    def _set_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr * float(group.get("lr_scale", 1.0))

    def _prepare_batch_context(self, batch: dict[str, Any]) -> dict[str, Any]:
        if self.tcfg.stage == 1:
            return {
                **batch,
                "llm_context": None,
                "llm_context_mask": None,
                "llm_response_loss": None,
            }
        if self.llm_audio_bridge is None:
            return batch
        prompts = batch.get("llm_prompts")
        if not isinstance(prompts, list):
            raise ValueError(
                "Stage 2 audio-adapter training requires a user transcription in "
                "'llm_prompt' for every sample."
            )
        user_wav = batch["user_wav"].to(self.device)
        with torch.no_grad():
            user_sem, user_ac = self.model.extract_batch_latents(
                batch, "user", user_wav
            )
            semantic_embeddings = self.model.codec.lookup_semantic(user_sem)
            audio_features = torch.cat((semantic_embeddings, user_ac), dim=-1)
            adapter_mask = batch.get("frame_mask")
            if adapter_mask is None:
                adapter_mask = torch.ones(
                    audio_features.shape[:2], device=self.device, dtype=torch.bool
                )
            else:
                adapter_mask = adapter_mask.to(self.device, dtype=torch.bool)
        adapter_embeddings, adapter_output_mask = self.model.dit.audio_to_qwen(
            audio_features, adapter_mask
        )
        contexts, context_mask, response_loss = self.llm_audio_bridge.encode_audio_batch(
            adapter_embeddings,
            adapter_output_mask,
            prompts,
            output_device=self.device,
        )
        return {
            **batch,
            "llm_context": contexts,
            "llm_context_mask": context_mask,
            "llm_response_loss": response_loss,
            "_user_sem_latents": user_sem,
            "_user_ac_latents": user_ac,
        }

    def save_checkpoint(self, tag: str = "latest") -> Path:
        ckpt_path = self.output_dir / f"{tag}.pt"
        payload: dict[str, Any] = {
            "global_step": self.global_step,
            "training_stage": self.tcfg.stage,
            "training_mode": (
                "llm_free_full_dit"
                if self.tcfg.stage == 1
                else "llm_conditioned_full_dit"
            ),
            "dit_state_dict": self.model.dit.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "zca_state_dict": self.model.zca.state_dict(),
            "config": self.cfg.to_dict(),
        }
        if self.ema is not None:
            payload["ema_state_dict"] = self.ema.state_dict()
        torch.save(payload, ckpt_path)
        return ckpt_path

    def load_checkpoint(self, path: str | Path) -> None:
        ckpt = torch.load(str(path), map_location=self.device, weights_only=False)
        saved_stage_value = ckpt.get(
            "training_stage", ckpt.get("config", {}).get("training", {}).get("stage")
        )
        saved_stage = int(saved_stage_value) if saved_stage_value is not None else 2
        current_mode = (
            "llm_free_full_dit"
            if self.tcfg.stage == 1
            else "llm_conditioned_full_dit"
        )
        saved_mode = ckpt.get("training_mode")
        if saved_mode is None and saved_stage == 1:
            saved_mode = "legacy_llm_adapter_stage1"
        stage_changed = saved_stage != self.tcfg.stage or saved_mode not in (
            None,
            current_mode,
        )
        if "dit_state_dict" in ckpt:
            incompatible = self.model.dit.load_state_dict(
                ckpt["dit_state_dict"], strict=False
            )
            unexpected = incompatible.unexpected_keys
            missing_context = any(
                key.startswith("llm_context_proj.")
                or key.startswith("audio_to_qwen.")
                or ".context_attention." in key
                for key in incompatible.missing_keys
            )
            missing = [
                key for key in incompatible.missing_keys
                if not key.startswith("llm_context_proj.")
                and not key.startswith("audio_to_qwen.")
                and ".context_attention." not in key
            ]
            if unexpected or missing:
                raise RuntimeError(
                    "Checkpoint/model mismatch: "
                    f"unexpected={unexpected}, missing={missing}"
                )
            stage_changed = stage_changed or missing_context
        if "zca_state_dict" in ckpt:
            self.model.zca.load_state_dict(ckpt["zca_state_dict"], strict=False)
        if "optimizer_state_dict" in ckpt and not stage_changed:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if self.ema is not None and "ema_state_dict" in ckpt and not stage_changed:
            self.ema.load_state_dict(ckpt["ema_state_dict"], device=self.device)
        self.global_step = 0 if stage_changed else int(ckpt.get("global_step", 0))

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        if self.val_loader is None:
            return {}
        self.model.dit.eval()
        totals = {
            "total": 0.0,
            "j_fm": 0.0,
            "ctmc": 0.0,
            "text": 0.0,
            "llm_response": 0.0,
        }
        count = 0
        for batch in self.val_loader:
            batch = self._prepare_batch_context(batch)
            loss_bd = self.model.training_step(
                batch,
                chunk_level_forcing=self.tcfg.chunk_level_forcing,
                require_llm_context=self.require_llm_context,
            )
            response_loss = batch.get("llm_response_loss")
            response_loss_value = (
                float(response_loss.item()) if torch.is_tensor(response_loss) else 0.0
            )
            totals["total"] += float(
                (loss_bd.total + self.tcfg.llm_response_loss_weight * response_loss_value)
                .item()
            )
            totals["j_fm"] += float(loss_bd.j_fm.item())
            totals["ctmc"] += float(loss_bd.ctmc.item())
            totals["text"] += float(loss_bd.text.item())
            totals["llm_response"] += response_loss_value
            count += 1
        self.model.dit.train()
        if count == 0:
            return {}
        return {k: v / count for k, v in totals.items()}

    def _log_metrics(self, row: dict[str, Any]) -> None:
        write_header = not self.metrics_csv.exists()
        with self.metrics_csv.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def train(self) -> dict[str, float]:
        """Run end-to-end training up to `training.max_steps` optimizer updates."""
        self.model.dit.train()
        self.optimizer.zero_grad(set_to_none=True)

        data_iter = iter(self.train_loader)
        pbar = tqdm(
            total=self.tcfg.max_steps,
            initial=self.global_step,
            desc=f"FD-HCFM [stage {self.tcfg.stage}]",
        )
        last_metrics: dict[str, float] = {}
        accum_steps = max(1, self.tcfg.grad_accum_steps)

        while self.global_step < self.tcfg.max_steps:
            lr = self._compute_lr(self.global_step)
            self._set_lr(lr)

            accum_loss = {
                "total": 0.0,
                "j_fm": 0.0,
                "ctmc": 0.0,
                "text": 0.0,
                "llm_response": 0.0,
            }
            for _ in range(accum_steps):
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(self.train_loader)
                    batch = next(data_iter)
                batch = self._prepare_batch_context(batch)

                if self.amp_dtype is not None:
                    with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                        loss_bd = self.model.training_step(
                            batch,
                            chunk_level_forcing=self.tcfg.chunk_level_forcing,
                            context_dropout_prob=self.tcfg.context_dropout_prob,
                            require_llm_context=self.require_llm_context,
                        )
                        response_loss = batch.get("llm_response_loss")
                        total_loss = loss_bd.total
                        if torch.is_tensor(response_loss):
                            total_loss = total_loss + (
                                self.tcfg.llm_response_loss_weight * response_loss
                            )
                        scaled_loss = total_loss / float(accum_steps)
                else:
                    loss_bd = self.model.training_step(
                        batch,
                        chunk_level_forcing=self.tcfg.chunk_level_forcing,
                        context_dropout_prob=self.tcfg.context_dropout_prob,
                        require_llm_context=self.require_llm_context,
                    )
                    response_loss = batch.get("llm_response_loss")
                    total_loss = loss_bd.total
                    if torch.is_tensor(response_loss):
                        total_loss = total_loss + (
                            self.tcfg.llm_response_loss_weight * response_loss
                        )
                    scaled_loss = total_loss / float(accum_steps)

                if self.use_scaler:
                    self.scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                accum_loss["total"] += float(total_loss.item()) / float(accum_steps)
                accum_loss["j_fm"] += float(loss_bd.j_fm.item()) / float(accum_steps)
                accum_loss["ctmc"] += float(loss_bd.ctmc.item()) / float(accum_steps)
                accum_loss["text"] += float(loss_bd.text.item()) / float(accum_steps)
                if torch.is_tensor(response_loss):
                    accum_loss["llm_response"] += (
                        float(response_loss.item()) / float(accum_steps)
                    )

            if self.use_scaler:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.trainable_parameters(), self.tcfg.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(self.model.trainable_parameters(), self.tcfg.max_grad_norm)
                self.optimizer.step()

            self.optimizer.zero_grad(set_to_none=True)
            if self.ema is not None:
                self.ema.update(self.model.dit)

            self.global_step += 1
            pbar.update(1)
            last_metrics = accum_loss

            if self.global_step % self.tcfg.log_every_steps == 0 or self.global_step == 1:
                pbar.set_postfix(
                    loss=f"{accum_loss['total']:.4f}",
                    jfm=f"{accum_loss['j_fm']:.4f}",
                    ctmc=f"{accum_loss['ctmc']:.4f}",
                    txt=f"{accum_loss['text']:.4f}",
                    llm=f"{accum_loss['llm_response']:.4f}",
                    lr=f"{lr:.2e}",
                )
                self._log_metrics(
                    {
                        "step": self.global_step,
                        "lr": lr,
                        **{
                            key: value
                            for key, value in accum_loss.items()
                            if key != "llm_response"
                        },
                    }
                )

            if self.val_loader is not None and self.global_step % self.tcfg.val_every_steps == 0:
                val_metrics = self.validate()
                if val_metrics:
                    self._log_metrics(
                        {
                            "step": self.global_step,
                            "split": "val",
                            **{
                                key: value
                                for key, value in val_metrics.items()
                                if key != "llm_response"
                            },
                        }
                    )

            if self.global_step % self.tcfg.save_every_steps == 0:
                self.save_checkpoint(f"step_{self.global_step}")
                self.save_checkpoint("latest")

        pbar.close()
        self.save_checkpoint("latest")
        if self.ema is not None:
            # Also save an EMA-applied inference checkpoint
            backup = copy.deepcopy(self.model.dit.state_dict())
            self.ema.copy_to(self.model.dit)
            self.save_checkpoint("latest_ema")
            self.model.dit.load_state_dict(backup)
        return last_metrics
