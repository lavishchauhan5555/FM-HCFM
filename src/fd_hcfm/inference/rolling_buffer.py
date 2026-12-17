"""Rolling-window denoising with per-frame flow time and CTMC unmasking."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from fd_hcfm.constants import CODEC_LATENT_DIM, SEMANTIC_MASK_TOKEN_ID


@dataclass
class EmittedFrame:
    """Finalized (t = 1.00) frame popped from the leading edge of the rolling buffer."""

    c_sem: torch.Tensor    # [1] int64 clean semantic token c^(1)
    r_tilde: torch.Tensor  # [D] float whitened acoustic residual x_tilde_1
    u_sem: torch.Tensor    # [1] int64 corresponding user semantic token
    u_ac: torch.Tensor     # [D] float corresponding user whitened residual
    text_token_id: int     # Predicted Head 1 token ID


class RollingDenoisingBuffer:
    """Keep up to K lookahead frames plus the new frame at flow time zero."""

    def __init__(
        self,
        window_size: int = 3,
        latent_dim: int = CODEC_LATENT_DIM,
        mask_token_id: int = SEMANTIC_MASK_TOKEN_ID,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.window_size = window_size
        self.max_active_frames = window_size + 1
        self.D = latent_dim
        self.mask_token_id = mask_token_id
        self.device = torch.device(device)
        self.dtype = dtype
        self.dt = 1.0 / float(self.max_active_frames)
        self.reset()

    @property
    def K(self) -> int:
        return self.x_buf.shape[1]

    def reset(self) -> None:
        self.x_buf = torch.empty((1, 0, self.D), device=self.device, dtype=self.dtype)
        self.c_buf = torch.empty((1, 0), device=self.device, dtype=torch.long)
        self.t_buf = torch.empty((1, 0), device=self.device, dtype=self.dtype)
        self.u_sem_buf = torch.empty((1, 0), device=self.device, dtype=torch.long)
        self.u_ac_buf = torch.empty((1, 0, self.D), device=self.device, dtype=self.dtype)

    def append_frame(self, u_sem: torch.Tensor, u_ac: torch.Tensor) -> None:
        """Add a fresh noise/mask frame paired with this tick's user observation."""
        if self.K >= self.max_active_frames:
            raise RuntimeError("Rolling window is full before its oldest frame was finalized.")
        self.x_buf = torch.cat(
            [self.x_buf, torch.randn((1, 1, self.D), device=self.device, dtype=self.dtype)],
            dim=1,
        )
        self.c_buf = torch.cat(
            [
                self.c_buf,
                torch.full((1, 1), self.mask_token_id, device=self.device, dtype=torch.long),
            ],
            dim=1,
        )
        self.t_buf = torch.cat(
            [self.t_buf, torch.zeros((1, 1), device=self.device, dtype=self.dtype)], dim=1
        )
        self.u_sem_buf = torch.cat(
            [self.u_sem_buf, u_sem.reshape(1, 1).to(device=self.device, dtype=torch.long)], dim=1
        )
        self.u_ac_buf = torch.cat(
            [
                self.u_ac_buf,
                u_ac.reshape(1, 1, self.D).to(device=self.device, dtype=self.dtype),
            ],
            dim=1,
        )

    @staticmethod
    def apply_dual_scale_cfg(
        sem_logits_cond: torch.Tensor,
        sem_logits_uncond: torch.Tensor,
        vel_cond: torch.Tensor,
        vel_uncond: torch.Tensor,
        w_sem: float = 2.0,
        w_ac: float = 1.5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply Dual-Scale Classifier-Free Guidance (Eqs. 27-28)."""
        l_cfg = sem_logits_uncond + w_sem * (sem_logits_cond - sem_logits_uncond)
        v_cfg = vel_uncond + w_ac * (vel_cond - vel_uncond)
        return l_cfg, v_cfg

    @torch.no_grad()
    def step_and_pop(
        self,
        sem_logits_cfg: torch.Tensor,
        vel_cfg: torch.Tensor,
        text_logits_cond: torch.Tensor,
        tau_temp: float = 0.8,
    ) -> EmittedFrame | None:
        """Advance active frames and emit only after the oldest reaches flow time one."""
        if self.K == 0:
            raise RuntimeError("Cannot denoise an empty rolling window.")

        self.x_buf = self.x_buf + self.dt * vel_cfg.to(self.dtype)

        temp = max(tau_temp, 1e-4)
        probs = F.softmax(sem_logits_cfg / temp, dim=-1)
        for slot in range(self.K):
            if int(self.c_buf[0, slot].item()) == self.mask_token_id:
                t_val = float(self.t_buf[0, slot].item())
                p_unmask = min(1.0, self.dt / max(1.0 - t_val, 1e-6))
                if p_unmask >= 1.0 - 1e-6 or float(torch.rand((), device=self.device).item()) < p_unmask:
                    sampled = torch.multinomial(probs[0, slot], num_samples=1).squeeze(-1)
                    self.c_buf[0, slot] = sampled

        self.t_buf = (self.t_buf + self.dt).clamp(max=1.0)
        if float(self.t_buf[0, 0].item()) < 1.0:
            return None

        pred_text_id = int(text_logits_cond[0, 0].argmax(dim=-1).item())
        emitted = EmittedFrame(
            c_sem=self.c_buf[:, 0].clone(),
            r_tilde=self.x_buf[0, 0].clone(),
            u_sem=self.u_sem_buf[:, 0].clone(),
            u_ac=self.u_ac_buf[0, 0].clone(),
            text_token_id=pred_text_id,
        )

        self.x_buf = self.x_buf[:, 1:].clone()
        self.c_buf = self.c_buf[:, 1:].clone()
        self.t_buf = self.t_buf[:, 1:].clone()
        self.u_sem_buf = self.u_sem_buf[:, 1:].clone()
        self.u_ac_buf = self.u_ac_buf[:, 1:].clone()
        return emitted
