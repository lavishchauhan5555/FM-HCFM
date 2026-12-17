"""Stage 4 Single-Pass Combined Training Objective (Eqs. 22-25).

Computes all three head losses from a single forward pass:
  1. Head 1 (Inner-Monologue Text + Floor Control):
       L_text = -(1 / L) * sum_l log Softmax(l_hat_text, l)[w_l]
  2. Head 2 (Discrete Semantic Absorbing-State CTMC Flow):
       L_CTMC = -(1 / L) * sum_l I[c_{t_l, l}^(1) == MASK] * omega(t_l) * log Softmax(l_hat_sem, l)[c_{1,l}^(1)]
       where omega(t_l) = 1 / (1 - t_l + eps_stab), eps_stab = 1e-3
  3. Head 3 (Jacobian-Weighted Continuous Acoustic Velocity CFM):
       L_J-FM = (1 / L) * sum_l sum_d w_bar_d^2 * (v_hat_{theta, l, d} - u_{t_l, l, d}^target)^2
  4. Total:
       L_total = L_J-FM + lambda_sem * L_CTMC + lambda_text * L_text
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from fd_hcfm.constants import CTMC_ELBO_EPS_STAB, DEFAULT_LAMBDA_SEM, DEFAULT_LAMBDA_TEXT


@dataclass
class LossBreakdown:
    """Detailed scalar losses for logging and backward pass."""

    total: torch.Tensor
    j_fm: torch.Tensor
    ctmc: torch.Tensor
    text: torch.Tensor
    masked_frac: torch.Tensor


class FDHCFMLoss(nn.Module):
    """Joint Jacobian-CFM + Absorbing-CTMC + Inner-Monologue Text loss."""

    def __init__(
        self,
        lambda_sem: float = DEFAULT_LAMBDA_SEM,
        lambda_text: float = DEFAULT_LAMBDA_TEXT,
        eps_stab: float = CTMC_ELBO_EPS_STAB,
        text_pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.lambda_sem = lambda_sem
        self.lambda_text = lambda_text
        self.eps_stab = eps_stab
        self.text_pad_id = text_pad_id

    def forward(
        self,
        text_logits: torch.Tensor,
        semantic_logits: torch.Tensor,
        velocity_pred: torch.Tensor,
        text_targets: torch.Tensor,
        semantic_targets: torch.Tensor,
        velocity_targets: torch.Tensor,
        t: torch.Tensor,
        semantic_mask_indicator: torch.Tensor,
        jacobian_weights: torch.Tensor,
        valid_frame_mask: torch.Tensor | None = None,
        text_ignore_index: int = -100,
    ) -> LossBreakdown:
        """Compute composite FD-HCFM objective (Eq. 25).

        Args:
            text_logits: `[B, L, |V_text|]`
            semantic_logits: `[B, L, V]`
            velocity_pred: `[B, L, D]`
            text_targets: `[B, L]` int64 (positions with `text_ignore_index` excluded)
            semantic_targets: `[B, L]` int64 clean semantic tokens `c_1^(1)`
            velocity_targets: `[B, L, D]` float target velocity `r_tilde_1 - eps`
            t: `[B, L]` flow timesteps in `[0, 1]`
            semantic_mask_indicator: `[B, L]` bool `True` where `c_{t_l, l}^(1) == [MASK]`
            jacobian_weights: `[D]` normalized sensitivity weights `w_bar^2` (sum == D)
            valid_frame_mask: `[B, L]` bool mask (`True` on active conversational training frames,
                `False` on padding or prepended clean reference frames).
        """
        B, L, D = velocity_pred.shape
        if valid_frame_mask is None:
            valid_frame_mask = torch.ones((B, L), device=velocity_pred.device, dtype=torch.bool)

        valid_f = valid_frame_mask.float()
        denom_frames = valid_f.sum().clamp(min=1.0)

        # 1. Head 3: Jacobian-Weighted Continuous Acoustic CFM Loss (Eq. 24)
        w = jacobian_weights.to(device=velocity_pred.device, dtype=velocity_pred.dtype).view(1, 1, D)
        sq_err = (velocity_pred - velocity_targets).pow(2) * w  # [B, L, D]
        per_frame_jfm = sq_err.sum(dim=-1)  # [B, L]  (matches sum_d w_bar_d^2 (...)^2 in Eq. 24)
        loss_jfm = (per_frame_jfm * valid_f).sum() / denom_frames

        # 2. Head 2: Absorbing-State CTMC Flow Loss (Eq. 23)
        # Note: omega(t_l) = 1 / (1 - t_l + eps_stab)
        ce_sem = F.cross_entropy(
            semantic_logits.reshape(-1, semantic_logits.shape[-1]),
            semantic_targets.reshape(-1),
            reduction="none",
        ).reshape(B, L)
        omega = 1.0 / (1.0 - t.clamp(0.0, 1.0) + self.eps_stab)
        active_sem_mask = semantic_mask_indicator & valid_frame_mask
        loss_ctmc = (ce_sem * omega * active_sem_mask.float()).sum() / denom_frames

        # 3. Head 1: Inner-Monologue Text + Floor Control Loss (Eq. 22)
        text_valid = valid_frame_mask & (text_targets != text_ignore_index)
        if text_valid.any():
            safe_text_targets = torch.where(text_valid, text_targets, torch.zeros_like(text_targets))
            ce_text = F.cross_entropy(
                text_logits.reshape(-1, text_logits.shape[-1]),
                safe_text_targets.reshape(-1),
                reduction="none",
            ).reshape(B, L)
            loss_text = (ce_text * text_valid.float()).sum() / text_valid.float().sum().clamp(min=1.0)
        else:
            loss_text = velocity_pred.new_zeros(())

        total = loss_jfm + self.lambda_sem * loss_ctmc + self.lambda_text * loss_text
        masked_frac = active_sem_mask.float().sum() / denom_frames

        return LossBreakdown(
            total=total,
            j_fm=loss_jfm,
            ctmc=loss_ctmc,
            text=loss_text,
            masked_frac=masked_frac,
        )
