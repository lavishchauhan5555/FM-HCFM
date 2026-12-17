"""Verify Stage 4 composite losses: L_J-FM, L_CTMC ELBO weighting, L_text, and gradients."""

from __future__ import annotations

import torch

from fd_hcfm.losses.joint_loss import FDHCFMLoss


def test_joint_loss_elbo_masking_and_jacobian_weights() -> None:
    loss_fn = FDHCFMLoss(lambda_sem=0.5, lambda_text=0.25, eps_stab=1e-3)
    B, L, D, V, Vt = 2, 6, 8, 16, 20

    text_logits = torch.randn(B, L, Vt, requires_grad=True)
    sem_logits = torch.randn(B, L, V, requires_grad=True)
    vel_pred = torch.randn(B, L, D, requires_grad=True)

    text_targets = torch.randint(0, Vt, (B, L))
    text_targets[0, -1] = -100  # ignored
    sem_targets = torch.randint(0, V, (B, L))
    vel_targets = torch.randn(B, L, D)

    t = torch.tensor([[0.1, 0.5, 0.9, 0.2, 0.8, 1.0], [0.0, 0.3, 0.6, 0.7, 0.95, 0.4]])
    mask_ind = torch.tensor(
        [[True, True, False, True, False, False], [True, False, True, True, True, False]]
    )
    w_bar = torch.linspace(0.5, 1.5, D)
    w_bar = w_bar * (D / w_bar.sum())

    bd = loss_fn(
        text_logits=text_logits,
        semantic_logits=sem_logits,
        velocity_pred=vel_pred,
        text_targets=text_targets,
        semantic_targets=sem_targets,
        velocity_targets=vel_targets,
        t=t,
        semantic_mask_indicator=mask_ind,
        jacobian_weights=w_bar,
    )
    assert torch.isfinite(bd.total)
    assert bd.total.item() > 0.0
    assert torch.isclose(bd.total, bd.j_fm + 0.5 * bd.ctmc + 0.25 * bd.text, atol=1e-6)

    bd.total.backward()
    assert text_logits.grad is not None
    assert sem_logits.grad is not None
    assert vel_pred.grad is not None
