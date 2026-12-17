"""Offline Step A: ZCA (Mahalanobis) Whitening Transformation (Stage 1, Eqs. 7-11).

Eliminates covariance anisotropy and off-diagonal correlations across Mimi's
512 acoustic residual channels without retraining the codec:
    mu = (1 / N_cal) * sum(r_ac)
    Sigma_lambda = (1 / (N_cal - 1)) * sum((r_ac - mu)(r_ac - mu)^T) + lambda * I_D
    Sigma_lambda = U * Lambda * U^T
    Sigma_lambda^{-1/2} = U * Lambda^{-1/2} * U^T
    Sigma_lambda^{1/2}  = U * Lambda^{1/2} * U^T
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from fd_hcfm.constants import CODEC_LATENT_DIM, ZCA_TIKHONOV_LAMBDA


class RunningZCACalibrator:
    """Streaming double-precision accumulator for empirical mean and covariance."""

    def __init__(self, dim: int = CODEC_LATENT_DIM, tikhonov_lambda: float = ZCA_TIKHONOV_LAMBDA) -> None:
        self.dim = dim
        self.tikhonov_lambda = tikhonov_lambda
        self.count: int = 0
        self.sum_x = torch.zeros(dim, dtype=torch.float64)
        self.sum_xxT = torch.zeros(dim, dim, dtype=torch.float64)

    @torch.no_grad()
    def update(self, r_ac: torch.Tensor) -> None:
        """Accumulate a batch of acoustic residuals `[..., D]` into running statistics."""
        flat = r_ac.detach().reshape(-1, self.dim).to(device="cpu", dtype=torch.float64)
        if flat.numel() == 0:
            return
        self.count += flat.shape[0]
        self.sum_x += flat.sum(dim=0)
        self.sum_xxT += flat.t() @ flat

    def finalize(self) -> dict[str, torch.Tensor]:
        """Compute `(mean, zca_forward, zca_inverse, eigenvalues)` via symmetric eigendecomposition."""
        if self.count < 2:
            raise ValueError(f"Need at least 2 frames for covariance estimation, got {self.count}")

        mean = self.sum_x / float(self.count)
        # Unbiased sample covariance: (sum(x x^T) - N * mu * mu^T) / (N - 1) + lambda * I
        centered_outer = self.sum_xxT - float(self.count) * torch.outer(mean, mean)
        cov = centered_outer / float(self.count - 1)
        cov = 0.5 * (cov + cov.t())  # enforce exact symmetry
        cov = cov + self.tikhonov_lambda * torch.eye(self.dim, dtype=torch.float64)

        eigvals, eigvecs = torch.linalg.eigh(cov)
        eigvals = eigvals.clamp(min=self.tikhonov_lambda)

        inv_sqrt_vals = eigvals.rsqrt()
        sqrt_vals = eigvals.sqrt()

        # Eq. (9): Sigma^{-1/2} = U Lambda^{-1/2} U^T ; Sigma^{1/2} = U Lambda^{1/2} U^T
        zca_forward = (eigvecs * inv_sqrt_vals.unsqueeze(0)) @ eigvecs.t()
        zca_inverse = (eigvecs * sqrt_vals.unsqueeze(0)) @ eigvecs.t()

        return {
            "mean": mean.float(),
            "zca_forward": zca_forward.float(),
            "zca_inverse": zca_inverse.float(),
            "eigenvalues": eigvals.float(),
            "num_frames": torch.tensor(self.count, dtype=torch.long),
        }


class ZCAWhitening(nn.Module):
    """Differentiable/buffer-backed ZCA forward and inverse transform module."""

    def __init__(
        self,
        dim: int = CODEC_LATENT_DIM,
        mean: torch.Tensor | None = None,
        zca_forward: torch.Tensor | None = None,
        zca_inverse: torch.Tensor | None = None,
        jacobian_weights: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.register_buffer("mean", torch.zeros(dim) if mean is None else mean.float().clone())
        self.register_buffer(
            "zca_forward", torch.eye(dim) if zca_forward is None else zca_forward.float().clone()
        )
        self.register_buffer(
            "zca_inverse", torch.eye(dim) if zca_inverse is None else zca_inverse.float().clone()
        )
        self.register_buffer(
            "jacobian_weights",
            torch.ones(dim) if jacobian_weights is None else jacobian_weights.float().clone(),
        )

    def whiten(self, r_ac: torch.Tensor) -> torch.Tensor:
        """Eq. (10): r_tilde = (r_ac - mu) @ Sigma^{-1/2}."""
        mean = self.mean.to(dtype=r_ac.dtype, device=r_ac.device)
        mat = self.zca_forward.to(dtype=r_ac.dtype, device=r_ac.device)
        return torch.matmul(r_ac - mean, mat)

    def unwhiten(self, r_tilde: torch.Tensor) -> torch.Tensor:
        """Eq. (11): r_hat = r_tilde @ Sigma^{1/2} + mu."""
        mean = self.mean.to(dtype=r_tilde.dtype, device=r_tilde.device)
        mat = self.zca_inverse.to(dtype=r_tilde.dtype, device=r_tilde.device)
        return torch.matmul(r_tilde, mat) + mean

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "dim": self.dim,
                "mean": self.mean.cpu(),
                "zca_forward": self.zca_forward.cpu(),
                "zca_inverse": self.zca_inverse.cpu(),
                "jacobian_weights": self.jacobian_weights.cpu(),
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, map_location: str | torch.device = "cpu") -> "ZCAWhitening":
        payload = torch.load(path, map_location=map_location, weights_only=True)
        return cls(
            dim=int(payload["dim"]),
            mean=payload["mean"],
            zca_forward=payload["zca_forward"],
            zca_inverse=payload["zca_inverse"],
            jacobian_weights=payload.get("jacobian_weights"),
        )
