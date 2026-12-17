"""Offline Step B: Decoder-Jacobian Perceptual Sensitivity Weights (Stage 1, Eqs. 12-15).

Computes per-channel diagonal Gauss-Newton sensitivity weights via central finite
differences of the composed ZCA-unwhitening + Mimi decoder D_tilde:
    w_d^2 = (1 / M_cal) * sum_m || (D_tilde(e^(1,m), r_tilde^(m) + delta e_d)
                                   - D_tilde(e^(1,m), r_tilde^(m) - delta e_d)) / (2 * delta) ||_2^2
    w_bar_d^2 = (D * w_d^2) / sum_j(w_j^2)    (ensuring Tr(W) = D)
"""

from __future__ import annotations

from typing import Sequence

import torch
from tqdm import tqdm

from fd_hcfm.calibration.zca import ZCAWhitening
from fd_hcfm.codec.mimi_wrapper import MimiCodecWrapper
from fd_hcfm.constants import JACOBIAN_FINITE_DIFF_DELTA


@torch.no_grad()
def compute_decoder_jacobian_weights(
    codec: MimiCodecWrapper,
    zca: ZCAWhitening,
    waveforms: Sequence[torch.Tensor],
    delta: float = JACOBIAN_FINITE_DIFF_DELTA,
    max_frames_per_utterance: int = 25,
    show_progress: bool = True,
) -> torch.Tensor:
    """Estimate normalized Decoder-Jacobian sensitivity weights `w_bar^2` of shape `[D]`.

    Args:
        codec: Frozen Mimi codec wrapper.
        zca: Fitted ZCA whitening transform.
        waveforms: Sequence of M_cal (~64) calibration waveforms `[1, T]` or `[T]`.
        delta: Finite difference step size (default ``1e-3``).
        max_frames_per_utterance: Optional frame cap per utterance to keep 2D passes fast.
        show_progress: Show tqdm progress bar over the D=512 dimensions.

    Returns:
        1D tensor ``w_bar_sq`` of shape ``[D]`` with ``w_bar_sq.sum() == D``.
    """
    if len(waveforms) == 0:
        raise ValueError("Need at least one calibration waveform to compute Jacobian weights.")

    device = codec.device
    D = codec.latent_dim

    # Pre-encode all M_cal utterances once
    e_sem_list: list[torch.Tensor] = []
    r_tilde_list: list[torch.Tensor] = []
    for wav in waveforms:
        latents = codec.encode_factorized(wav)
        e_s = latents.e_sem[:, :max_frames_per_utterance, :]
        r_t = zca.whiten(latents.r_ac[:, :max_frames_per_utterance, :])
        e_sem_list.append(e_s)
        r_tilde_list.append(r_t)

    w_sq = torch.zeros(D, dtype=torch.float64, device=device)
    M_cal = len(e_sem_list)

    dim_iter = range(D)
    if show_progress:
        dim_iter = tqdm(dim_iter, desc="Jacobian Finite-Diff (2D passes)", leave=False)

    for d in dim_iter:
        e_d = torch.zeros(D, dtype=torch.float32, device=device)
        e_d[d] = delta

        accum_m = 0.0
        for m in range(M_cal):
            e_sem = e_sem_list[m]
            r_tilde = r_tilde_list[m]
            r_plus = zca.unwhiten(r_tilde + e_d)
            r_minus = zca.unwhiten(r_tilde - e_d)
            y_plus = codec.decode_from_latent(e_sem + r_plus)
            y_minus = codec.decode_from_latent(e_sem + r_minus)
            diff = (y_plus - y_minus) / (2.0 * delta)
            accum_m += float(diff.pow(2).sum().item())

        w_sq[d] = accum_m / float(M_cal)

    # Eq. (15): Normalize so Tr(W) = D
    total = w_sq.sum().clamp(min=1e-12)
    w_bar_sq = (float(D) * w_sq / total).float().cpu()
    return w_bar_sq
