"""Stage 1 verification: ZCA whitening covariance identity & Jacobian trace normalization."""

from __future__ import annotations

import pytest
import torch

from fd_hcfm.calibration.jacobian import compute_decoder_jacobian_weights
from fd_hcfm.calibration.zca import RunningZCACalibrator, ZCAWhitening
from fd_hcfm.codec.mimi_wrapper import MimiCodecWrapper
from fd_hcfm.config import CalibrationConfig, CodecConfig, ModelConfig
from fd_hcfm.models.fd_hcfm import FDHCFMModel


def test_zca_whitening_recovers_identity_covariance_and_roundtrip() -> None:
    torch.manual_seed(7)
    N, D = 4000, 32
    # Construct strongly anisotropic & correlated synthetic codec residuals
    scales = torch.logspace(-1.0, 1.0, D)
    q_mat, _ = torch.linalg.qr(torch.randn(D, D))
    raw = (torch.randn(N, D) * scales) @ q_mat.t() + torch.linspace(-2.0, 2.0, D)

    acc = RunningZCACalibrator(dim=D, tikhonov_lambda=1e-5)
    acc.update(raw[:1500])
    acc.update(raw[1500:])
    stats = acc.finalize()

    zca = ZCAWhitening(
        dim=D,
        mean=stats["mean"],
        zca_forward=stats["zca_forward"],
        zca_inverse=stats["zca_inverse"],
    )
    whitened = zca.whiten(raw)
    reconstructed = zca.unwhiten(whitened)

    assert torch.allclose(whitened.mean(dim=0), torch.zeros(D), atol=1e-4)
    cov_w = torch.cov(whitened.t())
    assert torch.allclose(cov_w, torch.eye(D), atol=1e-2)
    assert torch.allclose(reconstructed, raw, atol=1e-4)


def test_decoder_jacobian_weights_trace_equals_d() -> None:
    torch.manual_seed(11)
    codec = MimiCodecWrapper(CodecConfig(backend="mock", latent_dim=16, semantic_codebook_size=64, downsample_factor=160))
    wavs = [torch.randn(1, 160 * 6) * 0.1 for _ in range(3)]
    acc = RunningZCACalibrator(dim=16, tikhonov_lambda=1e-5)
    for w in wavs:
        acc.update(codec.encode_factorized(w).r_ac)
    stats = acc.finalize()
    zca = ZCAWhitening(
        dim=16,
        mean=stats["mean"],
        zca_forward=stats["zca_forward"],
        zca_inverse=stats["zca_inverse"],
    )

    w_bar_sq = compute_decoder_jacobian_weights(
        codec=codec,
        zca=zca,
        waveforms=wavs,
        delta=1e-3,
        max_frames_per_utterance=4,
        show_progress=False,
    )
    assert w_bar_sq.shape == (16,)
    assert torch.all(w_bar_sq > 0)
    assert torch.isclose(w_bar_sq.sum(), torch.tensor(16.0), atol=1e-3)


def test_model_requires_calibration_when_stats_file_is_missing(tmp_path) -> None:
    cfg = ModelConfig(
        codec=CodecConfig(backend="mock", latent_dim=8, semantic_codebook_size=16),
        calibration=CalibrationConfig(stats_path=str(tmp_path / "missing.pt")),
    )
    with pytest.raises(FileNotFoundError, match="Run the codec calibration step first"):
        FDHCFMModel(cfg=cfg, text_vocab_size=16, codec=MimiCodecWrapper(cfg.codec))
