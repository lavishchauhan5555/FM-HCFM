"""Frozen Speaker Verification Encoder (ECAPA-TDNN / WavLM / Built-in fallback).

Extracts time-invariant global speaker identity vector s_spk in R^{d_s} from
a 3-10 s reference audio prompt y_ref (Stage 2, Section 3.2.2).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from fd_hcfm.audio.io import resample_waveform
from fd_hcfm.config import SpeakerEncoderConfig


class _BuiltinECAPAStyleEncoder(nn.Module):
    """Lightweight Conv1d + Attentive Statistics Pooling speaker encoder (192-dim)."""

    def __init__(self, n_mels: int = 80, channels: int = 256, emb_dim: int = 192, sample_rate: int = 16000) -> None:
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=512,
            win_length=400,
            hop_length=160,
            n_mels=n_mels,
        )
        self.conv1 = nn.Conv1d(n_mels, channels, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, dilation=2, padding=2)
        self.conv3 = nn.Conv1d(channels, channels, kernel_size=3, dilation=3, padding=3)
        self.attn = nn.Sequential(
            nn.Conv1d(channels, 128, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(128, channels, kernel_size=1),
        )
        self.proj = nn.Linear(channels * 2, emb_dim)

    def forward(self, wav_16k: torch.Tensor) -> torch.Tensor:
        # wav_16k: [B, T]
        if wav_16k.ndim == 3:
            wav_16k = wav_16k.squeeze(1)
        mel = self.mel(wav_16k).clamp(min=1e-5).log()  # [B, M, Frames]
        mel = mel - mel.mean(dim=-1, keepdim=True)
        h = F.relu(self.conv1(mel))
        h = h + F.relu(self.conv2(h))
        h = h + F.relu(self.conv3(h))
        w = torch.softmax(self.attn(h), dim=-1)
        mean = (h * w).sum(dim=-1)
        var = ((h - mean.unsqueeze(-1)).pow(2) * w).sum(dim=-1).clamp(min=1e-6)
        stats = torch.cat([mean, var.sqrt()], dim=-1)
        emb = self.proj(stats)
        return F.normalize(emb, p=2, dim=-1)


class SpeakerEncoder(nn.Module):
    """Unified frozen speaker encoder producing L2-normalized `s_spk` of shape `[B, d_s]`."""

    def __init__(self, cfg: SpeakerEncoderConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or SpeakerEncoderConfig()
        self.embedding_dim = self.cfg.embedding_dim
        self.target_sr = self.cfg.sample_rate
        self.backend_name, self._encoder, self._proj = self._load_backend(self.cfg)
        if self.cfg.freeze:
            self.eval()
            for p in self.parameters():
                p.requires_grad_(False)

    @staticmethod
    def _load_backend(cfg: SpeakerEncoderConfig) -> tuple[str, nn.Module, nn.Module | None]:
        backend = cfg.backend.lower()
        errors: list[str] = []

        if backend in ("auto", "speechbrain"):
            try:
                from speechbrain.inference.speaker import EncoderClassifier

                clf = EncoderClassifier.from_hparams(source=cfg.repo_id, run_opts={"device": "cpu"})
                return "speechbrain", clf, None
            except Exception as exc:
                if backend == "speechbrain":
                    raise RuntimeError(f"Failed to load SpeechBrain ECAPA-TDNN ({cfg.repo_id}): {exc}") from exc
                errors.append(f"speechbrain: {exc}")

        if backend in ("auto", "wavlm"):
            try:
                from transformers import AutoModel

                repo = "microsoft/wavlm-base-plus-sv" if "ecapa" in cfg.repo_id else cfg.repo_id
                model = AutoModel.from_pretrained(repo)
                hidden = getattr(model.config, "hidden_size", 768)
                proj = nn.Linear(hidden, cfg.embedding_dim) if hidden != cfg.embedding_dim else None
                return "wavlm", model, proj
            except Exception as exc:
                if backend == "wavlm":
                    raise RuntimeError(f"Failed to load WavLM speaker encoder: {exc}") from exc
                errors.append(f"wavlm: {exc}")

        if backend == "builtin":
            return (
                "builtin",
                _BuiltinECAPAStyleEncoder(emb_dim=cfg.embedding_dim, sample_rate=cfg.sample_rate),
                None,
            )
        if backend == "auto":
            raise RuntimeError(
                "Could not load a pretrained speaker encoder. Install/configure SpeechBrain or "
                "WavLM, or select backend='builtin' explicitly for tests. " + "; ".join(errors)
            )
        raise ValueError(f"Unsupported speaker encoder backend: {cfg.backend}")

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device if any(True for _ in self.parameters()) else torch.device("cpu")

    @torch.no_grad()
    def forward(self, wav: torch.Tensor, sample_rate: int = 24_000) -> torch.Tensor:
        """Extract `[B, embedding_dim]` speaker vector from `[B, T]` or `[B, 1, T]` audio."""
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        elif wav.ndim == 3:
            wav = wav.squeeze(1)

        wav = wav.float()
        if sample_rate != self.target_sr:
            wav = resample_waveform(wav, sample_rate, self.target_sr)

        if self.backend_name == "speechbrain":
            embs = self._encoder.encode_batch(wav.to(self.device))
            embs = embs.squeeze(1)
            return F.normalize(embs, p=2, dim=-1)

        if self.backend_name == "wavlm":
            out = self._encoder(wav.to(self.device))
            pooled = out.last_hidden_state.mean(dim=1)
            if self._proj is not None:
                pooled = self._proj(pooled)
            return F.normalize(pooled, p=2, dim=-1)

        return self._encoder(wav.to(self.device))
