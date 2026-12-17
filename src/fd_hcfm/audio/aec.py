"""Adaptive Normalized Least Mean Squares (NLMS) Acoustic Echo Cancellation (AEC).

Implements the Stage 1 Concept Deep-Dive (Page 3):
    y_mic(t) = y_user(t) + (h_room * y_agent)(t) + n(t)
Using the known digital output waveform y_agent as a reference signal, the adaptive FIR
filter estimates h_hat_room and subtracts the acoustic echo before the signal enters
the frozen Mimi codec encoder.
"""

from __future__ import annotations

import numpy as np
import torch


class AdaptiveEchoCanceller:
    """Block/sample-level NLMS adaptive echo canceller operating at 24 kHz."""

    def __init__(
        self,
        filter_length: int = 512,
        step_size: float = 0.25,
        eps: float = 1e-6,
        double_talk_threshold: float = 1.5,
    ) -> None:
        self.filter_length = filter_length
        self.step_size = step_size
        self.eps = eps
        self.double_talk_threshold = double_talk_threshold
        self.reset()

    def reset(self) -> None:
        """Reset adaptive room impulse response estimate and reference history."""
        self.weights = np.zeros(self.filter_length, dtype=np.float32)
        self.ref_history = np.zeros(self.filter_length - 1, dtype=np.float32)

    def process_frame(
        self,
        mic_frame: torch.Tensor | np.ndarray,
        agent_ref_frame: torch.Tensor | np.ndarray | None = None,
    ) -> torch.Tensor:
        """Subtract estimated speaker echo from a microphone frame.

        Args:
            mic_frame: Microphone samples of shape ``[T]`` or ``[1, T]``.
            agent_ref_frame: Known digital agent output samples played simultaneously,
                matching ``mic_frame`` length. If ``None`` or zero, passes through cleanly.

        Returns:
            Echo-cancelled user speech tensor matching the shape/device of ``mic_frame``.
        """
        is_tensor = torch.is_tensor(mic_frame)
        orig_shape = mic_frame.shape
        orig_device = mic_frame.device if is_tensor else None
        orig_dtype = mic_frame.dtype if is_tensor else None

        mic_np = (
            mic_frame.detach().cpu().float().reshape(-1).numpy()
            if is_tensor
            else np.asarray(mic_frame, dtype=np.float32).reshape(-1)
        )

        if agent_ref_frame is None:
            out = mic_np
        else:
            ref_np = (
                agent_ref_frame.detach().cpu().float().reshape(-1).numpy()
                if torch.is_tensor(agent_ref_frame)
                else np.asarray(agent_ref_frame, dtype=np.float32).reshape(-1)
            )
            if len(ref_np) != len(mic_np):
                if len(ref_np) < len(mic_np):
                    ref_np = np.pad(ref_np, (0, len(mic_np) - len(ref_np)))
                else:
                    ref_np = ref_np[: len(mic_np)]

            if float(np.max(np.abs(ref_np))) < 1e-7 and float(np.max(np.abs(self.ref_history))) < 1e-7:
                out = mic_np
            else:
                out = self._nlms_filter(mic_np, ref_np)

        if is_tensor:
            return torch.from_numpy(out.copy()).to(device=orig_device, dtype=orig_dtype).reshape(orig_shape)
        return out.reshape(orig_shape)

    def _nlms_filter(self, mic: np.ndarray, ref: np.ndarray) -> np.ndarray:
        n_samples = len(mic)
        padded_ref = np.concatenate([self.ref_history, ref])
        err = np.empty(n_samples, dtype=np.float32)
        L = self.filter_length
        w = self.weights
        mu = self.step_size
        eps = self.eps

        for n in range(n_samples):
            # Reference vector [ref[n], ref[n-1], ..., ref[n-L+1]]
            x_vec = padded_ref[n : n + L][::-1]
            y_hat = float(np.dot(w, x_vec))
            e_n = float(mic[n]) - y_hat
            err[n] = e_n

            ref_energy = float(np.dot(x_vec, x_vec))
            # Simple Geigel-style double-talk freeze: slow adaptation when user barge-in dominates
            if ref_energy > 1e-8:
                is_double_talk = abs(float(mic[n])) > self.double_talk_threshold * (np.sqrt(ref_energy / L) + 1e-4)
                eff_mu = mu * 0.1 if is_double_talk else mu
                w += (eff_mu * e_n / (ref_energy + eps)) * x_vec

        self.weights = w
        self.ref_history = padded_ref[-(L - 1) :].astype(np.float32, copy=True)
        return err
