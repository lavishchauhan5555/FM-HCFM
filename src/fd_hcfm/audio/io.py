"""Audio loading, resampling, frame chunking, and flushable playback ring buffer."""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

from fd_hcfm.constants import CODEC_DOWNSAMPLE_FACTOR, SAMPLE_RATE


def resample_waveform(waveform: torch.Tensor, orig_sr: int, target_sr: int) -> torch.Tensor:
    """Resample waveform tensor `[..., T]` from `orig_sr` to `target_sr`."""
    if orig_sr == target_sr:
        return waveform
    return torchaudio.functional.resample(waveform, orig_freq=orig_sr, new_freq=target_sr)


def load_audio(
    path: str | Path,
    target_sr: int = SAMPLE_RATE,
    mono: bool = True,
) -> torch.Tensor:
    """Load an audio file as a float32 tensor `[C, T]` (or `[1, T]` when mono=True)."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    # soundfile returns [T, C] -> [C, T]
    wav = torch.from_numpy(data.T.copy())
    if mono and wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = resample_waveform(wav, sr, target_sr)
    return wav


def save_audio(
    path: str | Path,
    waveform: torch.Tensor | np.ndarray,
    sample_rate: int = SAMPLE_RATE,
) -> None:
    """Save waveform tensor `[T]` or `[C, T]` to disk as 16-bit PCM WAV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if torch.is_tensor(waveform):
        arr = waveform.detach().cpu().float().numpy()
    else:
        arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim == 2:
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            arr = arr.T  # [C, T] -> [T, C]
    arr = np.clip(arr, -1.0, 1.0)
    sf.write(str(path), arr, sample_rate, subtype="PCM_16")


def pad_to_frame_multiple(
    waveform: torch.Tensor,
    frame_size: int = CODEC_DOWNSAMPLE_FACTOR,
) -> tuple[torch.Tensor, int]:
    """Right-pad `[..., T]` to a positive multiple of `frame_size` (1920 samples = 80 ms)."""
    T = waveform.shape[-1]
    rem = T % frame_size
    if T == 0:
        pad_len = frame_size
    elif rem != 0:
        pad_len = frame_size - rem
    else:
        pad_len = 0
    if pad_len > 0:
        waveform = torch.nn.functional.pad(waveform, (0, pad_len))
    return waveform, pad_len


def chunk_waveform(
    waveform: torch.Tensor,
    frame_size: int = CODEC_DOWNSAMPLE_FACTOR,
) -> list[torch.Tensor]:
    """Split `[C, T]` waveform into exact 80 ms frames of shape `[C, frame_size]`."""
    wav, _ = pad_to_frame_multiple(waveform, frame_size)
    num_frames = wav.shape[-1] // frame_size
    return [wav[..., i * frame_size : (i + 1) * frame_size] for i in range(num_frames)]


class AudioRingBuffer:
    """Bounded playback queue supporting instantaneous flush on <YIELD> barge-in (<= 160 ms)."""

    def __init__(self, max_frames: int = 2) -> None:
        self.max_frames = max_frames
        self._queue: deque[torch.Tensor] = deque()
        self._flushed_count = 0

    def push(self, frame_wav: torch.Tensor) -> torch.Tensor | None:
        """Push an 80 ms decoded audio frame; returns evicted oldest frame if buffer full."""
        evicted = None
        if len(self._queue) >= self.max_frames:
            evicted = self._queue.popleft()
        self._queue.append(frame_wav.detach().cpu())
        return evicted

    def pop_all(self) -> list[torch.Tensor]:
        """Drain all queued audio frames in FIFO order for playback."""
        frames = list(self._queue)
        self._queue.clear()
        return frames

    def flush(self) -> int:
        """Immediately discard unplayed queued audio upon <YIELD> barge-in."""
        dropped = len(self._queue)
        self._queue.clear()
        self._flushed_count += dropped
        return dropped

    @property
    def num_queued_frames(self) -> int:
        return len(self._queue)

    @property
    def total_flushed_frames(self) -> int:
        return self._flushed_count
