"""Audio utilities, Acoustic Echo Cancellation (AEC), and synthetic dialogue helpers."""

from fd_hcfm.audio.aec import AdaptiveEchoCanceller
from fd_hcfm.audio.io import (
    AudioRingBuffer,
    chunk_waveform,
    load_audio,
    pad_to_frame_multiple,
    resample_waveform,
    save_audio,
)

__all__ = [
    "AdaptiveEchoCanceller",
    "AudioRingBuffer",
    "chunk_waveform",
    "load_audio",
    "pad_to_frame_multiple",
    "resample_waveform",
    "save_audio",
]
