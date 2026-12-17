"""Synthetic two-channel conversational audio generator for Stage 3 testing & bootstrapping."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from fd_hcfm.audio.io import save_audio
from fd_hcfm.constants import CODEC_DOWNSAMPLE_FACTOR, SAMPLE_RATE


def _synth_voice_tone(
    num_samples: int,
    f0_hz: float,
    sample_rate: int = SAMPLE_RATE,
    amplitude: float = 0.25,
) -> torch.Tensor:
    """Generate a smooth harmonic speech-like waveform for deterministic smoke tests."""
    t = torch.arange(num_samples, dtype=torch.float32) / float(sample_rate)
    # Slowly varying pitch + 3 formants/harmonics
    f0 = f0_hz * (1.0 + 0.08 * torch.sin(2.0 * math.pi * 2.5 * t))
    phase = 2.0 * math.pi * torch.cumsum(f0 / float(sample_rate), dim=0)
    env = 0.6 + 0.4 * torch.sin(2.0 * math.pi * 4.0 * t).abs()
    wav = amplitude * env * (0.6 * torch.sin(phase) + 0.25 * torch.sin(2.0 * phase) + 0.15 * torch.sin(3.0 * phase))
    return wav


def create_synthetic_duplex_dataset(
    output_dir: str | Path,
    num_samples: int = 8,
    duration_sec: float = 4.0,
) -> Path:
    """Create a small synthetic two-channel full-duplex JSONL manifest + WAV files.

    Each conversation includes:
      - Agent speaking first,
      - User barge-in overlap triggering `<YIELD>`,
      - User speaking followed by Agent `<BC>` backchannel.
    """
    output_dir = Path(output_dir)
    audio_dir = output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "synthetic_duplex_manifest.jsonl"

    total_frames = int(round(duration_sec * 12.5))
    total_samples = total_frames * CODEC_DOWNSAMPLE_FACTOR

    records: list[dict] = []
    for idx in range(num_samples):
        user_wav = torch.zeros(1, total_samples)
        agent_wav = torch.zeros(1, total_samples)
        ref_wav = _synth_voice_tone(CODEC_DOWNSAMPLE_FACTOR * 16, f0_hz=175.0 + idx * 5.0).unsqueeze(0)

        # Agent speaks frames 2..22, gets interrupted around frame 18
        barge_frame = max(10, total_frames // 3)
        agent_start = 2 * CODEC_DOWNSAMPLE_FACTOR
        agent_stop = (barge_frame + 2) * CODEC_DOWNSAMPLE_FACTOR
        agent_wav[0, agent_start:agent_stop] = _synth_voice_tone(
            agent_stop - agent_start, f0_hz=175.0 + idx * 5.0
        )

        # User barges in at barge_frame and speaks until frame total_frames - 4
        user_start = barge_frame * CODEC_DOWNSAMPLE_FACTOR
        user_stop = (total_frames - 4) * CODEC_DOWNSAMPLE_FACTOR
        user_wav[0, user_start:user_stop] = _synth_voice_tone(
            user_stop - user_start, f0_hz=125.0 + idx * 4.0
        )

        # Agent emits brief backchannel near frame total_frames // 2 + 4
        bc_frame = min(total_frames - 6, barge_frame + 8)
        bc_start = bc_frame * CODEC_DOWNSAMPLE_FACTOR
        bc_stop = (bc_frame + 2) * CODEC_DOWNSAMPLE_FACTOR
        agent_wav[0, bc_start:bc_stop] = _synth_voice_tone(
            bc_stop - bc_start, f0_hz=175.0 + idx * 5.0, amplitude=0.18
        )

        u_path = audio_dir / f"conv_{idx:03d}_user.wav"
        a_path = audio_dir / f"conv_{idx:03d}_agent.wav"
        r_path = audio_dir / f"conv_{idx:03d}_ref.wav"
        save_audio(u_path, user_wav, SAMPLE_RATE)
        save_audio(a_path, agent_wav, SAMPLE_RATE)
        save_audio(r_path, ref_wav, SAMPLE_RATE)

        # Frame-aligned inner monologue tokens & control events
        control_events = [
            {"frame": barge_frame, "token": "<YIELD>"},
            {"frame": bc_frame, "token": "<BC>"},
        ]
        records.append(
            {
                "id": f"synth_{idx:03d}",
                "user_audio": str(u_path),
                "agent_audio": str(a_path),
                "ref_audio": str(r_path),
                "text": "hello how can i help you today yes okay",
                "language": "en",
                "control_events": control_events,
                "agent_active_ranges": [[2, barge_frame + 2], [bc_frame, bc_frame + 2]],
            }
        )

    with manifest_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    return manifest_path
