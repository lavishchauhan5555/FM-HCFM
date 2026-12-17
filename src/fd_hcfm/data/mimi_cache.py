"""Offline export of frozen Mimi factorized latents for dialogue manifests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from fd_hcfm.audio.io import load_audio, pad_to_frame_multiple
from fd_hcfm.codec.mimi_wrapper import MimiCodecWrapper


MIMI_CACHE_VERSION = 2


def _encode_stream(codec: MimiCodecWrapper, waveform: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    latents = codec.encode_factorized(waveform.unsqueeze(0).to(codec.device))
    return latents.c_sem[0].detach().cpu(), latents.r_ac[0].detach().float().cpu()


def precompute_mimi_manifest(
    codec: MimiCodecWrapper,
    manifest_path: str | Path,
    output_manifest: str | Path,
    cache_dir: str | Path,
    max_seq_frames: int,
    ref_prompt_max_frames: int,
    fallback_ref_frames: int = 38,
) -> int:
    """Write cached semantic code IDs/residual latents and a matching output manifest."""
    manifest_path = Path(manifest_path)
    output_manifest = Path(output_manifest)
    if manifest_path.resolve() == output_manifest.resolve():
        raise ValueError("output_manifest must not overwrite the input manifest.")
    if min(max_seq_frames, ref_prompt_max_frames, fallback_ref_frames) <= 0:
        raise ValueError("Frame limits for Mimi cache generation must be positive.")

    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            for name in ("user_audio", "agent_audio"):
                if not isinstance(record.get(name), str) or not record[name]:
                    raise ValueError(
                        f"Manifest line {line_number} needs a non-empty {name} path."
                    )

            user_wav = load_audio(
                record["user_audio"], target_sr=codec.sample_rate, mono=True
            )
            agent_wav = load_audio(
                record["agent_audio"], target_sr=codec.sample_rate, mono=True
            )
            target_samples = max(user_wav.shape[-1], agent_wav.shape[-1])
            user_wav = torch.nn.functional.pad(
                user_wav, (0, target_samples - user_wav.shape[-1])
            )
            agent_wav = torch.nn.functional.pad(
                agent_wav, (0, target_samples - agent_wav.shape[-1])
            )
            user_wav, _ = pad_to_frame_multiple(user_wav, codec.downsample_factor)
            agent_wav, _ = pad_to_frame_multiple(agent_wav, codec.downsample_factor)
            max_samples = max_seq_frames * codec.downsample_factor
            user_wav = user_wav[:, :max_samples]
            agent_wav = agent_wav[:, :max_samples]

            if record.get("ref_audio"):
                ref_wav = load_audio(
                    record["ref_audio"], target_sr=codec.sample_rate, mono=True
                )
                ref_wav, _ = pad_to_frame_multiple(ref_wav, codec.downsample_factor)
                ref_wav = ref_wav[:, : ref_prompt_max_frames * codec.downsample_factor]
            else:
                ref_samples = min(
                    agent_wav.shape[-1],
                    fallback_ref_frames * codec.downsample_factor,
                )
                ref_wav = agent_wav[:, :ref_samples].clone()

            agent_c, agent_r = _encode_stream(codec, agent_wav)
            user_c, user_r = _encode_stream(codec, user_wav)
            ref_c, ref_r = _encode_stream(codec, ref_wav)
            cache_path = cache_root / f"sample_{len(records):08d}.pt"
            torch.save(
                {
                    "version": MIMI_CACHE_VERSION,
                    "codec": {
                        "backend": codec.backend_name,
                        "sample_rate": codec.sample_rate,
                        "downsample_factor": codec.downsample_factor,
                        "latent_dim": codec.latent_dim,
                        "semantic_codebook_size": codec.codebook_size,
                    },
                    "agent_c_sem": agent_c,
                    "agent_r_ac": agent_r,
                    "user_c_sem": user_c,
                    "user_r_ac": user_r,
                    "ref_c_sem": ref_c,
                    "ref_r_ac": ref_r,
                },
                cache_path,
            )
            record["mimi_cache_path"] = str(cache_path.resolve())
            records.append(record)

    with output_manifest.open("w", encoding="utf-8") as target:
        for record in records:
            target.write(json.dumps(record, ensure_ascii=False) + "\n")
    return len(records)
