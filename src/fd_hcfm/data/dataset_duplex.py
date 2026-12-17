"""Stage 3 Dataset: Two-Channel Full-Duplex Conversational Dialogue Tuning (Table 2, Phase 3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from fd_hcfm.audio.io import load_audio, pad_to_frame_multiple
from fd_hcfm.data.mimi_cache import MIMI_CACHE_VERSION
from fd_hcfm.constants import CODEC_DOWNSAMPLE_FACTOR, SAMPLE_RATE
from fd_hcfm.data.tokenizer import InnerMonologueTokenizer


def infer_duplex_control_events(
    user_wav: torch.Tensor,
    agent_wav: torch.Tensor,
    downsample_factor: int = CODEC_DOWNSAMPLE_FACTOR,
    vad_rms_threshold: float = 0.015,
) -> tuple[list[list[int]], list[dict[str, Any]]]:
    """Automatically detect active agent ranges, `<BC>` backchannels, and `<YIELD>` barge-ins."""
    num_frames = min(user_wav.shape[-1], agent_wav.shape[-1]) // downsample_factor
    u_frames = user_wav[0, : num_frames * downsample_factor].view(num_frames, downsample_factor)
    a_frames = agent_wav[0, : num_frames * downsample_factor].view(num_frames, downsample_factor)

    u_active = u_frames.pow(2).mean(dim=-1).sqrt() > vad_rms_threshold
    a_active = a_frames.pow(2).mean(dim=-1).sqrt() > vad_rms_threshold

    active_ranges: list[list[int]] = []
    events: list[dict[str, Any]] = []

    in_seg = False
    seg_start = 0
    for f in range(num_frames):
        if a_active[f] and not in_seg:
            in_seg = True
            seg_start = f
        elif not a_active[f] and in_seg:
            in_seg = False
            active_ranges.append([seg_start, f])
    if in_seg:
        active_ranges.append([seg_start, num_frames])

    for start, end in active_ranges:
        dur = end - start
        overlap_during = bool(u_active[start:end].any().item())
        if dur <= 5 and overlap_during:
            events.append({"frame": start, "token": "<BC>"})
        elif end < num_frames - 1 and overlap_during:
            # User kept speaking after agent stopped -> agent yielded the floor
            if bool(u_active[max(0, end - 2) : min(num_frames, end + 2)].any().item()):
                events.append({"frame": max(0, end - 1), "token": "<YIELD>"})

    return active_ranges, events


class FullDuplexDialogueDataset(Dataset):
    """Loads synchronized 2-channel `(user_audio, agent_audio, ref_audio)` conversation segments."""

    def __init__(
        self,
        manifest_path: str | Path,
        tokenizer: InnerMonologueTokenizer,
        sample_rate: int = SAMPLE_RATE,
        downsample_factor: int = CODEC_DOWNSAMPLE_FACTOR,
        max_seq_frames: int = 375,
        ref_prompt_max_frames: int = 100,
        text_ahead_frames: int = 1,
        prepend_ref_frames: bool = True,
        require_llm_prompt: bool = False,
        load_llm_context: bool = True,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.tokenizer = tokenizer
        self.sample_rate = sample_rate
        self.downsample_factor = downsample_factor
        self.max_seq_frames = max_seq_frames
        self.ref_prompt_max_frames = ref_prompt_max_frames
        self.text_ahead_frames = text_ahead_frames
        self.prepend_ref_frames = prepend_ref_frames
        self.load_llm_context = load_llm_context

        self.records: list[dict[str, Any]] = []
        with self.manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    record = json.loads(line)
                    if require_llm_prompt and (
                        not isinstance(record.get("llm_prompt"), str)
                        or not record["llm_prompt"].strip()
                    ):
                        raise ValueError(
                            f"Manifest record {len(self.records) + 1} needs a non-empty llm_prompt."
                        )
                    self.records.append(record)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        user_wav = load_audio(rec["user_audio"], target_sr=self.sample_rate, mono=True)
        agent_wav = load_audio(rec["agent_audio"], target_sr=self.sample_rate, mono=True)

        # Synchronize channel lengths
        target_samples = max(user_wav.shape[-1], agent_wav.shape[-1])
        if user_wav.shape[-1] < target_samples:
            user_wav = torch.nn.functional.pad(user_wav, (0, target_samples - user_wav.shape[-1]))
        if agent_wav.shape[-1] < target_samples:
            agent_wav = torch.nn.functional.pad(agent_wav, (0, target_samples - agent_wav.shape[-1]))

        user_wav, _ = pad_to_frame_multiple(user_wav, self.downsample_factor)
        agent_wav, _ = pad_to_frame_multiple(agent_wav, self.downsample_factor)

        total_frames = agent_wav.shape[-1] // self.downsample_factor
        if total_frames > self.max_seq_frames:
            max_samples = self.max_seq_frames * self.downsample_factor
            user_wav = user_wav[:, :max_samples]
            agent_wav = agent_wav[:, :max_samples]
            total_frames = self.max_seq_frames

        if rec.get("ref_audio"):
            ref_wav = load_audio(rec["ref_audio"], target_sr=self.sample_rate, mono=True)
            ref_wav, _ = pad_to_frame_multiple(ref_wav, self.downsample_factor)
            ref_wav = ref_wav[:, : self.ref_prompt_max_frames * self.downsample_factor]
        else:
            ref_samples = min(agent_wav.shape[-1], 38 * self.downsample_factor)
            ref_wav = agent_wav[:, :ref_samples].clone()

        active_ranges = rec.get("agent_active_ranges")
        control_events = rec.get("control_events")
        if active_ranges is None or control_events is None:
            inferred_ranges, inferred_events = infer_duplex_control_events(
                user_wav, agent_wav, downsample_factor=self.downsample_factor
            )
            if active_ranges is None:
                active_ranges = inferred_ranges
            if control_events is None:
                control_events = inferred_events

        lang_spec = rec.get("segments") or rec.get("language", "en")
        text_tokens, lang_ids = self.tokenizer.align_text_to_frames(
            text=rec.get("text", ""),
            num_frames=total_frames,
            text_ahead_frames=self.text_ahead_frames,
            active_ranges=active_ranges,
            control_events=control_events,
            language=lang_spec,
        )

        item = {
            "agent_wav": agent_wav,
            "user_wav": user_wav,
            "ref_wav": ref_wav,
            "text_tokens": text_tokens,
            "lang_ids": lang_ids,
            "num_frames": total_frames,
            "prepend_ref_frames": self.prepend_ref_frames,
            "llm_prompt": rec.get("llm_prompt"),
        }
        context_path = rec.get("llm_context_path") if self.load_llm_context else None
        if context_path:
            context_data = torch.load(
                context_path, map_location="cpu", weights_only=True
            )
            if isinstance(context_data, dict):
                context_data = context_data.get("hidden_states")
            if not torch.is_tensor(context_data):
                raise ValueError(
                    f"LLM context for manifest record {idx} must contain a tensor "
                    "or a 'hidden_states' tensor."
                )
            if context_data.ndim == 1:
                context_data = context_data.unsqueeze(0)
            if context_data.ndim != 2 or context_data.shape[0] == 0:
                raise ValueError(
                    f"LLM context for manifest record {idx} must have shape [tokens, hidden_dim]."
                )
            item["llm_context"] = context_data.float()
        else:
            item["llm_context"] = None

        mimi_cache_path = rec.get("mimi_cache_path")
        if mimi_cache_path:
            cache_path = Path(mimi_cache_path)
            if not cache_path.is_absolute():
                cache_path = self.manifest_path.parent / cache_path
            cache = torch.load(cache_path, map_location="cpu", weights_only=True)
            if not isinstance(cache, dict) or cache.get("version") != MIMI_CACHE_VERSION:
                raise ValueError(
                    f"Mimi cache for manifest record {idx} has an unsupported format."
                )
            codec_metadata = cache.get("codec")
            required_metadata = (
                "backend",
                "sample_rate",
                "downsample_factor",
                "latent_dim",
                "semantic_codebook_size",
            )
            if not isinstance(codec_metadata, dict) or any(
                key not in codec_metadata for key in required_metadata
            ):
                raise ValueError(
                    f"Mimi cache for manifest record {idx} has incomplete codec metadata."
                )
            if (
                int(codec_metadata["sample_rate"]) != self.sample_rate
                or int(codec_metadata["downsample_factor"]) != self.downsample_factor
            ):
                raise ValueError(
                    f"Mimi cache for manifest record {idx} uses a different sample rate "
                    "or frame stride than this dataset."
                )
            required_cache_keys = (
                "agent_c_sem",
                "agent_r_ac",
                "user_c_sem",
                "user_r_ac",
                "ref_c_sem",
                "ref_r_ac",
            )
            if any(not torch.is_tensor(cache.get(key)) for key in required_cache_keys):
                raise ValueError(
                    f"Mimi cache for manifest record {idx} is missing factorized latents."
                )
            mimi_cache = {
                key: cache[key].detach().cpu()
                for key in required_cache_keys
            }
            for name in ("agent", "user", "ref"):
                codes = mimi_cache[f"{name}_c_sem"]
                residual = mimi_cache[f"{name}_r_ac"]
                if codes.ndim != 1 or residual.ndim != 2 or codes.shape[0] != residual.shape[0]:
                    raise ValueError(
                        f"Mimi cache {name} latents for manifest record {idx} "
                        "must have shapes [frames] and [frames, latent_dim]."
                    )
                if (
                    residual.shape[-1] != int(codec_metadata["latent_dim"])
                    or (codes.numel() and (
                        int(codes.min()) < 0
                        or int(codes.max()) >= int(codec_metadata["semantic_codebook_size"])
                    ))
                ):
                    raise ValueError(
                        f"Mimi cache {name} codes or residual dimensions are inconsistent "
                        f"for manifest record {idx}."
                    )
            if (
                mimi_cache["agent_c_sem"].shape[0] != total_frames
                or mimi_cache["user_c_sem"].shape[0] != total_frames
            ):
                raise ValueError(
                    f"Mimi cache for manifest record {idx} does not match the "
                    "truncated audio frame count."
                )
            expected_ref_frames = ref_wav.shape[-1] // self.downsample_factor
            if mimi_cache["ref_c_sem"].shape[0] != expected_ref_frames:
                raise ValueError(
                    f"Mimi reference cache for manifest record {idx} does not match "
                    "the reference audio frame count."
                )
            item["mimi_cache"] = mimi_cache
            item["mimi_cache_metadata"] = codec_metadata
        else:
            item["mimi_cache"] = None
            item["mimi_cache_metadata"] = None
        return item


def collate_duplex_batch(
    batch: list[dict[str, Any]],
    downsample_factor: int = CODEC_DOWNSAMPLE_FACTOR,
) -> dict[str, Any]:
    """Collate synchronized 2-channel full-duplex batches (with ref_mask & frame_mask)."""
    B = len(batch)
    max_frames = max(item["num_frames"] for item in batch)
    max_samples = max_frames * downsample_factor
    max_ref_samples = max(item["ref_wav"].shape[-1] for item in batch)
    max_ref_frames = max(1, max_ref_samples // downsample_factor)

    agent_wav = torch.zeros((B, 1, max_samples), dtype=torch.float32)
    user_wav = torch.zeros((B, 1, max_samples), dtype=torch.float32)
    ref_wav = torch.zeros((B, 1, max_ref_samples), dtype=torch.float32)
    text_tokens = torch.full((B, max_frames), -100, dtype=torch.long)
    lang_ids = torch.zeros((B, max_frames), dtype=torch.long)
    frame_mask = torch.zeros((B, max_frames), dtype=torch.bool)
    ref_mask = torch.zeros((B, max_ref_frames), dtype=torch.bool)
    contexts = [item.get("llm_context") for item in batch]
    mimi_caches = [item.get("mimi_cache") for item in batch]
    mimi_metadata = [item.get("mimi_cache_metadata") for item in batch]
    llm_context = None
    llm_context_mask = None
    if any(context is not None for context in contexts):
        context_dim = next(context.shape[1] for context in contexts if context is not None)
        if any(context is not None and context.shape[1] != context_dim for context in contexts):
            raise ValueError("LLM context hidden dimensions must match within each batch.")
        max_context_len = max(
            context.shape[0] for context in contexts if context is not None
        )
        llm_context = torch.zeros((B, max_context_len, context_dim), dtype=torch.float32)
        llm_context_mask = torch.zeros((B, max_context_len), dtype=torch.bool)

    mimi_cache_batch: dict[str, torch.Tensor] | None = None
    if any(cache is not None for cache in mimi_caches):
        if any(cache is None for cache in mimi_caches):
            raise ValueError("A batch cannot mix cached and uncached Mimi features.")
        if any(metadata is None for metadata in mimi_metadata):
            raise ValueError("Mimi cache metadata is required for every cached sample.")
        first_metadata = mimi_metadata[0]
        if any(metadata != first_metadata for metadata in mimi_metadata[1:]):
            raise ValueError("Mimi codec metadata must match within each batch.")
        latent_dim = mimi_caches[0]["agent_r_ac"].shape[-1]
        if any(
            cache["agent_r_ac"].shape[-1] != latent_dim
            or cache["user_r_ac"].shape[-1] != latent_dim
            or cache["ref_r_ac"].shape[-1] != latent_dim
            for cache in mimi_caches
        ):
            raise ValueError("Mimi latent dimensions must match within each batch.")
        mimi_cache_batch = {}
        for name in ("agent", "user"):
            mimi_cache_batch[f"{name}_c_sem"] = torch.zeros(
                (B, max_frames), dtype=torch.long
            )
            mimi_cache_batch[f"{name}_r_ac"] = torch.zeros(
                (B, max_frames, latent_dim), dtype=torch.float32
            )
        mimi_cache_batch["ref_c_sem"] = torch.zeros(
            (B, max_ref_frames), dtype=torch.long
        )
        mimi_cache_batch["ref_r_ac"] = torch.zeros(
            (B, max_ref_frames, latent_dim), dtype=torch.float32
        )

    for i, item in enumerate(batch):
        nf = item["num_frames"]
        ns = nf * downsample_factor
        agent_wav[i, :, :ns] = item["agent_wav"][:, :ns]
        user_wav[i, :, :ns] = item["user_wav"][:, :ns]
        r_len = item["ref_wav"].shape[-1]
        r_frames = min(max_ref_frames, r_len // downsample_factor) if r_len else 0
        ref_wav[i, :, :r_len] = item["ref_wav"]
        ref_mask[i, :r_frames] = True
        text_tokens[i, :nf] = item["text_tokens"][:nf]
        lang_ids[i, :nf] = item["lang_ids"][:nf]
        frame_mask[i, :nf] = True
        context = contexts[i]
        if context is not None:
            context_len = context.shape[0]
            llm_context[i, :context_len] = context
            llm_context_mask[i, :context_len] = True
        mimi_cache = mimi_caches[i]
        if mimi_cache is not None and mimi_cache_batch is not None:
            for name in ("agent", "user"):
                mimi_cache_batch[f"{name}_c_sem"][i, :nf] = mimi_cache[
                    f"{name}_c_sem"
                ][:nf]
                mimi_cache_batch[f"{name}_r_ac"][i, :nf] = mimi_cache[
                    f"{name}_r_ac"
                ][:nf]
            ref_len = min(
                max_ref_frames,
                mimi_cache["ref_c_sem"].shape[0],
                mimi_cache["ref_r_ac"].shape[0],
            )
            mimi_cache_batch["ref_c_sem"][i, :ref_len] = mimi_cache["ref_c_sem"][
                :ref_len
            ]
            mimi_cache_batch["ref_r_ac"][i, :ref_len] = mimi_cache["ref_r_ac"][
                :ref_len
            ]

    result = {
        "agent_wav": agent_wav,
        "user_wav": user_wav,
        "ref_wav": ref_wav,
        "text_tokens": text_tokens,
        "lang_ids": lang_ids,
        "frame_mask": frame_mask,
        "ref_mask": ref_mask,
        "prepend_ref_frames": any(item.get("prepend_ref_frames", False) for item in batch),
        "llm_context": llm_context,
        "llm_context_mask": llm_context_mask,
        "llm_prompts": [item.get("llm_prompt") for item in batch],
    }
    if mimi_cache_batch is not None:
        result.update(mimi_cache_batch)
        result["mimi_cache_metadata"] = mimi_metadata[0]
    return result
