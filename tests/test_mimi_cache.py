from __future__ import annotations

import json
from pathlib import Path

import soundfile as sf
import torch

from fd_hcfm.calibration.zca import ZCAWhitening
from fd_hcfm.codec.mimi_wrapper import MimiCodecWrapper
from fd_hcfm.config import (
    BackboneConfig,
    CalibrationConfig,
    CodecConfig,
    ModelConfig,
    SpeakerEncoderConfig,
)
from fd_hcfm.data.dataset_duplex import FullDuplexDialogueDataset, collate_duplex_batch
from fd_hcfm.data.mimi_cache import precompute_mimi_manifest
from fd_hcfm.data.tokenizer import InnerMonologueTokenizer
from fd_hcfm.models.fd_hcfm import FDHCFMModel


def test_precomputed_mimi_codes_load_and_train_without_reencoding(tmp_path: Path) -> None:
    audio_path = tmp_path / "dialogue.wav"
    sf.write(audio_path, torch.randn(3_840).mul(0.01).numpy(), 24_000)
    manifest_path = tmp_path / "stage1.jsonl"
    manifest_path.write_text(
        json.dumps(
            {
                "user_audio": str(audio_path),
                "agent_audio": str(audio_path),
                "ref_audio": str(audio_path),
                "text": "hello",
                "language": "en",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    codec_config = CodecConfig(
        backend="mock",
        latent_dim=8,
        semantic_codebook_size=8,
        downsample_factor=1_920,
    )
    codec = MimiCodecWrapper(codec_config)
    cached_manifest = tmp_path / "stage1_mimi.jsonl"
    count = precompute_mimi_manifest(
        codec,
        manifest_path,
        cached_manifest,
        tmp_path / "stage1_mimi_cache",
        max_seq_frames=4,
        ref_prompt_max_frames=2,
    )
    assert count == 1

    dataset = FullDuplexDialogueDataset(
        cached_manifest,
        InnerMonologueTokenizer(languages=["en"]),
        max_seq_frames=4,
        ref_prompt_max_frames=2,
    )
    batch = collate_duplex_batch([dataset[0]], downsample_factor=1_920)
    assert batch["agent_c_sem"].shape == (1, 2)
    assert batch["user_r_ac"].shape == (1, 2, 8)
    assert batch["ref_c_sem"].shape == (1, 2)

    model_config = ModelConfig(
        d_sem=8,
        d_ac=8,
        lid_dim=4,
        languages=["en"],
        codec=codec_config,
        calibration=CalibrationConfig(stats_path="unused.pt"),
        speaker_encoder=SpeakerEncoderConfig(backend="builtin", embedding_dim=8),
        backbone=BackboneConfig(
            dim=16,
            depth=1,
            heads=2,
            dim_head=8,
            ff_mult=2,
            init_from_xvoice=False,
        ),
    )
    model = FDHCFMModel(
        model_config,
        text_vocab_size=InnerMonologueTokenizer(languages=["en"]).vocab_size,
        codec=codec,
        zca=ZCAWhitening(dim=8),
    )
    model.codec.encode_factorized = lambda _wav: (_ for _ in ()).throw(
        AssertionError("training should consume cached Mimi features")
    )
    loss = model.training_step(batch)
    assert torch.isfinite(loss.total)
