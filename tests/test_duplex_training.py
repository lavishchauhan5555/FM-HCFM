from __future__ import annotations

import json
from pathlib import Path

import soundfile as sf
import pytest
import torch

from fd_hcfm.calibration.zca import ZCAWhitening
from fd_hcfm.config import (
    BackboneConfig,
    CalibrationConfig,
    CodecConfig,
    FDHCFMConfig,
    InferenceConfig,
    ModelConfig,
    SpeakerEncoderConfig,
    TrainingConfig,
    save_config,
)
from fd_hcfm.cli import run_inference, run_training
from fd_hcfm.data.dataset_duplex import FullDuplexDialogueDataset, collate_duplex_batch
from fd_hcfm.data.tokenizer import InnerMonologueTokenizer
from fd_hcfm.models.fd_hcfm import FDHCFMModel


def _write_duplex_manifest(tmp_path: Path, audio_path: Path) -> Path:
    manifest_path = tmp_path / "duplex.jsonl"
    context_path = tmp_path / "llm_context.pt"
    torch.save(torch.randn(3, 2048), context_path)
    manifest_path.write_text(
        json.dumps(
            {
                "user_audio": str(audio_path),
                "agent_audio": str(audio_path),
                "ref_audio": str(audio_path),
                "text": "hello",
                "language": "en",
                "llm_context_path": str(context_path),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return manifest_path


def test_training_config_resolves_independent_stage_manifests() -> None:
    cfg = TrainingConfig(
        manifest_path="legacy.jsonl",
        val_manifest_path="legacy_val.jsonl",
        stage1_manifest_path="stage1.jsonl",
        stage1_val_manifest_path="stage1_val.jsonl",
        stage2_manifest_path="stage2.jsonl",
        stage2_val_manifest_path="stage2_val.jsonl",
    )

    assert cfg.manifest_for_stage(1) == "stage1.jsonl"
    assert cfg.val_manifest_for_stage(1) == "stage1_val.jsonl"
    assert cfg.manifest_for_stage(2) == "stage2.jsonl"
    assert cfg.val_manifest_for_stage(2) == "stage2_val.jsonl"
    assert TrainingConfig(manifest_path="legacy.jsonl").manifest_for_stage(2) == "legacy.jsonl"


def test_training_cli_selects_stage_specific_train_and_validation_manifests(
    tmp_path: Path, monkeypatch
) -> None:
    calibration_path = tmp_path / "calibration.pt"
    ZCAWhitening(dim=8).save(calibration_path)
    cfg = FDHCFMConfig(
        model=ModelConfig(
            d_sem=8,
            d_ac=8,
            lid_dim=4,
            languages=["en"],
            codec=CodecConfig(backend="mock", latent_dim=8, semantic_codebook_size=8),
            calibration=CalibrationConfig(stats_path=str(calibration_path)),
            speaker_encoder=SpeakerEncoderConfig(backend="builtin", embedding_dim=8),
            backbone=BackboneConfig(
                dim=16,
                depth=1,
                heads=2,
                dim_head=8,
                ff_mult=2,
                init_from_xvoice=False,
            ),
        ),
        training=TrainingConfig(
            stage=1,
            stage1_manifest_path="stage1_train.jsonl",
            stage1_val_manifest_path="stage1_val.jsonl",
            stage2_manifest_path="stage2_train.jsonl",
            stage2_val_manifest_path="stage2_val.jsonl",
            resume_checkpoint="stage1_checkpoint.pt",
            num_workers=0,
            batch_size=1,
        ),
    )
    config_path = tmp_path / "train.yaml"
    save_config(cfg, config_path)
    seen_manifests: list[str] = []

    class FakeDataset:
        def __init__(self, manifest_path, **_kwargs):
            seen_manifests.append(manifest_path)

        def __len__(self):
            return 1

    class FakeTrainer:
        def __init__(self, **_kwargs):
            self.global_step = 0

        def train(self):
            return {}

    monkeypatch.setattr("fd_hcfm.cli.FullDuplexDialogueDataset", FakeDataset)
    monkeypatch.setattr("fd_hcfm.cli.FDHCFMTrainer", FakeTrainer)

    run_training(config_path, stage_override=2, device="cpu")

    assert seen_manifests == ["stage2_train.jsonl", "stage2_val.jsonl"]


def test_online_llm_training_requires_prompt_per_manifest_record(tmp_path: Path) -> None:
    audio_path = tmp_path / "sample.wav"
    sf.write(audio_path, torch.zeros(1920).numpy(), 24_000)
    manifest_path = _write_duplex_manifest(tmp_path, audio_path)

    with pytest.raises(ValueError, match="llm_prompt"):
        FullDuplexDialogueDataset(
            manifest_path,
            InnerMonologueTokenizer(languages=["en"]),
            require_llm_prompt=True,
        )


def test_duplex_manifest_runs_training_and_inference(tmp_path: Path) -> None:
    audio_path = tmp_path / "sample.wav"
    sf.write(audio_path, torch.zeros(1920).numpy(), 24_000)
    manifest_path = _write_duplex_manifest(tmp_path, audio_path)

    tokenizer = InnerMonologueTokenizer(languages=["en"])
    dataset = FullDuplexDialogueDataset(manifest_path, tokenizer, max_seq_frames=4)
    batch = collate_duplex_batch([dataset[0]], downsample_factor=1920)
    assert batch["agent_wav"].shape == (1, 1, 1920)
    assert batch["user_wav"].shape == (1, 1, 1920)
    assert batch["frame_mask"].all()

    calibration_path = tmp_path / "calibration.pt"
    ZCAWhitening(dim=8).save(calibration_path)
    cfg = FDHCFMConfig(
        model=ModelConfig(
            d_sem=8,
            d_ac=8,
            lid_dim=4,
            languages=["en"],
            codec=CodecConfig(backend="mock", latent_dim=8, semantic_codebook_size=8),
            calibration=CalibrationConfig(stats_path=str(calibration_path)),
            speaker_encoder=SpeakerEncoderConfig(backend="builtin", embedding_dim=8),
            backbone=BackboneConfig(
                dim=16, depth=1, heads=2, dim_head=8, ff_mult=2, init_from_xvoice=False
            ),
        ),
        training=TrainingConfig(
            manifest_path=str(manifest_path),
            output_dir=str(tmp_path / "duplex-checkpoint"),
            batch_size=1,
            grad_accum_steps=1,
            max_steps=1,
            learning_rate=1e-3,
            warmup_steps=1,
            mixed_precision="no",
            num_workers=0,
            use_ema=False,
            save_every_steps=1,
            log_every_steps=1,
        ),
    )
    config_path = tmp_path / "train_duplex.yaml"
    save_config(cfg, config_path)
    run_training(config_path, device="cpu")
    checkpoint_path = tmp_path / "duplex-checkpoint" / "latest.pt"
    assert checkpoint_path.is_file()

    cfg.inference = InferenceConfig(window_size=3, enable_aec=False, dtype="float32")
    infer_config_path = tmp_path / "infer.yaml"
    save_config(cfg, infer_config_path)
    output_path = tmp_path / "reply.wav"
    run_inference(
        infer_config_path,
        audio_path,
        audio_path,
        output_path,
        checkpoint=checkpoint_path,
        device="cpu",
    )
    assert sf.info(output_path).frames == 1920


def test_cfg_dropout_masks_reference_prompt(tmp_path: Path, monkeypatch) -> None:
    audio_path = tmp_path / "sample.wav"
    sf.write(audio_path, torch.randn(1920).numpy() * 0.05, 24_000)
    manifest_path = _write_duplex_manifest(tmp_path, audio_path)
    tokenizer = InnerMonologueTokenizer(languages=["en"])
    dataset = FullDuplexDialogueDataset(manifest_path, tokenizer, max_seq_frames=4)
    batch = collate_duplex_batch([dataset[0]], downsample_factor=1920)
    cfg = ModelConfig(
        d_sem=8,
        d_ac=8,
        lid_dim=4,
        languages=["en"],
        cfg_drop_prob=1.0,
        codec=CodecConfig(backend="mock", latent_dim=8, semantic_codebook_size=8),
        calibration=CalibrationConfig(stats_path=str(tmp_path / "unused.pt")),
        speaker_encoder=SpeakerEncoderConfig(backend="builtin", embedding_dim=8),
        backbone=BackboneConfig(
            dim=16, depth=1, heads=2, dim_head=8, ff_mult=2, init_from_xvoice=False
        ),
    )
    model = FDHCFMModel(cfg, tokenizer.vocab_size, zca=ZCAWhitening(dim=8))
    inputs = {}
    original_forward = model.dit.forward

    def capture_forward(**kwargs):
        inputs.update(kwargs)
        return original_forward(**kwargs)

    monkeypatch.setattr(model.dit, "forward", capture_forward)
    model.training_step(batch)

    ref_len = dataset[0]["ref_wav"].shape[-1] // 1920
    assert torch.all(
        inputs["c_agent"][:, :ref_len] == model.dit.conditioning.null_user_sem_id
    )
    assert torch.count_nonzero(inputs["x_agent"][:, :ref_len]) == 0
