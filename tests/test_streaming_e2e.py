"""End-to-end smoke test: Calibration -> Duplex Training -> Streaming & Barge-In."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from fd_hcfm.audio.io import AudioRingBuffer
from fd_hcfm.audio.synthetic_dialogue import create_synthetic_duplex_dataset
from fd_hcfm.calibration.zca import RunningZCACalibrator, ZCAWhitening
from fd_hcfm.codec.mimi_wrapper import MimiCodecWrapper
from fd_hcfm.config import (
    BackboneConfig,
    CalibrationConfig,
    CodecConfig,
    FDHCFMConfig,
    InferenceConfig,
    ModelConfig,
    SpeakerEncoderConfig,
    TrainingConfig,
)
from fd_hcfm.data.dataset_duplex import FullDuplexDialogueDataset, collate_duplex_batch
from fd_hcfm.data.tokenizer import InnerMonologueTokenizer
from fd_hcfm.inference.engine import FullDuplexStreamingEngine
from fd_hcfm.models.fd_hcfm import FDHCFMModel
from fd_hcfm.training.trainer import FDHCFMTrainer


def test_end_to_end_duplex_train_and_streaming_barge_in(tmp_path: Path) -> None:
    torch.manual_seed(42)
    manifest_path = create_synthetic_duplex_dataset(tmp_path / "synth", num_samples=4, duration_sec=1.6)

    tokenizer = InnerMonologueTokenizer(languages=["en", "zh"])
    codec_cfg = CodecConfig(backend="mock", latent_dim=64, semantic_codebook_size=128, downsample_factor=1920, frame_rate=12.5)

    cal_path = tmp_path / "cal.pt"
    model_cfg = ModelConfig(
        d_sem=32,
        d_ac=32,
        chunk_size=1,
        lid_dim=16,
        languages=["en", "zh"],
        codec=codec_cfg,
        calibration=CalibrationConfig(stats_path=str(cal_path)),
        speaker_encoder=SpeakerEncoderConfig(backend="builtin", embedding_dim=32),
        backbone=BackboneConfig(dim=64, depth=2, heads=4, dim_head=16, ff_mult=2, init_from_xvoice=False),
    )

    # Stage 1: Quick ZCA calibration on synthetic audio
    codec = MimiCodecWrapper(codec_cfg)
    ds = FullDuplexDialogueDataset(
        manifest_path=manifest_path,
        tokenizer=tokenizer,
        max_seq_frames=20,
        ref_prompt_max_frames=16,
    )
    acc = RunningZCACalibrator(dim=64)
    for idx in range(len(ds)):
        item = ds[idx]
        acc.update(codec.encode_factorized(item["agent_wav"].unsqueeze(0)).r_ac)
    stats = acc.finalize()
    zca = ZCAWhitening(dim=64, mean=stats["mean"], zca_forward=stats["zca_forward"], zca_inverse=stats["zca_inverse"])
    zca.save(cal_path)

    # Stage 3: Single-pass Full-Duplex training
    train_cfg = TrainingConfig(
        stage=2,
        manifest_path=str(manifest_path),
        output_dir=str(tmp_path / "ckpt"),
        batch_size=2,
        grad_accum_steps=1,
        max_steps=3,
        require_llm_context=False,
        run_llm_per_sample=False,
        learning_rate=1e-3,
        backbone_lr_scale=0.5,
        warmup_steps=1,
        mixed_precision="no",
        num_workers=0,
        save_every_steps=3,
        log_every_steps=1,
    )
    full_cfg = FDHCFMConfig(
        model=model_cfg,
        training=train_cfg,
        inference=InferenceConfig(window_size=3, w_sem=1.5, w_ac=1.2, enable_aec=True, dtype="float32"),
    )

    model = FDHCFMModel(cfg=model_cfg, text_vocab_size=tokenizer.vocab_size, codec=codec, zca=zca)
    loader = DataLoader(ds, batch_size=2, shuffle=True, collate_fn=collate_duplex_batch)
    trainer = FDHCFMTrainer(model=model, cfg=full_cfg, train_loader=loader, device="cpu")
    metrics = trainer.train()
    assert metrics["total"] > 0.0
    assert (tmp_path / "ckpt" / "latest_ema.pt").exists()

    # Stage 5: 80 ms rolling-window streaming inference
    engine = FullDuplexStreamingEngine(model=model, tokenizer=tokenizer, infer_cfg=full_cfg.inference, device="cpu")
    sample = ds[0]
    agent_out, logs = engine.process_conversation(user_wav=sample["user_wav"], ref_wav=sample["ref_wav"], language="en")
    assert agent_out.shape[0] == 1
    assert agent_out.shape[1] == len(logs) * 1920
    assert len(logs) == sample["num_frames"]
    assert torch.count_nonzero(agent_out[:, : 3 * 1920]) == 0
    assert engine.kv_cache.keys[0] is not None
    assert engine.kv_cache.keys[0].shape[0] == 2
    assert not torch.allclose(engine.kv_cache.keys[0][0], engine.kv_cache.keys[0][1])

    # Verify Barge-In controller flushes ring buffer & preserves KV-cache prefix
    ring = AudioRingBuffer(max_frames=2)
    ring.push(torch.ones(1, 1920))
    ring.push(torch.ones(1, 1920))
    fake_logits = torch.full((1, 3, tokenizer.vocab_size), -10.0)
    fake_logits[0, 0, tokenizer.yield_id] = 10.0  # Strong <YIELD> prediction
    triggered, mode, ev = engine.barge_in.inspect_tick(
        text_logits_cond=fake_logits,
        tick_index=5,
        ring_buffer=ring,
        rolling_buffer=engine.rolling_buffer,
        retained_kv_frames=engine.kv_cache.seq_len,
    )
    assert triggered is True
    assert mode == "<YIELD>"
    assert ev is not None and ev.flushed_audio_frames == 2
    assert ring.num_queued_frames == 0

