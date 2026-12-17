"""Console script entrypoints for FD-HCFM calibration, full-duplex training, and inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from fd_hcfm.audio.io import load_audio, save_audio
from fd_hcfm.calibration.jacobian import compute_decoder_jacobian_weights
from fd_hcfm.calibration.zca import RunningZCACalibrator, ZCAWhitening
from fd_hcfm.codec.mimi_wrapper import MimiCodecWrapper
from fd_hcfm.config import load_config
from fd_hcfm.data.dataset_duplex import FullDuplexDialogueDataset, collate_duplex_batch
from fd_hcfm.data.mimi_cache import precompute_mimi_manifest
from fd_hcfm.data.tokenizer import InnerMonologueTokenizer
from fd_hcfm.inference.engine import FullDuplexStreamingEngine
from fd_hcfm.models.fd_hcfm import FDHCFMModel
from fd_hcfm.training.trainer import FDHCFMTrainer


def _collect_audio_files(audio_dir: Path) -> list[Path]:
    exts = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
    return sorted(p for p in audio_dir.rglob("*") if p.suffix.lower() in exts)


def run_calibration(
    config_path: str | Path,
    audio_dir: str | Path,
    output_path: str | Path | None = None,
    device: str | None = None,
    skip_jacobian: bool = False,
) -> Path:
    cfg = load_config(config_path)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    codec = MimiCodecWrapper(cfg.model.codec).to(dev)

    files = _collect_audio_files(Path(audio_dir))
    if not files:
        raise FileNotFoundError(f"No audio files found under {audio_dir}")

    cal_cfg = cfg.model.calibration
    zca_acc = RunningZCACalibrator(dim=codec.latent_dim, tikhonov_lambda=cal_cfg.zca_lambda)

    jacobian_wavs: list[torch.Tensor] = []
    for wav_path in files:
        wav = load_audio(wav_path, target_sr=codec.sample_rate, mono=True)
        if len(jacobian_wavs) < cal_cfg.num_jacobian_utterances:
            jacobian_wavs.append(wav)
        latents = codec.encode_factorized(wav.unsqueeze(0))
        zca_acc.update(latents.r_ac)
        if zca_acc.count >= cal_cfg.max_zca_frames:
            break

    stats = zca_acc.finalize()
    zca = ZCAWhitening(
        dim=codec.latent_dim,
        mean=stats["mean"],
        zca_forward=stats["zca_forward"],
        zca_inverse=stats["zca_inverse"],
    )

    if not skip_jacobian:
        w_bar_sq = compute_decoder_jacobian_weights(
            codec=codec,
            zca=zca.to(dev),
            waveforms=jacobian_wavs,
            delta=cal_cfg.jacobian_delta,
            max_frames_per_utterance=cal_cfg.jacobian_utterance_frames,
        )
        zca.jacobian_weights.copy_(w_bar_sq)

    out_path = Path(output_path or cal_cfg.stats_path)
    zca.save(out_path)
    print(f"[Calibration] Saved ZCA + Jacobian weights ({zca_acc.count} frames) -> {out_path}")
    return out_path


def run_training(
    config_path: str | Path,
    manifest_override: str | None = None,
    output_dir_override: str | None = None,
    max_steps_override: int | None = None,
    xvoice_ckpt: str | None = None,
    device: str | None = None,
    stage_override: int | None = None,
    resume_checkpoint_override: str | None = None,
    val_manifest_override: str | None = None,
) -> None:
    cfg = load_config(config_path)
    if stage_override is not None:
        cfg.training.stage = stage_override
    if manifest_override:
        if cfg.training.stage == 1:
            cfg.training.stage1_manifest_path = manifest_override
        else:
            cfg.training.stage2_manifest_path = manifest_override
    if val_manifest_override:
        if cfg.training.stage == 1:
            cfg.training.stage1_val_manifest_path = val_manifest_override
        else:
            cfg.training.stage2_val_manifest_path = val_manifest_override
    if output_dir_override:
        cfg.training.output_dir = output_dir_override
    if max_steps_override is not None:
        cfg.training.max_steps = max_steps_override
    if resume_checkpoint_override is not None:
        cfg.training.resume_checkpoint = resume_checkpoint_override
    if cfg.training.stage not in (1, 2):
        raise ValueError(f"Training stage must be 1 or 2, got {cfg.training.stage}.")
    _ = cfg.training.uses_llm_per_sample
    _ = cfg.training.requires_llm_context
    if cfg.training.stage == 2 and not cfg.training.resume_checkpoint:
        raise ValueError(
            "Stage 2 requires training.resume_checkpoint to point to a Stage 1 checkpoint."
        )

    train_manifest = cfg.training.manifest_for_stage(cfg.training.stage)
    val_manifest = cfg.training.val_manifest_for_stage(cfg.training.stage)
    tokenizer = InnerMonologueTokenizer(languages=cfg.model.languages)
    model = FDHCFMModel(cfg=cfg.model, text_vocab_size=tokenizer.vocab_size)

    if not cfg.training.resume_checkpoint and (
        cfg.model.backbone.init_from_xvoice or xvoice_ckpt
    ):
        report = model.init_from_xvoice(ckpt_path=xvoice_ckpt)
        print(report.summary())

    dataset_args = {
        "manifest_path": train_manifest,
        "tokenizer": tokenizer,
        "sample_rate": cfg.model.codec.sample_rate,
        "downsample_factor": cfg.model.codec.downsample_factor,
        "max_seq_frames": cfg.training.max_seq_frames,
        "ref_prompt_max_frames": cfg.training.ref_prompt_max_frames,
        "text_ahead_frames": cfg.model.text_ahead_frames,
        "require_llm_prompt": cfg.training.uses_llm_per_sample,
        "load_llm_context": (
            cfg.training.stage == 2 and not cfg.training.uses_llm_per_sample
        ),
    }
    train_ds = FullDuplexDialogueDataset(**dataset_args)
    collate_fn = lambda b: collate_duplex_batch(b, cfg.model.codec.downsample_factor)
    val_ds = (
        FullDuplexDialogueDataset(
            **{**dataset_args, "manifest_path": val_manifest}
        )
        if val_manifest
        else None
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.training.num_workers,
        collate_fn=collate_fn,
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=cfg.training.batch_size,
            shuffle=False,
            num_workers=cfg.training.num_workers,
            collate_fn=collate_fn,
        )
        if val_ds is not None
        else None
    )

    trainer = FDHCFMTrainer(
        model=model,
        cfg=cfg,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
    )
    metrics = trainer.train()
    print(f"[Training] Completed step={trainer.global_step}, last_metrics={metrics}")


def run_inference(
    config_path: str | Path,
    user_audio: str | Path,
    ref_audio: str | Path,
    output_audio: str | Path,
    checkpoint: str | Path | None = None,
    language: str = "en",
    device: str | None = None,
    reasoning_prompt: str | None = None,
) -> None:
    cfg = load_config(config_path)
    tokenizer = InnerMonologueTokenizer(languages=cfg.model.languages)
    ckpt_path = checkpoint or cfg.inference.checkpoint_path
    payload = None
    if ckpt_path:
        if not Path(ckpt_path).is_file():
            raise FileNotFoundError(f"Inference checkpoint not found: {ckpt_path}")
        payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

    zca = None
    if payload is not None and "zca_state_dict" in payload:
        zca = ZCAWhitening(dim=cfg.model.codec.latent_dim)
        zca.load_state_dict(payload["zca_state_dict"], strict=True)
    model = FDHCFMModel(cfg=cfg.model, text_vocab_size=tokenizer.vocab_size, zca=zca)

    if payload is not None:
        sd = payload.get("ema_state_dict") or payload.get("dit_state_dict") or payload
        model.dit.load_state_dict(sd, strict=False)
        print(f"[Infer] Loaded checkpoint: {ckpt_path}")

    engine = FullDuplexStreamingEngine(
        model=model,
        tokenizer=tokenizer,
        infer_cfg=cfg.inference,
        device=device,
    )
    try:
        user_wav = load_audio(user_audio, target_sr=model.codec.sample_rate, mono=True)
        ref_wav = load_audio(ref_audio, target_sr=model.codec.sample_rate, mono=True)
        agent_wav, logs = engine.process_conversation(
            user_wav=user_wav,
            ref_wav=ref_wav,
            language=language,
            reasoning_prompt=reasoning_prompt,
        )
    finally:
        engine.close()
    save_audio(output_audio, agent_wav, sample_rate=model.codec.sample_rate)
    barge_ins = sum(1 for row in logs if row["barge_in"])
    mean_ms = sum(row["latency_ms"] for row in logs) / max(1, len(logs))
    print(
        f"[Infer] Wrote {output_audio} ({len(logs)} ticks x 80ms, "
        f"barge_ins={barge_ins}, mean_tick_latency={mean_ms:.2f} ms)"
    )


def precompute_llm_contexts(
    config_path: str | Path,
    manifest_path: str | Path,
    output_manifest: str | Path,
    context_dir: str | Path,
    device: str | None = None,
) -> None:
    """Encode manifest `llm_context_text` targets into frozen Qwen hidden states."""
    from transformers import AutoModel, AutoTokenizer

    cfg = load_config(config_path)
    input_path = Path(manifest_path)
    output_path = Path(output_manifest)
    if input_path.resolve() == output_path.resolve():
        raise ValueError("output_manifest must not overwrite the input manifest.")
    records: list[tuple[int, dict]] = []
    with input_path.open("r", encoding="utf-8") as source:
        for index, line in enumerate(source):
            if not line.strip():
                continue
            record = json.loads(line)
            context_text = record.get("llm_context_text")
            if not isinstance(context_text, str) or not context_text.strip():
                raise ValueError(
                    f"Manifest record {index + 1} needs a non-empty llm_context_text."
                )
            records.append((index, record))

    selected_device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    dtype = (
        torch.bfloat16
        if selected_device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16
        if selected_device.type == "cuda"
        else torch.float32
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg.inference.llm_model_id)
    llm = AutoModel.from_pretrained(
        cfg.inference.llm_model_id, torch_dtype=dtype
    ).to(selected_device)
    llm.eval()
    for parameter in llm.parameters():
        parameter.requires_grad_(False)
    hidden_size = getattr(llm.config, "hidden_size", None)
    if hidden_size != cfg.model.llm_context_dim:
        raise ValueError(
            f"Qwen hidden size {hidden_size} does not match "
            f"model.llm_context_dim={cfg.model.llm_context_dim}."
        )

    context_root = Path(context_dir)
    context_root.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as target:
        for index, record in records:
            context_text = record["llm_context_text"]
            encoded = tokenizer(
                context_text,
                return_tensors="pt",
                truncation=True,
                max_length=cfg.inference.llm_max_context_tokens,
            )
            encoded = {
                key: value.to(selected_device) for key, value in encoded.items()
            }
            with torch.inference_mode():
                output = llm(**encoded, use_cache=False)
            context_path = context_root / f"context_{index:08d}.pt"
            torch.save(
                {
                    "hidden_states": output.last_hidden_state[0]
                    .detach()
                    .to(device="cpu", dtype=torch.float32)
                },
                context_path,
            )
            record["llm_context_path"] = str(context_path.resolve())
            target.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"[Precompute] Wrote context features and manifest -> {output_path}")


def precompute_mimi_codebooks(
    config_path: str | Path,
    manifest_path: str | Path,
    output_manifest: str | Path,
    cache_dir: str | Path,
    device: str | None = None,
) -> None:
    """Pre-encode dialogue audio with the configured frozen Mimi codebook."""
    cfg = load_config(config_path)
    selected_device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    codec = MimiCodecWrapper(cfg.model.codec).to(selected_device)
    count = precompute_mimi_manifest(
        codec=codec,
        manifest_path=manifest_path,
        output_manifest=output_manifest,
        cache_dir=cache_dir,
        max_seq_frames=cfg.training.max_seq_frames,
        ref_prompt_max_frames=cfg.training.ref_prompt_max_frames,
    )
    if count == 0:
        raise ValueError(f"No records found in Mimi input manifest: {manifest_path}")
    print(
        f"[Mimi cache] Encoded {count} records with pretrained codebooks -> "
        f"{output_manifest}"
    )


def calibrate_main() -> None:
    p = argparse.ArgumentParser(description="FD-HCFM Offline Mimi Codec Calibration")
    p.add_argument("-c", "--config", default="configs/calibrate.yaml")
    p.add_argument("--audio-dir", required=True)
    p.add_argument("-o", "--output", default=None)
    p.add_argument("--skip-jacobian", action="store_true")
    p.add_argument("--device", default=None)
    args = p.parse_args()
    run_calibration(args.config, args.audio_dir, args.output, args.device, args.skip_jacobian)


def train_main() -> None:
    p = argparse.ArgumentParser(description="FD-HCFM Full-Duplex Model Training")
    p.add_argument("-c", "--config", default="configs/train_full_duplex.yaml")
    p.add_argument("--manifest", default=None)
    p.add_argument("--val-manifest", default=None)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--xvoice-ckpt", default=None)
    p.add_argument("--stage", type=int, choices=(1, 2), default=None)
    p.add_argument("--resume-checkpoint", default=None)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    run_training(
        args.config,
        args.manifest,
        args.output_dir,
        args.max_steps,
        args.xvoice_ckpt,
        args.device,
        stage_override=args.stage,
        resume_checkpoint_override=args.resume_checkpoint,
        val_manifest_override=args.val_manifest,
    )


def infer_main() -> None:
    p = argparse.ArgumentParser(description="FD-HCFM Full-Duplex 80 ms Streaming Inference")
    p.add_argument("-c", "--config", default="configs/infer_streaming.yaml")
    p.add_argument("--user-audio", required=True)
    p.add_argument("--ref-audio", required=True)
    p.add_argument("-o", "--output", default="outputs/agent_reply.wav")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--language", default="en")
    p.add_argument("--device", default=None)
    p.add_argument("--reasoning-prompt", default=None)
    args = p.parse_args()
    run_inference(
        args.config,
        args.user_audio,
        args.ref_audio,
        args.output,
        args.checkpoint,
        args.language,
        args.device,
        args.reasoning_prompt,
    )


def precompute_context_main() -> None:
    p = argparse.ArgumentParser(
        description="Precompute frozen Qwen context features for FD-HCFM training"
    )
    p.add_argument("-c", "--config", default="configs/train_full_duplex.yaml")
    p.add_argument("--manifest", required=True)
    p.add_argument("--output-manifest", required=True)
    p.add_argument("--context-dir", required=True)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    precompute_llm_contexts(
        args.config,
        args.manifest,
        args.output_manifest,
        args.context_dir,
        args.device,
    )


def precompute_mimi_main() -> None:
    p = argparse.ArgumentParser(
        description="Precompute frozen Mimi semantic codes and acoustic residuals"
    )
    p.add_argument("-c", "--config", default="configs/train_full_duplex.yaml")
    p.add_argument("--manifest", required=True)
    p.add_argument("--output-manifest", required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    precompute_mimi_codebooks(
        args.config,
        args.manifest,
        args.output_manifest,
        args.cache_dir,
        args.device,
    )
