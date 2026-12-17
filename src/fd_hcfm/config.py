"""Typed configuration dataclasses and YAML loader for FD-HCFM."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from fd_hcfm.constants import (
    CODEC_DOWNSAMPLE_FACTOR,
    CODEC_LATENT_DIM,
    CTMC_ELBO_EPS_STAB,
    DEFAULT_CFG_DROP_PROB,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_LAMBDA_SEM,
    DEFAULT_LAMBDA_TEXT,
    DEFAULT_MIMI_REPO,
    DEFAULT_ROLLING_WINDOW_SIZE,
    DEFAULT_SPEAKER_ENCODER_REPO,
    DEFAULT_XVOICE_REPO,
    DEFAULT_XVOICE_STAGE1_WEIGHTS,
    FRAME_RATE_HZ,
    JACOBIAN_FINITE_DIFF_DELTA,
    NUM_RVQ_CODEBOOKS,
    SAMPLE_RATE,
    SEMANTIC_CODEBOOK_SIZE,
    XVOICE_LANGUAGES,
    ZCA_TIKHONOV_LAMBDA,
)


@dataclass
class CodecConfig:
    backend: str = "auto"  # "auto" | "transformers" | "moshi" | "mock"
    repo_id: str = DEFAULT_MIMI_REPO
    moshi_repo_id: str = "kyutai/moshiko-pytorch-bf16"
    local_weights_path: str | None = None
    sample_rate: int = SAMPLE_RATE
    downsample_factor: int = CODEC_DOWNSAMPLE_FACTOR
    frame_rate: float = FRAME_RATE_HZ
    latent_dim: int = CODEC_LATENT_DIM
    semantic_codebook_size: int = SEMANTIC_CODEBOOK_SIZE
    num_quantizers: int = NUM_RVQ_CODEBOOKS
    freeze: bool = True


@dataclass
class CalibrationConfig:
    zca_lambda: float = ZCA_TIKHONOV_LAMBDA
    jacobian_delta: float = JACOBIAN_FINITE_DIFF_DELTA
    max_zca_frames: int = 450_000  # ~10 hours max, or ~45k-90k for 1-2 hours
    num_jacobian_utterances: int = 64
    jacobian_utterance_frames: int = 25  # 2 seconds per utterance during finite diff
    stats_path: str = "checkpoints/calibration/mimi_calibration.pt"


@dataclass
class SpeakerEncoderConfig:
    backend: str = "auto"  # "auto" | "speechbrain" | "wavlm" | "builtin"
    repo_id: str = DEFAULT_SPEAKER_ENCODER_REPO
    embedding_dim: int = 192  # ECAPA-TDNN output dim (192)
    sample_rate: int = 16_000
    freeze: bool = True


@dataclass
class BackboneConfig:
    # Matches X-Voice Base DiT (~330M parameters)
    dim: int = 1024
    depth: int = 22
    heads: int = 16
    dim_head: int = 64
    ff_mult: int = 2
    dropout: float = 0.0
    qk_norm: str | None = None
    pe_attn_head: int | None = None
    attn_backend: str = "torch"
    use_swiglu: bool = False
    use_rmsnorm: bool = False
    checkpoint_activations: bool = False
    long_skip_connection: bool = False
    # Pretrained X-Voice initialization
    init_from_xvoice: bool = True
    xvoice_repo_id: str = DEFAULT_XVOICE_REPO
    xvoice_weights_file: str = DEFAULT_XVOICE_STAGE1_WEIGHTS
    xvoice_local_path: str | None = None


@dataclass
class ModelConfig:
    # Stage 2 fusion dimensions
    d_sem: int = 256
    d_ac: int = 512
    # Stage 3 Block-Causal attention
    chunk_size: int = DEFAULT_CHUNK_SIZE  # B_c in {1, 2}
    # Stage 4 Inner-Monologue & Languages
    text_ahead_frames: int = 1  # 1-2 frames (80-160 ms) ahead of acoustic frame
    languages: list[str] = field(default_factory=lambda: list(XVOICE_LANGUAGES))
    lid_dim: int = 128
    llm_context_dim: int = 2048
    llm_adapter_mid_dim: int = 512
    llm_adapter_heads: int = 8
    llm_adapter_layers: int = 2
    llm_adapter_stride: int = 2
    llm_adapter_dropout: float = 0.1
    # Loss weights
    lambda_sem: float = DEFAULT_LAMBDA_SEM
    lambda_text: float = DEFAULT_LAMBDA_TEXT
    ctmc_eps_stab: float = CTMC_ELBO_EPS_STAB
    cfg_drop_prob: float = DEFAULT_CFG_DROP_PROB
    # Sub-configs
    codec: CodecConfig = field(default_factory=CodecConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    speaker_encoder: SpeakerEncoderConfig = field(default_factory=SpeakerEncoderConfig)
    backbone: BackboneConfig = field(default_factory=BackboneConfig)


@dataclass
class TrainingConfig:
    manifest_path: str = "data/duplex_train_manifest.jsonl"
    val_manifest_path: str | None = None
    stage1_manifest_path: str | None = None
    stage1_val_manifest_path: str | None = None
    stage2_manifest_path: str | None = None
    stage2_val_manifest_path: str | None = None
    output_dir: str = "checkpoints/fd_hcfm_full_duplex"
    resume_checkpoint: str | None = None
    stage: int = 1
    require_llm_context: bool | None = None
    run_llm_per_sample: bool | None = None
    llm_device: str = "cpu"
    llm_max_prompt_tokens: int = 512
    llm_max_new_tokens: int = 128
    llm_max_context_tokens: int = 128
    llm_response_loss_weight: float = 1.0
    context_dropout_prob: float = 0.2
    context_learning_rate: float = 1e-4
    batch_size: int = 4
    grad_accum_steps: int = 4
    max_steps: int = 50_000
    learning_rate: float = 5.0e-5
    backbone_lr_scale: float = 0.5  # Scale LR on pretrained X-Voice DiT blocks vs new fusion/heads
    min_learning_rate: float = 1e-6
    warmup_steps: int = 1_000
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    mixed_precision: str = "bf16"  # "no" | "fp16" | "bf16"
    ema_decay: float = 0.9999
    use_ema: bool = True
    num_workers: int = 4
    max_seq_frames: int = 375  # 30 s dual-channel segments at 12.5 Hz
    ref_prompt_min_frames: int = 38  # ~3.0 s
    ref_prompt_max_frames: int = 100  # ~8.0 s
    chunk_level_forcing: bool = False  # False => independent t_l per frame, True => t_k per chunk
    save_every_steps: int = 1_000
    val_every_steps: int = 500
    log_every_steps: int = 20
    seed: int = 42

    def manifest_for_stage(self, stage: int) -> str:
        if stage == 1:
            return self.stage1_manifest_path or self.manifest_path
        if stage == 2:
            return self.stage2_manifest_path or self.manifest_path
        raise ValueError(f"Training stage must be 1 or 2, got {stage}.")

    def val_manifest_for_stage(self, stage: int) -> str | None:
        if stage == 1:
            return self.stage1_val_manifest_path or self.val_manifest_path
        if stage == 2:
            return self.stage2_val_manifest_path or self.val_manifest_path
        raise ValueError(f"Training stage must be 1 or 2, got {stage}.")

    @property
    def uses_llm_per_sample(self) -> bool:
        if self.stage == 1:
            if self.run_llm_per_sample:
                raise ValueError("Stage 1 must not run Qwen; per-sample generation is Stage 2 only.")
            return False
        return (
            True
            if self.run_llm_per_sample is None
            else self.run_llm_per_sample
        )

    @property
    def requires_llm_context(self) -> bool:
        if self.stage == 1:
            if self.require_llm_context:
                raise ValueError("Stage 1 must not use LLM context.")
            return False
        return self.require_llm_context is not False


@dataclass
class InferenceConfig:
    checkpoint_path: str | None = None
    window_size: int = DEFAULT_ROLLING_WINDOW_SIZE  # K = 3
    w_sem: float = 2.0  # Discrete semantic CFG scale
    w_ac: float = 1.5   # Continuous acoustic CFG scale
    tau_temp: float = 0.8  # Sampling temperature for CTMC unmasking
    commit_clean_kv: bool = True  # Recompute exact t=1.0 K/V when emitting frame
    enable_aec: bool = True
    aec_filter_length: int = 512
    aec_mu: float = 0.25
    barge_in_yield_threshold: float = 0.45
    barge_in_consecutive_frames: int = 1
    ring_buffer_max_frames: int = 2  # <= 160 ms queued audio flush
    dtype: str = "bfloat16"
    llm_enabled: bool = False
    llm_model_id: str = "Qwen/Qwen2.5-3B-Instruct"
    llm_device: str | None = None
    llm_max_prompt_tokens: int = 512
    llm_max_new_tokens: int = 128
    llm_max_context_tokens: int = 128
    llm_context_update_tokens: int = 1
    llm_audio_history_frames: int = 375


@dataclass
class FDHCFMConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge_dataclass(cls: type, data: dict[str, Any] | None) -> Any:
    if data is None:
        return cls()
    kwargs: dict[str, Any] = {}
    for field_name, field_def in cls.__dataclass_fields__.items():
        if field_name not in data:
            continue
        val = data[field_name]
        # Handle nested dataclasses
        if field_name == "codec":
            kwargs[field_name] = _merge_dataclass(CodecConfig, val)
        elif field_name == "calibration":
            kwargs[field_name] = _merge_dataclass(CalibrationConfig, val)
        elif field_name == "speaker_encoder":
            kwargs[field_name] = _merge_dataclass(SpeakerEncoderConfig, val)
        elif field_name == "backbone":
            kwargs[field_name] = _merge_dataclass(BackboneConfig, val)
        elif field_name == "model":
            kwargs[field_name] = _merge_dataclass(ModelConfig, val)
        elif field_name == "training":
            kwargs[field_name] = _merge_dataclass(TrainingConfig, val)
        elif field_name == "inference":
            kwargs[field_name] = _merge_dataclass(InferenceConfig, val)
        else:
            kwargs[field_name] = val
    return cls(**kwargs)


def load_config(path: str | Path) -> FDHCFMConfig:
    """Load an FD-HCFM YAML configuration file into typed dataclasses."""
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return _merge_dataclass(FDHCFMConfig, raw)


def save_config(cfg: FDHCFMConfig, path: str | Path) -> None:
    """Persist an FD-HCFM configuration to YAML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)
