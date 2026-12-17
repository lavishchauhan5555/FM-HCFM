"""Full-Duplex Hierarchical Codec Flow Matching (FD-HCFM) constants."""

from __future__ import annotations

# Stage 1: Causal Neural Audio Codec (Mimi) specifications
SAMPLE_RATE: int = 24_000
CODEC_DOWNSAMPLE_FACTOR: int = 1920  # 1920 samples / 24000 Hz = 80 ms
FRAME_RATE_HZ: float = 12.5
FRAME_DURATION_SEC: float = 1.0 / FRAME_RATE_HZ  # 0.080 s = 80 ms
CODEC_LATENT_DIM: int = 512  # D = 512
SEMANTIC_CODEBOOK_SIZE: int = 2048  # V = 2048
NUM_RVQ_CODEBOOKS: int = 8  # Q = 8 (1 semantic + 7 acoustic)

# Special token IDs for Discrete Semantic CTMC Flow (Stage 2 & Stage 4)
SEMANTIC_MASK_TOKEN_ID: int = SEMANTIC_CODEBOOK_SIZE  # [MASK] = 2048
SEMANTIC_VOCAB_SIZE_WITH_MASK: int = SEMANTIC_CODEBOOK_SIZE + 1  # V + 1 = 2049

# Calibration constants (Stage 1 Offline Step A & B)
ZCA_TIKHONOV_LAMBDA: float = 1e-5
JACOBIAN_FINITE_DIFF_DELTA: float = 1e-3

# Causal Diffusion Forcing & CTMC ELBO constants (Stage 3 & 4)
CTMC_ELBO_EPS_STAB: float = 1e-3
DEFAULT_LAMBDA_SEM: float = 0.5
DEFAULT_LAMBDA_TEXT: float = 0.25
DEFAULT_CFG_DROP_PROB: float = 0.15

# Rolling-Window Streaming Inference (Stage 5)
DEFAULT_ROLLING_WINDOW_SIZE: int = 3  # Three lookahead frames plus the incoming frame
DEFAULT_CHUNK_SIZE: int = 1  # B_c in {1, 2}

# Inner-Monologue Text & Floor-Control Special Tokens (Stage 4 Head 1)
PAD_TOKEN: str = "<pad>"
SIL_TOKEN: str = "<SIL>"
BC_TOKEN: str = "<BC>"
YIELD_TOKEN: str = "<YIELD>"
BOS_TOKEN: str = "<BOS>"
EOS_TOKEN: str = "<EOS>"
UNK_TOKEN: str = "<UNK>"

SPECIAL_CONTROL_TOKENS: tuple[str, ...] = (
    PAD_TOKEN,
    SIL_TOKEN,
    BC_TOKEN,
    YIELD_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    UNK_TOKEN,
)

# 30 languages supported by X-Voice backbone (plus optional code-switch / bilingual tags)
XVOICE_LANGUAGES: tuple[str, ...] = (
    "bg", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr",
    "hr", "hu", "id", "it", "ja", "ko", "lt", "lv", "mt", "nl",
    "pl", "pt", "ro", "ru", "sk", "sl", "sv", "th", "vi", "zh",
)

# Pretrained HuggingFace model identifiers
DEFAULT_XVOICE_REPO: str = "XRXRX/X-Voice"
DEFAULT_XVOICE_STAGE1_WEIGHTS: str = "XVoice_Base_Stage1/model_600000.safetensors"
DEFAULT_XVOICE_STAGE2_WEIGHTS: str = "XVoice_Base_Stage2/model_70000.safetensors"
DEFAULT_XVOICE_VOCAB_FILE: str = "XVoice_Base_Stage1/vocab.txt"
DEFAULT_MIMI_REPO: str = "kyutai/mimi"
DEFAULT_MOSHI_MIMI_REPO: str = "kyutai/moshiko-pytorch-bf16"
DEFAULT_SPEAKER_ENCODER_REPO: str = "speechbrain/spkrec-ecapa-voxceleb"
