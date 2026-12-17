"""Full X-Voice DiT backbone implementation adapted for FD-HCFM fine-tuning.

Source adapted from: https://github.com/sunnyxrxrx/X-Voice
Pretrained weights: https://huggingface.co/XRXRX/X-Voice
"""

from fd_hcfm.backbones.x_voice.dit import DiT, InputEmbedding, TextEmbedding
from fd_hcfm.backbones.x_voice.modules import (
    AdaLayerNorm,
    AdaLayerNorm_Final,
    Attention,
    AttnProcessor,
    ConvNeXtV2Block,
    ConvPositionEmbedding,
    DiTBlock,
    FeedForward,
    RMSNorm,
    RotaryEmbedding,
    SinusPositionEmbedding,
    SwiGLUFFNFused,
    TimestepEmbedding,
    apply_rotary_pos_emb,
)
from fd_hcfm.backbones.x_voice.weight_loader import (
    download_xvoice_checkpoint,
    load_xvoice_backbone_weights,
    load_xvoice_vocab,
)

__all__ = [
    "AdaLayerNorm",
    "AdaLayerNorm_Final",
    "Attention",
    "AttnProcessor",
    "ConvNeXtV2Block",
    "ConvPositionEmbedding",
    "DiT",
    "DiTBlock",
    "FeedForward",
    "InputEmbedding",
    "RMSNorm",
    "RotaryEmbedding",
    "SinusPositionEmbedding",
    "SwiGLUFFNFused",
    "TextEmbedding",
    "TimestepEmbedding",
    "apply_rotary_pos_emb",
    "download_xvoice_checkpoint",
    "load_xvoice_backbone_weights",
    "load_xvoice_vocab",
]
