"""Causal projection from FD-HCFM user latents to frozen Qwen input embeddings."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from fd_hcfm.backbones.x_voice.modules import (
    RotaryEmbedding,
    apply_rotary_pos_emb,
)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(input_dtype)


class CausalAudioTransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError(f"Adapter dimension {dim} must be divisible by {heads} heads.")
        head_dim = dim // heads
        if head_dim % 2:
            raise ValueError("Adapter attention head dimension must be even for RoPE.")
        self.heads = heads
        self.head_dim = head_dim
        self.norm_attn = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * dim, dim),
        )
        self.dropout = nn.Dropout(dropout)
        self.rotary = RotaryEmbedding(head_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch, seq_len, dim = x.shape
        q, k, v = self.to_qkv(self.norm_attn(x)).chunk(3, dim=-1)
        q = q.view(batch, seq_len, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, seq_len, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, seq_len, self.heads, self.head_dim).transpose(1, 2)
        rope, _ = self.rotary.forward_from_seq_len(seq_len)
        q = apply_rotary_pos_emb(q, rope)
        k = apply_rotary_pos_emb(k, rope)
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=True,
        )
        attended = attended.transpose(1, 2).reshape(batch, seq_len, dim)
        x = x + self.dropout(self.to_out(attended))
        x = x + self.dropout(self.ff(self.norm_ff(x)))
        return x.masked_fill(~mask.unsqueeze(-1), 0.0)


class AudioToQwenAdapter(nn.Module):
    """Map Mimi semantic/acoustic frame features to the Qwen embedding dimension."""

    def __init__(
        self,
        input_dim: int,
        mid_dim: int,
        output_dim: int,
        heads: int = 8,
        num_layers: int = 2,
        stride: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if stride not in (1, 2):
            raise ValueError(f"Audio adapter stride must be 1 or 2, got {stride}.")
        if input_dim <= 0 or mid_dim <= 0 or output_dim <= 0 or num_layers <= 0:
            raise ValueError("Audio adapter dimensions and layer count must be positive.")
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.stride = stride
        self.input_norm = nn.LayerNorm(input_dim)
        self.input_proj = nn.Linear(input_dim, mid_dim)
        self.depthwise_conv = nn.Conv1d(
            mid_dim,
            mid_dim,
            kernel_size=3,
            stride=stride,
            groups=mid_dim,
        )
        self.pointwise_conv = nn.Conv1d(mid_dim, mid_dim, kernel_size=1)
        self.blocks = nn.ModuleList(
            CausalAudioTransformerBlock(mid_dim, heads, dropout)
            for _ in range(num_layers)
        )
        self.swiglu_proj = nn.Linear(mid_dim, 2 * output_dim)
        self.output_norm = RMSNorm(output_dim)
        self.output_scale = nn.Parameter(torch.ones(()))

    def forward(
        self,
        user_features: torch.Tensor,
        input_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if user_features.ndim != 3 or user_features.shape[-1] != self.input_dim:
            raise ValueError(
                f"Audio adapter expected [B, T, {self.input_dim}] input, "
                f"got {tuple(user_features.shape)}."
            )
        batch, seq_len, _ = user_features.shape
        if input_mask is None:
            input_mask = torch.ones(
                (batch, seq_len), device=user_features.device, dtype=torch.bool
            )
        elif input_mask.shape != (batch, seq_len):
            raise ValueError(
                f"Audio adapter mask must have shape {(batch, seq_len)}, "
                f"got {tuple(input_mask.shape)}."
            )
        input_mask = input_mask.to(device=user_features.device, dtype=torch.bool)
        if not input_mask.any(dim=1).all():
            raise ValueError("Every audio adapter sample must contain a valid frame.")

        x = self.input_proj(self.input_norm(user_features))
        x = x.masked_fill(~input_mask.unsqueeze(-1), 0.0)
        x = F.pad(x.transpose(1, 2), (2, 0))
        x = self.pointwise_conv(self.depthwise_conv(x)).transpose(1, 2)

        output_lengths = (
            input_mask.sum(dim=1) + self.stride - 1
        ) // self.stride
        output_mask = (
            torch.arange(x.shape[1], device=x.device).unsqueeze(0)
            < output_lengths.unsqueeze(1)
        )
        x = x.masked_fill(~output_mask.unsqueeze(-1), 0.0)
        for block in self.blocks:
            x = block(x, output_mask)

        value, gate = self.swiglu_proj(x).chunk(2, dim=-1)
        embeddings = self.output_norm(F.silu(value) * gate) * self.output_scale
        return embeddings.masked_fill(~output_mask.unsqueeze(-1), 0.0), output_mask
