# Adapted from https://github.com/sunnyxrxrx/X-Voice/blob/main/src/x_voice/model/modules.py
# Enhanced with:
#   - Pure-PyTorch RoPE fallback (exact parity with x_transformers when installed)
#   - Per-frame AdaLayerNorm modulation [B, L, D] for Causal Diffusion Forcing
#   - Arbitrary causal/block-causal attention mask [B, 1, L_q, L_k] + KV-cache support
#     while preserving 100% parameter-name parity with pretrained X-Voice checkpoints.

from __future__ import annotations

import math
from typing import Callable, Optional

import torch
import torch.nn.functional as F
import torchaudio
from torch import Tensor, nn

from fd_hcfm.backbones.x_voice.utils import is_package_available

if is_package_available("x_transformers"):
    from x_transformers.x_transformers import RotaryEmbedding as _XTRotaryEmbedding
    from x_transformers.x_transformers import apply_rotary_pos_emb as _xt_apply_rotary_pos_emb
else:
    _XTRotaryEmbedding = None
    _xt_apply_rotary_pos_emb = None


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    # Interleaved rotation matching x_transformers
    x = x.reshape(*x.shape[:-1], -1, 2)
    x1, x2 = x.unbind(dim=-1)
    x_rot = torch.stack((-x2, x1), dim=-1)
    return x_rot.reshape(*x.shape[:-2], -1)


def _apply_rotary_pos_emb_torch(
    t: torch.Tensor,
    freqs: torch.Tensor,
    scale: float = 1.0,
) -> torch.Tensor:
    # t: [B, H, N, D_h], freqs: [N, D_h] or [1, N, D_h] or [B, N, D_h]
    rot_dim = freqs.shape[-1]
    t_rot, t_pass = t[..., :rot_dim], t[..., rot_dim:]
    if freqs.ndim == 2:
        freqs = freqs.unsqueeze(0).unsqueeze(0)  # [1, 1, N, D_h]
    elif freqs.ndim == 3:
        freqs = freqs.unsqueeze(1)  # [B, 1, N, D_h]
    cos_f = freqs.cos().to(t.dtype) * scale
    sin_f = freqs.sin().to(t.dtype) * scale
    t_out = (t_rot * cos_f) + (_rotate_half(t_rot) * sin_f)
    if t_pass.shape[-1] > 0:
        return torch.cat((t_out, t_pass), dim=-1)
    return t_out


class _TorchRotaryEmbedding(nn.Module):
    """Exact pure-PyTorch RotaryEmbedding matching x_transformers' interface."""

    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward_from_seq_len(self, seq_len: int, offset: int = 0) -> tuple[torch.Tensor, None]:
        t = torch.arange(offset, offset + seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        return self.forward(t)

    def forward(self, t: torch.Tensor) -> tuple[torch.Tensor, None]:
        # Supports 1D [L] or 2D [B, L] frame positions (including negative reference indices!)
        freqs = torch.einsum("...i,j->...ij", t.to(self.inv_freq.dtype), self.inv_freq)
        freqs = torch.repeat_interleave(freqs, 2, dim=-1)
        return freqs, None


class RotaryEmbedding(nn.Module):
    """Wrapper using x_transformers when available, with offset support for KV-caching."""

    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.theta = theta
        self._torch_rope = _TorchRotaryEmbedding(dim, theta=theta)
        self._xt_rope = _XTRotaryEmbedding(dim) if _XTRotaryEmbedding is not None else None

    def forward_from_seq_len(self, seq_len: int, offset: int = 0) -> tuple[torch.Tensor, float | None]:
        if offset == 0 and self._xt_rope is not None:
            # Keep exact buffer device sync with _xt_rope
            device = self._torch_rope.inv_freq.device
            if self._xt_rope.inv_freq.device != device:
                self._xt_rope = self._xt_rope.to(device)
            return self._xt_rope.forward_from_seq_len(seq_len)
        return self._torch_rope.forward_from_seq_len(seq_len, offset=offset)

    def forward_positions(self, positions: torch.Tensor) -> tuple[torch.Tensor, float | None]:
        """Compute RoPE frequencies for explicit frame indices (e.g. `[-L_ref+1 .. 0, 1 .. L]`)."""
        return self._torch_rope.forward(positions)


def apply_rotary_pos_emb(t: torch.Tensor, freqs: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    if _xt_apply_rotary_pos_emb is not None and freqs.ndim == 2:
        return _xt_apply_rotary_pos_emb(t, freqs, scale)
    return _apply_rotary_pos_emb_torch(t, freqs, scale)


# --- Mel spectrogram helpers from X-Voice ---

mel_basis_cache: dict = {}
hann_window_cache: dict = {}


def get_bigvgan_mel_spectrogram(
    waveform,
    n_fft=1024,
    n_mel_channels=100,
    target_sample_rate=24000,
    hop_length=256,
    win_length=1024,
    fmin=0,
    fmax=None,
    center=False,
):
    from librosa.filters import mel as librosa_mel_fn

    device = waveform.device
    key = f"{n_fft}_{n_mel_channels}_{target_sample_rate}_{hop_length}_{win_length}_{fmin}_{fmax}_{device}"
    if key not in mel_basis_cache:
        mel = librosa_mel_fn(sr=target_sample_rate, n_fft=n_fft, n_mels=n_mel_channels, fmin=fmin, fmax=fmax)
        mel_basis_cache[key] = torch.from_numpy(mel).float().to(device)
        hann_window_cache[key] = torch.hann_window(win_length).to(device)

    mel_basis = mel_basis_cache[key]
    hann_window = hann_window_cache[key]
    padding = (n_fft - hop_length) // 2
    waveform = F.pad(waveform.unsqueeze(1), (padding, padding), mode="reflect").squeeze(1)
    spec = torch.stft(
        waveform,
        n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=hann_window,
        center=center,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
        return_complex=True,
    )
    spec = torch.sqrt(torch.view_as_real(spec).pow(2).sum(-1) + 1e-9)
    mel_spec = torch.matmul(mel_basis, spec)
    return torch.log(torch.clamp(mel_spec, min=1e-5))


def get_vocos_mel_spectrogram(
    waveform,
    n_fft=1024,
    n_mel_channels=100,
    target_sample_rate=24000,
    hop_length=256,
    win_length=1024,
):
    mel_stft = torchaudio.transforms.MelSpectrogram(
        sample_rate=target_sample_rate,
        n_fft=n_fft,
        win_length=win_length,
        hop_length=hop_length,
        n_mels=n_mel_channels,
        power=1,
        center=True,
        normalized=False,
        norm=None,
    ).to(waveform.device)
    if len(waveform.shape) == 3:
        waveform = waveform.squeeze(1)
    mel = mel_stft(waveform)
    return mel.clamp(min=1e-5).log()


class MelSpec(nn.Module):
    def __init__(
        self,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        n_mel_channels=100,
        target_sample_rate=24_000,
        mel_spec_type="vocos",
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.n_mel_channels = n_mel_channels
        self.target_sample_rate = target_sample_rate
        if mel_spec_type == "vocos":
            self.extractor = get_vocos_mel_spectrogram
        elif mel_spec_type == "bigvgan":
            self.extractor = get_bigvgan_mel_spectrogram
        else:
            raise ValueError(f"Unsupported mel_spec_type: {mel_spec_type}")
        self.register_buffer("dummy", torch.tensor(0), persistent=False)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        if self.dummy.device != wav.device:
            self.to(wav.device)
        return self.extractor(
            waveform=wav,
            n_fft=self.n_fft,
            n_mel_channels=self.n_mel_channels,
            target_sample_rate=self.target_sample_rate,
            hop_length=self.hop_length,
            win_length=self.win_length,
        )


# --- Positional & Normalization Modules ---


class SinusPositionEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor, scale: float = 1000.0) -> torch.Tensor:
        # Supports [B] or [B, L] timesteps
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / max(half_dim - 1, 1)
        emb = torch.exp(torch.arange(half_dim, device=device, dtype=torch.float32) * -emb)
        emb = scale * x.float().unsqueeze(-1) * emb
        return torch.cat((emb.sin(), emb.cos()), dim=-1).to(x.dtype)


class ConvPositionEmbedding(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 31, groups: int = 16) -> None:
        super().__init__()
        assert kernel_size % 2 != 0
        self.conv1d = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size, groups=groups, padding=kernel_size // 2),
            nn.Mish(),
            nn.Conv1d(dim, dim, kernel_size, groups=groups, padding=kernel_size // 2),
            nn.Mish(),
        )
        self.layer_need_mask_idx = [i for i, layer in enumerate(self.conv1d) if isinstance(layer, nn.Conv1d)]

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        if mask is not None:
            mask = mask.unsqueeze(1)
        x = x.permute(0, 2, 1)
        if mask is not None:
            x = x.masked_fill(~mask, 0.0)
        for i, block in enumerate(self.conv1d):
            x = block(x)
            if mask is not None and i in self.layer_need_mask_idx:
                x = x.masked_fill(~mask, 0.0)
        return x.permute(0, 2, 1)


def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0, theta_rescale_factor: float = 1.0):
    theta *= theta_rescale_factor ** (dim / (dim - 2))
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    return torch.cat([torch.cos(freqs), torch.sin(freqs)], dim=-1)


class GRN(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        Gx = torch.norm(x, p=2, dim=1, keepdim=True)
        Nx = Gx / (Gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * Nx) + self.beta + x


class ConvNeXtV2Block(nn.Module):
    def __init__(self, dim: int, intermediate_dim: int, dilation: int = 1) -> None:
        super().__init__()
        padding = (dilation * (7 - 1)) // 2
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=padding, groups=dim, dilation=dilation)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.act = nn.GELU()
        self.grn = GRN(intermediate_dim)
        self.pwconv2 = nn.Linear(intermediate_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        x = self.pwconv2(self.grn(self.act(self.pwconv1(self.norm(x)))))
        return residual + x


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        if hasattr(F, "rms_norm"):
            x = F.rms_norm(x.float(), normalized_shape=(x.shape[-1],), weight=self.weight.float(), eps=self.eps)
            return x.to(input_dtype)
        variance = x.float().pow(2).mean(-1, keepdim=True)
        x = x.float() * torch.rsqrt(variance + self.eps)
        return (x * self.weight.float()).to(input_dtype)


def get_rms_norm(qk_norm: str, dim: int, eps: float = 1e-6) -> nn.Module:
    if qk_norm in ("rms_norm", "torch"):
        return RMSNorm(dim, eps=eps)
    raise ValueError(f"Unsupported qk_norm: {qk_norm}")


class AdaLayerNorm(nn.Module):
    """AdaLN-Zero supporting both global `[B, D]` and per-frame `[B, L, D]` conditioning."""

    def __init__(self, dim: int, use_rmsnorm: bool = False) -> None:
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(dim, dim * 6)
        if not use_rmsnorm:
            self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        else:
            self.norm = RMSNorm(dim, eps=1e-6)

    def forward(self, x: torch.Tensor, emb: torch.Tensor):
        # emb: [B, D] or [B, L, D]
        if emb.ndim == 2:
            emb = emb.unsqueeze(1)  # [B, 1, D]
        mod = self.linear(self.silu(emb))  # [B, 1|L, 6*D]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = torch.chunk(mod, 6, dim=-1)
        x = self.norm(x) * (1.0 + scale_msa) + shift_msa
        return x, gate_msa, shift_mlp, scale_mlp, gate_mlp


class AdaLayerNorm_Final(nn.Module):
    """Final AdaLN modulation supporting both `[B, D]` and `[B, L, D]` conditioning."""

    def __init__(self, dim: int, use_rmsnorm: bool = False) -> None:
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(dim, dim * 2)
        if not use_rmsnorm:
            self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        else:
            self.norm = RMSNorm(dim, eps=1e-6)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        if emb.ndim == 2:
            emb = emb.unsqueeze(1)
        mod = self.linear(self.silu(emb))
        scale, shift = torch.chunk(mod, 2, dim=-1)
        return self.norm(x) * (1.0 + scale) + shift


class FeedForward(nn.Module):
    def __init__(self, dim: int, dim_out: int | None = None, mult: int = 4, dropout: float = 0.0, approximate: str = "none"):
        super().__init__()
        inner_dim = int(dim * mult)
        dim_out = dim_out if dim_out is not None else dim
        activation = nn.GELU(approximate=approximate)
        project_in = nn.Sequential(nn.Linear(dim, inner_dim), activation)
        self.ff = nn.Sequential(project_in, nn.Dropout(dropout), nn.Linear(inner_dim, dim_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ff(x)


class SwiGLUFFN(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Callable[..., nn.Module] | None = None,
        drop: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.w12 = nn.Linear(in_features, 2 * hidden_features, bias=bias)
        self.w3 = nn.Linear(hidden_features, out_features, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class SwiGLUFFNFused(SwiGLUFFN):
    def __init__(
        self,
        dim: int,
        dim_out: Optional[int] = None,
        mult: int = 4,
        act_layer: Callable[..., nn.Module] | None = None,
        drop_out: float = 0.0,
        bias: bool = True,
    ) -> None:
        dim_out = dim_out or dim
        hidden_features = (int(dim * mult * 2 / 3) + 7) // 8 * 8
        super().__init__(
            in_features=dim,
            hidden_features=hidden_features,
            out_features=dim_out,
            bias=bias,
            drop=drop_out,
        )


class AttnProcessor:
    """Self-attention processor supporting padding masks, block-causal 2D/4D masks, and KV-caching."""

    def __init__(
        self,
        pe_attn_head: int | None = None,
        attn_backend: str = "torch",
        attn_mask_enabled: bool = True,
    ) -> None:
        self.pe_attn_head = pe_attn_head
        self.attn_backend = attn_backend
        self.attn_mask_enabled = attn_mask_enabled

    def __call__(
        self,
        attn: "Attention",
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        rope=None,
        attn_mask: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        batch_size = x.shape[0]
        query = attn.to_q(x)
        key = attn.to_k(x)
        value = attn.to_v(x)

        head_dim = key.shape[-1] // attn.heads
        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        if attn.q_norm is not None:
            query = attn.q_norm(query)
        if attn.k_norm is not None:
            key = attn.k_norm(key)

        if rope is not None:
            freqs, xpos_scale = rope
            q_xpos_scale, k_xpos_scale = (xpos_scale, xpos_scale**-1.0) if xpos_scale is not None else (1.0, 1.0)
            if self.pe_attn_head is not None:
                pn = self.pe_attn_head
                query[:, :pn] = apply_rotary_pos_emb(query[:, :pn], freqs, q_xpos_scale)
                key[:, :pn] = apply_rotary_pos_emb(key[:, :pn], freqs, k_xpos_scale)
            else:
                query = apply_rotary_pos_emb(query, freqs, q_xpos_scale)
                key = apply_rotary_pos_emb(key, freqs, k_xpos_scale)

        # Save post-RoPE local K/V before concatenating with past cache
        new_k, new_v = key, value
        if kv_cache is not None:
            past_k, past_v = kv_cache
            key = torch.cat([past_k, key], dim=2)
            value = torch.cat([past_v, value], dim=2)

        # Combine arbitrary block-causal mask + padding mask
        combined_mask = None
        if attn_mask is not None:
            # attn_mask: bool [L_q, L_k] or [B, 1, L_q, L_k] or float additive mask
            if attn_mask.ndim == 2:
                combined_mask = attn_mask.unsqueeze(0).unsqueeze(0)
            elif attn_mask.ndim == 3:
                combined_mask = attn_mask.unsqueeze(1)
            else:
                combined_mask = attn_mask

        if self.attn_mask_enabled and mask is not None:
            pad_mask = mask.unsqueeze(1).unsqueeze(1)  # [B, 1, 1, L_k]
            if combined_mask is None:
                combined_mask = pad_mask
            elif combined_mask.dtype == torch.bool:
                combined_mask = combined_mask & pad_mask
            else:
                combined_mask = combined_mask.masked_fill(~pad_mask, float("-inf"))

        if combined_mask is not None and combined_mask.ndim == 4:
            if combined_mask.shape[0] == 1 and batch_size > 1:
                combined_mask = combined_mask.expand(batch_size, -1, -1, -1)

        out = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=combined_mask,
            dropout_p=0.0,
            is_causal=False,
        )
        out = out.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim).to(query.dtype)
        out = attn.to_out[0](out)
        out = attn.to_out[1](out)

        if mask is not None and mask.shape[1] == out.shape[1]:
            out = out.masked_fill(~mask.unsqueeze(-1), 0.0)

        if return_kv:
            return out, (new_k, new_v)
        return out


class Attention(nn.Module):
    def __init__(
        self,
        processor: AttnProcessor,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        qk_norm: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.processor = processor
        self.dim = dim
        self.heads = heads
        self.inner_dim = dim_head * heads
        self.dropout = dropout

        self.to_q = nn.Linear(dim, self.inner_dim)
        self.to_k = nn.Linear(dim, self.inner_dim)
        self.to_v = nn.Linear(dim, self.inner_dim)

        if qk_norm is None:
            self.q_norm = None
            self.k_norm = None
        else:
            self.q_norm = get_rms_norm(qk_norm, dim_head, eps=1e-6)
            self.k_norm = get_rms_norm(qk_norm, dim_head, eps=1e-6)

        self.to_out = nn.ModuleList([nn.Linear(self.inner_dim, dim), nn.Dropout(dropout)])

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        rope=None,
        attn_mask: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: bool = False,
    ):
        return self.processor(
            self,
            x,
            mask=mask,
            rope=rope,
            attn_mask=attn_mask,
            kv_cache=kv_cache,
            return_kv=return_kv,
        )


class ContextCrossAttention(nn.Module):
    """Zero-gated attention over a separate, non-RoPE LLM context stream."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"Context attention dim {dim} must be divisible by {heads} heads.")
        self.heads = heads
        self.head_dim = dim // heads
        self.query_norm = nn.LayerNorm(dim)
        self.context_norm = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, dim)
        self.to_kv = nn.Linear(dim, 2 * dim)
        self.to_out = nn.Linear(dim, dim)
        self.gate = nn.Parameter(torch.zeros(1))

    def project_kv(
        self, context: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, dim = context.shape
        key, value = self.to_kv(self.context_norm(context)).chunk(2, dim=-1)
        key = key.view(batch, seq_len, self.heads, self.head_dim).transpose(1, 2)
        value = value.view(batch, seq_len, self.heads, self.head_dim).transpose(1, 2)
        return key, value

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        context_mask: torch.Tensor | None = None,
        context_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if context_kv is None:
            if context is None:
                return x
            key, value = self.project_kv(context)
        else:
            key, value = context_kv

        batch, seq_len, dim = x.shape
        query = self.to_q(self.query_norm(x))
        query = query.view(batch, seq_len, self.heads, self.head_dim).transpose(1, 2)

        if key.shape[0] == 1 and batch != 1:
            key = key.expand(batch, -1, -1, -1)
            value = value.expand(batch, -1, -1, -1)
        if context_mask is not None and context_mask.shape[0] == 1 and batch != 1:
            context_mask = context_mask.expand(batch, -1)

        attn_mask = None
        empty_rows = None
        if context_mask is not None:
            empty_rows = ~context_mask.any(dim=-1)
            safe_mask = context_mask.clone()
            safe_mask[empty_rows, 0] = True
            attn_mask = safe_mask[:, None, None, :]

        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False,
        )
        attended = attended.transpose(1, 2).reshape(batch, seq_len, dim)
        attended = self.to_out(attended)
        if empty_rows is not None:
            attended = attended.masked_fill(empty_rows[:, None, None], 0.0)
        return x + torch.tanh(self.gate) * attended


class DiTBlock(nn.Module):
    """X-Voice DiTBlock with per-frame AdaLN-Zero, block-causal mask, and KV-cache support."""

    def __init__(
        self,
        dim: int,
        heads: int,
        dim_head: int,
        ff_mult: int = 4,
        dropout: float = 0.1,
        qk_norm: str | None = None,
        pe_attn_head: int | None = None,
        attn_backend: str = "torch",
        attn_mask_enabled: bool = True,
        use_swiglu: bool = False,
        use_rmsnorm: bool = False,
        context_attention_enabled: bool = False,
    ) -> None:
        super().__init__()
        self.attn_norm = AdaLayerNorm(dim, use_rmsnorm)
        if not use_rmsnorm:
            self.ff_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        else:
            self.ff_norm = RMSNorm(dim, eps=1e-6)
        self.attn = Attention(
            processor=AttnProcessor(
                pe_attn_head=pe_attn_head,
                attn_backend=attn_backend,
                attn_mask_enabled=attn_mask_enabled,
            ),
            dim=dim,
            heads=heads,
            dim_head=dim_head,
            dropout=dropout,
            qk_norm=qk_norm,
        )
        self.context_attention = (
            ContextCrossAttention(dim, heads) if context_attention_enabled else None
        )
        if use_swiglu:
            self.ff = SwiGLUFFNFused(dim=dim, mult=ff_mult, drop_out=dropout)
        else:
            self.ff = FeedForward(dim=dim, mult=ff_mult, dropout=dropout, approximate="tanh")

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        mask: torch.Tensor | None = None,
        rope=None,
        infer_mode: bool = False,
        attn_mask: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: bool = False,
        context: torch.Tensor | None = None,
        context_mask: torch.Tensor | None = None,
        context_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        norm, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.attn_norm(x, emb=t)
        attn_res = self.attn(
            x=norm,
            mask=mask,
            rope=rope,
            attn_mask=attn_mask,
            kv_cache=kv_cache,
            return_kv=return_kv,
        )
        if return_kv:
            attn_output, new_kv = attn_res
        else:
            attn_output = attn_res
            new_kv = None

        x = x + gate_msa * attn_output
        if self.context_attention is not None:
            x = self.context_attention(
                x,
                context=context,
                context_mask=context_mask,
                context_kv=context_kv,
            )
        norm_ff = self.ff_norm(x) * (1.0 + scale_mlp) + shift_mlp
        ff_output = self.ff(norm_ff)
        x = x + gate_mlp * ff_output

        if return_kv:
            return x, new_kv
        return x


class TimestepEmbedding(nn.Module):
    def __init__(self, dim: int, freq_embed_dim: int = 256) -> None:
        super().__init__()
        self.time_embed = SinusPositionEmbedding(freq_embed_dim)
        self.time_mlp = nn.Sequential(nn.Linear(freq_embed_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        time_hidden = self.time_embed(timestep).to(timestep.dtype)
        return self.time_mlp(time_hidden)
