"""Stage 2 Conditioning, Stochastic Corruption, and Dual-Stream Input Fusion.

Implements:
  - Eq. (16): Absorbing-state semantic masking c_{t_l, l}^(1)
  - Eq. (17): Linear Optimal Transport continuous interpolation x_tilde_{t_l, l}
  - Eq. (18): Frame-level dual-stream feature fusion h_l^(0)
  - Eq. (19): AdaLN-Zero per-frame timestep + global speaker vector c_{adaln, l}
  - Eq. (21): Causal Diffusion Forcing i.i.d. per-frame (or per-chunk) timesteps t_l
  - Sec 3.2.3: Language-agnostic acoustics + per-token LID exclusively on text stream
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from fd_hcfm.backbones.x_voice.modules import TimestepEmbedding
from fd_hcfm.constants import CODEC_LATENT_DIM, SEMANTIC_CODEBOOK_SIZE, SEMANTIC_MASK_TOKEN_ID


@dataclass
class CorruptedHybridState:
    """Output of Stage 2 coupled discrete-continuous corruption."""

    t: torch.Tensor               # [B, L] flow timesteps in [0, 1]
    c_noisy: torch.Tensor         # [B, L] masked semantic tokens (with [MASK] = V)
    x_noisy: torch.Tensor         # [B, L, D] interpolated acoustic residuals x_tilde_{t_l, l}
    noise: torch.Tensor           # [B, L, D] standard Gaussian noise epsilon_l
    target_velocity: torch.Tensor # [B, L, D] OT target velocity u_target = r_tilde_1 - epsilon
    mask_indicator: torch.Tensor  # [B, L] bool tensor True where c_noisy == [MASK]


def sample_causal_forcing_timesteps(
    batch_size: int,
    seq_len: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    chunk_size: int = 1,
    chunk_level: bool = False,
    ref_len: int = 0,
) -> torch.Tensor:
    """Sample Causal Diffusion Forcing timesteps t_l ~ U(0, 1) (Eq. 21).

    Clean reference frames `[0 : ref_len]` always receive `t = 1.0`.
    """
    conv_len = seq_len - ref_len
    if conv_len <= 0:
        return torch.ones((batch_size, seq_len), device=device, dtype=dtype)

    if chunk_level and chunk_size > 1:
        num_chunks = (conv_len + chunk_size - 1) // chunk_size
        t_chunks = torch.rand((batch_size, num_chunks), device=device, dtype=dtype)
        t_conv = t_chunks.repeat_interleave(chunk_size, dim=1)[:, :conv_len]
    else:
        t_conv = torch.rand((batch_size, conv_len), device=device, dtype=dtype)

    if ref_len > 0:
        t_ref = torch.ones((batch_size, ref_len), device=device, dtype=dtype)
        return torch.cat([t_ref, t_conv], dim=1)
    return t_conv


def corrupt_hybrid_targets(
    c_clean: torch.Tensor,
    r_tilde_clean: torch.Tensor,
    t: torch.Tensor,
    mask_token_id: int = SEMANTIC_MASK_TOKEN_ID,
    noise: torch.Tensor | None = None,
) -> CorruptedHybridState:
    """Apply coupled absorbing-state semantic masking (Eq. 16) and linear OT interpolation (Eq. 17).

    Args:
        c_clean: Clean semantic tokens `[B, L]` in `{0, ..., V-1}`.
        r_tilde_clean: Clean ZCA-whitened acoustic residuals `[B, L, D]`.
        t: Per-frame flow time `[B, L]` in `[0, 1]`.
        mask_token_id: ID of `[MASK]` token (default `V = 2048`).
        noise: Optional pre-drawn Gaussian noise `[B, L, D]`.
    """
    if noise is None:
        noise = torch.randn_like(r_tilde_clean)

    # Eq. (16): Retain clean token with prob kappa(t_l) = t_l; replace with [MASK] with prob 1 - t_l
    keep_prob = t.clamp(0.0, 1.0)
    keep_mask = torch.rand_like(keep_prob) < keep_prob
    # Guarantee t == 1.0 is strictly unmasked and t == 0.0 is strictly masked
    keep_mask = torch.where(keep_prob >= 1.0, torch.ones_like(keep_mask), keep_mask)
    keep_mask = torch.where(keep_prob <= 0.0, torch.zeros_like(keep_mask), keep_mask)

    c_noisy = torch.where(keep_mask, c_clean, torch.full_like(c_clean, mask_token_id))
    mask_indicator = c_noisy == mask_token_id

    # Eq. (17): x_tilde = (1 - t_l) * eps + t_l * r_tilde_1 ; target_v = r_tilde_1 - eps
    t_exp = t.unsqueeze(-1).to(r_tilde_clean.dtype)
    x_noisy = (1.0 - t_exp) * noise + t_exp * r_tilde_clean
    target_velocity = r_tilde_clean - noise

    return CorruptedHybridState(
        t=t,
        c_noisy=c_noisy,
        x_noisy=x_noisy,
        noise=noise,
        target_velocity=target_velocity,
        mask_indicator=mask_indicator,
    )


class DualStreamConditioner(nn.Module):
    """Stage 2 dual-stream feature fusion (Eq. 18), AdaLN-Zero (Eq. 19), and LID text bias."""

    def __init__(
        self,
        d_model: int,
        d_sem: int = 256,
        d_ac: int = 512,
        codec_latent_dim: int = CODEC_LATENT_DIM,
        semantic_vocab_size: int = SEMANTIC_CODEBOOK_SIZE,
        speaker_dim: int = 192,
        num_languages: int = 30,
        lid_dim: int = 128,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_sem = d_sem
        self.d_ac = d_ac
        self.semantic_vocab_size = semantic_vocab_size
        self.mask_token_id = semantic_vocab_size

        # Shared semantic token embedding (+1 for [MASK] token, +1 optional null/drop slot)
        self.emb_sem = nn.Embedding(semantic_vocab_size + 2, d_sem)
        self.null_user_sem_id = semantic_vocab_size + 1

        # Shared continuous acoustic residual projection W_ac in R^{d_ac x D}
        self.w_ac = nn.Linear(codec_latent_dim, d_ac, bias=False)

        # Frame-level feature fusion W_fuse in R^{d_model x (2*d_sem + 2*d_ac)} (Eq. 18)
        self.w_fuse = nn.Linear(2 * d_sem + 2 * d_ac, d_model)

        # AdaLN-Zero timestep & speaker vector conditioning (Eq. 19)
        # Uses X-Voice compatible `time_embed` naming so pretrained weights transfer directly!
        self.time_embed = TimestepEmbedding(d_model)
        self.spk_mlp = nn.Sequential(
            nn.Linear(speaker_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        # Per-token Language ID embedding exclusively for inner-monologue text stream (Sec 3.2.3)
        self.num_languages = num_languages
        self.lid_embed = nn.Embedding(num_languages + 1, lid_dim)
        self.lid_to_text_hidden = nn.Linear(lid_dim, d_model)

    def fuse_streams(
        self,
        u_sem: torch.Tensor,
        u_ac: torch.Tensor,
        c_agent: torch.Tensor,
        x_agent: torch.Tensor,
        drop_cond_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute Eq. (18) frame-level dual-stream fusion `h^(0)` of shape `[B, L, d_model]`.

        Args:
            u_sem: User discrete semantic tokens `[B, L]`.
            u_ac: User whitened acoustic residuals `[B, L, D]`.
            c_agent: Noisy/masked agent semantic tokens `[B, L]`.
            x_agent: Noisy agent whitened acoustic residuals `[B, L, D]`.
            drop_cond_mask: Optional bool `[B]` (True => drop user stream for CFG unconditional branch).
        """
        if drop_cond_mask is not None:
            drop_b1 = drop_cond_mask.unsqueeze(1)
            u_sem = torch.where(drop_b1, torch.full_like(u_sem, self.null_user_sem_id), u_sem)
            u_ac = torch.where(drop_b1.unsqueeze(-1), torch.zeros_like(u_ac), u_ac)

        e_u_sem = self.emb_sem(u_sem)
        e_u_ac = self.w_ac(u_ac)
        e_a_sem = self.emb_sem(c_agent)
        e_a_ac = self.w_ac(x_agent)

        concat = torch.cat((e_u_sem, e_u_ac, e_a_sem, e_a_ac), dim=-1)
        return self.w_fuse(concat)

    def compute_adaln_cond(
        self,
        t: torch.Tensor,
        speaker_emb: torch.Tensor,
        drop_cond_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute Eq. (19) conditioning vector `c_adaln,l = MLP_t(psi(t_l)) + MLP_spk(s_spk)`.

        Args:
            t: Per-frame flow times `[B, L]` (or `[B]`).
            speaker_emb: Global speaker vector `[B, d_s]`.
            drop_cond_mask: Optional bool `[B]` (True => zero speaker conditioning for CFG).
        """
        t_emb = self.time_embed(t)  # [B, L, d_model] or [B, d_model]
        if drop_cond_mask is not None:
            speaker_emb = torch.where(
                drop_cond_mask.unsqueeze(-1), torch.zeros_like(speaker_emb), speaker_emb
            )
        spk_emb = self.spk_mlp(speaker_emb)  # [B, d_model]
        if t_emb.ndim == 3:
            spk_emb = spk_emb.unsqueeze(1)
        return t_emb + spk_emb

    def compute_text_lid_bias(
        self,
        lang_ids: torch.Tensor | None,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Compute per-token LID bias strictly for Head 1 (Inner-Monologue Text Head)."""
        if lang_ids is None:
            return torch.zeros((batch_size, seq_len, self.d_model), device=device, dtype=dtype)
        if lang_ids.ndim == 1:
            lang_ids = lang_ids.unsqueeze(1).expand(batch_size, seq_len)
        safe_ids = lang_ids.clamp(min=0, max=self.num_languages)
        return self.lid_to_text_hidden(self.lid_embed(safe_ids)).to(dtype=dtype)
