"""Stage 3 & 4: Block-Causal DiT (X-Voice Backbone) with KV-Cache & Triple Output Heads."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from fd_hcfm.backbones.x_voice.modules import (
    AdaLayerNorm_Final,
    DiTBlock,
    RotaryEmbedding,
)
from fd_hcfm.config import ModelConfig
from fd_hcfm.constants import CODEC_LATENT_DIM, SEMANTIC_CODEBOOK_SIZE
from fd_hcfm.models.audio_to_qwen import AudioToQwenAdapter
from fd_hcfm.models.conditioning import DualStreamConditioner
from fd_hcfm.models.kv_cache import KVCache, build_block_causal_mask


@dataclass(frozen=True)
class ContextKVCache:
    """Projected LLM context keys, values, and mask, separate from audio self-attention KV."""

    layers: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    mask: torch.Tensor | None


@dataclass
class BlockCausalDiTOutputs:
    """Outputs of the Triple-Head Block-Causal DiT forward pass."""

    text_logits: torch.Tensor      # [B, L, |V_text|]  (Head 1: Inner-Monologue & Floor Control)
    semantic_logits: torch.Tensor  # [B, L, V]         (Head 2: Discrete Semantic CTMC)
    velocity: torch.Tensor         # [B, L, D]         (Head 3: Continuous Acoustic Velocity)
    hidden_states: torch.Tensor    # [B, L, d_model]   (Final DiT hidden states H^(N))


class BlockCausalDiT(nn.Module):
    """FD-HCFM Block-Causal DiT built directly from X-Voice DiT blocks.

    Parameter names `transformer_blocks.*`, `norm_out.*`, `rotary_embed.*`, and
    `conditioning.time_embed.*` match pretrained XRXRX/X-Voice checkpoints for seamless
    weight transfer and fine-tuning.
    """

    def __init__(self, cfg: ModelConfig, text_vocab_size: int) -> None:
        super().__init__()
        self.cfg = cfg
        bb = cfg.backbone
        self.dim = bb.dim
        self.depth = bb.depth
        self.chunk_size = cfg.chunk_size
        self.text_vocab_size = text_vocab_size
        self.semantic_vocab_size = cfg.codec.semantic_codebook_size or SEMANTIC_CODEBOOK_SIZE
        self.codec_latent_dim = cfg.codec.latent_dim or CODEC_LATENT_DIM

        # Stage 2 dual-stream conditioner (Feature fusion + AdaLN-Zero + LID text bias)
        self.conditioning = DualStreamConditioner(
            d_model=bb.dim,
            d_sem=cfg.d_sem,
            d_ac=cfg.d_ac,
            codec_latent_dim=self.codec_latent_dim,
            semantic_vocab_size=self.semantic_vocab_size,
            speaker_dim=cfg.speaker_encoder.embedding_dim,
            num_languages=len(cfg.languages),
            lid_dim=cfg.lid_dim,
        )
        self.llm_context_proj = nn.Linear(cfg.llm_context_dim, bb.dim, bias=False)
        self.audio_to_qwen = AudioToQwenAdapter(
            input_dim=2 * self.codec_latent_dim,
            mid_dim=cfg.llm_adapter_mid_dim,
            output_dim=cfg.llm_context_dim,
            heads=cfg.llm_adapter_heads,
            num_layers=cfg.llm_adapter_layers,
            stride=cfg.llm_adapter_stride,
            dropout=cfg.llm_adapter_dropout,
        )

        # Rotary embeddings (supporting negative reference indices and streaming offsets)
        self.rotary_embed = RotaryEmbedding(bb.dim_head)

        # X-Voice DiT transformer blocks (exact parameter hierarchy for pretrained loading)
        self.transformer_blocks = nn.ModuleList(
            [
                DiTBlock(
                    dim=bb.dim,
                    heads=bb.heads,
                    dim_head=bb.dim_head,
                    ff_mult=bb.ff_mult,
                    dropout=bb.dropout,
                    qk_norm=bb.qk_norm,
                    pe_attn_head=bb.pe_attn_head,
                    attn_backend=bb.attn_backend,
                    attn_mask_enabled=True,
                    use_swiglu=bb.use_swiglu,
                    use_rmsnorm=bb.use_rmsnorm,
                    context_attention_enabled=True,
                )
                for _ in range(bb.depth)
            ]
        )

        self.long_skip_connection = (
            nn.Linear(bb.dim * 2, bb.dim, bias=False) if bb.long_skip_connection else None
        )
        self.norm_out = AdaLayerNorm_Final(bb.dim, use_rmsnorm=bb.use_rmsnorm)

        # Stage 4 Triple Output Heads (Eqs. 22-24)
        self.text_head = nn.Linear(bb.dim, text_vocab_size)
        self.semantic_head = nn.Linear(bb.dim, self.semantic_vocab_size)
        self.velocity_head = nn.Linear(bb.dim, self.codec_latent_dim)

        self.checkpoint_activations = bb.checkpoint_activations
        self.initialize_weights()

    def initialize_weights(self) -> None:
        def _init_linear(m: nn.Module) -> None:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

        self.apply(_init_linear)
        # AdaLN-Zero: zero-initialize gate/scale/shift projections in every DiT block
        for block in self.transformer_blocks:
            nn.init.constant_(block.attn_norm.linear.weight, 0.0)
            nn.init.constant_(block.attn_norm.linear.bias, 0.0)
        nn.init.constant_(self.norm_out.linear.weight, 0.0)
        nn.init.constant_(self.norm_out.linear.bias, 0.0)
        nn.init.constant_(self.velocity_head.weight, 0.0)
        nn.init.constant_(self.velocity_head.bias, 0.0)
        nn.init.xavier_uniform_(self.llm_context_proj.weight)
        for block in self.transformer_blocks:
            if block.context_attention is not None:
                nn.init.zeros_(block.context_attention.gate)

    def _run_blocks(
        self,
        h: torch.Tensor,
        c_adaln: torch.Tensor,
        rope,
        attn_mask: torch.Tensor | None = None,
        pad_mask: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        update_cache: bool = False,
        context: torch.Tensor | None = None,
        context_mask: torch.Tensor | None = None,
        context_kv: ContextKVCache | None = None,
    ) -> torch.Tensor:
        residual = h
        for layer_idx, block in enumerate(self.transformer_blocks):
            layer_kv = kv_cache.get_layer(layer_idx) if kv_cache is not None else None
            if self.checkpoint_activations and self.training and kv_cache is None:
                def _ckpt_fn(x_in, t_in, ctx_in=None, block_ref=block):
                    return block_ref(
                        x_in,
                        t_in,
                        mask=pad_mask,
                        rope=rope,
                        attn_mask=attn_mask,
                        context=ctx_in,
                        context_mask=context_mask,
                    )

                if context is None:
                    h = torch.utils.checkpoint.checkpoint(
                        _ckpt_fn, h, c_adaln, use_reentrant=False
                    )
                else:
                    h = torch.utils.checkpoint.checkpoint(
                        _ckpt_fn, h, c_adaln, context, use_reentrant=False
                    )
            elif update_cache and kv_cache is not None:
                h, (new_k, new_v) = block(
                    h,
                    c_adaln,
                    mask=pad_mask,
                    rope=rope,
                    attn_mask=attn_mask,
                    kv_cache=layer_kv,
                    return_kv=True,
                    context_kv=(
                        context_kv.layers[layer_idx] if context_kv is not None else None
                    ),
                    context_mask=context_kv.mask if context_kv is not None else None,
                )
                kv_cache.append_layer(layer_idx, new_k, new_v)
            else:
                h = block(
                    h,
                    c_adaln,
                    mask=pad_mask,
                    rope=rope,
                    attn_mask=attn_mask,
                    kv_cache=layer_kv,
                    return_kv=False,
                    context=context,
                    context_mask=context_mask,
                    context_kv=(
                        context_kv.layers[layer_idx] if context_kv is not None else None
                    ),
                )

        if self.long_skip_connection is not None:
            h = self.long_skip_connection(torch.cat((h, residual), dim=-1))
        return self.norm_out(h, c_adaln)

    def _apply_triple_heads(
        self,
        hidden: torch.Tensor,
        lang_ids: torch.Tensor | None = None,
    ) -> BlockCausalDiTOutputs:
        B, L, _ = hidden.shape
        lid_bias = self.conditioning.compute_text_lid_bias(
            lang_ids, batch_size=B, seq_len=L, device=hidden.device, dtype=hidden.dtype
        )
        text_logits = self.text_head(hidden + lid_bias)
        semantic_logits = self.semantic_head(hidden)
        velocity = self.velocity_head(hidden)
        return BlockCausalDiTOutputs(
            text_logits=text_logits,
            semantic_logits=semantic_logits,
            velocity=velocity,
            hidden_states=hidden,
        )

    def forward(
        self,
        u_sem: torch.Tensor,
        u_ac: torch.Tensor,
        c_agent: torch.Tensor,
        x_agent: torch.Tensor,
        t: torch.Tensor,
        speaker_emb: torch.Tensor,
        lang_ids: torch.Tensor | None = None,
        pad_mask: torch.Tensor | None = None,
        drop_cond_mask: torch.Tensor | None = None,
        ref_len: int = 0,
        llm_context: torch.Tensor | None = None,
        llm_context_mask: torch.Tensor | None = None,
    ) -> BlockCausalDiTOutputs:
        """Full sequence Block-Causal forward pass (used for training & parity evaluation).

        If `ref_len > 0`, the leading `ref_len` frames are treated as clean reference frames
        at logical RoPE positions `[-ref_len + 1, ..., 0]`, followed by conversational frames
        at `[1, ..., L - ref_len]`.
        """
        B, L = c_agent.shape
        h0 = self.conditioning.fuse_streams(
            u_sem=u_sem,
            u_ac=u_ac,
            c_agent=c_agent,
            x_agent=x_agent,
            drop_cond_mask=drop_cond_mask,
        )
        context = (
            self.llm_context_proj(llm_context.to(dtype=self.llm_context_proj.weight.dtype))
            if llm_context is not None
            else None
        )
        c_adaln = self.conditioning.compute_adaln_cond(
            t=t,
            speaker_emb=speaker_emb,
            drop_cond_mask=drop_cond_mask,
        )

        # RoPE positions: [-ref_len + 1, ..., 0, 1, ..., L - ref_len] when ref_len > 0
        positions = torch.arange(L, device=h0.device) - (ref_len - 1 if ref_len > 0 else 0)
        rope = self.rotary_embed.forward_positions(positions)

        attn_mask = build_block_causal_mask(
            q_len=L,
            kv_len=L,
            chunk_size=self.chunk_size,
            ref_len=ref_len,
            past_len=0,
            device=h0.device,
        )
        hidden = self._run_blocks(
            h=h0,
            c_adaln=c_adaln,
            rope=rope,
            attn_mask=attn_mask,
            pad_mask=pad_mask,
            kv_cache=None,
            update_cache=False,
            context=context,
            context_mask=llm_context_mask,
        )
        return self._apply_triple_heads(hidden, lang_ids=lang_ids)

    @torch.no_grad()
    def prepare_context_kv(
        self,
        llm_context: torch.Tensor,
        context_mask: torch.Tensor | None = None,
        batch_size: int | None = None,
    ) -> ContextKVCache:
        """Project frozen-LLM features once for cross-attention, never into the audio KV cache."""
        device = self.llm_context_proj.weight.device
        dtype = self.llm_context_proj.weight.dtype
        context = self.llm_context_proj(llm_context.to(device=device, dtype=dtype))
        if batch_size is not None and context.shape[0] == 1 and batch_size > 1:
            context = context.expand(batch_size, -1, -1)
            if context_mask is not None and context_mask.shape[0] == 1:
                context_mask = context_mask.expand(batch_size, -1)
        layers = tuple(
            block.context_attention.project_kv(context)
            for block in self.transformer_blocks
            if block.context_attention is not None
        )
        if len(layers) != self.depth:
            raise RuntimeError("Every DiT block must have an LLM context attention layer.")
        if context_mask is not None:
            context_mask = context_mask.to(device=device, dtype=torch.bool)
        return ContextKVCache(layers=layers, mask=context_mask)

    @torch.no_grad()
    def prefill_reference(
        self,
        c_ref: torch.Tensor,
        r_tilde_ref: torch.Tensor,
        speaker_emb: torch.Tensor,
        kv_cache: KVCache,
        batch_size: int = 1,
    ) -> None:
        """Prefill 3-10 s clean target speaker reference frames at negative RoPE indices (Sec 3.2.1)."""
        kv_cache.reset()
        B, L_ref = c_ref.shape
        if B != batch_size:
            c_ref = c_ref.expand(batch_size, L_ref)
            r_tilde_ref = r_tilde_ref.expand(batch_size, L_ref, -1)
            speaker_emb = speaker_emb.expand(batch_size, -1)

        # Reference frames have clean t = 1.0 and null user input
        u_sem_null = torch.full_like(c_ref, self.conditioning.null_user_sem_id)
        u_ac_zero = torch.zeros_like(r_tilde_ref)
        t_ref = torch.ones((batch_size, L_ref), device=c_ref.device, dtype=r_tilde_ref.dtype)

        h0 = self.conditioning.fuse_streams(
            u_sem=u_sem_null,
            u_ac=u_ac_zero,
            c_agent=c_ref,
            x_agent=r_tilde_ref,
            drop_cond_mask=None,
        )
        c_adaln = self.conditioning.compute_adaln_cond(t=t_ref, speaker_emb=speaker_emb)

        positions = torch.arange(L_ref, device=h0.device) - (L_ref - 1)  # [-L_ref + 1 .. 0]
        rope = self.rotary_embed.forward_positions(positions)
        attn_mask = build_block_causal_mask(
            q_len=L_ref,
            kv_len=L_ref,
            chunk_size=self.chunk_size,
            ref_len=L_ref,
            past_len=0,
            device=h0.device,
        )
        _ = self._run_blocks(
            h=h0,
            c_adaln=c_adaln,
            rope=rope,
            attn_mask=attn_mask,
            kv_cache=kv_cache,
            update_cache=True,
        )
        kv_cache.advance_length(L_ref, is_ref=True)

    @torch.no_grad()
    def step_with_cache(
        self,
        u_sem: torch.Tensor,
        u_ac: torch.Tensor,
        c_agent: torch.Tensor,
        x_agent: torch.Tensor,
        t: torch.Tensor,
        speaker_emb: torch.Tensor,
        kv_cache: KVCache,
        lang_ids: torch.Tensor | None = None,
        drop_cond_mask: torch.Tensor | None = None,
        commit_to_cache: bool = False,
        context_kv: ContextKVCache | None = None,
    ) -> BlockCausalDiTOutputs:
        """Evaluate K active buffer frames (e.g., K=3) against the finalized KV-cache."""
        B, K = c_agent.shape
        past_len = kv_cache.seq_len
        ref_len = kv_cache.ref_len

        h0 = self.conditioning.fuse_streams(
            u_sem=u_sem,
            u_ac=u_ac,
            c_agent=c_agent,
            x_agent=x_agent,
            drop_cond_mask=drop_cond_mask,
        )
        c_adaln = self.conditioning.compute_adaln_cond(
            t=t,
            speaker_emb=speaker_emb,
            drop_cond_mask=drop_cond_mask,
        )

        pos_start = past_len - (ref_len - 1 if ref_len > 0 else 0)
        positions = torch.arange(pos_start, pos_start + K, device=h0.device)
        rope = self.rotary_embed.forward_positions(positions)

        attn_mask = build_block_causal_mask(
            q_len=K,
            kv_len=past_len + K,
            chunk_size=self.chunk_size,
            ref_len=ref_len,
            past_len=past_len,
            device=h0.device,
        )
        hidden = self._run_blocks(
            h=h0,
            c_adaln=c_adaln,
            rope=rope,
            attn_mask=attn_mask,
            kv_cache=kv_cache,
            update_cache=commit_to_cache,
            context_kv=context_kv,
        )
        if commit_to_cache:
            kv_cache.advance_length(K, is_ref=False)
        return self._apply_triple_heads(hidden, lang_ids=lang_ids)
