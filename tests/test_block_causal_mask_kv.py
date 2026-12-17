"""Verify exact numerical equivalence between full block-causal forward pass and KV-cached streaming."""

from __future__ import annotations

import torch

from fd_hcfm.config import BackboneConfig, CodecConfig, ModelConfig, SpeakerEncoderConfig
from fd_hcfm.models.block_causal_dit import BlockCausalDiT
from fd_hcfm.models.kv_cache import KVCache, build_block_causal_mask


def test_block_causal_mask_structure() -> None:
    # ref_len = 2, conv_len = 4, chunk_size = 2 => chunks [2,3] and [4,5]
    mask = build_block_causal_mask(q_len=6, kv_len=6, chunk_size=2, ref_len=2, past_len=0)
    # Reference frames 0..1 visible to all
    assert mask[:, :2].all()
    # Conv chunk 0 (rows 2,3) sees ref + chunk 0 (cols 0..3), NOT chunk 1 (cols 4..5)
    assert mask[2:4, :4].all()
    assert not mask[2:4, 4:].any()
    # Conv chunk 1 (rows 4,5) sees everything
    assert mask[4:6, :].all()


def test_kv_cache_matches_full_causal_forward() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(
        d_sem=32,
        d_ac=32,
        chunk_size=1,
        lid_dim=16,
        languages=["en"],
        codec=CodecConfig(backend="mock", latent_dim=32, semantic_codebook_size=64, downsample_factor=160),
        speaker_encoder=SpeakerEncoderConfig(backend="builtin", embedding_dim=32),
        backbone=BackboneConfig(dim=64, depth=2, heads=4, dim_head=16, ff_mult=2, init_from_xvoice=False),
    )
    dit = BlockCausalDiT(cfg=cfg, text_vocab_size=50).eval()
    # Ensure non-zero AdaLN weights so blocks actually compute non-trivial transformations
    with torch.no_grad():
        for b in dit.transformer_blocks:
            b.attn_norm.linear.weight.normal_(std=0.05)
        dit.norm_out.linear.weight.normal_(std=0.05)
        dit.velocity_head.weight.normal_(std=0.05)

    L_ref = 3
    L_conv = 4
    c_ref = torch.randint(0, 64, (1, L_ref))
    r_ref = torch.randn(1, L_ref, 32)
    u_sem = torch.randint(0, 64, (1, L_conv))
    u_ac = torch.randn(1, L_conv, 32)
    c_agent = torch.randint(0, 65, (1, L_conv))
    x_agent = torch.randn(1, L_conv, 32)
    t_conv = torch.rand(1, L_conv)
    spk = torch.randn(1, 32)
    lang_conv = torch.zeros((1, L_conv), dtype=torch.long)

    # Full uncached forward with prepended reference frames
    u_sem_full = torch.cat([torch.full_like(c_ref, dit.conditioning.null_user_sem_id), u_sem], dim=1)
    u_ac_full = torch.cat([torch.zeros_like(r_ref), u_ac], dim=1)
    c_full = torch.cat([c_ref, c_agent], dim=1)
    x_full = torch.cat([r_ref, x_agent], dim=1)
    t_full = torch.cat([torch.ones(1, L_ref), t_conv], dim=1)
    lang_full = torch.zeros((1, L_ref + L_conv), dtype=torch.long)

    with torch.no_grad():
        full_out = dit(
            u_sem=u_sem_full,
            u_ac=u_ac_full,
            c_agent=c_full,
            x_agent=x_full,
            t=t_full,
            speaker_emb=spk,
            lang_ids=lang_full,
            ref_len=L_ref,
        )

        # Streaming KV-cached forward: prefill reference, then step frame-by-frame
        cache = KVCache(num_layers=dit.depth)
        dit.prefill_reference(c_ref=c_ref, r_tilde_ref=r_ref, speaker_emb=spk, kv_cache=cache, batch_size=1)
        step_vels = []
        step_sem = []
        for l in range(L_conv):
            out_l = dit.step_with_cache(
                u_sem=u_sem[:, l : l + 1],
                u_ac=u_ac[:, l : l + 1],
                c_agent=c_agent[:, l : l + 1],
                x_agent=x_agent[:, l : l + 1],
                t=t_conv[:, l : l + 1],
                speaker_emb=spk,
                kv_cache=cache,
                lang_ids=lang_conv[:, l : l + 1],
                commit_to_cache=True,
            )
            step_vels.append(out_l.velocity)
            step_sem.append(out_l.semantic_logits)

        cached_vel = torch.cat(step_vels, dim=1)
        cached_sem = torch.cat(step_sem, dim=1)

    assert torch.allclose(full_out.velocity[:, L_ref:], cached_vel, atol=1e-5)
    assert torch.allclose(full_out.semantic_logits[:, L_ref:], cached_sem, atol=1e-5)
