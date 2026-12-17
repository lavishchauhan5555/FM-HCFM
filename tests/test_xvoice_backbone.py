"""Verify full X-Voice backbone standalone forward and weight transfer into BlockCausalDiT."""

from __future__ import annotations

from pathlib import Path

import torch

from fd_hcfm.backbones.x_voice import DiT as XVoiceDiT
from fd_hcfm.backbones.x_voice.weight_loader import load_xvoice_backbone_weights, load_xvoice_vocab
from fd_hcfm.config import BackboneConfig, CodecConfig, ModelConfig, SpeakerEncoderConfig
from fd_hcfm.models.block_causal_dit import BlockCausalDiT


def test_xvoice_standalone_dit_forward() -> None:
    vocab_map, vocab_size = load_xvoice_vocab()
    assert vocab_size > 100
    assert "<pad>" in vocab_map

    dit = XVoiceDiT(
        dim=128,
        depth=2,
        heads=4,
        dim_head=32,
        ff_mult=2,
        mel_dim=100,
        text_num_embeds=vocab_size,
        text_dim=64,
        conv_layers=1,
        languages=["en", "zh"],
        text_infill_lang_type="ada",
        time_infill_lang_type="time_concat",
        lang_dim=32,
        lang_dim_in_t=32,
        share_lang_embed=True,
    )
    x = torch.randn(2, 16, 100)
    cond = torch.randn(2, 16, 100)
    text = torch.randint(0, 50, (2, 10))
    time = torch.rand(2)
    out = dit(x=x, cond=cond, text=text, time=time, language_ids=["en", "zh"])
    assert out.shape == (2, 16, 100)


def test_xvoice_weight_transfer_into_block_causal_dit(tmp_path: Path) -> None:
    src_dit = XVoiceDiT(
        dim=128,
        depth=2,
        heads=4,
        dim_head=32,
        ff_mult=2,
        mel_dim=100,
        text_num_embeds=128,
        text_dim=64,
        languages=["en", "zh"],
        text_infill_lang_type="ada",
        time_infill_lang_type="time_concat",
        lang_dim=64,
        lang_dim_in_t=64,
        share_lang_embed=True,
    )
    # Give attn weights non-zero signature so we can verify exact transfer
    with torch.no_grad():
        src_dit.transformer_blocks[0].attn.to_q.weight.fill_(0.1234)
        src_dit.time_embed.time_mlp[0].weight.fill_(0.5678)

    ckpt_path = tmp_path / "xvoice_mock.pt"
    torch.save({"model_state_dict": src_dit.state_dict()}, ckpt_path)

    cfg = ModelConfig(
        d_sem=32,
        d_ac=64,
        lid_dim=64,
        languages=["en", "zh"],
        codec=CodecConfig(backend="mock", latent_dim=64, semantic_codebook_size=128, downsample_factor=160),
        speaker_encoder=SpeakerEncoderConfig(backend="builtin", embedding_dim=64),
        backbone=BackboneConfig(dim=128, depth=2, heads=4, dim_head=32, ff_mult=2, init_from_xvoice=False),
    )
    dst_dit = BlockCausalDiT(cfg=cfg, text_vocab_size=200)
    report = load_xvoice_backbone_weights(dst_dit, ckpt_path=ckpt_path, use_ema=False)

    assert len(report.loaded_keys) > 0
    assert torch.allclose(
        dst_dit.transformer_blocks[0].attn.to_q.weight,
        torch.full_like(dst_dit.transformer_blocks[0].attn.to_q.weight, 0.1234),
    )
    assert torch.allclose(
        dst_dit.conditioning.time_embed.time_mlp[0].weight,
        torch.full_like(dst_dit.conditioning.time_embed.time_mlp[0].weight, 0.5678),
    )
