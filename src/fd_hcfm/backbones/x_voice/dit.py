# Adapted from https://github.com/sunnyxrxrx/X-Voice/blob/main/src/x_voice/model/backbones/dit.py
# Preserves the complete X-Voice DiT backbone, TextEmbedding, and InputEmbedding so
# pretrained X-Voice checkpoints can be loaded and fine-tuned directly.

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from fd_hcfm.backbones.x_voice.modules import (
    AdaLayerNorm_Final,
    ConvNeXtV2Block,
    ConvPositionEmbedding,
    DiTBlock,
    RotaryEmbedding,
    TimestepEmbedding,
    precompute_freqs_cis,
)


class TextEmbedding(nn.Module):
    def __init__(
        self,
        text_num_embeds: int,
        text_dim: int,
        mask_padding: bool = True,
        average_upsampling: bool = False,
        conv_layers: int = 0,
        conv_mult: int = 2,
        num_languages: int | None = None,
        lang_dim: int | None = None,
        text_infill_lang_type: str | None = None,
        share_lang_embed: bool = False,
        lang_embed_obj: nn.Embedding | None = None,
        sft: bool = False,
    ) -> None:
        super().__init__()
        self.text_embed = nn.Embedding(text_num_embeds + 1, text_dim)
        self.text_infill_lang_type = text_infill_lang_type
        self.num_languages = num_languages
        if self.num_languages is not None:
            if share_lang_embed:
                assert lang_embed_obj is not None and (
                    lang_dim is None or lang_dim == lang_embed_obj.embedding_dim
                )
                self.lang_embed = lang_embed_obj
            else:
                if not lang_dim:
                    lang_dim = text_dim
                self.lang_embed = nn.Embedding(num_languages + 1, lang_dim)
                nn.init.normal_(self.lang_embed.weight, std=0.02)

            if self.text_infill_lang_type == "token_concat":
                self.fusion = nn.Linear(text_dim + lang_dim, text_dim)
            elif self.text_infill_lang_type == "ada":
                self.lang_ada_layer = nn.Linear(lang_dim, text_dim * 2)

        self.sft = sft
        self.mask_padding = mask_padding
        self.average_upsampling = average_upsampling
        if conv_layers > 0:
            self.extra_modeling = True
            self.precompute_max_pos = 8192
            self.register_buffer("freqs_cis", precompute_freqs_cis(text_dim, self.precompute_max_pos), persistent=False)
            self.text_blocks = nn.Sequential(
                *[ConvNeXtV2Block(text_dim, text_dim * conv_mult) for _ in range(conv_layers)]
            )
        else:
            self.extra_modeling = False

    def average_upsample_text_by_mask(self, text, text_mask, target_lens):
        batch = text.shape[0]
        text_lens = text_mask.sum(dim=1)
        upsampled_text = torch.zeros_like(text)
        for i in range(batch):
            text_len = int(text_lens[i].item())
            audio_len = int(target_lens[i].item())
            if text_len == 0 or audio_len <= 0:
                continue
            valid_ind = torch.where(text_mask[i])[0]
            valid_data = text[i, valid_ind, :]
            base_repeat = audio_len // text_len
            remainder = audio_len % text_len
            indices = []
            for j in range(text_len):
                repeat_count = base_repeat + (1 if j >= text_len - remainder else 0)
                indices.extend([j] * repeat_count)
            idx_t = torch.tensor(indices[:audio_len], device=text.device, dtype=torch.long)
            upsampled_text[i, :audio_len, :] = valid_data[idx_t]
        return upsampled_text

    def forward(self, text: torch.Tensor, seq_len, drop_text=False, drop_lang=False, language_ids=None):
        text = text + 1
        valid_pos_mask = None
        if torch.is_tensor(seq_len):
            seq_len = seq_len.to(device=text.device, dtype=torch.long)
            max_seq_len = int(seq_len.max().item())
        else:
            max_seq_len = int(seq_len)

        text = text[:, :max_seq_len]
        text = F.pad(text, (0, max_seq_len - text.shape[1]), value=0)
        if torch.is_tensor(seq_len):
            seq_pos = torch.arange(max_seq_len, device=text.device).unsqueeze(0)
            valid_pos_mask = seq_pos < seq_len.unsqueeze(1)
            text = text.masked_fill(~valid_pos_mask, 0)

        text_mask = text == 0 if self.mask_padding else None
        if drop_text:
            text = torch.zeros_like(text)

        text = self.text_embed(text)
        if valid_pos_mask is not None:
            text = text.masked_fill(~valid_pos_mask.unsqueeze(-1), 0.0)

        if self.num_languages is not None and language_ids is not None:
            if language_ids.dim() == 2:
                language_ids = F.pad(
                    language_ids[:, :max_seq_len],
                    (0, max_seq_len - language_ids[:, :max_seq_len].shape[1]),
                    value=self.num_languages,
                )
            else:
                language_ids = language_ids.unsqueeze(1).expand(-1, text.size(1))

            current_lang_ids = language_ids.clone()
            if not self.sft:
                if drop_lang:
                    current_lang_ids = torch.full_like(current_lang_ids, self.num_languages)
                l_emb = self.lang_embed(current_lang_ids)
                if self.text_infill_lang_type == "token_concat":
                    text = self.fusion(torch.cat([text, l_emb], dim=-1))
                elif self.text_infill_lang_type == "ada":
                    scale, shift = self.lang_ada_layer(l_emb).chunk(2, dim=-1)
                    text = text * (1 + scale) + shift
            else:
                no_lang_fusion_mask = current_lang_ids == -1
                safe_lang_ids = current_lang_ids.masked_fill(no_lang_fusion_mask, 0)
                if drop_lang:
                    safe_lang_ids = torch.where(
                        no_lang_fusion_mask,
                        safe_lang_ids,
                        torch.full_like(safe_lang_ids, self.num_languages),
                    )
                l_emb = self.lang_embed(safe_lang_ids)
                if self.text_infill_lang_type == "token_concat":
                    fused = self.fusion(torch.cat([text, l_emb], dim=-1))
                    text = torch.where(no_lang_fusion_mask.unsqueeze(-1), text, fused)
                elif self.text_infill_lang_type == "ada":
                    scale, shift = self.lang_ada_layer(l_emb).chunk(2, dim=-1)
                    fused = text * (1 + scale) + shift
                    text = torch.where(no_lang_fusion_mask.unsqueeze(-1), text, fused)

        if self.extra_modeling:
            freqs = self.freqs_cis[:max_seq_len, :]
            if valid_pos_mask is not None:
                freqs = freqs.unsqueeze(0) * valid_pos_mask.unsqueeze(-1).to(freqs.dtype)
            text = text + freqs
            if self.mask_padding and text_mask is not None:
                text = text.masked_fill(text_mask.unsqueeze(-1).expand(-1, -1, text.size(-1)), 0.0)
                for block in self.text_blocks:
                    text = block(text)
                    text = text.masked_fill(text_mask.unsqueeze(-1).expand(-1, -1, text.size(-1)), 0.0)
            else:
                text = self.text_blocks(text)

        if self.average_upsampling and text_mask is not None:
            target_lens = (
                seq_len.to(device=text.device, dtype=torch.long)
                if torch.is_tensor(seq_len)
                else torch.full((text.shape[0],), int(seq_len), device=text.device, dtype=torch.long)
            )
            text = self.average_upsample_text_by_mask(text, ~text_mask, target_lens)
        return text


class InputEmbedding(nn.Module):
    def __init__(self, mel_dim: int, text_dim: int, out_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(mel_dim * 2 + text_dim, out_dim)
        self.conv_pos_embed = ConvPositionEmbedding(dim=out_dim)

    def forward(self, x, cond, text_embed, drop_audio_cond=False, audio_mask=None):
        if drop_audio_cond:
            cond = torch.zeros_like(cond)
        x = self.proj(torch.cat((x, cond, text_embed), dim=-1))
        return self.conv_pos_embed(x, mask=audio_mask) + x


class DiT(nn.Module):
    """Complete X-Voice DiT backbone."""

    def __init__(
        self,
        *,
        dim: int,
        depth: int = 8,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.1,
        ff_mult: int = 4,
        mel_dim: int = 100,
        text_num_embeds: int = 256,
        text_dim: int | None = None,
        text_mask_padding: bool = True,
        text_embedding_average_upsampling: bool = False,
        qk_norm: str | None = None,
        conv_layers: int = 0,
        pe_attn_head: int | None = None,
        attn_backend: str = "torch",
        attn_mask_enabled: bool = False,
        long_skip_connection: bool = False,
        checkpoint_activations: bool = False,
        languages: list[str] | None = None,
        text_infill_lang_type: str | None = None,
        time_infill_lang_type: str | None = None,
        use_swiglu: bool = False,
        use_rmsnorm: bool = False,
        use_ctc: bool = False,
        lang_dim: int | None = None,
        lang_dim_in_t: int | None = None,
        drop_lang_in_time: bool = False,
        share_lang_embed: bool = False,
        sft: bool = False,
    ) -> None:
        super().__init__()
        self.time_embed = TimestepEmbedding(dim)
        self.languages = languages
        self.drop_lang_in_time = drop_lang_in_time
        self.time_infill_lang_type = time_infill_lang_type
        self.text_infill_lang_type = text_infill_lang_type
        if self.languages is not None:
            self.lang_to_id = {lang: i for i, lang in enumerate(self.languages)}
            self.num_languages = len(self.languages)
            self.lang_dim_in_t = lang_dim_in_t if lang_dim_in_t is not None else dim
            if self.time_infill_lang_type in ["add_only", "time_concat"]:
                self.lang_embed = nn.Embedding(self.num_languages + 1, self.lang_dim_in_t)
                nn.init.normal_(self.lang_embed.weight, std=0.02)
                if self.time_infill_lang_type == "time_concat":
                    self.cond_fusion = nn.Sequential(
                        nn.Linear(dim + self.lang_dim_in_t, dim),
                        nn.SiLU(),
                        nn.Linear(dim, dim),
                    )
                elif self.time_infill_lang_type == "add_only":
                    self.lang_proj = nn.Linear(self.lang_dim_in_t, dim)

        text_embed_num_langs = (
            self.num_languages if (languages and self.text_infill_lang_type in ["token_concat", "ada"]) else None
        )
        if text_dim is None:
            text_dim = mel_dim
        self.text_dim = text_dim
        lang_embed_obj = self.lang_embed if (share_lang_embed and hasattr(self, "lang_embed")) else None
        self.text_embed = TextEmbedding(
            text_num_embeds,
            text_dim,
            mask_padding=text_mask_padding,
            average_upsampling=text_embedding_average_upsampling,
            conv_layers=conv_layers,
            num_languages=text_embed_num_langs,
            lang_dim=lang_dim,
            text_infill_lang_type=text_infill_lang_type,
            share_lang_embed=share_lang_embed,
            lang_embed_obj=lang_embed_obj,
            sft=sft,
        )
        self.input_embed = InputEmbedding(mel_dim, text_dim, dim)
        self.rotary_embed = RotaryEmbedding(dim_head)
        self.dim = dim
        self.depth = depth
        self.transformer_blocks = nn.ModuleList(
            [
                DiTBlock(
                    dim=dim,
                    heads=heads,
                    dim_head=dim_head,
                    ff_mult=ff_mult,
                    dropout=dropout,
                    qk_norm=qk_norm,
                    pe_attn_head=pe_attn_head,
                    attn_backend=attn_backend,
                    attn_mask_enabled=attn_mask_enabled,
                    use_swiglu=use_swiglu,
                    use_rmsnorm=use_rmsnorm,
                )
                for _ in range(depth)
            ]
        )
        self.long_skip_connection = nn.Linear(dim * 2, dim, bias=False) if long_skip_connection else None
        self.norm_out = AdaLayerNorm_Final(dim, use_rmsnorm)
        self.proj_out = nn.Linear(dim, mel_dim)
        self.checkpoint_activations = checkpoint_activations
        self.use_ctc = use_ctc
        if use_ctc:
            self.ctc_head = nn.Linear(dim, text_num_embeds + 1)
        self.initialize_weights()

    def initialize_weights(self) -> None:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)
        for block in self.transformer_blocks:
            nn.init.constant_(block.attn_norm.linear.weight, 0)
            nn.init.constant_(block.attn_norm.linear.bias, 0)
        nn.init.constant_(self.norm_out.linear.weight, 0)
        nn.init.constant_(self.norm_out.linear.bias, 0)
        nn.init.constant_(self.proj_out.weight, 0)
        nn.init.constant_(self.proj_out.bias, 0)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        text: torch.Tensor,
        time: torch.Tensor,
        mask: torch.Tensor | None = None,
        drop_audio_cond: bool = False,
        drop_lang: bool = False,
        drop_text: bool = False,
        infer_mode: bool = False,
        language_ids: list[str] | torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, seq_len = x.shape[0], x.shape[1]
        if time.ndim == 0:
            time = time.repeat(batch)
        t = self.time_embed(time)
        lang_ids_tensor = None
        if self.languages is not None and language_ids is not None:
            if isinstance(language_ids, list):
                lang_ids_tensor = torch.tensor([self.lang_to_id[l] for l in language_ids], dtype=torch.long, device=text.device)
            else:
                lang_ids_tensor = language_ids
            if self.time_infill_lang_type in ["add_only", "time_concat"]:
                g_lang = lang_ids_tensor if lang_ids_tensor.dim() == 1 else lang_ids_tensor[:, -1]
                if drop_lang and self.drop_lang_in_time:
                    g_lang = torch.full_like(g_lang, self.num_languages)
                l_emb = self.lang_embed(g_lang)
                if self.time_infill_lang_type == "add_only":
                    t = t + self.lang_proj(l_emb)
                else:
                    t = self.cond_fusion(torch.cat([t, l_emb], dim=-1))

        t_len = mask.sum(dim=1) if mask is not None else seq_len
        text_embed = self.text_embed(text, seq_len=t_len, drop_text=drop_text, drop_lang=drop_lang, language_ids=lang_ids_tensor)
        x = self.input_embed(x, cond, text_embed, drop_audio_cond=drop_audio_cond, audio_mask=mask)
        rope = self.rotary_embed.forward_from_seq_len(seq_len)
        residual = x
        for block in self.transformer_blocks:
            x = block(x, t, mask=mask, rope=rope, infer_mode=infer_mode)
        if self.long_skip_connection is not None:
            x = self.long_skip_connection(torch.cat((x, residual), dim=-1))
        x = self.norm_out(x, t)
        return self.proj_out(x)
