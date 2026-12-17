"""Inner-Monologue Text & Floor-Control Tokenizer (Stage 4 Head 1) + 30-Language LID."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from fd_hcfm.backbones.x_voice.utils import load_vocab_file
from fd_hcfm.constants import (
    BC_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    SIL_TOKEN,
    SPECIAL_CONTROL_TOKENS,
    UNK_TOKEN,
    XVOICE_LANGUAGES,
    YIELD_TOKEN,
)


class InnerMonologueTokenizer:
    """Extends X-Voice's vocabulary with full-duplex floor-control tokens (<SIL>, <BC>, <YIELD>)."""

    def __init__(
        self,
        vocab_path: str | Path | None = None,
        languages: list[str] | tuple[str, ...] = XVOICE_LANGUAGES,
    ) -> None:
        base_vocab, _ = load_vocab_file(vocab_path)
        self.token_to_id: dict[str, int] = dict(base_vocab)

        # Ensure special floor-control tokens are registered
        for tok in SPECIAL_CONTROL_TOKENS:
            if tok not in self.token_to_id:
                self.token_to_id[tok] = len(self.token_to_id)

        self.id_to_token: dict[int, str] = {idx: tok for tok, idx in self.token_to_id.items()}
        self.languages = list(languages)
        self.lang_to_id: dict[str, int] = {lang: idx for idx, lang in enumerate(self.languages)}
        self.unknown_lang_id: int = len(self.languages)

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @property
    def pad_id(self) -> int:
        return self.token_to_id[PAD_TOKEN]

    @property
    def sil_id(self) -> int:
        return self.token_to_id[SIL_TOKEN]

    @property
    def bc_id(self) -> int:
        return self.token_to_id[BC_TOKEN]

    @property
    def yield_id(self) -> int:
        return self.token_to_id[YIELD_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.token_to_id[BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.token_to_id[EOS_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[UNK_TOKEN]

    def encode_lang(self, lang: str | None) -> int:
        if lang is None:
            return self.unknown_lang_id
        return self.lang_to_id.get(lang.lower(), self.unknown_lang_id)

    def encode_text(self, text: str) -> list[int]:
        """Greedy token lookup matching X-Voice IPA/character tokens with character fallback."""
        if not text:
            return []
        ids: list[int] = []
        # Check space-delimited words/phonemes first, else fallback to character-level
        for idx, ch in enumerate(text):
            if ch in self.token_to_id:
                ids.append(self.token_to_id[ch])
            else:
                ids.append(self.unk_id)
        return ids

    def decode_ids(self, token_ids: list[int] | torch.Tensor) -> list[str]:
        if torch.is_tensor(token_ids):
            token_ids = token_ids.detach().cpu().tolist()
        return [self.id_to_token.get(int(i), UNK_TOKEN) for i in token_ids]

    def align_text_to_frames(
        self,
        text: str,
        num_frames: int,
        text_ahead_frames: int = 1,
        active_ranges: list[list[int]] | None = None,
        control_events: list[dict[str, Any]] | None = None,
        language: str | list[dict[str, str]] = "en",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Align text + floor-control tokens (`<SIL>`, `<BC>`, `<YIELD>`) to 12.5 Hz codec frames.

        Text tokens are shifted `text_ahead_frames` (1-2 frames = 80-160 ms) ahead of the
        corresponding acoustic frames as specified in Section 5.1.
        """
        frame_tokens = torch.full((num_frames,), self.sil_id, dtype=torch.long)

        # Handle code-switching segments if `language` is a list of {"text": ..., "lang": ...}
        if isinstance(language, list):
            tok_ids: list[int] = []
            tok_langs: list[int] = []
            for seg in language:
                seg_ids = self.encode_text(seg.get("text", ""))
                seg_lid = self.encode_lang(seg.get("lang", "en"))
                tok_ids.extend(seg_ids)
                tok_langs.extend([seg_lid] * len(seg_ids))
            default_lid = tok_langs[0] if tok_langs else self.unknown_lang_id
        else:
            tok_ids = self.encode_text(text)
            default_lid = self.encode_lang(language)
            tok_langs = [default_lid] * len(tok_ids)

        frame_langs = torch.full((num_frames,), default_lid, dtype=torch.long)

        if active_ranges is None:
            active_frames = list(range(num_frames))
        else:
            active_frames = []
            for start, end in active_ranges:
                s = max(0, int(start) - text_ahead_frames)
                e = min(num_frames, int(end) - text_ahead_frames)
                active_frames.extend(range(s, e))

        if tok_ids and active_frames:
            n_act = len(active_frames)
            n_tok = len(tok_ids)
            for k, f_idx in enumerate(active_frames):
                t_idx = min(n_tok - 1, int(k * n_tok / n_act))
                shifted_idx = max(0, f_idx - text_ahead_frames) if active_ranges is None else f_idx
                frame_tokens[shifted_idx] = tok_ids[t_idx]
                frame_langs[shifted_idx] = tok_langs[t_idx]

        if control_events:
            for ev in control_events:
                f_idx = int(ev["frame"])
                tok_str = ev["token"]
                if 0 <= f_idx < num_frames and tok_str in self.token_to_id:
                    frame_tokens[f_idx] = self.token_to_id[tok_str]

        return frame_tokens, frame_langs
