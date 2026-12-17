# Adapted from https://github.com/sunnyxrxrx/X-Voice/blob/main/src/x_voice/model/utils.py
# Preserves full X-Voice tokenization, IPA normalization, and tensor helpers.

from __future__ import annotations

import importlib.util
import os
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import List

import torch
from torch.nn.utils.rnn import pad_sequence


def seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def exists(v):
    return v is not None


def default(v, d):
    return v if exists(v) else d


def is_package_available(package_name: str) -> bool:
    try:
        return importlib.util.find_spec(package_name) is not None
    except Exception:
        return False


def lens_to_mask(t: torch.Tensor, length: int | None = None) -> torch.Tensor:
    if not exists(length):
        length = int(t.amax().item())
    seq = torch.arange(length, device=t.device)
    return seq[None, :] < t[:, None]


def mask_from_start_end_indices(seq_len: torch.Tensor, start: torch.Tensor, end: torch.Tensor) -> torch.Tensor:
    max_seq_len = int(seq_len.max().item())
    seq = torch.arange(max_seq_len, device=start.device).long()
    start_mask = seq[None, :] >= start[:, None]
    end_mask = seq[None, :] < end[:, None]
    return start_mask & end_mask


def mask_from_frac_lengths(seq_len: torch.Tensor, frac_lengths: torch.Tensor) -> torch.Tensor:
    lengths = (frac_lengths * seq_len).long()
    max_start = seq_len - lengths
    rand = torch.rand_like(frac_lengths)
    start = (max_start * rand).long().clamp(min=0)
    end = start + lengths
    return mask_from_start_end_indices(seq_len, start, end)


def maybe_masked_mean(t: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    if not exists(mask):
        return t.mean(dim=1)
    t = torch.where(mask[:, :, None], t, torch.tensor(0.0, device=t.device, dtype=t.dtype))
    num = t.sum(dim=1)
    den = mask.float().sum(dim=1)
    return num / den.clamp(min=1.0)


def list_str_to_tensor(text: list[str], padding_value: int = -1) -> torch.Tensor:
    list_tensors = [torch.tensor([*bytes(t, "UTF-8")], dtype=torch.long) for t in text]
    return pad_sequence(list_tensors, padding_value=padding_value, batch_first=True)


def list_str_to_idx(
    text: list[str] | list[list[str]],
    vocab_char_map: dict[str, int],
    padding_value: int = -1,
) -> torch.Tensor:
    list_idx_tensors = [
        torch.tensor([vocab_char_map.get(c, 0) for c in t], dtype=torch.long) for t in text
    ]
    return pad_sequence(list_idx_tensors, padding_value=padding_value, batch_first=True)


def get_ipa_id(in_language: str) -> str:
    lang_map = {
        "zh": "cmn",
        "en": "en-us",
        "fr": "fr-fr",
        "pt": "pt-br",
    }
    return lang_map.get(in_language, in_language)


def str_to_list_ipa_v3(phonemized: str) -> List[str]:
    fields: List[str] = []
    words = phonemized.split(" ")
    for i, word in enumerate(words):
        if not word:
            continue
        processed_tokens = []
        for token in word.split("|"):
            if not token:
                continue
            match = re.match(r"^([^0-9]+)([0-9]+)$", token)
            if match:
                processed_tokens.append(match.group(1))
                processed_tokens.append(match.group(2))
            else:
                processed_tokens.append(token)
        fields.extend(processed_tokens)
        if i < len(words) - 1:
            fields.append(" ")
    return fields


TOKEN_EXTRACTOR = re.compile(r"([a-zA-Z\u00C0-\u02AF]+)|(.)")
IPA_NORMALIZATION_MAP = {
    "eɪɛ": "eɪ|ɛ",
    "zeɪɛ": "z|eɪ|ɛ",
    "teɪɛ": "t|eɪ|ɛ",
    "əeɪ": "ə|eɪ",
    "aɪɛ": "aɪ|ɛ",
    "taɪ": "t|aɪ",
    "jap": "ja|p",
    "jud": "ju|d",
    "jaɛ": "ja|ɛ",
    "ʃja": "ʃ|ja",
    "jat": "ja|t",
    "ɑja": "ɑ|ja",
    "əlɹ": "əl|ɹ",
    "əlf": "əl|f",
    "oʊw": "oʊ|w",
    "daʊ": "d|aʊ",
    "meɪ": "m|eɪ",
    "taʊ": "t|aʊ",
    "daɪ": "d|aɪ",
}
GARBAGE_CHARS = r"[&ㄜでかすπ%@]"


def str_to_list_ipa_v6(phonemized: str) -> List[str]:
    fields: List[str] = []
    text = re.sub(GARBAGE_CHARS, "", phonemized)
    for key in sorted(IPA_NORMALIZATION_MAP.keys(), key=len, reverse=True):
        text = text.replace(key, IPA_NORMALIZATION_MAP[key])
    words = text.split(" ")
    for i, word in enumerate(words):
        if not word:
            continue
        for token in word.split("|"):
            if not token:
                continue
            for m in TOKEN_EXTRACTOR.finditer(token):
                text_chunk = m.group(1)
                symbol_chunk = m.group(2)
                if text_chunk:
                    fields.append(text_chunk)
                elif symbol_chunk:
                    fields.append(symbol_chunk)
        if i < len(words) - 1:
            fields.append(" ")
    return fields


def str_to_list_ipa_all(ipa_string: str, tokenizer: str, language_id=None) -> List[str]:
    if tokenizer == "ipa_v3":
        return str_to_list_ipa_v3(ipa_string)
    if tokenizer == "ipa_v6":
        return str_to_list_ipa_v6(ipa_string)
    raise ValueError(f"Unsupported IPA tokenizer version: {tokenizer}")


def list_str_to_idx_ipa(
    text: list[str],
    vocab_char_map: dict[str, int],
    tokenizer: str,
    padding_value: int = -1,
    language_ids: list[str] | None = None,
) -> torch.Tensor:
    unk_idx = vocab_char_map.get("<pad>", 0)
    if language_ids is None:
        language_ids = ["en"] * len(text)
    assert len(text) == len(language_ids), "text and language_ids must have the same length"
    batch_indices = []
    for i, ipa_string in enumerate(text):
        fields = str_to_list_ipa_all(ipa_string, tokenizer, language_ids[i])
        indices = []
        for token in fields:
            idx = vocab_char_map.get(token, unk_idx)
            if idx == unk_idx and token != "…":
                indices.extend(vocab_char_map.get(t, unk_idx) for t in token)
            else:
                indices.append(idx)
        batch_indices.append(torch.tensor(indices, dtype=torch.long))
    return pad_sequence(batch_indices, batch_first=True, padding_value=padding_value)


def get_bundled_vocab_path() -> Path:
    return Path(__file__).parent / "vocab.txt"


def load_vocab_file(vocab_path: str | Path | None = None) -> tuple[dict[str, int], int]:
    path = Path(vocab_path) if vocab_path is not None else get_bundled_vocab_path()
    vocab_char_map: dict[str, int] = {}
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            vocab_char_map[line.rstrip("\r\n")] = i
    return vocab_char_map, len(vocab_char_map)


def convert_char_to_pinyin(text_list: list[str], polyphone: bool = True) -> list[list[str]]:
    import jieba
    from pypinyin import Style, lazy_pinyin

    if jieba.dt.initialized is False:
        jieba.default_logger.setLevel(50)
        jieba.initialize()

    final_text_list = []
    custom_trans = str.maketrans({";": ",", "“": '"', "”": '"', "‘": "'", "’": "'"})

    def is_chinese(c: str) -> bool:
        return "\u3100" <= c <= "\u9fff"

    for text in text_list:
        char_list = []
        text = text.translate(custom_trans)
        for seg in jieba.cut(text):
            seg_byte_len = len(bytes(seg, "UTF-8"))
            if seg_byte_len == len(seg):
                if char_list and seg_byte_len > 1 and char_list[-1] not in " :'\"":
                    char_list.append(" ")
                char_list.extend(seg)
            elif polyphone and seg_byte_len == 3 * len(seg):
                seg_ = lazy_pinyin(seg, style=Style.TONE3, tone_sandhi=True)
                for i, c in enumerate(seg):
                    if is_chinese(c):
                        char_list.append(" ")
                    char_list.append(seg_[i])
            else:
                for c in seg:
                    if ord(c) < 256:
                        char_list.extend(c)
                    elif is_chinese(c):
                        char_list.append(" ")
                        char_list.extend(lazy_pinyin(c, style=Style.TONE3, tone_sandhi=True))
                    else:
                        char_list.append(c)
        final_text_list.append(char_list)
    return final_text_list


def repetition_found(text: str, length: int = 2, tolerance: int = 10) -> bool:
    pattern_count: dict[str, int] = defaultdict(int)
    for i in range(len(text) - length + 1):
        pattern = text[i : i + length]
        pattern_count[pattern] += 1
    return any(count > tolerance for count in pattern_count.values())
