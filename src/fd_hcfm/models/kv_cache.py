"""Block-Causal Attention Mask (Eq. 20) and Per-Layer KV-Cache for Streaming DiT."""

from __future__ import annotations

import torch


def build_block_causal_mask(
    q_len: int,
    kv_len: int,
    chunk_size: int = 1,
    ref_len: int = 0,
    past_len: int = 0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build boolean attention mask `[q_len, kv_len]` implementing Eq. (20).

    True means attention is ALLOWED (0.0 additive bias); False means BLOCKED (-inf).

    Indices:
      - Key positions `0 .. ref_len - 1` are clean reference frames (negative logical indices),
        always visible to every query frame.
      - Key positions `j >= ref_len` belong to chunk `(j - ref_len) // chunk_size`.
      - Query position `i` (`0 .. q_len - 1`) has global index `l = past_len + i`.
        If `l < ref_len`, it can see all reference frames (`j < ref_len`) if `l` is itself
        during prefill, or `j <= l` within the reference prefix.
        For conversational frames `l >= ref_len`, frame `l` attends to all reference frames
        and all conversational frames `j` with `(j - ref_len) // B_c <= (l - ref_len) // B_c`.
    """
    q_idx = torch.arange(past_len, past_len + q_len, device=device).unsqueeze(1)  # [q_len, 1]
    k_idx = torch.arange(0, kv_len, device=device).unsqueeze(0)  # [1, kv_len]

    # Reference keys are always visible to conversational queries; within ref prefix allow causal/full ref
    is_ref_key = k_idx < ref_len
    is_ref_query = q_idx < ref_len

    # Chunk indices for conversational positions
    q_chunk = torch.div(q_idx - ref_len, chunk_size, rounding_mode="floor")
    k_chunk = torch.div(k_idx - ref_len, chunk_size, rounding_mode="floor")

    conv_allowed = (~is_ref_query) & (is_ref_key | (k_chunk <= q_chunk))
    # Reference frames attend freely among themselves (zero noise/clean speaker prompt)
    ref_allowed = is_ref_query & is_ref_key
    return conv_allowed | ref_allowed


class KVCache:
    """Per-layer Key/Value cache supporting reference prefix & barge-in truncation."""

    def __init__(self, num_layers: int) -> None:
        self.num_layers = num_layers
        self.keys: list[torch.Tensor | None] = [None] * num_layers
        self.values: list[torch.Tensor | None] = [None] * num_layers
        self.ref_len: int = 0
        self.seq_len: int = 0

    def reset(self) -> None:
        self.keys = [None] * self.num_layers
        self.values = [None] * self.num_layers
        self.ref_len = 0
        self.seq_len = 0

    def get_layer(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        k = self.keys[layer_idx]
        v = self.values[layer_idx]
        if k is None or v is None:
            return None
        return k, v

    def append_layer(self, layer_idx: int, new_k: torch.Tensor, new_v: torch.Tensor) -> None:
        if self.keys[layer_idx] is None:
            self.keys[layer_idx] = new_k
            self.values[layer_idx] = new_v
        else:
            self.keys[layer_idx] = torch.cat([self.keys[layer_idx], new_k], dim=2)
            self.values[layer_idx] = torch.cat([self.values[layer_idx], new_v], dim=2)

    def advance_length(self, delta: int, is_ref: bool = False) -> None:
        self.seq_len += delta
        if is_ref:
            self.ref_len += delta

    def truncate_to(self, keep_total_len: int) -> None:
        """Truncate cached history (e.g., discard unplayed frames while preserving spoken history)."""
        keep_total_len = max(keep_total_len, self.ref_len)
        if keep_total_len >= self.seq_len:
            return
        for idx in range(self.num_layers):
            if self.keys[idx] is not None:
                self.keys[idx] = self.keys[idx][:, :, :keep_total_len, :].contiguous()
                self.values[idx] = self.values[idx][:, :, :keep_total_len, :].contiguous()
        self.seq_len = keep_total_len

