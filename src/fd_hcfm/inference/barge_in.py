"""Stage 5.3: Live Barge-In (User Interruption) & Floor-Control Controller."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from fd_hcfm.audio.io import AudioRingBuffer
from fd_hcfm.inference.rolling_buffer import RollingDenoisingBuffer


@dataclass
class BargeInEvent:
    """Diagnostic record emitted when the user interrupts the agent."""

    tick_index: int
    yield_prob: float
    flushed_audio_frames: int
    retained_kv_frames: int


class BargeInController:
    """Monitors Head 1 (<YIELD>/<BC>/<SIL>) predictions to execute 80-160 ms floor surrender."""

    def __init__(
        self,
        yield_token_id: int,
        bc_token_id: int,
        sil_token_id: int,
        yield_threshold: float = 0.45,
        consecutive_frames: int = 1,
    ) -> None:
        self.yield_token_id = yield_token_id
        self.bc_token_id = bc_token_id
        self.sil_token_id = sil_token_id
        self.yield_threshold = yield_threshold
        self.consecutive_frames = consecutive_frames
        self._streak = 0
        self.events: list[BargeInEvent] = []

    def reset(self) -> None:
        self._streak = 0
        self.events.clear()

    @torch.no_grad()
    def inspect_tick(
        self,
        text_logits_cond: torch.Tensor,
        tick_index: int,
        ring_buffer: AudioRingBuffer,
        rolling_buffer: RollingDenoisingBuffer,
        retained_kv_frames: int,
    ) -> tuple[bool, str, BargeInEvent | None]:
        """Inspect Head 1 active-window logits for `<YIELD>` or `<BC>` / `<SIL>`.

        Returns:
            `(triggered_barge_in, mode_label, optional_event)`
        """
        probs = F.softmax(text_logits_cond[0], dim=-1)  # [K, |V_text|]
        # Look across active buffer frames (1-2 frames ahead lookahead)
        max_yield_prob = float(probs[:, self.yield_token_id].max().item())
        max_bc_prob = float(probs[:, self.bc_token_id].max().item())
        mean_sil_prob = float(probs[:, self.sil_token_id].mean().item())

        if max_yield_prob >= self.yield_threshold:
            self._streak += 1
        else:
            self._streak = 0

        if self._streak >= self.consecutive_frames:
            self._streak = 0
            # Section 6.3 Step 3: Flush queued unplayed frames (<= 160 ms) & reset unplayed buffer
            flushed = ring_buffer.flush()
            rolling_buffer.reset()
            event = BargeInEvent(
                tick_index=tick_index,
                yield_prob=max_yield_prob,
                flushed_audio_frames=flushed,
                retained_kv_frames=retained_kv_frames,
            )
            self.events.append(event)
            return True, "<YIELD>", event

        if max_bc_prob > 0.5:
            return False, "<BC>", None
        if mean_sil_prob > 0.5:
            return False, "<SIL>", None
        return False, "<SPEAK>", None
