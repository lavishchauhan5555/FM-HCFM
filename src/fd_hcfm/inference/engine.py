"""Stage 5 End-to-End 80 ms Streaming Full-Duplex Inference Engine."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import torch

from fd_hcfm.audio.aec import AdaptiveEchoCanceller
from fd_hcfm.audio.io import AudioRingBuffer, chunk_waveform
from fd_hcfm.config import InferenceConfig
from fd_hcfm.data.tokenizer import InnerMonologueTokenizer
from fd_hcfm.inference.barge_in import BargeInController, BargeInEvent
from fd_hcfm.inference.llm_reasoner import AsyncQwenReasoner, AtomicContextBuffer
from fd_hcfm.inference.rolling_buffer import RollingDenoisingBuffer
from fd_hcfm.models.block_causal_dit import ContextKVCache
from fd_hcfm.models.fd_hcfm import FDHCFMModel
from fd_hcfm.models.kv_cache import KVCache


@dataclass
class StreamingTickResult:
    """Outputs of a single 80 ms full-duplex streaming tick."""

    tick_index: int
    audio_out: torch.Tensor       # [1, 1920] 24 kHz agent audio (zeroed on <YIELD> flush)
    text_token: str               # Head 1 predicted token (<SIL>, <BC>, <YIELD>, or linguistic token)
    mode: str                     # "<SPEAK>" | "<SIL>" | "<BC>" | "<YIELD>"
    barge_in_event: BargeInEvent | None
    latency_ms: float


class FullDuplexStreamingEngine:
    """Real-time 80 ms clock-tick streaming engine for FD-HCFM."""

    def __init__(
        self,
        model: FDHCFMModel,
        tokenizer: InnerMonologueTokenizer,
        infer_cfg: InferenceConfig | None = None,
        device: str | torch.device | None = None,
        on_reasoning_update: Callable[[str], None] | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.icfg = infer_cfg or InferenceConfig()
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model.to(self.device)
        self.model.eval()

        self.aec = (
            AdaptiveEchoCanceller(
                filter_length=self.icfg.aec_filter_length,
                step_size=self.icfg.aec_mu,
            )
            if self.icfg.enable_aec
            else None
        )
        self.ring_buffer = AudioRingBuffer(max_frames=self.icfg.ring_buffer_max_frames)
        self.rolling_buffer = RollingDenoisingBuffer(
            window_size=self.icfg.window_size,
            latent_dim=self.model.codec.latent_dim,
            mask_token_id=self.model.dit.semantic_vocab_size,
            device=self.device,
            dtype=torch.float32,
        )
        self.barge_in = BargeInController(
            yield_token_id=self.tokenizer.yield_id,
            bc_token_id=self.tokenizer.bc_id,
            sil_token_id=self.tokenizer.sil_id,
            yield_threshold=self.icfg.barge_in_yield_threshold,
            consecutive_frames=self.icfg.barge_in_consecutive_frames,
        )

        self.context_buffer = AtomicContextBuffer()
        self.reasoner: AsyncQwenReasoner | None = None
        self._user_sem_history: list[torch.Tensor] = []
        self._user_ac_history: list[torch.Tensor] = []
        if self.icfg.llm_audio_history_frames <= 0:
            raise ValueError("llm_audio_history_frames must be positive.")
        if self.icfg.llm_enabled:
            llm_device = self.icfg.llm_device or "cpu"
            self.reasoner = AsyncQwenReasoner(
                model_id=self.icfg.llm_model_id,
                device=llm_device,
                max_new_tokens=self.icfg.llm_max_new_tokens,
                max_context_tokens=self.icfg.llm_max_context_tokens,
                on_context=self._publish_llm_context,
                max_prompt_tokens=self.icfg.llm_max_prompt_tokens,
                on_response_update=on_reasoning_update,
                context_update_tokens=self.icfg.llm_context_update_tokens,
            )
            hidden_size = getattr(self.reasoner.model.config, "hidden_size", None)
            embedding_size = self.reasoner.model.get_input_embeddings().weight.shape[-1]
            if (
                hidden_size != self.model.cfg.llm_context_dim
                or embedding_size != self.model.cfg.llm_context_dim
            ):
                self.reasoner.close()
                raise ValueError(
                    f"Qwen hidden/input embedding sizes ({hidden_size}/{embedding_size}) do not match "
                    f"model.llm_context_dim={self.model.cfg.llm_context_dim}."
                )

        self.kv_cache = KVCache(num_layers=self.model.dit.depth)
        self.uncond_user_sem_id = self.model.dit.conditioning.null_user_sem_id
        self.speaker_emb: torch.Tensor | None = None
        self.tick_index = 0
        self._last_agent_frame = torch.zeros(
            (1, self.model.codec.downsample_factor), dtype=torch.float32
        )

    def _publish_llm_context(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        is_current: Callable[[], bool],
        context_version: int,
    ) -> None:
        if not is_current():
            return
        context_mask = context_mask.expand(2, -1).clone()
        context_mask[1].zero_()
        chunk_cache = self.model.dit.prepare_context_kv(
            context,
            context_mask=context_mask,
            batch_size=2,
        )
        previous, current_version = self.context_buffer.read()
        if current_version != context_version or not is_current():
            return
        cache = chunk_cache
        if previous is not None:
            if len(previous.layers) != len(chunk_cache.layers):
                raise RuntimeError("Incremental Qwen context cache depth changed.")
            layers = tuple(
                (
                    torch.cat((old_key, new_key), dim=2),
                    torch.cat((old_value, new_value), dim=2),
                )
                for (old_key, old_value), (new_key, new_value) in zip(
                    previous.layers, chunk_cache.layers
                )
            )
            if previous.mask is None or chunk_cache.mask is None:
                context_mask = None
            else:
                context_mask = torch.cat((previous.mask, chunk_cache.mask), dim=1)
            cache = ContextKVCache(layers=layers, mask=context_mask)
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        if is_current():
            self.context_buffer.publish(cache, request_version=context_version)

    def request_reasoning(self, prompt: str):
        """Queue a reasoning request from an external transcript/intent detector."""
        if self.reasoner is None:
            raise RuntimeError(
                "Reasoning is disabled; set inference.llm_enabled=true to enable Qwen."
            )
        context_version = self.context_buffer.swap(None)
        if context_version is None:
            raise RuntimeError("Failed to clear the LLM context buffer before submission.")
        return self.reasoner.submit(prompt, context_version=context_version)

    @torch.no_grad()
    def request_reasoning_from_latents(
        self,
        user_semantic: torch.Tensor,
        user_acoustic: torch.Tensor,
        audio_mask: torch.Tensor | None = None,
    ):
        """Queue Qwen reasoning directly from Mimi latents, without an ASR transcript."""
        if self.reasoner is None:
            raise RuntimeError(
                "Reasoning is disabled; set inference.llm_enabled=true to enable Qwen."
            )
        if user_semantic.ndim != 2 or user_acoustic.ndim != 3:
            raise ValueError(
                "User latents must have shapes [1, frames] and [1, frames, latent_dim]."
            )
        if (
            user_semantic.shape[0] != 1
            or user_acoustic.shape[:2] != user_semantic.shape
            or user_acoustic.shape[-1] != self.model.codec.latent_dim
        ):
            raise ValueError(
                "Streaming reasoning expects one batch with matching semantic/acoustic "
                f"frames and acoustic width {self.model.codec.latent_dim}."
            )
        user_semantic = user_semantic.to(self.device)
        user_acoustic = user_acoustic.to(self.device)
        if audio_mask is None:
            audio_mask = torch.ones_like(user_semantic, dtype=torch.bool)
        elif audio_mask.shape != user_semantic.shape:
            raise ValueError("Audio mask must match the semantic latent shape.")
        semantic_embeddings = self.model.codec.lookup_semantic(user_semantic)
        audio_features = torch.cat((semantic_embeddings, user_acoustic), dim=-1)
        audio_embeddings, output_mask = self.model.dit.audio_to_qwen(
            audio_features,
            audio_mask.to(self.device, dtype=torch.bool),
        )
        context_version = self.context_buffer.swap(None)
        if context_version is None:
            raise RuntimeError("Failed to clear the LLM context buffer before submission.")
        return self.reasoner.submit_audio(
            audio_embeddings,
            output_mask,
            context_version=context_version,
        )

    def request_reasoning_from_recent_audio(self):
        """Reason asynchronously over buffered mic latents since the previous request."""
        if not self._user_sem_history or not self._user_ac_history:
            raise RuntimeError("No user audio latents are buffered for Qwen reasoning.")
        user_semantic = torch.cat(self._user_sem_history, dim=1)
        user_acoustic = torch.cat(self._user_ac_history, dim=1)
        future = self.request_reasoning_from_latents(user_semantic, user_acoustic)
        self._user_sem_history.clear()
        self._user_ac_history.clear()
        return future

    def cancel_reasoning(self) -> None:
        """Cancel pending reasoning and remove its context from subsequent DiT ticks."""
        if self.reasoner is not None:
            self.reasoner.cancel()
        self.context_buffer.swap(None)

    def close(self) -> None:
        if self.reasoner is not None:
            self.reasoner.close()

    @torch.no_grad()
    def set_reference_speaker(self, ref_wav: torch.Tensor, sample_rate: int = 24_000) -> int:
        """Encode target speaker prompt `y_ref` and prefill KV-cache at negative indices."""
        self.cancel_reasoning()
        if ref_wav.ndim == 1:
            ref_wav = ref_wav.unsqueeze(0).unsqueeze(0)
        elif ref_wav.ndim == 2:
            ref_wav = ref_wav.unsqueeze(1)

        c_ref, r_tilde_ref = self.model.extract_stream_latents(ref_wav.to(self.device))
        self.speaker_emb = self.model.speaker_encoder(ref_wav.to(self.device), sample_rate=sample_rate)

        self.kv_cache.reset()
        self.rolling_buffer.reset()
        self.barge_in.reset()
        self.ring_buffer.flush()
        if self.aec is not None:
            self.aec.reset()
        self.tick_index = 0
        self._last_agent_frame.zero_()
        self._user_sem_history.clear()
        self._user_ac_history.clear()

        c_ref_cfg = torch.cat(
            [
                c_ref,
                torch.full_like(c_ref, self.uncond_user_sem_id),
            ],
            dim=0,
        )
        r_ref_cfg = torch.cat([r_tilde_ref, torch.zeros_like(r_tilde_ref)], dim=0)
        speaker_cfg = torch.cat([self.speaker_emb, torch.zeros_like(self.speaker_emb)], dim=0)
        self.model.dit.prefill_reference(
            c_ref=c_ref_cfg,
            r_tilde_ref=r_ref_cfg,
            speaker_emb=speaker_cfg,
            kv_cache=self.kv_cache,
            batch_size=2,
        )
        return int(c_ref.shape[1])

    @torch.no_grad()
    def step_tick(
        self,
        mic_frame: torch.Tensor,
        language: str = "en",
    ) -> StreamingTickResult:
        """Execute one 80 ms full-duplex streaming tick (Section 6.2)."""
        t_start = time.perf_counter()
        if self.speaker_emb is None:
            self.speaker_emb = torch.zeros(
                (1, self.model.cfg.speaker_encoder.embedding_dim),
                device=self.device,
                dtype=torch.float32,
            )

        # 1. Acoustic Echo Cancellation + Causal Mimi Encode + ZCA Whitening
        if mic_frame.ndim == 1:
            mic_frame = mic_frame.unsqueeze(0)
        clean_mic = (
            self.aec.process_frame(mic_frame, self._last_agent_frame)
            if self.aec is not None
            else mic_frame
        )
        u_sem, u_ac = self.model.extract_stream_latents(clean_mic.to(self.device))
        if self.reasoner is not None:
            self._user_sem_history.append(u_sem[:, -1:].detach())
            self._user_ac_history.append(u_ac[:, -1:, :].detach())
            if len(self._user_sem_history) > self.icfg.llm_audio_history_frames:
                self._user_sem_history.pop(0)
                self._user_ac_history.pop(0)
        self.rolling_buffer.append_frame(u_sem[:, -1], u_ac[:, -1, :])

        # 2. Single batched DiT pass for conditional and unconditional CFG branches
        K = self.rolling_buffer.K
        u_sem_2 = self.rolling_buffer.u_sem_buf.expand(2, K)
        u_ac_2 = self.rolling_buffer.u_ac_buf.expand(2, K, -1)
        c_2 = self.rolling_buffer.c_buf.expand(2, K)
        x_2 = self.rolling_buffer.x_buf.expand(2, K, -1)
        t_2 = self.rolling_buffer.t_buf.expand(2, K)
        spk_2 = self.speaker_emb.expand(2, -1)
        drop_mask = torch.tensor([False, True], device=self.device, dtype=torch.bool)
        lid = self.tokenizer.encode_lang(language)
        lang_ids_2 = torch.full((2, K), lid, device=self.device, dtype=torch.long)
        context_kv, _ = self.context_buffer.read()

        out = self.model.dit.step_with_cache(
            u_sem=u_sem_2,
            u_ac=u_ac_2,
            c_agent=c_2,
            x_agent=x_2,
            t=t_2,
            speaker_emb=spk_2,
            kv_cache=self.kv_cache,
            lang_ids=lang_ids_2,
            drop_cond_mask=drop_mask,
            commit_to_cache=False,
            context_kv=context_kv,
        )

        # Dual-Scale CFG (Eqs. 27-28)
        sem_cfg, vel_cfg = self.rolling_buffer.apply_dual_scale_cfg(
            sem_logits_cond=out.semantic_logits[0:1],
            sem_logits_uncond=out.semantic_logits[1:2],
            vel_cond=out.velocity[0:1],
            vel_uncond=out.velocity[1:2],
            w_sem=self.icfg.w_sem,
            w_ac=self.icfg.w_ac,
        )
        text_cond = out.text_logits[0:1]

        # 3. Check Barge-In (<YIELD>) before emitting audio
        triggered, mode, barge_event = self.barge_in.inspect_tick(
            text_logits_cond=text_cond,
            tick_index=self.tick_index,
            ring_buffer=self.ring_buffer,
            rolling_buffer=self.rolling_buffer,
            retained_kv_frames=self.kv_cache.seq_len,
        )

        if triggered:
            self.cancel_reasoning()
            frame_wav = torch.zeros((1, self.model.codec.downsample_factor), dtype=torch.float32)
            pred_tok = "<YIELD>"
            # Preserve interrupting user audio observation after resetting unplayed agent buffer
            self.rolling_buffer.append_frame(u_sem[:, -1], u_ac[:, -1, :])
            if self.icfg.commit_clean_kv:
                u_sem_commit = torch.cat(
                    [
                        u_sem[:, -1:],
                        torch.full_like(u_sem[:, -1:], self.uncond_user_sem_id),
                    ],
                    dim=0,
                )
                u_ac_commit = torch.cat(
                    [u_ac[:, -1:], torch.zeros_like(u_ac[:, -1:])], dim=0
                )
                silent_latents = self.model.codec.encode_factorized(frame_wav.to(self.device))
                silent_r_tilde = self.model.zca.whiten(silent_latents.r_ac)
                self.model.dit.step_with_cache(
                    u_sem=u_sem_commit,
                    u_ac=u_ac_commit,
                    c_agent=silent_latents.c_sem[:, -1:].expand(2, -1),
                    x_agent=silent_r_tilde[:, -1:, :].expand(2, -1, -1),
                    t=torch.ones((2, 1), device=self.device, dtype=torch.float32),
                    speaker_emb=self.speaker_emb.expand(2, -1),
                    kv_cache=self.kv_cache,
                    lang_ids=torch.full((2, 1), lid, device=self.device, dtype=torch.long),
                    drop_cond_mask=drop_mask,
                    commit_to_cache=True,
                )
        else:
            emitted = self.rolling_buffer.step_and_pop(
                sem_logits_cfg=sem_cfg,
                vel_cfg=vel_cfg,
                text_logits_cond=text_cond,
                tau_temp=self.icfg.tau_temp,
            )
            if emitted is None:
                frame_wav = torch.zeros((1, self.model.codec.downsample_factor), dtype=torch.float32)
                pred_tok = "<SIL>"
                mode = "<SIL>"
            else:
                pred_tok = self.tokenizer.decode_ids([emitted.text_token_id])[0]
                r_hat = self.model.zca.unwhiten(emitted.r_tilde.unsqueeze(0).unsqueeze(0))
                wav_chunk = self.model.codec.decode_from_components(
                    emitted.c_sem.unsqueeze(0), r_hat
                ).squeeze(1)
                self.ring_buffer.push(wav_chunk.cpu())
                popped = self.ring_buffer.pop_all()
                frame_wav = popped[-1] if popped else wav_chunk.cpu()

                if self.icfg.commit_clean_kv:
                    u_sem_commit = torch.cat(
                        [
                            emitted.u_sem.unsqueeze(0),
                            torch.full(
                                (1, 1),
                                self.uncond_user_sem_id,
                                device=self.device,
                                dtype=torch.long,
                            ),
                        ],
                        dim=0,
                    )
                    u_ac_cond = emitted.u_ac.unsqueeze(0).unsqueeze(0)
                    self.model.dit.step_with_cache(
                        u_sem=u_sem_commit,
                        u_ac=torch.cat([u_ac_cond, torch.zeros_like(u_ac_cond)], dim=0),
                        c_agent=emitted.c_sem.unsqueeze(0).expand(2, -1),
                        x_agent=emitted.r_tilde.unsqueeze(0).unsqueeze(0).expand(2, -1, -1),
                        t=torch.ones((2, 1), device=self.device, dtype=torch.float32),
                        speaker_emb=self.speaker_emb.expand(2, -1),
                        kv_cache=self.kv_cache,
                        lang_ids=torch.full((2, 1), lid, device=self.device, dtype=torch.long),
                        drop_cond_mask=drop_mask,
                        commit_to_cache=True,
                    )

        self._last_agent_frame = frame_wav.detach().cpu()
        latency_ms = (time.perf_counter() - t_start) * 1000.0
        result = StreamingTickResult(
            tick_index=self.tick_index,
            audio_out=frame_wav,
            text_token=pred_tok,
            mode=mode,
            barge_in_event=barge_event,
            latency_ms=latency_ms,
        )
        self.tick_index += 1
        return result

    @torch.no_grad()
    def process_conversation(
        self,
        user_wav: torch.Tensor,
        ref_wav: torch.Tensor,
        language: str = "en",
        reasoning_prompt: str | None = None,
    ) -> tuple[torch.Tensor, list[dict[str, Any]]]:
        """Simulate full-duplex 80 ms streaming over a complete user audio tensor."""
        self.set_reference_speaker(ref_wav, sample_rate=self.model.codec.sample_rate)
        if reasoning_prompt is not None:
            self.request_reasoning(reasoning_prompt)
        frames = chunk_waveform(user_wav, frame_size=self.model.codec.downsample_factor)

        out_chunks: list[torch.Tensor] = []
        logs: list[dict[str, Any]] = []

        with self.model.codec.streaming(batch_size=1):
            for mic_frame in frames:
                res = self.step_tick(mic_frame, language=language)
                out_chunks.append(res.audio_out)
                logs.append(
                    {
                        "tick": res.tick_index,
                        "token": res.text_token,
                        "mode": res.mode,
                        "barge_in": res.barge_in_event is not None,
                        "latency_ms": round(res.latency_ms, 2),
                    }
                )

        agent_wav = torch.cat(out_chunks, dim=-1) if out_chunks else torch.zeros((1, 0))
        return agent_wav, logs
