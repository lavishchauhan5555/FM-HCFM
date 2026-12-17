"""Asynchronous frozen Qwen reasoning and a separate atomic context-KV buffer."""

from __future__ import annotations

import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable

import torch

from fd_hcfm.llm_prompts import AUDIO_QWEN_USER_PROMPT, QWEN_SYSTEM_PROMPT
from fd_hcfm.models.block_causal_dit import ContextKVCache


class AtomicContextBuffer:
    """Publish immutable context KV snapshots without touching the audio self-attention cache."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: ContextKVCache | None = None
        self._version = 0

    def swap(
        self,
        cache: ContextKVCache | None,
        expected_version: int | None = None,
    ) -> int | None:
        with self._lock:
            if expected_version is not None and expected_version != self._version:
                return None
            self._cache = cache
            self._version += 1
            return self._version

    def read(self) -> tuple[ContextKVCache | None, int]:
        with self._lock:
            return self._cache, self._version

    def publish(self, cache: ContextKVCache, request_version: int) -> bool:
        """Publish another immutable snapshot for the current request without changing its epoch."""
        with self._lock:
            if request_version != self._version:
                return False
            self._cache = cache
            return True


class AsyncQwenReasoner:
    """Run incremental Qwen decoding off the audio tick and publish answer features."""

    def __init__(
        self,
        model_id: str,
        device: str | torch.device,
        max_new_tokens: int,
        max_context_tokens: int,
        on_context: Callable[
            [torch.Tensor, torch.Tensor, Callable[[], bool], int], None
        ],
        max_prompt_tokens: int = 512,
        on_response_update: Callable[[str], None] | None = None,
        context_update_tokens: int = 1,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if min(max_new_tokens, max_context_tokens, max_prompt_tokens) <= 0:
            raise ValueError("Qwen prompt, generation, and context limits must be positive.")
        if context_update_tokens <= 0:
            raise ValueError("Qwen context_update_tokens must be positive.")
        self.device = torch.device(device)
        if self.device.type == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token is None:
                raise ValueError("Qwen tokenizer needs an EOS token for padding.")
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
        ).to(self.device)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        self.max_new_tokens = max_new_tokens
        self.max_context_tokens = max_context_tokens
        self.max_prompt_tokens = max_prompt_tokens
        self.on_context = on_context
        self.on_response_update = on_response_update
        self.context_update_tokens = context_update_tokens
        self._cuda_stream: torch.cuda.Stream | None = None
        if self.device.type == "cuda":
            lowest_priority, _ = torch.cuda.get_stream_priority_range()
            self._cuda_stream = torch.cuda.Stream(
                device=self.device,
                priority=lowest_priority,
            )
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fd-hcfm-qwen")
        self._lock = threading.Lock()
        self._request_id = 0
        self._cancel_event: threading.Event | None = None
        self._future: Future[str | None] | None = None

    def submit(
        self, prompt: str, context_version: int
    ) -> Future[str | None]:
        if not prompt.strip():
            raise ValueError("Reasoning prompt must not be empty.")
        with self._lock:
            if self._cancel_event is not None:
                self._cancel_event.set()
            if self._future is not None:
                self._future.cancel()
            self._request_id += 1
            request_id = self._request_id
            cancel_event = threading.Event()
            self._cancel_event = cancel_event
            self._future = self._executor.submit(
                self._run_request, request_id, prompt, cancel_event, context_version
            )
            return self._future

    def submit_audio(
        self,
        audio_embeddings: torch.Tensor,
        audio_mask: torch.Tensor,
        context_version: int,
    ) -> Future[str | None]:
        if audio_embeddings.ndim != 3:
            raise ValueError("Audio embeddings must have shape [batch, frames, hidden].")
        if audio_mask.shape != audio_embeddings.shape[:2]:
            raise ValueError("Audio mask must match the embedding batch and frame dimensions.")
        expected_dim = self.model.get_input_embeddings().weight.shape[-1]
        if audio_embeddings.shape[-1] != expected_dim:
            raise ValueError(
                f"Audio adapter output dimension {audio_embeddings.shape[-1]} does not "
                f"match Qwen input embedding dimension {expected_dim}."
            )
        if not audio_mask.to(dtype=torch.bool).any(dim=1).all():
            raise ValueError("Every audio reasoning request must contain valid audio frames.")
        ready_event = None
        if audio_embeddings.device.type == "cuda":
            ready_event = torch.cuda.Event()
            ready_event.record(torch.cuda.current_stream(audio_embeddings.device))
        with self._lock:
            if self._cancel_event is not None:
                self._cancel_event.set()
            if self._future is not None:
                self._future.cancel()
            self._request_id += 1
            request_id = self._request_id
            cancel_event = threading.Event()
            self._cancel_event = cancel_event
            self._future = self._executor.submit(
                self._run_audio_request,
                request_id,
                audio_embeddings.detach(),
                audio_mask.detach(),
                ready_event,
                cancel_event,
                context_version,
            )
            return self._future

    def cancel(self) -> None:
        with self._lock:
            self._request_id += 1
            if self._cancel_event is not None:
                self._cancel_event.set()
            if self._future is not None:
                self._future.cancel()
            self._cancel_event = None

    def close(self) -> None:
        self.cancel()
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _run_request(
        self,
        request_id: int,
        prompt: str,
        cancel_event: threading.Event,
        context_version: int,
    ) -> str | None:
        if self._cuda_stream is None:
            return self._run_request_on_stream(
                request_id, prompt, cancel_event, context_version
            )
        with torch.cuda.device(self.device), torch.cuda.stream(self._cuda_stream):
            return self._run_request_on_stream(
                request_id, prompt, cancel_event, context_version
            )

    def _run_request_on_stream(
        self,
        request_id: int,
        prompt: str,
        cancel_event: threading.Event,
        context_version: int,
    ) -> str | None:
        messages = [
            {"role": "system", "content": QWEN_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        encoded = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
        )
        inputs = {key: value.to(self.device) for key, value in encoded.items()}
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask", torch.ones_like(input_ids))
        prompt_embeddings = self.model.get_input_embeddings()(input_ids)
        position_ids = attention_mask.long().cumsum(dim=-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 0)
        return self._stream_from_embeddings(
            request_id=request_id,
            inputs_embeds=prompt_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cancel_event=cancel_event,
            context_version=context_version,
        )

    def _run_audio_request(
        self,
        request_id: int,
        audio_embeddings: torch.Tensor,
        audio_mask: torch.Tensor,
        ready_event: torch.cuda.Event | None,
        cancel_event: threading.Event,
        context_version: int,
    ) -> str | None:
        if self._cuda_stream is None:
            return self._run_audio_request_on_stream(
                request_id,
                audio_embeddings,
                audio_mask,
                ready_event,
                cancel_event,
                context_version,
            )
        with torch.cuda.device(self.device), torch.cuda.stream(self._cuda_stream):
            return self._run_audio_request_on_stream(
                request_id,
                audio_embeddings,
                audio_mask,
                ready_event,
                cancel_event,
                context_version,
            )

    def _run_audio_request_on_stream(
        self,
        request_id: int,
        audio_embeddings: torch.Tensor,
        audio_mask: torch.Tensor,
        ready_event: torch.cuda.Event | None,
        cancel_event: threading.Event,
        context_version: int,
    ) -> str | None:
        if ready_event is not None:
            if self.device.type == "cuda" and audio_embeddings.device == self.device:
                torch.cuda.current_stream(self.device).wait_event(ready_event)
            else:
                ready_event.synchronize()

        embedding_layer = self.model.get_input_embeddings()
        qwen_dtype = embedding_layer.weight.dtype
        audio_embeddings = audio_embeddings.to(device=self.device, dtype=qwen_dtype)
        audio_mask = audio_mask.to(device=self.device, dtype=torch.bool)
        batch_size = audio_embeddings.shape[0]
        if batch_size != 1:
            raise ValueError("Streaming Qwen reasoning accepts exactly one conversation.")
        lengths = audio_mask.sum(dim=1)
        width = int(lengths.max().item())
        padded_audio = audio_embeddings.new_zeros(
            (batch_size, width, audio_embeddings.shape[-1])
        )
        padded_audio_mask = torch.zeros(
            (batch_size, width), device=self.device, dtype=torch.bool
        )
        for index in range(batch_size):
            valid = audio_embeddings[index, audio_mask[index]]
            padded_audio[index, width - valid.shape[0] :] = valid
            padded_audio_mask[index, width - valid.shape[0] :] = True

        prompt = self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": QWEN_SYSTEM_PROMPT},
                {"role": "user", "content": AUDIO_QWEN_USER_PROMPT},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        encoded_prompt = self.tokenizer(
            [prompt],
            return_tensors="pt",
            truncation=True,
            max_length=self.max_prompt_tokens,
            add_special_tokens=False,
        )
        prompt_ids = encoded_prompt["input_ids"].to(self.device)
        prompt_embeddings = embedding_layer(prompt_ids).expand(batch_size, -1, -1)
        prompt_length = prompt_embeddings.shape[1]
        input_embeddings = torch.cat((prompt_embeddings, padded_audio), dim=1)
        attention_mask = torch.cat(
            (
                torch.ones(
                    (batch_size, prompt_length), device=self.device, dtype=torch.bool
                ),
                padded_audio_mask,
            ),
            dim=1,
        )
        position_ids = attention_mask.long().cumsum(dim=1) - 1
        position_ids.masked_fill_(~attention_mask, 0)
        return self._stream_from_embeddings(
            request_id=request_id,
            inputs_embeds=input_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cancel_event=cancel_event,
            context_version=context_version,
        )

    def _stream_from_embeddings(
        self,
        request_id: int,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        cancel_event: threading.Event,
        context_version: int,
    ) -> str | None:
        """Greedily decode one token at a time and publish each token's hidden state."""

        def is_current() -> bool:
            with self._lock:
                return request_id == self._request_id and not cancel_event.is_set()

        generation_config = getattr(self.model, "generation_config", None)
        eos_ids = getattr(generation_config, "eos_token_id", None)
        if eos_ids is None:
            eos_ids = self.tokenizer.eos_token_id
        if isinstance(eos_ids, int):
            eos_ids = {eos_ids}
        elif eos_ids is None:
            eos_ids = set()
        else:
            eos_ids = set(eos_ids)

        generated_ids: list[torch.Tensor] = []
        response_hidden: list[torch.Tensor] = []
        published_tokens = 0
        response = ""
        last_response_update = ""
        context_length = min(self.max_context_tokens, self.max_new_tokens)

        def publish_context(final: bool = False) -> None:
            nonlocal published_tokens
            available = min(len(response_hidden), context_length)
            pending = available - published_tokens
            if pending <= 0 or not response:
                return
            if not final and pending < self.context_update_tokens:
                return
            chunk = torch.cat(response_hidden[published_tokens:available], dim=1)
            chunk_mask = torch.ones(
                (chunk.shape[0], chunk.shape[1]),
                device=chunk.device,
                dtype=torch.bool,
            )
            self.on_context(
                chunk.detach(),
                chunk_mask,
                is_current,
                context_version,
            )
            published_tokens = available

        with torch.inference_mode():
            output = self.model.base_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask.long(),
                position_ids=position_ids,
                use_cache=True,
                return_dict=True,
            )
            past_key_values = output.past_key_values
            next_logits = self.model.get_output_embeddings()(
                output.last_hidden_state[:, -1, :]
            )

            for step in range(self.max_new_tokens):
                if cancel_event.is_set():
                    return None

                next_id = next_logits.argmax(dim=-1, keepdim=True)
                generated_ids.append(next_id)
                full_attention_mask = torch.cat(
                    (
                        attention_mask.long(),
                        torch.ones(
                            (attention_mask.shape[0], 1),
                            device=attention_mask.device,
                            dtype=torch.long,
                        ),
                    ),
                    dim=1,
                )
                next_position = attention_mask.long().sum(dim=-1, keepdim=True)
                token_output = self.model.base_model(
                    inputs_embeds=self.model.get_input_embeddings()(next_id),
                    attention_mask=full_attention_mask,
                    position_ids=next_position,
                    past_key_values=past_key_values,
                    use_cache=True,
                    return_dict=True,
                )
                past_key_values = token_output.past_key_values
                if len(response_hidden) < context_length:
                    response_hidden.append(token_output.last_hidden_state)

                response = self.tokenizer.decode(
                    torch.cat(generated_ids, dim=1)[0].tolist(),
                    skip_special_tokens=True,
                ).strip()
                is_eos = int(next_id.item()) in eos_ids
                publish_context(final=is_eos or step == self.max_new_tokens - 1)
                if (
                    response
                    and response != last_response_update
                    and self.on_response_update is not None
                ):
                    self.on_response_update(response)
                last_response_update = response

                if is_eos:
                    break

                attention_mask = full_attention_mask
                next_logits = self.model.get_output_embeddings()(
                    token_output.last_hidden_state[:, -1, :]
                )

        if not response:
            return None
        publish_context(final=True)
        return response
