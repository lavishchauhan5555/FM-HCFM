"""Frozen Qwen response generation and context encoding for training batches."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from fd_hcfm.llm_prompts import AUDIO_QWEN_USER_PROMPT, QWEN_SYSTEM_PROMPT


class FrozenQwenContextEncoder:
    """Generate a response for each prompt and encode it as frozen Qwen hidden states."""

    def __init__(
        self,
        model_id: str,
        device: str | torch.device,
        context_dim: int,
        max_prompt_tokens: int,
        max_new_tokens: int,
        max_context_tokens: int,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = torch.device(device)
        if self.device.type == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token is None:
                raise ValueError("Qwen tokenizer needs an EOS token to pad training prompts.")
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
        ).to(self.device)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        hidden_size = getattr(self.model.config, "hidden_size", None)
        if hidden_size != context_dim:
            raise ValueError(
                f"Qwen hidden size {hidden_size} does not match model.llm_context_dim={context_dim}."
            )
        self.max_prompt_tokens = max_prompt_tokens
        self.max_new_tokens = max_new_tokens
        self.max_context_tokens = max_context_tokens

    def encode_prompts(
        self,
        prompts: list[str],
        output_device: str | torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not prompts:
            raise ValueError("At least one LLM prompt is required for a training batch.")
        for index, prompt in enumerate(prompts):
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"Training sample {index} has an empty llm_prompt.")

        messages = [
            [
                {"role": "system", "content": "Answer the user clearly and concisely."},
                {"role": "user", "content": prompt},
            ]
            for prompt in prompts
        ]
        chat_prompts = [
            self.tokenizer.apply_chat_template(
                message,
                tokenize=False,
                add_generation_prompt=True,
            )
            for message in messages
        ]
        encoded_prompts = self.tokenizer(
            chat_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_prompt_tokens,
            add_special_tokens=False,
        )
        encoded_prompts = {
            key: value.to(self.device) for key, value in encoded_prompts.items()
        }
        prompt_width = encoded_prompts["input_ids"].shape[1]
        with torch.no_grad():
            generated = self.model.generate(
                **encoded_prompts,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        response_texts = [
            self.tokenizer.decode(
                generated[index, prompt_width:],
                skip_special_tokens=True,
            ).strip()
            for index in range(len(prompts))
        ]
        for index, response in enumerate(response_texts):
            if not response:
                raise RuntimeError(
                    f"Qwen generated an empty response for training sample {index}."
                )

        encoded_responses = self.tokenizer(
            response_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_context_tokens,
        )
        encoded_responses = {
            key: value.to(self.device) for key, value in encoded_responses.items()
        }
        with torch.no_grad():
            output = self.model.base_model(**encoded_responses, use_cache=False)

        target_device = torch.device(output_device)
        return (
            output.last_hidden_state.detach().to(target_device),
            encoded_responses["attention_mask"].detach().to(target_device).bool(),
        )


class FrozenQwenAudioBridge:
    """Train an audio-to-Qwen adapter against Qwen answers to user transcripts."""

    def __init__(
        self,
        model_id: str,
        device: str | torch.device,
        context_dim: int,
        max_prompt_tokens: int,
        max_new_tokens: int,
        max_context_tokens: int,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = torch.device(device)
        if self.device.type == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token is None:
                raise ValueError("Qwen tokenizer needs an EOS token for batching.")
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
        ).to(self.device)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        hidden_size = getattr(self.model.config, "hidden_size", None)
        embedding_dim = self.model.get_input_embeddings().weight.shape[-1]
        if hidden_size != context_dim or embedding_dim != context_dim:
            raise ValueError(
                f"Qwen hidden/input embedding sizes ({hidden_size}/{embedding_dim}) "
                f"must both match model.llm_context_dim={context_dim}."
            )
        self.max_prompt_tokens = max_prompt_tokens
        self.max_new_tokens = max_new_tokens
        self.max_context_tokens = max_context_tokens

    def _render_chat(self, user_text: str) -> str:
        return self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": QWEN_SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )

    def _generate_transcript_answers(self, transcripts: list[str]) -> list[list[int]]:
        if not transcripts:
            raise ValueError("At least one user transcript is required for Stage 2.")
        for index, transcript in enumerate(transcripts):
            if not isinstance(transcript, str) or not transcript.strip():
                raise ValueError(
                    f"Training sample {index} has an empty user transcript in llm_prompt."
                )
        prompts = [
            self._render_chat(transcript.strip())
            for transcript in transcripts
        ]
        encoded = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_prompt_tokens,
            add_special_tokens=False,
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.no_grad():
            generated = self.model.generate(
                **encoded,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        prompt_width = encoded["input_ids"].shape[1]
        eos_id = self.tokenizer.eos_token_id
        answers: list[list[int]] = []
        for index, row in enumerate(generated[:, prompt_width:]):
            answer = row.tolist()
            if eos_id is not None and eos_id in answer:
                answer = answer[: answer.index(eos_id) + 1]
            answer = answer[: self.max_context_tokens]
            if not answer:
                raise RuntimeError(
                    f"Qwen generated an empty teacher answer for sample {index}."
                )
            answers.append(answer)
        return answers

    def _audio_prompt_embeddings(self, batch_size: int) -> torch.Tensor:
        prompt = self._render_chat(AUDIO_QWEN_USER_PROMPT)
        encoded = self.tokenizer(
            [prompt],
            return_tensors="pt",
            truncation=True,
            max_length=self.max_prompt_tokens,
            add_special_tokens=False,
        )
        input_ids = encoded["input_ids"].to(self.device)
        embedding_layer = self.model.get_input_embeddings()
        return embedding_layer(input_ids).expand(batch_size, -1, -1)

    @staticmethod
    def _left_pad_audio(
        audio_embeddings: torch.Tensor,
        audio_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, _, hidden_dim = audio_embeddings.shape
        lengths = audio_mask.sum(dim=1)
        if not lengths.gt(0).all():
            raise ValueError("Every audio adapter output must contain a valid frame.")
        width = int(lengths.max().item())
        padded = audio_embeddings.new_zeros((batch, width, hidden_dim))
        mask = torch.zeros((batch, width), device=audio_embeddings.device, dtype=torch.bool)
        for index in range(batch):
            valid = audio_embeddings[index, audio_mask[index]]
            padded[index, width - valid.shape[0] :] = valid
            mask[index, width - valid.shape[0] :] = True
        return padded, mask

    def encode_audio_batch(
        self,
        audio_embeddings: torch.Tensor,
        audio_mask: torch.Tensor,
        transcripts: list[str],
        output_device: str | torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return response context, response mask, and differentiable answer loss."""
        if audio_embeddings.ndim != 3:
            raise ValueError("Audio adapter output must have shape [batch, frames, hidden].")
        batch_size, _, hidden_dim = audio_embeddings.shape
        if audio_mask.shape != audio_embeddings.shape[:2]:
            raise ValueError("Audio adapter mask must match its batch and frame dimensions.")
        expected_dim = self.model.get_input_embeddings().weight.shape[-1]
        if hidden_dim != expected_dim:
            raise ValueError(
                f"Audio adapter output dimension {hidden_dim} does not match Qwen "
                f"input embedding dimension {expected_dim}."
            )
        if len(transcripts) != batch_size:
            raise ValueError(
                f"Expected {batch_size} user transcripts, received {len(transcripts)}."
            )

        device = self.device
        embedding_layer = self.model.get_input_embeddings()
        qwen_dtype = embedding_layer.weight.dtype
        audio_embeddings = audio_embeddings.to(device=device, dtype=qwen_dtype)
        audio_mask = audio_mask.to(device=device, dtype=torch.bool)
        padded_audio, padded_audio_mask = self._left_pad_audio(
            audio_embeddings, audio_mask
        )
        audio_width = padded_audio.shape[1]
        prefix_embeddings = self._audio_prompt_embeddings(batch_size)
        prefix_length = prefix_embeddings.shape[1]
        teacher_answers = self._generate_transcript_answers(transcripts)
        response_width = max(len(answer) for answer in teacher_answers)
        response_ids = torch.full(
            (batch_size, response_width),
            fill_value=self.tokenizer.pad_token_id,
            device=device,
            dtype=torch.long,
        )
        response_mask = torch.zeros(
            (batch_size, response_width), device=device, dtype=torch.bool
        )
        for index, answer in enumerate(teacher_answers):
            response_ids[index, : len(answer)] = torch.tensor(answer, device=device)
            response_mask[index, : len(answer)] = True

        response_embeddings = embedding_layer(response_ids)
        input_embeddings = torch.cat(
            (prefix_embeddings, padded_audio, response_embeddings), dim=1
        )
        attention_mask = torch.cat(
            (
                torch.ones(
                    (batch_size, prefix_length), device=device, dtype=torch.bool
                ),
                padded_audio_mask,
                response_mask,
            ),
            dim=1,
        )
        position_ids = attention_mask.long().cumsum(dim=1) - 1
        position_ids.masked_fill_(~attention_mask, 0)

        output = self.model.base_model(
            inputs_embeds=input_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
        )
        hidden = output.last_hidden_state
        logits = self.model.get_output_embeddings()(hidden)
        prediction_start = prefix_length + audio_width - 1
        response_logits = logits[
            :, prediction_start : prediction_start + response_width, :
        ]
        labels = response_ids.masked_fill(~response_mask, -100)
        answer_loss = F.cross_entropy(
            response_logits.reshape(-1, response_logits.shape[-1]),
            labels.reshape(-1),
            ignore_index=-100,
        )

        response_start = prefix_length + audio_width
        response_context = hidden[:, response_start : response_start + response_width]
        target_device = torch.device(output_device)
        return (
            response_context.to(target_device),
            response_mask.to(target_device),
            answer_loss.to(target_device),
        )

