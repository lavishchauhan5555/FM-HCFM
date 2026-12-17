from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
import torch

from fd_hcfm.backbones.x_voice.modules import ContextCrossAttention
from fd_hcfm.calibration.zca import ZCAWhitening
from fd_hcfm.config import (
    BackboneConfig,
    CalibrationConfig,
    CodecConfig,
    FDHCFMConfig,
    InferenceConfig,
    ModelConfig,
    SpeakerEncoderConfig,
    TrainingConfig,
)
from fd_hcfm.inference.llm_reasoner import AsyncQwenReasoner, AtomicContextBuffer
from fd_hcfm.inference.engine import FullDuplexStreamingEngine
from fd_hcfm.data.tokenizer import InnerMonologueTokenizer
from fd_hcfm.models.audio_to_qwen import AudioToQwenAdapter
from fd_hcfm.models.block_causal_dit import ContextKVCache
from fd_hcfm.models.fd_hcfm import FDHCFMModel
from fd_hcfm.models.kv_cache import KVCache
from fd_hcfm.training.llm_context import FrozenQwenAudioBridge
from fd_hcfm.training.trainer import FDHCFMTrainer


def _small_model() -> FDHCFMModel:
    config = ModelConfig(
        d_sem=8,
        d_ac=8,
        lid_dim=4,
        llm_context_dim=12,
        languages=["en"],
        codec=CodecConfig(backend="mock", latent_dim=8, semantic_codebook_size=8),
        calibration=CalibrationConfig(stats_path="unused.pt"),
        speaker_encoder=SpeakerEncoderConfig(backend="builtin", embedding_dim=8),
        backbone=BackboneConfig(
            dim=16,
            depth=1,
            heads=2,
            dim_head=8,
            ff_mult=2,
            init_from_xvoice=False,
        ),
    )
    return FDHCFMModel(config, text_vocab_size=16, zca=ZCAWhitening(dim=8))


def test_training_stages_and_separate_context_cache() -> None:
    model = _small_model()
    model.configure_training_stage(1)
    assert not any(parameter.requires_grad for parameter in model.dit.audio_to_qwen.parameters())
    assert not any(parameter.requires_grad for parameter in model.dit.llm_context_proj.parameters())
    assert any(parameter.requires_grad for parameter in model.dit.transformer_blocks.parameters())

    audio_cache = KVCache(num_layers=model.dit.depth)
    context = torch.randn(1, 3, model.cfg.llm_context_dim)
    context_mask = torch.tensor([[True, True, True]])
    context_cache = model.dit.prepare_context_kv(
        context, context_mask=context_mask, batch_size=2
    )
    assert isinstance(context_cache, ContextKVCache)
    assert context_cache.layers[0][0].shape[0] == 2
    assert audio_cache.keys == [None]

    model.configure_training_stage(2)
    assert all(parameter.requires_grad for parameter in model.dit.parameters())


def test_training_config_defaults_llm_usage_by_stage() -> None:
    stage_one = TrainingConfig(stage=1)
    assert not stage_one.uses_llm_per_sample
    assert not stage_one.requires_llm_context
    with pytest.raises(ValueError, match="Stage 1 must not run Qwen"):
        TrainingConfig(stage=1, run_llm_per_sample=True).uses_llm_per_sample
    with pytest.raises(ValueError, match="Stage 1 must not use LLM context"):
        TrainingConfig(stage=1, require_llm_context=True).requires_llm_context

    stage_two = TrainingConfig(stage=2)
    assert stage_two.uses_llm_per_sample
    assert stage_two.requires_llm_context


def test_stage_one_training_discards_any_llm_context() -> None:
    trainer = FDHCFMTrainer.__new__(FDHCFMTrainer)
    trainer.tcfg = SimpleNamespace(stage=1)
    trainer.llm_audio_bridge = None
    batch = {
        "llm_context": torch.ones(1, 2, 4),
        "llm_context_mask": torch.ones(1, 2, dtype=torch.bool),
    }

    prepared = trainer._prepare_batch_context(batch)

    assert prepared["llm_context"] is None
    assert prepared["llm_context_mask"] is None


def test_context_attention_empty_mask_is_finite_and_noop() -> None:
    attention = ContextCrossAttention(dim=16, heads=2)
    attention.gate.data.fill_(1.0)
    x = torch.randn(2, 4, 16)
    context = torch.randn(2, 3, 16)
    mask = torch.tensor([[True, True, True], [False, False, False]])
    output = attention(x, context=context, context_mask=mask)
    assert torch.isfinite(output).all()
    assert torch.equal(output[1], x[1])


def test_required_training_context_rejects_empty_examples() -> None:
    model = _small_model()
    batch = {
        "agent_wav": torch.zeros(1, 1, 1920),
        "user_wav": torch.zeros(1, 1, 1920),
        "ref_wav": torch.zeros(1, 1, 1920),
        "text_tokens": torch.zeros(1, 1, dtype=torch.long),
        "llm_context": torch.zeros(1, 2, model.cfg.llm_context_dim),
        "llm_context_mask": torch.zeros(1, 2, dtype=torch.bool),
    }
    with pytest.raises(ValueError, match="Every training example"):
        model.training_step(batch, require_llm_context=True)


def test_audio_bridge_uses_transcript_teacher_and_backpropagates_to_adapter() -> None:
    class FakeTokenizer:
        pad_token_id = 0
        eos_token_id = 5

        def __init__(self) -> None:
            self.seen_prompts: list[str] = []

        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            self.seen_prompts.append(messages[1]["content"])
            return messages[1]["content"]

        def __call__(self, texts, **kwargs):
            batch_size = len(texts)
            input_ids = torch.ones(batch_size, 3, dtype=torch.long)
            return {
                "input_ids": input_ids,
                "attention_mask": torch.ones_like(input_ids),
            }

    class FakeBaseModel(torch.nn.Module):
        def forward(
            self,
            inputs_embeds,
            attention_mask,
            position_ids,
            use_cache,
        ):
            return SimpleNamespace(last_hidden_state=inputs_embeds)

    class FakeQwen(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base_model = FakeBaseModel()
            self.config = SimpleNamespace(hidden_size=8)
            self.embedding = torch.nn.Embedding(16, 8)
            self.lm_head = torch.nn.Linear(8, 16, bias=False)

        def get_input_embeddings(self):
            return self.embedding

        def get_output_embeddings(self):
            return self.lm_head

        def generate(self, input_ids, **kwargs):
            generated_ids = torch.tensor([[4, 5]], dtype=torch.long).expand(
                input_ids.shape[0], -1
            )
            return torch.cat((input_ids, generated_ids), dim=1)

    bridge = FrozenQwenAudioBridge.__new__(FrozenQwenAudioBridge)
    bridge.device = torch.device("cpu")
    bridge.tokenizer = FakeTokenizer()
    bridge.model = FakeQwen()
    bridge.max_prompt_tokens = 32
    bridge.max_new_tokens = 4
    bridge.max_context_tokens = 8
    for parameter in bridge.model.parameters():
        parameter.requires_grad_(False)

    audio_embeddings = torch.randn(2, 4, 8, requires_grad=True)
    audio_mask = torch.tensor(
        [[True, True, True, True], [False, True, True, True]]
    )
    contexts, context_mask, answer_loss = bridge.encode_audio_batch(
        audio_embeddings,
        audio_mask,
        ["first user transcript", "second user transcript"],
        output_device="cpu",
    )
    answer_loss.backward()

    assert bridge.tokenizer.seen_prompts == [
        "Listen to the user's spoken request represented by the following audio embeddings.",
        "first user transcript",
        "second user transcript",
    ]
    assert contexts.shape == (2, 2, 8)
    assert context_mask.all()
    assert torch.isfinite(answer_loss)
    assert audio_embeddings.grad is not None
    assert audio_embeddings.grad[0].abs().sum() > 0
    assert audio_embeddings.grad[1, 0].abs().sum() == 0
    with pytest.raises(ValueError, match="does not match Qwen input embedding dimension"):
        bridge.encode_audio_batch(
            torch.randn(1, 2, 7),
            torch.ones(1, 2, dtype=torch.bool),
            ["user transcript"],
            output_device="cpu",
        )


def test_audio_adapter_shapes_masks_and_rejects_mismatched_input() -> None:
    adapter = AudioToQwenAdapter(
        input_dim=16,
        mid_dim=16,
        output_dim=12,
        heads=2,
        num_layers=2,
        stride=2,
        dropout=0.0,
    )
    features = torch.randn(2, 5, 16)
    mask = torch.tensor(
        [[True, True, True, True, True], [True, True, True, False, False]]
    )
    embeddings, output_mask = adapter(features, mask)

    assert embeddings.shape == (2, 3, 12)
    assert output_mask.tolist() == [[True, True, True], [True, True, False]]
    assert torch.equal(embeddings[1, 2], torch.zeros(12))
    with pytest.raises(ValueError, match="expected \\[B, T, 16\\]"):
        adapter(torch.randn(2, 5, 15), mask)


def test_stage_two_batch_uses_user_latents_and_trains_audio_adapter() -> None:
    class FakeBridge:
        def encode_audio_batch(self, audio_embeddings, audio_mask, transcripts, output_device):
            assert transcripts == ["spoken user request"]
            return (
                audio_embeddings,
                audio_mask,
                audio_embeddings.square().mean(),
            )

    model = _small_model()
    trainer = FDHCFMTrainer.__new__(FDHCFMTrainer)
    trainer.model = model
    trainer.tcfg = SimpleNamespace(stage=2)
    trainer.llm_audio_bridge = FakeBridge()
    trainer.device = torch.device("cpu")

    prepared = trainer._prepare_batch_context(
        {
            "user_wav": torch.randn(1, 1, 1920),
            "frame_mask": torch.ones(1, 1, dtype=torch.bool),
            "llm_prompts": ["spoken user request"],
        }
    )
    prepared["llm_response_loss"].backward()

    assert prepared["llm_context"].shape == (1, 1, model.cfg.llm_context_dim)
    assert prepared["_user_sem_latents"].shape == (1, 1)
    assert prepared["_user_ac_latents"].shape == (1, 1, model.codec.latent_dim)
    assert any(
        parameter.grad is not None
        for parameter in model.dit.audio_to_qwen.parameters()
    )


def test_async_reasoner_generates_from_audio_embeddings_and_publishes_context() -> None:
    class FakeTokenizer:
        pad_token_id = 0
        eos_token_id = 5

        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            return messages[1]["content"]

        def __call__(self, texts, **kwargs):
            ids = torch.ones(len(texts), 3, dtype=torch.long)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

        def decode(self, tokens, skip_special_tokens):
            ids = set(tokens)
            if 6 in ids:
                return "hello world"
            if 4 in ids:
                return "hello"
            return ""

    class FakeBaseModel(torch.nn.Module):
        def forward(
            self,
            inputs_embeds,
            attention_mask,
            position_ids,
            use_cache,
            past_key_values=None,
            return_dict=True,
        ):
            past_length = int(past_key_values or 0)
            return SimpleNamespace(
                last_hidden_state=inputs_embeds,
                past_key_values=past_length + inputs_embeds.shape[1],
            )

    class FakeQwen(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base_model = FakeBaseModel()
            self.embedding = torch.nn.Embedding(16, 8)
            self.generation_config = SimpleNamespace(eos_token_id=5)
            self.lm_head = SequenceHead()

        def get_input_embeddings(self):
            return self.embedding

        def get_output_embeddings(self):
            return self.lm_head

    class SequenceHead(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def forward(self, hidden):
            token_ids = (4, 6, 5)
            token_id = token_ids[min(self.calls, len(token_ids) - 1)]
            self.calls += 1
            logits = torch.full((hidden.shape[0], 16), -1.0, device=hidden.device)
            logits[:, token_id] = 1.0
            return logits

    published: list[tuple[torch.Tensor, torch.Tensor]] = []
    response_updates: list[str] = []
    reasoner = AsyncQwenReasoner.__new__(AsyncQwenReasoner)
    reasoner.device = torch.device("cpu")
    reasoner.model = FakeQwen()
    reasoner.tokenizer = FakeTokenizer()
    reasoner.max_new_tokens = 2
    reasoner.max_context_tokens = 2
    reasoner.max_prompt_tokens = 32
    reasoner.context_update_tokens = 1
    reasoner.on_response_update = response_updates.append
    reasoner.on_context = lambda context, mask, _current, _version: published.append(
        (context, mask)
    )
    reasoner._lock = threading.Lock()
    reasoner._request_id = 1

    response = reasoner._run_audio_request_on_stream(
        request_id=1,
        audio_embeddings=torch.randn(1, 3, 8),
        audio_mask=torch.ones(1, 3, dtype=torch.bool),
        ready_event=None,
        cancel_event=threading.Event(),
        context_version=7,
    )

    assert response == "hello world"
    assert [context.shape for context, _mask in published] == [(1, 1, 8), (1, 1, 8)]
    assert all(mask.tolist() == [[True]] for _context, mask in published)
    assert response_updates == ["hello", "hello world"]


def test_incremental_qwen2_decode_matches_greedy_generate() -> None:
    from transformers import Qwen2Config, Qwen2ForCausalLM

    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=32,
        )
    ).eval()
    model.generation_config.eos_token_id = None
    input_ids = torch.tensor([[1, 2, 3, 0, 0, 4]])
    attention_mask = torch.tensor([[1, 1, 1, 0, 0, 1]])
    position_ids = attention_mask.cumsum(dim=-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 0)
    prefix_embeddings = model.get_input_embeddings()(input_ids)
    with torch.inference_mode():
        expected = model.generate(
            inputs_embeds=prefix_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            max_new_tokens=4,
            do_sample=False,
            eos_token_id=None,
            pad_token_id=0,
        )[0].tolist()

    class Tokenizer:
        eos_token_id = None

        def decode(self, tokens, skip_special_tokens):
            return ",".join(str(token) for token in tokens)

    reasoner = AsyncQwenReasoner.__new__(AsyncQwenReasoner)
    reasoner.model = model
    reasoner.tokenizer = Tokenizer()
    reasoner.max_new_tokens = 4
    reasoner.max_context_tokens = 4
    reasoner.context_update_tokens = 2
    reasoner.on_context = lambda *_args: None
    reasoner.on_response_update = None
    reasoner._lock = threading.Lock()
    reasoner._request_id = 1
    response = reasoner._stream_from_embeddings(
        request_id=1,
        inputs_embeds=prefix_embeddings,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cancel_event=threading.Event(),
        context_version=1,
    )

    assert response == ",".join(str(token) for token in expected)


def test_streaming_engine_sends_mimi_latents_to_qwen_adapter() -> None:
    class FakeReasoner:
        def __init__(self) -> None:
            self.submission = None

        def submit_audio(self, audio_embeddings, audio_mask, context_version):
            self.submission = (audio_embeddings, audio_mask, context_version)
            return "submitted"

    model = _small_model()
    engine = FullDuplexStreamingEngine(
        model=model,
        tokenizer=InnerMonologueTokenizer(languages=["en"]),
        infer_cfg=InferenceConfig(enable_aec=False),
        device="cpu",
    )
    reasoner = FakeReasoner()
    engine.reasoner = reasoner
    response = engine.request_reasoning_from_latents(
        torch.tensor([[1, 2]], dtype=torch.long),
        torch.randn(1, 2, model.codec.latent_dim),
    )

    assert response == "submitted"
    assert reasoner.submission is not None
    embeddings, mask, version = reasoner.submission
    assert embeddings.shape == (1, 1, model.cfg.llm_context_dim)
    assert mask.tolist() == [[True]]
    assert version == 1


def test_atomic_context_buffer_swaps_and_clears() -> None:
    buffer = AtomicContextBuffer()
    cache = ContextKVCache(layers=(), mask=None)
    first_version = buffer.swap(cache)
    assert first_version is not None
    stored, second_version = buffer.read()
    assert stored is cache
    assert second_version == first_version

    clear_version = buffer.swap(None)
    assert clear_version is not None
    assert buffer.swap(cache, expected_version=first_version) is None
    stored, third_version = buffer.read()
    assert stored is None
    assert third_version == clear_version
    assert third_version > second_version


def test_atomic_context_buffer_publishes_stream_chunks_without_changing_request_epoch() -> None:
    buffer = AtomicContextBuffer()
    request_version = buffer.swap(None)
    assert request_version is not None
    first = ContextKVCache(layers=(), mask=None)
    second = ContextKVCache(layers=(), mask=None)

    assert buffer.publish(first, request_version)
    assert buffer.read() == (first, request_version)
    assert buffer.publish(second, request_version)
    assert buffer.read() == (second, request_version)
    assert not buffer.publish(first, request_version - 1)


def test_streamed_context_kv_is_appended_and_stale_request_is_rejected() -> None:
    model = _small_model()
    engine = FullDuplexStreamingEngine(
        model=model,
        tokenizer=InnerMonologueTokenizer(languages=["en"]),
        infer_cfg=InferenceConfig(enable_aec=False),
        device="cpu",
    )
    request_version = engine.context_buffer.swap(None)
    assert request_version is not None
    mask = torch.ones(1, 1, dtype=torch.bool)
    engine._publish_llm_context(
        torch.randn(1, 1, model.cfg.llm_context_dim),
        mask,
        lambda: True,
        request_version,
    )
    first_cache, _ = engine.context_buffer.read()
    assert first_cache is not None
    first_length = first_cache.layers[0][0].shape[2]

    engine._publish_llm_context(
        torch.randn(1, 1, model.cfg.llm_context_dim),
        mask,
        lambda: True,
        request_version,
    )
    second_cache, current_version = engine.context_buffer.read()
    assert second_cache is not None
    assert current_version == request_version
    assert first_length == 1
    assert second_cache.layers[0][0].shape[2] == 2
    assert second_cache.mask is not None
    assert second_cache.mask.tolist() == [[True, True], [False, False]]

    engine.context_buffer.swap(None)
    engine._publish_llm_context(
        torch.randn(1, 1, model.cfg.llm_context_dim),
        mask,
        lambda: True,
        request_version,
    )
    assert engine.context_buffer.read()[0] is None


def test_stage_two_loads_stage_one_weights_with_fresh_optimizer(tmp_path) -> None:
    model = _small_model()
    stage_one_cfg = FDHCFMConfig(
        model=model.cfg,
        training=TrainingConfig(
            stage=1,
            require_llm_context=False,
            run_llm_per_sample=False,
            output_dir=str(tmp_path / "stage-one"),
            use_ema=False,
            mixed_precision="no",
            learning_rate=1e-3,
            context_learning_rate=1e-3,
        ),
    )
    stage_one = FDHCFMTrainer(model, stage_one_cfg, train_loader=[], device="cpu")
    parameter = next(model.trainable_parameters())
    parameter.grad = torch.ones_like(parameter)
    stage_one.optimizer.step()
    stage_one.global_step = 7
    checkpoint_path = stage_one.save_checkpoint()
    expected_weight = model.dit.llm_context_proj.weight.detach().clone()

    stage_two_model = _small_model()
    stage_two_cfg = FDHCFMConfig(
        model=stage_two_model.cfg,
        training=TrainingConfig(
            stage=2,
            require_llm_context=False,
            run_llm_per_sample=False,
            resume_checkpoint=str(checkpoint_path),
            output_dir=str(tmp_path / "stage-two"),
            use_ema=False,
            mixed_precision="no",
            learning_rate=1e-3,
            context_learning_rate=1e-3,
        ),
    )
    stage_two = FDHCFMTrainer(
        stage_two_model, stage_two_cfg, train_loader=[], device="cpu"
    )

    assert stage_two.global_step == 0
    assert not stage_two.optimizer.state
    assert all(parameter.requires_grad for parameter in stage_two_model.dit.parameters())
    assert torch.equal(stage_two_model.dit.llm_context_proj.weight, expected_weight)
