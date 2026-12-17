# FD-HCFM: Full-Duplex Hierarchical Codec Flow Matching

End-to-end PyTorch implementation of **Full-Duplex Hierarchical Codec Flow Matching (FD-HCFM)** built exclusively for **real-time full-duplex spoken dialogue**, using the **X-Voice DiT backbone** ([`sunnyxrxrx/X-Voice`](https://github.com/sunnyxrxrx/X-Voice), [`XRXRX/X-Voice`](https://huggingface.co/XRXRX/X-Voice)) and **Kyutai Mimi** causal neural audio codec ([`kyutai-labs/moshi`](https://github.com/kyutai-labs/moshi), [`kyutai/mimi`](https://huggingface.co/kyutai/mimi)).

---

## Architecture Overview

FD-HCFM models spoken conversation as two synchronized parallel streams operating at **12.5 Hz** ($80\text{ ms}$ per frame, $24\text{ kHz}$ audio with downsample stride $S = 1920$):

1. **Frozen Causal Codec & Offline Calibration (`codec/`, `calibration/`, `audio/aec.py`)**
   - **Adaptive Acoustic Echo Cancellation (AEC)**: NLMS filter subtracts agent loudspeaker echo $\hat{h}_{\text{room}} * y_{\text{agent}}$ from $y_{\text{mic}}$ before encoding.
   - **Frozen Kyutai Mimi** (imported via `moshi` or HuggingFace `transformers`): Encodes $24\text{ kHz}$ audio into $D=512$ unquantized latents $Z_1$, factorized into discrete semantic tokens $c^{(1)} \in \{0,\dots,2047\}$ ($e^{(1)} = \text{Lookup}_1(c^{(1)})$) and continuous acoustic residuals $r_{\text{ac}} = Z_1 - e^{(1)}$. `auto` requires one of these pretrained backends; `mock` must be selected explicitly for tests.
   - **Offline Step A (ZCA Whitening)**: Computes $\mu$ and Tikhonov-regularized covariance $\Sigma_\lambda = U\Lambda U^\top$ ($\lambda = 10^{-5}$) to whiten residuals $\tilde{r}_{\text{ac}} = \Sigma_\lambda^{-1/2}(r_{\text{ac}} - \mu)$ toward $\mathcal{N}(0, I_D)$.
   - **Offline Step B (Decoder-Jacobian Weights)**: Central finite differences ($\delta = 10^{-3}$) across $M_{\text{cal}}$ utterances yield trace-normalized perceptual sensitivity weights $W = \text{diag}(\overline{w}_1^2, \dots, \overline{w}_D^2)$ ($\text{Tr}(W) = D$).

2. **Dual-Stream Input Fusion & Zero-Shot Conditioning (`models/conditioning.py`, `models/speaker_encoder.py`)**
   - **Hybrid Corruption**:
     - Semantic absorbing-state masking: $c_{t_l, l}^{(1)} \sim \text{Categorical}(t_l \delta_{c_{1,l}^{(1)}} + (1 - t_l)\delta_{[\text{MASK}]})$
     - Continuous linear OT interpolation: $\tilde{x}_{t_l, l} = (1 - t_l)\epsilon_l + t_l\tilde{r}_{1,l}$, target velocity $u_{t_l,l}^{\text{target}} = \tilde{r}_{1,l} - \epsilon_l$
   - **Frame-Level Fusion**:
     $$h_l^{(0)} = W_{\text{fuse}}\big[\text{Emb}_{\text{sem}}(u_l^{(1)}) \;\|\; W_{\text{ac}}\tilde{u}_l^{(2:Q)} \;\|\; \text{Emb}_{\text{sem}}(c_{t_l,l}^{(1)}) \;\|\; W_{\text{ac}}\tilde{x}_{t_l,l}\big]$$
   - **Zero-Shot Voice Cloning & Multilingual Code-Switching**:
     - Clean speaker reference prompt $y_{\text{ref}}$ ($3\text{--}10\text{ s}$) prepended at negative RoPE indices $\{-L_{\text{ref}}+1, \dots, 0\}$ in the KV-cache.
     - Global speaker vector $s_{\text{spk}}$ (ECAPA-TDNN / WavLM) added to sinusoidal timestep embedding inside AdaLN-Zero: $c_{\text{adaln},l} = \text{MLP}_t(\psi(t_l)) + \text{MLP}_{\text{spk}}(s_{\text{spk}})$.
     - Language-agnostic acoustic stream with per-token $\text{Emb}_{\text{LID}}(\text{lang}_i)$ applied **exclusively** to the inner-monologue text stream.

3. **Block-Causal X-Voice DiT & Causal Diffusion Forcing (`backbones/x_voice/`, `models/block_causal_dit.py`, `models/kv_cache.py`)**
   - Includes the **complete X-Voice DiT source code** (`DiT`, `DiTBlock`, `AdaLayerNorm`, `Attention`, `RotaryEmbedding`, IPA utilities, and `vocab.txt`) for direct weight initialization and full backbone fine-tuning.
   - **Block-Causal Mask** with chunk size $B_c \in \{1, 2\}$ and per-layer **KV-caching**.
   - **Causal Diffusion Forcing**: independent per-frame timesteps $t_l \stackrel{\text{i.i.d.}}{\sim} \mathcal{U}(0, 1)$ during training.

4. **Triple Output Heads & Single-Pass Joint Loss (`losses/joint_loss.py`)**
   - **Head 1 (Inner-Monologue Text + Floor Control)**: Predicts text tokens + `<SIL>`, `<BC>`, `<YIELD>` $1\text{--}2$ frames ahead ($\mathcal{L}_{\text{text}}$).
   - **Head 2 (Discrete Semantic CTMC)**: ELBO-weighted masked cross-entropy with $\omega(t_l) = \frac{1}{1 - t_l + 10^{-3}}$ ($\mathcal{L}_{\text{CTMC}}$).
   - **Head 3 (Continuous Acoustic Velocity)**: Decoder-Jacobian weighted CFM MSE ($\mathcal{L}_{\text{J-FM}}$).
   - **Combined Loss**: $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{J-FM}} + 0.5\,\mathcal{L}_{\text{CTMC}} + 0.25\,\mathcal{L}_{\text{text}}$ with $p_{\text{drop}} = 0.15$ CFG dropout.

5. **Low-Latency 80 ms Rolling-Window Inference & Barge-In (`inference/`)**
   - Three-frame lookahead plus the incoming $t=0$ frame, with per-frame flow times and $\Delta t = 0.25$.
   - A frame is emitted only after four Euler/CTMC updates reach $t=1$; the first three ticks output silence while the window fills.
   - Single batched CFG pass ($B=2$) with Dual-Scale CFG ($w_{\text{sem}}, w_{\text{ac}}$), Euler velocity steps, and exact CTMC unmasking $p_{\text{unmask}} = \frac{\Delta t}{1 - t}$.
   - Instantaneous `<YIELD>` barge-in detection flushes unplayed audio ring-buffer frames ($\le 160\text{ ms}$) while retaining spoken history and the interrupting user frame in the KV-cache.

---

## Project Structure

```text
FD_HCFM/
├── configs/
│   ├── model_base.yaml                # Base ~330M X-Voice DiT + frozen Mimi config
│   ├── model_small.yaml               # Lightweight config for quick local dev & tests
│   ├── calibrate.yaml                 # Offline Mimi ZCA + Jacobian calibration config
│   ├── train_full_duplex.yaml         # Full-duplex two-channel training config
│   └── infer_streaming.yaml           # Real-time 80 ms streaming inference config
├── notebooks/
│   ├── 01_Offline_Calibration_Colab.ipynb          # Colab: ZCA + Jacobian calibration (imports moshi)
│   ├── 02_Train_And_Infer_FullDuplex_Colab.ipynb   # Original single-stage training demo
│   ├── 03_Precompute_Mimi_Codes_Colab.ipynb       # Colab: cache Mimi codes for both datasets
│   └── 04_Two_Stage_Train_And_Stream_Qwen_Colab.ipynb # Colab: separate datasets + incremental Qwen
├── scripts/
│   ├── download_pretrained.py         # Download X-Voice, Mimi, and ECAPA-TDNN weights
│   ├── 01_calibrate_codec.py          # Offline ZCA & Jacobian calibration
│   ├── 02_train_full_duplex.py        # Full-duplex 2-channel training & backbone fine-tuning
│   ├── 03_infer_duplex.py             # Streaming simulation & barge-in inference
│   ├── 04_benchmark_latency.py        # Per-tick latency & parameter benchmark
│   └── 05_precompute_mimi_codes.py    # Cache frozen Mimi code IDs and residual latents
├── src/fd_hcfm/
│   ├── audio/                         # AEC (NLMS), WAV I/O, RingBuffer, synthetic duplex data
│   ├── backbones/x_voice/             # Full X-Voice DiT code, vocab, & weight transfer loader
│   ├── calibration/                   # Offline ZCA whitening & finite-diff Jacobian weights
│   ├── codec/                         # Frozen Kyutai Mimi wrapper (moshi / transformers / mock)
│   ├── data/                          # Full-duplex dataset & inner-monologue tokenizer
│   ├── inference/                     # Three-frame lookahead, CFG, barge-in, streaming engine
│   ├── losses/                        # Single-pass joint loss (L_J-FM + L_CTMC + L_text)
│   ├── models/                        # BlockCausalDiT, DualStreamConditioner, KVCache, FDHCFMModel
│   ├── training/                      # Single-pass trainer, EMA, differential backbone LR, AMP
│   ├── cli.py                         # Console entrypoints
│   ├── config.py                      # Typed dataclasses + YAML config loader
│   └── constants.py                   # Frame rates, codebook sizes, special tokens, repos
└── tests/                             # Unit & end-to-end verification tests
```

---

## Colab Notebooks

- **[notebooks/01_Offline_Calibration_Colab.ipynb](notebooks/01_Offline_Calibration_Colab.ipynb)**: Imports `moshi` directly to load Kyutai Mimi, runs ZCA whitening + finite-difference Decoder-Jacobian calibration, plots diagnostics, and saves `mimi_calibration.pt`.
- **[notebooks/02_Train_And_Infer_FullDuplex_Colab.ipynb](notebooks/02_Train_And_Infer_FullDuplex_Colab.ipynb)**: Imports `moshi` for Mimi, loads pretrained `XRXRX/X-Voice` backbone weights into `BlockCausalDiT`, fine-tunes the full backbone + triple heads on two-channel conversational audio, and runs 80 ms rolling-window streaming inference with interactive audio playback.
- **[notebooks/03_Precompute_Mimi_Codes_Colab.ipynb](notebooks/03_Precompute_Mimi_Codes_Colab.ipynb)**: Precomputes frozen Mimi semantic codes and acoustic residuals for separate Stage 1/Stage 2 train/validation manifests. This reuses the pretrained Mimi codebook; it does not train a new quantizer.
- **[notebooks/04_Two_Stage_Train_And_Stream_Qwen_Colab.ipynb](notebooks/04_Two_Stage_Train_And_Stream_Qwen_Colab.ipynb)**: Trains Stage 1 and Stage 2 from separate cached manifests, then demonstrates incremental Qwen answer/context updates while DiT ticks continue.

---

## Quickstart (CLI / Local)

### 1. Installation

```bash
pip install -e .
# Recommended: native Moshi Mimi + SpeechBrain ECAPA-TDNN + dev tests:
pip install -e ".[moshi,speaker,dev]"
```

### 2. Download Pretrained Models (`XRXRX/X-Voice`, `kyutai/mimi`, `speechbrain/spkrec-ecapa-voxceleb`)

```bash
python scripts/download_pretrained.py --xvoice-stage stage1
```

### 3. Offline Mimi Calibration (ZCA + Decoder-Jacobian Weights)

```bash
python scripts/01_calibrate_codec.py -c configs/calibrate.yaml --audio-dir /path/to/raw_speech
```

Training requires the resulting calibration file; it will not silently substitute identity
whitening when calibration is missing. Inference can instead restore calibration from its
checkpoint.

### 4. Two-Stage Full-Duplex Training with Frozen Qwen2.5 Context

Prepare a JSONL manifest for full-duplex training. Each line contains synchronized user and
agent audio, an optional voice reference, and the agent transcript. Add `llm_prompt` for Stage 2
online Qwen generation; Stage 1 does not need it:
```json
{
  "user_audio": "/path/to/user.wav",
  "agent_audio": "/path/to/agent.wav",
  "ref_audio": "/path/to/agent_voice_prompt.wav",
  "text": "transcript of agent speech",
  "llm_prompt": "Transcript of the user's spoken question.",
  "language": "en"
}
```
*(If `control_events` and `agent_active_ranges` are omitted, `<BC>` and `<YIELD>` floor-control labels are automatically inferred from two-channel overlap energy envelopes.)*

Stage 1 trains the duplex DiT without running Qwen. The Qwen-specific adapter and context layers
stay frozen, and `llm_prompt` is not needed. Stage 2 loads the Stage 1 checkpoint, freezes Qwen,
and trains the audio-to-Qwen adapter together with the DiT. For Stage 2, `llm_prompt` must contain
the **user-side audio transcription** for each record.

The stages can use different train and validation manifests:
```yaml
training:
  stage1_manifest_path: data/stage1_train_mimi.jsonl
  stage1_val_manifest_path: data/stage1_val_mimi.jsonl
  stage2_manifest_path: data/stage2_train_mimi.jsonl
  stage2_val_manifest_path: data/stage2_val_mimi.jsonl
```
The legacy `manifest_path` and `val_manifest_path` remain fallbacks when stage-specific paths are
unset. `--manifest` and `--val-manifest` override the selected stage's paths.

To cache Mimi representations before training, run `notebooks/03_Precompute_Mimi_Codes_Colab.ipynb`
or use the CLI once per manifest:
```bash
fd-hcfm-precompute-mimi -c configs/train_full_duplex.yaml \
  --manifest data/stage1_train.jsonl \
  --output-manifest data/stage1_train_mimi.jsonl \
  --cache-dir data/mimi_cache/stage1_train
```
The cache stores the frozen Mimi semantic code IDs plus continuous acoustic residuals for user,
agent, and reference audio. Training consumes these cached features when `mimi_cache_path` is
present, and still accepts ordinary audio-only manifests.

The adapter input is the concatenation of Mimi semantic embeddings and whitened acoustic residuals
(`[B, T, 2 * codec.latent_dim]`). It projects to exactly `llm_context_dim`, which must match both
Qwen's hidden size and input-embedding size. Stage 2 generates a Qwen teacher answer from the
transcript, then teacher-forces that answer through frozen Qwen conditioned on the adapter's audio
embeddings. Token-level cross-entropy compares the audio-conditioned Qwen predictions with the
transcript-conditioned teacher answer; gradients flow through Qwen to the adapter, not to Qwen
weights. The answer's Qwen hidden states also condition the DiT.

Decoded answer strings cannot be directly compared to produce useful adapter gradients. The
token-level teacher-forced loss is the differentiable comparison used here; it does not free-run
and decode a second student answer during training. The Qwen teacher answer is a pseudo-label, so
its quality depends on Qwen and the supplied user transcript. `llm_response_loss_weight` controls
its contribution alongside the existing DiT losses. `run_llm_per_sample` and
`require_llm_context` default automatically from the selected stage: off in Stage 1 and on in
Stage 2.

Alternatively, Stage 2 can use precomputed Qwen features instead of the online audio-adapter path.
Set `training.run_llm_per_sample: false`, add a teacher/target `llm_context_text` response to every
record, and precompute frozen Qwen hidden states. This bypasses adapter answer-loss training and
writes a new manifest with an `llm_context_path` per record; keep the original manifest unchanged:
```bash
fd-hcfm-precompute-context \
  -c configs/train_full_duplex.yaml \
  --manifest data/duplex_train_manifest.jsonl \
  --output-manifest data/duplex_train_context.jsonl \
  --context-dir data/llm_context
```

Stage 1 trains the duplex DiT without Qwen. Stage 2 loads its weights, resets optimizer/EMA state,
then fine-tunes the DiT and audio adapter with frozen Qwen. Supply a separate manifest for each stage:
```bash
fd-hcfm-train -c configs/train_full_duplex.yaml --stage 1 \
  --manifest data/stage1_train_mimi.jsonl \
  --output-dir checkpoints/fd_hcfm_stage1

fd-hcfm-train -c configs/train_full_duplex.yaml --stage 2 \
  --resume-checkpoint checkpoints/fd_hcfm_stage1/latest.pt \
  --manifest data/stage2_train_mimi.jsonl \
  --output-dir checkpoints/fd_hcfm_stage2
```

For online Stage 2, Qwen runs on CPU by default to avoid competing with the DiT for GPU memory;
set `training.llm_device` to a CUDA device if your hardware can accommodate both. Online teacher
generation plus the audio-conditioned Qwen forward pass adds training time.
For multilingual corpora, keep the target response and transcript in the correct language and
ensure the tokenizer/language configuration supports that language.

### 5. Real-Time 80 ms Streaming with Optional Asynchronous Qwen Reasoning

```bash
python scripts/03_infer_duplex.py \
  -c configs/infer_streaming.yaml \
  --user-audio path/to/user_mic.wav \
  --ref-audio path/to/target_speaker_ref.wav \
  --reasoning-prompt "A transcript or question from the upstream ASR/intent detector" \
  -o outputs/agent_reply.wav
```

Enable `inference.llm_enabled` in the inference config. The audio path needs no ASR transcript:
`step_tick()` retains a bounded buffer of user Mimi latents, and the application can call
`engine.request_reasoning_from_recent_audio()` when its VAD/turn detector decides a user turn is
ready. Alternatively, pass `[1, T]` semantic tokens and `[1, T, latent_dim]` whitened acoustic
latents to `engine.request_reasoning_from_latents(...)`. The trained adapter converts them to Qwen
embeddings; Qwen decodes one token at a time using its own autoregressive KV cache. Each generated
token's hidden state is projected and appended to an immutable DiT cross-attention KV snapshot,
separate from audio self-attention KV. The default `llm_context_update_tokens: 1` publishes every
token. DiT ticks read the latest complete snapshot without awaiting Qwen. Applications may pass
`on_reasoning_update` to `FullDuplexStreamingEngine` to receive cumulative generated text while
the returned `Future` resolves to the final answer. Barge-in cancels pending reasoning and clears
the context. Automatic VAD/question detection is not included.
`engine.request_reasoning(transcript)` remains available for an external text/ASR path.

The default `llm_device: "cpu"` keeps Qwen compute off the DiT GPU. To use two GPUs, run DiT on
`cuda:0` (for example, `--device cuda:0`) and set `inference.llm_device: "cuda:1"`; each model
then uses its own GPU. If both use one GPU, Qwen runs on a lower-priority CUDA stream, but CUDA
does not reserve separate cores for it: the kernels still compete for GPU resources and latency
cannot be guaranteed unchanged. Streaming removes the wait for the full Qwen answer; it does not
guarantee unchanged DiT tick latency. Benchmark on the target hardware.

### 6. Latency Benchmark & Tests

The benchmark uses the calibration file configured in `configs/model_small.yaml`; run codec
calibration and point that config at the resulting stats before benchmarking.

```bash
python scripts/04_benchmark_latency.py -c configs/model_small.yaml --ticks 25
pytest -v
```
