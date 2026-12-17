"""Download pretrained checkpoints for X-Voice backbone, Kyutai Mimi codec, and Speaker Encoder."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download

from fd_hcfm.constants import (
    DEFAULT_MIMI_REPO,
    DEFAULT_XVOICE_REPO,
    DEFAULT_XVOICE_STAGE1_WEIGHTS,
    DEFAULT_XVOICE_STAGE2_WEIGHTS,
    DEFAULT_XVOICE_VOCAB_FILE,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download pretrained models for FD-HCFM")
    parser.add_argument("--xvoice-stage", choices=["stage1", "stage2", "both"], default="stage1")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--skip-mimi", action="store_true")
    parser.add_argument("--skip-speaker", action="store_true")
    args = parser.parse_args()

    cache_dir = str(Path(args.cache_dir)) if args.cache_dir else None

    print(f"[1/3] Downloading X-Voice vocab & checkpoints from {DEFAULT_XVOICE_REPO} ...")
    vocab_p = hf_hub_download(DEFAULT_XVOICE_REPO, DEFAULT_XVOICE_VOCAB_FILE, cache_dir=cache_dir)
    print(f"  -> vocab: {vocab_p}")

    if args.xvoice_stage in ("stage1", "both"):
        s1_p = hf_hub_download(DEFAULT_XVOICE_REPO, DEFAULT_XVOICE_STAGE1_WEIGHTS, cache_dir=cache_dir)
        print(f"  -> stage1: {s1_p}")
    if args.xvoice_stage in ("stage2", "both"):
        s2_p = hf_hub_download(DEFAULT_XVOICE_REPO, DEFAULT_XVOICE_STAGE2_WEIGHTS, cache_dir=cache_dir)
        print(f"  -> stage2: {s2_p}")

    if not args.skip_mimi:
        print(f"[2/3] Downloading Kyutai Mimi codec from {DEFAULT_MIMI_REPO} ...")
        for fname in ("config.json", "model.safetensors", "preprocessor_config.json"):
            m_p = hf_hub_download(DEFAULT_MIMI_REPO, fname, cache_dir=cache_dir)
            print(f"  -> {fname}: {m_p}")

    if not args.skip_speaker:
        print("[3/3] Checking SpeechBrain ECAPA-TDNN speaker encoder...")
        try:
            from speechbrain.inference.speaker import EncoderClassifier

            EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": "cpu"})
            print("  -> Cached speechbrain/spkrec-ecapa-voxceleb")
        except Exception as exc:
            print(f"  -> Skipped SpeechBrain download ({exc}); built-in speaker encoder fallback remains active.")


if __name__ == "__main__":
    main()
