"""Benchmark per-80ms-tick streaming latency and parameter/VRAM footprint."""

from __future__ import annotations

import argparse
import time

import torch

from fd_hcfm.config import load_config
from fd_hcfm.data.tokenizer import InnerMonologueTokenizer
from fd_hcfm.inference.engine import FullDuplexStreamingEngine
from fd_hcfm.models.fd_hcfm import FDHCFMModel


def main() -> None:
    parser = argparse.ArgumentParser(description="FD-HCFM 80 ms Tick Latency Benchmark")
    parser.add_argument("-c", "--config", default="configs/model_small.yaml")
    parser.add_argument("--ticks", type=int, default=25)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = InnerMonologueTokenizer(languages=cfg.model.languages)
    model = FDHCFMModel(cfg=cfg.model, text_vocab_size=tokenizer.vocab_size).to(device)

    dit_params = sum(p.numel() for p in model.dit.parameters())
    trainable_params = sum(p.numel() for p in model.dit.parameters() if p.requires_grad)
    print(f"Device: {device} | Codec backend: {model.codec.backend_name} | Speaker backend: {model.speaker_encoder.backend_name}")
    print(f"BlockCausalDiT parameters: {dit_params / 1e6:.2f} M (trainable: {trainable_params / 1e6:.2f} M)")

    engine = FullDuplexStreamingEngine(model=model, tokenizer=tokenizer, infer_cfg=cfg.inference, device=device)
    ref_wav = torch.randn(1, model.codec.sample_rate * 3) * 0.05
    engine.set_reference_speaker(ref_wav, sample_rate=model.codec.sample_rate)

    mic_frame = torch.randn(1, model.codec.downsample_factor) * 0.05
    with model.codec.streaming(batch_size=1):
        for _ in range(3):
            engine.step_tick(mic_frame)

        latencies: list[float] = []
        t0 = time.perf_counter()
        for _ in range(args.ticks):
            res = engine.step_tick(mic_frame)
            latencies.append(res.latency_ms)
        total_s = time.perf_counter() - t0

    mean_ms = sum(latencies) / len(latencies)
    p95_ms = sorted(latencies)[int(0.95 * (len(latencies) - 1))]
    rtf = mean_ms / 80.0
    print(f"Benchmark ({args.ticks} ticks x 80 ms): mean={mean_ms:.2f} ms, p95={p95_ms:.2f} ms, RTF={rtf:.3f}, total={total_s:.2f}s")
    if device.type == "cuda":
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        print(f"Peak GPU memory: {peak_gb:.3f} GB")


if __name__ == "__main__":
    main()
