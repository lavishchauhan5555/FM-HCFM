"""Utilities to download and transfer pretrained XRXRX/X-Voice weights into FD-HCFM."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_file as load_safetensors

from fd_hcfm.backbones.x_voice.utils import load_vocab_file
from fd_hcfm.constants import DEFAULT_XVOICE_REPO, DEFAULT_XVOICE_STAGE1_WEIGHTS


@dataclass
class WeightLoadReport:
    """Summary of backbone weight transfer from pretrained X-Voice checkpoint."""

    loaded_keys: list[str]
    skipped_shape_mismatch: list[str]
    missing_in_ckpt: list[str]
    source: str

    def summary(self) -> str:
        return (
            f"X-Voice weight transfer from '{self.source}': "
            f"{len(self.loaded_keys)} loaded, "
            f"{len(self.skipped_shape_mismatch)} shape-skipped, "
            f"{len(self.missing_in_ckpt)} newly-initialized."
        )


def load_xvoice_vocab(vocab_path: str | Path | None = None) -> tuple[dict[str, int], int]:
    """Load X-Voice IPA/character vocabulary (bundled or custom path)."""
    return load_vocab_file(vocab_path)


def download_xvoice_checkpoint(
    repo_id: str = DEFAULT_XVOICE_REPO,
    weights_file: str = DEFAULT_XVOICE_STAGE1_WEIGHTS,
    cache_dir: str | Path | None = None,
) -> Path:
    """Download a pretrained X-Voice checkpoint from HuggingFace Hub."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        repo_id=repo_id,
        filename=weights_file,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
    )
    return Path(path)


def _extract_state_dict(raw_ckpt: dict, use_ema: bool = True) -> dict[str, torch.Tensor]:
    if use_ema and "ema_model_state_dict" in raw_ckpt:
        state_dict = raw_ckpt["ema_model_state_dict"]
    elif "model_state_dict" in raw_ckpt:
        state_dict = raw_ckpt["model_state_dict"]
    elif "state_dict" in raw_ckpt:
        state_dict = raw_ckpt["state_dict"]
    else:
        state_dict = raw_ckpt

    cleaned: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if not torch.is_tensor(v):
            continue
        nk = k
        for prefix in ("ema_model.", "module.", "transformer."):
            if nk.startswith(prefix):
                nk = nk[len(prefix) :]
        cleaned[nk] = v
    return cleaned


def load_xvoice_backbone_weights(
    target_model: nn.Module,
    ckpt_path: str | Path | None = None,
    repo_id: str = DEFAULT_XVOICE_REPO,
    weights_file: str = DEFAULT_XVOICE_STAGE1_WEIGHTS,
    use_ema: bool = True,
) -> WeightLoadReport:
    """Transfer pretrained X-Voice DiT weights into FD-HCFM BlockCausalDiT (or X-Voice DiT).

    Transfers matching weights for:
      - ``transformer_blocks.*`` (AdaLN-Zero, Attention Q/K/V/Out, FeedForward)
      - ``time_embed.*`` (mapped to ``conditioning.time_embed.*`` if present)
      - ``norm_out.*`` (final AdaLayerNorm)
      - ``rotary_embed.*`` (if persisted)
      - ``lang_embed.*`` (transferred into compatible slots when shapes align)
    """
    if ckpt_path is None:
        resolved_path = download_xvoice_checkpoint(repo_id=repo_id, weights_file=weights_file)
    else:
        resolved_path = Path(ckpt_path)

    if resolved_path.suffix == ".safetensors":
        raw_ckpt = load_safetensors(str(resolved_path), device="cpu")
    else:
        raw_ckpt = torch.load(str(resolved_path), map_location="cpu", weights_only=False)

    src_sd = _extract_state_dict(raw_ckpt, use_ema=use_ema)
    dst_sd = target_model.state_dict()

    # Map X-Voice key names onto BlockCausalDiT / FD_HCFM namespaces
    remapped: dict[str, torch.Tensor] = {}
    for k, v in src_sd.items():
        remapped[k] = v
        # If target wraps DiT trunk inside `backbone.` or `dit.` or maps time_embed into conditioning:
        remapped[f"conditioning.{k}"] = v
        if k.startswith("text_embed.lang_embed."):
            sub = k[len("text_embed.lang_embed.") :]
            remapped[f"conditioning.lid_embed.{sub}"] = v

    loaded_keys: list[str] = []
    skipped_shape: list[str] = []
    missing_keys: list[str] = []

    updated_sd = dict(dst_sd)
    for dst_k, dst_tensor in dst_sd.items():
        if dst_k in remapped:
            src_tensor = remapped[dst_k]
            if src_tensor.shape == dst_tensor.shape:
                updated_sd[dst_k] = src_tensor.to(dtype=dst_tensor.dtype)
                loaded_keys.append(dst_k)
            elif dst_k.endswith("lid_embed.weight") and src_tensor.ndim == 2:
                # Copy shared language embeddings up to min(num_langs, src_num_langs)
                n_copy = min(src_tensor.shape[0], dst_tensor.shape[0])
                d_copy = min(src_tensor.shape[1], dst_tensor.shape[1])
                patched = dst_tensor.clone()
                patched[:n_copy, :d_copy] = src_tensor[:n_copy, :d_copy].to(dtype=dst_tensor.dtype)
                updated_sd[dst_k] = patched
                loaded_keys.append(f"{dst_k}[partial:{n_copy}x{d_copy}]")
            else:
                skipped_shape.append(f"{dst_k} (dst={tuple(dst_tensor.shape)}, src={tuple(src_tensor.shape)})")
        else:
            missing_keys.append(dst_k)

    target_model.load_state_dict(updated_sd, strict=False)
    return WeightLoadReport(
        loaded_keys=loaded_keys,
        skipped_shape_mismatch=skipped_shape,
        missing_in_ckpt=missing_keys,
        source=str(resolved_path),
    )
