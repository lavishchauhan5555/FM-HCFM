from __future__ import annotations

import builtins

import pytest

from fd_hcfm.codec.mimi_wrapper import MimiCodecWrapper
from fd_hcfm.config import CodecConfig, SpeakerEncoderConfig
from fd_hcfm.models.speaker_encoder import SpeakerEncoder


def test_auto_backends_fail_instead_of_using_untrained_fallbacks(monkeypatch) -> None:
    original_import = builtins.__import__

    def reject_pretrained_backends(name, *args, **kwargs):
        if name.startswith(("moshi", "transformers", "speechbrain")):
            raise ModuleNotFoundError(name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_pretrained_backends)
    with pytest.raises(RuntimeError, match="select backend='mock' explicitly"):
        MimiCodecWrapper._load_backend(CodecConfig(backend="auto"))
    with pytest.raises(RuntimeError, match="select backend='builtin' explicitly"):
        SpeakerEncoder._load_backend(SpeakerEncoderConfig(backend="auto"))
