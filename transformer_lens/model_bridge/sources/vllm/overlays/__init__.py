"""vLLM overlay registry.

One :class:`DecoderOnlyOverlay` handles every vLLM decoder-only model with the
conventional shape (Llama / Qwen / Mistral / Gemma / Phi3 / Qwen3 / Kimi / GLM /
…). It's the default for any architecture; per-architecture overlays land only
where a model breaks vLLM's conventional decoder-only shape (GPT-2, GPT-NeoX).
"""
from __future__ import annotations

from typing import Dict

from .base import AdapterOverlay
from .decoder_only import DecoderOnlyOverlay
from .gpt2 import GPT2Overlay
from .gpt_neox import GPTNeoXOverlay

DEFAULT_VLLM_OVERLAY: AdapterOverlay = DecoderOnlyOverlay()

# Keyed by the architecture name boot_vllm resolves from the HF config.
_OVERLAYS: Dict[str, AdapterOverlay] = {
    "GPT2LMHeadModel": GPT2Overlay(),
    "GPTNeoXForCausalLM": GPTNeoXOverlay(),
}


def get_overlay(architecture: str) -> AdapterOverlay:
    """Return the overlay for an architecture; falls back to the decoder-only default."""
    return _OVERLAYS.get(architecture, DEFAULT_VLLM_OVERLAY)


__all__ = [
    "AdapterOverlay",
    "DEFAULT_VLLM_OVERLAY",
    "DecoderOnlyOverlay",
    "GPT2Overlay",
    "GPTNeoXOverlay",
    "get_overlay",
]
