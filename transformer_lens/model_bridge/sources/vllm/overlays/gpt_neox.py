"""Overlay for vLLM's GPT-NeoX (``GPTNeoXForCausalLM``: the Pythia suite).

vLLM loads GPT-NeoX checkpoints by their HF names, so its tree is
``gpt_neox.embed_in`` / ``gpt_neox.layers.{i}`` (``attention``, ``mlp``) /
``gpt_neox.final_layer_norm`` / ``embed_out``. Compared with
:class:`DecoderOnlyOverlay`:

- ``blocks.{i}.hook_out``: a layer returns the residual stream itself (with
  Pythia's parallel attention and MLP already summed in), so the plugin
  materializes nothing.
- ``ln_final.hook_normalized``: ``final_layer_norm`` is a LayerNorm with bias;
  the driver subtracts the bias before dividing by the weight.
- The unembedding is ``embed_out``, not ``lm_head``.
- Block and sublayer inputs stay non-fireable: the plugin hooks module outputs
  only.
"""
from __future__ import annotations

from typing import Tuple

from .decoder_only import DecoderOnlyOverlay


class GPTNeoXOverlay(DecoderOnlyOverlay):
    """Overlay for vLLM's ``GPTNeoXForCausalLM``."""

    embed_path = "gpt_neox.embed_in"
    layers_path = "gpt_neox.layers"
    attn_name = "attention"
    final_norm_path = "gpt_neox.final_layer_norm"

    def unembed_paths(self) -> Tuple[str, ...]:
        return ("embed_out",)
