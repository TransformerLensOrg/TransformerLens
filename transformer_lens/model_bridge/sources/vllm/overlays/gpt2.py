"""Overlay for vLLM's GPT-2 (``GPT2LMHeadModel``).

vLLM loads GPT-2 checkpoints by their HF names, so its tree is ``transformer.wte``
/ ``transformer.wpe`` / ``transformer.h.{i}`` (``attn``, ``mlp``) /
``transformer.ln_f``, with ``lm_head`` tied to ``wte``. Compared with
:class:`DecoderOnlyOverlay`:

- ``pos_embed.hook_out``: learned positions, added to the token embedding in
  ``GPT2Model.forward``.
- ``blocks.{i}.hook_out``: a block returns the residual stream itself, not the
  fused ``(delta, residual)`` pair, so the plugin materializes nothing.
- ``ln_final.hook_normalized``: ``ln_f`` is a LayerNorm with bias; the driver
  subtracts the bias before dividing by the weight.
- No rotary embedding, hence no ``hook_rot_q`` / ``hook_rot_k``. Block and
  sublayer inputs stay non-fireable: the plugin hooks module outputs only.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from .decoder_only import DecoderOnlyOverlay


class GPT2Overlay(DecoderOnlyOverlay):
    """Overlay for vLLM's ``GPT2LMHeadModel``."""

    embed_path = "transformer.wte"
    layers_path = "transformer.h"
    attn_name = "attn"
    final_norm_path = "transformer.ln_f"

    def capture_specs(self, hf_config: Any) -> Dict[str, Tuple[str, int]]:
        specs = super().capture_specs(hf_config)
        specs["pos_embed.hook_out"] = ("transformer.wpe", hf_config.hidden_size)
        return specs

    def nonfiring_hooks(self) -> List[str]:
        return [name for name in super().nonfiring_hooks() if ".hook_rot_" not in name]
