"""Generic overlay for any decoder-only model vLLM supports.

vLLM's decoder-only models all share the same internal structure:
``model.embed_tokens`` / ``model.layers.{i}`` (each with ``self_attn`` and
``mlp`` submodules) / ``model.norm`` / ``lm_head``. This overlay hooks that
shared abstraction, so one file works for Llama, Qwen, Mistral, Gemma, Phi3,
Qwen3, Kimi, GLM, and every other model that inherits the standard shape.

Non-decoder-only architectures (Mamba SSM, T5 encoder-decoder, BERT, MoE
per-expert) break the convention and would need their own overlays. GPT-2 and
GPT-NeoX keep the shape under other module names: their overlays subclass this
one and override the paths below.

Two hooks capture different points than HF/HookedTransformer:

- ``blocks.{i}.hook_out``: vLLM's layer returns ``(mlp_delta, residual)``
  separately (fused-residual). The plugin's hook materializes the sum so the
  captured value matches HF's "post-MLP residual stream".
- ``ln_final.hook_normalized``: vLLM exposes ``x * rsqrt(var+eps) * weight``;
  HF/HT exposes the pre-weight value. The driver un-folds the user-facing
  capture (÷ weight, or ÷ (1 + weight) for Gemma) so the cache matches
  ``boot_transformers``, and edits act on that same pre-weight value; logit
  reconstruction consumes the raw post-weight value internally. If the norm
  weight is unreachable the driver warns, serves the raw post-weight value and
  edits that.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from .base import AdapterOverlay


class DecoderOnlyOverlay(AdapterOverlay):
    """Default overlay for vLLM decoder-only models."""

    embed_path = "model.embed_tokens"
    layers_path = "model.layers"
    attn_name = "self_attn"
    mlp_name = "mlp"
    final_norm_path = "model.norm"

    def capture_specs(self, hf_config: Any) -> Dict[str, Tuple[str, int]]:
        d_model = hf_config.hidden_size
        n_layers = hf_config.num_hidden_layers
        # unembed.hook_out is intentionally NOT captured here — vLLM's sampler
        # computes logits via a direct matmul on the final hidden state and
        # never invokes lm_head.__call__, so register_forward_hook on lm_head
        # would install but never fire. See nonfiring_hooks() below; the
        # driver synthesizes the next-token logits from vLLM's sampler output.
        specs: Dict[str, Tuple[str, int]] = {
            "embed.hook_out": (self.embed_path, d_model),
            "ln_final.hook_normalized": (self.final_norm_path, d_model),
        }
        for i in range(n_layers):
            layer = f"{self.layers_path}.{i}"
            specs[f"blocks.{i}.hook_out"] = (layer, d_model)
            specs[f"blocks.{i}.attn.hook_out"] = (f"{layer}.{self.attn_name}", d_model)
            specs[f"blocks.{i}.mlp.hook_out"] = (f"{layer}.{self.mlp_name}", d_model)
        return specs

    def nonfiring_hooks(self) -> List[str]:
        # vLLM's universal fused-kernel limitations — PagedAttention fuses the
        # QK^T → softmax → attn-weight path; QKVParallelLinear fuses RoPE inside
        # the projection. Same restriction on every decoder-only model.
        return [
            "blocks.{i}.attn.hook_pattern",
            "blocks.{i}.attn.hook_attn_scores",
            "blocks.{i}.attn.hook_rot_q",
            "blocks.{i}.attn.hook_rot_k",
            # Head-split projections live inside the fused QKVParallelLinear /
            # RowParallelLinear kernels — unobservable per-head.
            "blocks.{i}.attn.hook_q",
            "blocks.{i}.attn.hook_k",
            "blocks.{i}.attn.hook_v",
            "blocks.{i}.attn.hook_z",
            # Block/MLP inputs: vLLM passes (hidden, residual) fused between layers,
            # so the HF-convention pre-block/pre-MLP stream is never materialized.
            "blocks.{i}.hook_in",
            "blocks.{i}.mlp.hook_in",
            "blocks.{i}.attn.hook_in",
            # vLLM's sampler bypasses lm_head.__call__ — capture-via-forward-hook
            # never fires; driver synthesizes argmax-matching logits from the
            # sampler's returned token.
            "unembed.hook_out",
        ]
