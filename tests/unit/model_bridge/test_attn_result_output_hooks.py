"""With ``use_attn_result`` on, the output projection's hook still fires.

The per-head path computes the attention output from ``W_O`` directly, so ``attn.o`` never ran
and ``attn.o.hook_out`` never fired. Bloom aliases ``hook_attn_out`` to ``attn.o.hook_out``
(its ``attn.hook_out`` includes the residual), so a hook on ``blocks.N.hook_attn_out`` silently
did nothing once ``use_attn_result`` was set.
"""

import copy
from typing import Any, Callable

import pytest
import torch
from transformers import AutoModelForCausalLM, BloomConfig, GPT2Config, LlamaConfig

from transformer_lens.model_bridge.sources import build_bridge_from_module

TOKENS = torch.tensor([[1, 17, 42, 9, 7, 33, 5, 20]])


def _bridge(architecture: str, config: Any) -> Any:
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        hf_model = AutoModelForCausalLM.from_config(config).eval()
        # HF initialises biases to zero; non-zero ones make the hooked value include b_O.
        with torch.no_grad():
            for name, param in hf_model.named_parameters():
                if name.endswith("bias"):
                    param.normal_()
    return build_bridge_from_module(
        hf_model, architecture, hf_config=copy.deepcopy(config), device="cpu"
    ).eval()


def _bloom() -> Any:
    return _bridge(
        "BloomForCausalLM", BloomConfig(vocab_size=64, hidden_size=32, n_layer=2, n_head=4)
    )


def _gpt2() -> Any:
    return _bridge(
        "GPT2LMHeadModel", GPT2Config(vocab_size=64, n_positions=32, n_embd=32, n_layer=2, n_head=4)
    )


def _llama() -> Any:
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )
    return _bridge("LlamaForCausalLM", config)


@pytest.mark.parametrize("make_bridge", [_bloom, _gpt2, _llama], ids=["bloom", "gpt2", "llama"])
def test_attn_o_hook_out_fires_and_matches_with_use_attn_result(
    make_bridge: Callable[[], Any],
) -> None:
    bridge = make_bridge()
    name = "blocks.0.attn.o.hook_out"
    with torch.no_grad():
        _, plain = bridge.run_with_cache(TOKENS, names_filter=name)
        bridge.set_use_attn_result(True)
        _, per_head = bridge.run_with_cache(TOKENS, names_filter=name)

    assert name in per_head
    torch.testing.assert_close(per_head[name], plain[name])


def test_bloom_hook_attn_out_patch_applies_with_use_attn_result() -> None:
    bridge = _bloom()

    def zero(activation: torch.Tensor, hook: Any) -> torch.Tensor:
        return torch.zeros_like(activation)

    hooks = [("blocks.0.hook_attn_out", zero)]
    with torch.no_grad():
        clean = bridge(TOKENS)
        ablated_plain = bridge.run_with_hooks(TOKENS, fwd_hooks=hooks)
        bridge.set_use_attn_result(True)
        ablated_per_head = bridge.run_with_hooks(TOKENS, fwd_hooks=hooks)

    assert not torch.allclose(ablated_per_head, clean)
    torch.testing.assert_close(ablated_per_head, ablated_plain)
