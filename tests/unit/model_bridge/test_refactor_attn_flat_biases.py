"""refactor_factored_attn_matrices on adapters that keep the HF flat Q/K/V bias layout.

OPT and Bloom define no bias conversion, so b_Q, b_K and b_V reach the refactor as
[n_heads * d_head]. The refactor indexed them as [n_heads, d_head] and raised unless
fold_ln had already reshaped them.
"""

import copy
from typing import Any, Callable

import pytest
import torch
from transformers import AutoModelForCausalLM, BloomConfig, OPTConfig

from transformer_lens.model_bridge.sources import build_bridge_from_module

TOKENS = torch.tensor([[2, 17, 42, 9, 7, 33]])


def _hf_and_bridge(architecture: str, config: Any) -> tuple[Any, Any]:
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        hf_model = AutoModelForCausalLM.from_config(config).eval()
        # HF initialises biases to zero; non-zero ones are what the refactor must carry.
        # Init-scale Q/K weights give near-uniform attention, where b_Q barely moves the
        # logits, so scale them up until attention is peaked and each head's bias matters.
        with torch.no_grad():
            for name, param in hf_model.named_parameters():
                if name.endswith("bias"):
                    param.normal_(std=0.5)
                elif any(key in name for key in ("q_proj", "k_proj", "query_key_value")):
                    param.normal_(std=1.0)
    bridge = build_bridge_from_module(
        copy.deepcopy(hf_model), architecture, hf_config=copy.deepcopy(config), device="cpu"
    ).eval()
    return hf_model, bridge


def _opt() -> tuple[Any, Any]:
    config = OPTConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        ffn_dim=64,
        num_attention_heads=4,
        max_position_embeddings=64,
        word_embed_proj_dim=32,
    )
    return _hf_and_bridge("OPTForCausalLM", config)


def _bloom() -> tuple[Any, Any]:
    return _hf_and_bridge(
        "BloomForCausalLM", BloomConfig(vocab_size=64, hidden_size=32, n_layer=2, n_head=4)
    )


@pytest.mark.parametrize("fold_ln", [False, True], ids=["no-fold-ln", "fold-ln"])
@pytest.mark.parametrize("make", [_opt, _bloom], ids=["opt", "bloom"])
def test_refactor_keeps_logits_with_flat_qkv_biases(
    make: Callable[[], tuple[Any, Any]], fold_ln: bool
) -> None:
    hf_model, bridge = make()
    # fold_value_biases would zero b_V before the refactor, so keep it to refactor a real b_V.
    bridge.enable_compatibility_mode(
        disable_warnings=True,
        fold_ln=fold_ln,
        fold_value_biases=False,
        refactor_factored_attn_matrices=True,
    )

    with torch.no_grad():
        expected = hf_model(TOKENS).logits.log_softmax(-1)
        actual = bridge(TOKENS).log_softmax(-1)

    # Heads are distinguishable only through their own biases, so a bias reshaped in the
    # wrong head order changes the logits.
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
