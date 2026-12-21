"""fold_value_biases on grouped-query and multi-query models with a value bias.

The split value bias holds one entry per KV head, not per query head. It was reshaped to
[n_heads, d_head] before being repeated across the query heads, which raised for any model
with fewer KV heads than query heads.
"""

import copy
from typing import Any, Callable

import pytest
import torch
from transformers import (
    AutoModelForCausalLM,
    GPTBigCodeConfig,
    LlamaConfig,
    Olmo2Config,
)

from transformer_lens.model_bridge.sources import build_bridge_from_module

TOKENS = torch.tensor([[1, 17, 42, 9, 7, 33]])


def _hf_and_bridge(architecture: str, config: Any) -> tuple[Any, Any]:
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        hf_model = AutoModelForCausalLM.from_config(config).eval()
        # HF initialises biases to zero; a non-zero value bias is what fold_value_biases moves.
        with torch.no_grad():
            for name, param in hf_model.named_parameters():
                if name.endswith("bias"):
                    param.normal_()
    bridge = build_bridge_from_module(
        copy.deepcopy(hf_model), architecture, hf_config=copy.deepcopy(config), device="cpu"
    ).eval()
    return hf_model, bridge


def _llama_gqa() -> tuple[Any, Any]:
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        attention_bias=True,
    )
    return _hf_and_bridge("LlamaForCausalLM", config)


def _gpt_bigcode_mqa() -> tuple[Any, Any]:
    config = GPTBigCodeConfig(vocab_size=64, n_embd=32, n_layer=2, n_head=4, n_positions=32)
    return _hf_and_bridge("GPTBigCodeForCausalLM", config)


def _olmo2_gqa() -> tuple[Any, Any]:
    config = Olmo2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=32,
        attention_bias=True,
    )
    return _hf_and_bridge("Olmo2ForCausalLM", config)


@pytest.mark.parametrize(
    ("make", "fold_ln"),
    [(_llama_gqa, False), (_gpt_bigcode_mqa, False), (_olmo2_gqa, True)],
    ids=["llama-gqa-no-fold-ln", "gpt-bigcode-mqa-no-fold-ln", "olmo2-gqa-defaults"],
)
def test_compatibility_mode_folds_a_kv_head_value_bias(
    make: Callable[[], tuple[Any, Any]], fold_ln: bool
) -> None:
    hf_model, bridge = make()
    cfg = bridge.cfg
    group = cfg.n_heads // cfg.n_key_value_heads
    attn = "blocks.0.attn"
    state = bridge.state_dict()
    b_v_before = state[f"{attn}.v.bias"].clone()
    b_o_before = state[f"{attn}.o.bias"].clone()
    w_o = state[f"{attn}.o.weight"].clone()  # [d_model, n_heads * d_head]
    assert b_v_before.abs().max() > 0, "the test needs a non-zero value bias"

    # Centering the writing weights also rewrites b_O on LayerNorm models; turn it off so the
    # only change to b_O below is the folded value bias.
    bridge.enable_compatibility_mode(
        disable_warnings=True, fold_ln=fold_ln, center_writing_weights=False
    )

    with torch.no_grad():
        expected = hf_model(TOKENS).logits.log_softmax(-1)
        actual = bridge(TOKENS).log_softmax(-1)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    # Logit parity alone also holds if the fold is skipped, so check the bias moved: b_V is
    # zeroed and b_O absorbs each query head's share of its KV head's bias through W_O.
    state = bridge.state_dict()
    assert torch.count_nonzero(state[f"{attn}.v.bias"]) == 0
    per_query_head = b_v_before.reshape(-1, cfg.d_head).repeat_interleave(group, dim=0)
    expected_b_o = b_o_before + w_o @ per_query_head.reshape(-1)
    assert not torch.allclose(state[f"{attn}.o.bias"], b_o_before)
    torch.testing.assert_close(state[f"{attn}.o.bias"], expected_b_o, atol=1e-5, rtol=1e-5)
