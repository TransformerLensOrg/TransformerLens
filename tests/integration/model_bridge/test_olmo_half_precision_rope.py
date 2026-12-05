"""OLMo-family bridge forward in half precision.

OLMo rotary modules return fp32 cos/sin and HF casts Q and K back to the model
dtype after RoPE. Without that cast the bridge's pattern stays fp32: an uncached
forward fails on the pattern @ V matmul, and a cached one promotes V through the
cache and runs attention in fp32.
"""

import copy

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM, DynamicCache

from transformer_lens.model_bridge.sources import build_bridge_from_module

_CONFIG = dict(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=64,
    vocab_size=128,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
)
_ARCHS = {
    "olmo": {},
    "olmo2": {},
    "flex_olmo": dict(num_experts=4, num_experts_per_tok=2),
}

# Half precision moves these log-probs by ~3e-2 (bf16) and ~4e-3 (fp16) against
# fp32; the bridge reproduces HF's half-precision forward exactly.
_HALF_ATOL = 1e-4


def _build(model_type, dtype):
    hf_config = AutoConfig.for_model(model_type, **_CONFIG, **_ARCHS[model_type])
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(hf_config, attn_implementation="eager").eval()
    with torch.no_grad():
        # Default init leaves logits near uniform, which would hide a dtype gap.
        for param in model.parameters():
            param.add_(0.1 * torch.randn_like(param))
    model = model.to(dtype)
    # The bridge wraps the model's own submodules, so the reference must be a separate copy.
    reference = copy.deepcopy(model)
    bridge = build_bridge_from_module(model, type(model).__name__, hf_config=hf_config).eval()
    return reference, bridge


def _log_probs(logits):
    return logits.float().log_softmax(-1)


@pytest.fixture(scope="module")
def tokens():
    return torch.randint(3, 128, (2, 9), generator=torch.Generator().manual_seed(1))


@pytest.mark.parametrize("model_type", list(_ARCHS))
@pytest.mark.parametrize("use_cache", [True, False], ids=["cached", "uncached"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_half_precision_forward_matches_hf(tokens, model_type, dtype, use_cache):
    reference, bridge = _build(model_type, dtype)
    with torch.no_grad():
        expected = reference(tokens, use_cache=use_cache).logits
        actual = bridge(tokens, use_cache=use_cache)
    assert actual.dtype == dtype
    torch.testing.assert_close(_log_probs(actual), _log_probs(expected), atol=_HALF_ATOL, rtol=0)


@pytest.mark.parametrize("model_type", list(_ARCHS))
def test_float32_forward_is_bit_identical_to_hf(tokens, model_type):
    reference, bridge = _build(model_type, torch.float32)
    with torch.no_grad():
        expected = reference(tokens).logits
        actual = bridge(tokens)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_cached_decode_step_matches_hf(tokens, dtype):
    reference, bridge = _build("olmo2", dtype)
    next_token = torch.randint(3, 128, (2, 1), generator=torch.Generator().manual_seed(2))
    hf_cache, bridge_cache = DynamicCache(), DynamicCache()
    with torch.no_grad():
        reference(tokens, past_key_values=hf_cache, use_cache=True)
        bridge(tokens, past_key_values=bridge_cache, use_cache=True)
        expected = reference(next_token, past_key_values=hf_cache, use_cache=True).logits
        actual = bridge(next_token, past_key_values=bridge_cache, use_cache=True)
    assert bridge_cache.layers[0].keys.dtype == dtype
    assert bridge_cache.layers[0].values.dtype == dtype
    torch.testing.assert_close(_log_probs(actual), _log_probs(expected), atol=_HALF_ATOL, rtol=0)
