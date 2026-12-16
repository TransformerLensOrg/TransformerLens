"""CodeGen bridge forward in half precision with the fp32 sinusoidal table.

Loading with ``dtype=`` keeps CodeGen's ``embed_positions`` in fp32, so RoPE
promotes Q and K. With a cache, HF casts K back to the model dtype before the
update; the bridge must too, or the cache promotes V and ``out_proj`` gets fp32
input. Without a cache HF keeps K in fp32 before transformers 5.24 (from 5.24 it
casts Q and K back on every call), and so must the bridge.
"""

import copy

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM, DynamicCache
from transformers.models.codegen import modeling_codegen

from transformer_lens.model_bridge.sources import build_bridge_from_module

_CONFIG = dict(
    n_embd=64,
    n_layer=2,
    n_head=4,
    n_positions=64,
    rotary_dim=8,
    vocab_size=128,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
)

# transformers 5.24 (huggingface/transformers#50965) moved the table to
# CodeGenModel.rotary_emb and casts the rotated Q and K to the model dtype on every call.
_HF_524 = hasattr(modeling_codegen, "CodeGenRotaryEmbedding")

# Rounding K to the model dtype or not moves these log-probs by ~2e-3 (bf16) and
# ~5e-4 (fp16); the bridge reproduces HF's half-precision forward exactly.
_HALF_ATOL = 1e-4


def _build(dtype):
    hf_config = AutoConfig.for_model("codegen", **_CONFIG)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(
        hf_config, attn_implementation="eager", dtype=dtype
    ).eval()
    # The bridge wraps the model's own submodules, so the reference must be a separate copy.
    reference = copy.deepcopy(model)
    bridge = build_bridge_from_module(model, "CodeGenForCausalLM", hf_config=hf_config).eval()
    return reference, bridge


def _log_probs(logits):
    return logits.float().log_softmax(-1)


@pytest.fixture(scope="module")
def tokens():
    return torch.randint(3, 128, (2, 16), generator=torch.Generator().manual_seed(1))


@pytest.mark.parametrize("use_cache", [True, False], ids=["cached", "uncached"])
@pytest.mark.parametrize(
    "dtype,atol",
    [(torch.bfloat16, _HALF_ATOL), (torch.float16, _HALF_ATOL), (torch.float32, 1e-5)],
    ids=["bf16", "fp16", "fp32"],
)
def test_forward_matches_hf(tokens, dtype, atol, use_cache):
    model, bridge = _build(dtype)
    owner = model.transformer.rotary_emb if _HF_524 else model.transformer.h[0].attn
    assert owner.embed_positions.dtype == torch.float32
    with torch.no_grad():
        expected = model(tokens, use_cache=use_cache).logits
        actual = bridge(tokens, use_cache=use_cache)
    assert actual.dtype == dtype
    torch.testing.assert_close(_log_probs(actual), _log_probs(expected), atol=atol, rtol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_cached_decode_step_matches_hf(tokens, dtype):
    model, bridge = _build(dtype)
    next_token = torch.randint(3, 128, (2, 1), generator=torch.Generator().manual_seed(2))
    hf_cache, bridge_cache = DynamicCache(), DynamicCache()
    with torch.no_grad():
        model(tokens, past_key_values=hf_cache, use_cache=True)
        bridge(tokens, past_key_values=bridge_cache, use_cache=True)
        expected = model(next_token, past_key_values=hf_cache, use_cache=True).logits
        actual = bridge(next_token, past_key_values=bridge_cache, use_cache=True)
    assert bridge_cache.layers[0].keys.dtype == dtype
    assert bridge_cache.layers[0].values.dtype == dtype
    torch.testing.assert_close(_log_probs(actual), _log_probs(expected), atol=_HALF_ATOL, rtol=0)


@pytest.mark.parametrize(
    "use_cache,k_dtype",
    [(True, torch.bfloat16), (False, torch.bfloat16 if _HF_524 else torch.float32)],
    ids=["cached", "uncached"],
)
def test_hook_rot_k_shows_the_key_attention_uses(tokens, use_cache, k_dtype):
    _, bridge = _build(torch.bfloat16)
    with torch.no_grad():
        _, cache = bridge.run_with_cache(tokens, use_cache=use_cache)
    assert cache["blocks.0.attn.hook_rot_k"].dtype == k_dtype
