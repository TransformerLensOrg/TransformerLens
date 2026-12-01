"""HF submodule cache keywords must match the callee's declared forward signature."""

from __future__ import annotations

import copy
import inspect
import warnings

import pytest
import torch
from transformers.cache_utils import Cache

from tests.unit.model_bridge.test_caching_hooks_pos_slice_batch_dim import (
    _tiny_mla_bridge,
    _tiny_t5gemma2_bridge,
)
from transformer_lens.model_bridge import TransformerBridge


def _tiny_t5gemma_bridge() -> TransformerBridge:
    from transformers import (
        T5GemmaConfig,
        T5GemmaForConditionalGeneration,
        T5GemmaModuleConfig,
    )

    from transformer_lens.model_bridge.sources._bridge_builder import (
        build_bridge_from_module,
    )

    module_cfg = dict(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=32,
        sliding_window=8,
    )
    cfg = T5GemmaConfig(
        encoder=T5GemmaModuleConfig(**module_cfg),
        decoder=T5GemmaModuleConfig(**module_cfg),
        vocab_size=64,
    )
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    hf = T5GemmaForConditionalGeneration(cfg).eval()
    return build_bridge_from_module(
        hf,
        "T5GemmaForConditionalGeneration",
        hf_config=copy.deepcopy(cfg),
        tokenizer=None,
        device="cpu",
    ).eval()


def _run_decoder_only(bridge):
    return bridge.original_model(input_ids=torch.randint(3, 64, (1, 6)), use_cache=True)


def _run_encoder_decoder(bridge):
    return bridge.original_model(
        input_ids=torch.tensor([[3, 7, 11, 15, 19]]),
        decoder_input_ids=torch.tensor([[2, 5, 9, 13]]),
        use_cache=True,
    )


# (build bridge, HF callee that receives the cache, run a cached forward)
CASES = {
    "glm_moe_dsa_indexer": (
        lambda: _tiny_mla_bridge("GlmMoeDsa"),
        lambda b: b.original_model.model.layers[0].self_attn.original_component.indexer,
        _run_decoder_only,
    ),
    "t5gemma2_merged_attention": (
        _tiny_t5gemma2_bridge,
        lambda b: b.original_model.model.decoder.layers[0].self_attn.original_component,
        _run_encoder_decoder,
    ),
    "t5gemma_cross_attention": (
        _tiny_t5gemma_bridge,
        lambda b: b.original_model.model.decoder.layers[0].cross_attn.original_component,
        _run_encoder_decoder,
    ),
}


def _cache_kwarg_name(module: torch.nn.Module) -> str:
    params = inspect.signature(module.forward).parameters
    return "cache" if "cache" in params else "past_key_values"


def _output_cache(output):
    cache = getattr(output, "cache", None)
    if cache is None:
        cache = getattr(output, "past_key_values", None)
    assert isinstance(cache, Cache)
    return cache


@pytest.mark.parametrize("case", CASES)
def test_callee_receives_cache_under_declared_keyword(case):
    build, get_callee, run = CASES[case]
    bridge = build()
    callee = get_callee(bridge)
    expected_name = _cache_kwarg_name(callee)
    other_name = "past_key_values" if expected_name == "cache" else "cache"
    records = []
    handle = callee.register_forward_pre_hook(
        lambda _m, _a, kwargs: records.append(dict(kwargs)), with_kwargs=True
    )

    try:
        with warnings.catch_warnings(record=True) as caught, torch.no_grad():
            warnings.simplefilter("always")
            output = run(bridge)
    finally:
        handle.remove()

    cache = _output_cache(output)
    assert records, "the HF callee was not called"
    for kwargs in records:
        assert expected_name in kwargs
        assert other_name not in kwargs
        assert kwargs[expected_name] is cache
    deprecations = [
        str(w.message)
        for w in caught
        if issubclass(w.category, FutureWarning) and "past_key_values" in str(w.message)
    ]
    assert deprecations == []


@pytest.mark.parametrize("case", CASES)
def test_cache_reaches_callee_whose_signature_names_neither_keyword(case):
    build, get_callee, run = CASES[case]
    bridge = build()
    callee = get_callee(bridge)
    original_forward = callee.forward
    records = []

    # No functools.wraps: inspect.signature would follow __wrapped__ to the real names.
    def opaque_forward(*args, **kwargs):
        records.append(dict(kwargs))
        return original_forward(*args, **kwargs)

    callee.forward = opaque_forward
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore", FutureWarning)
        output = run(bridge)

    cache = _output_cache(output)
    assert records, "the HF callee was not called"
    for kwargs in records:
        assert kwargs.get("past_key_values") is cache
