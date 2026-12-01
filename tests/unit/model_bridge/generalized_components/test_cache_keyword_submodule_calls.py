"""HF submodule cache keywords must match the callee's declared forward signature."""

from __future__ import annotations

import inspect
import warnings

import torch
from transformers.cache_utils import Cache

from tests.unit.model_bridge.test_caching_hooks_pos_slice_batch_dim import (
    _tiny_mla_bridge,
    _tiny_t5gemma2_bridge,
)


def _cache_kwarg_name(module: torch.nn.Module) -> str:
    params = inspect.signature(module.forward).parameters
    return "cache" if "cache" in params else "past_key_values"


def _record_kwargs(module: torch.nn.Module):
    records = []

    def hook(_module, _args, kwargs):
        records.append(dict(kwargs))

    handle = module.register_forward_pre_hook(hook, with_kwargs=True)
    return records, handle


def _output_cache(output):
    cache = getattr(output, "cache", None)
    if cache is None:
        cache = getattr(output, "past_key_values", None)
    return cache


def _assert_cache_reaches_callee(records, expected_name: str, cache: Cache) -> None:
    other_name = "past_key_values" if expected_name == "cache" else "cache"
    assert records, "the HF callee was not called"
    for kwargs in records:
        assert expected_name in kwargs
        assert other_name not in kwargs
        assert kwargs[expected_name] is cache


def _assert_no_past_key_values_future_warning(caught) -> None:
    messages = [
        str(warning.message)
        for warning in caught
        if issubclass(warning.category, FutureWarning) and "past_key_values" in str(warning.message)
    ]
    assert messages == []


def test_glm_moe_dsa_indexer_receives_cache_under_declared_keyword():
    bridge = _tiny_mla_bridge("GlmMoeDsa")
    hf_attn = bridge.original_model.model.layers[0].self_attn.original_component
    indexer = hf_attn.indexer
    assert indexer is not None
    expected_name = _cache_kwarg_name(indexer)
    records, handle = _record_kwargs(indexer)
    tokens = torch.randint(3, 64, (1, 6))

    try:
        with warnings.catch_warnings(record=True) as caught, torch.no_grad():
            warnings.simplefilter("always")
            output = bridge.original_model(input_ids=tokens, use_cache=True)
    finally:
        handle.remove()

    cache = _output_cache(output)
    assert isinstance(cache, Cache)
    _assert_cache_reaches_callee(records, expected_name, cache)
    _assert_no_past_key_values_future_warning(caught)


def test_t5gemma2_merged_attention_receives_cache_under_declared_keyword():
    bridge = _tiny_t5gemma2_bridge()
    self_attn = bridge.original_model.model.decoder.layers[0].self_attn.original_component
    assert self_attn is not None
    expected_name = _cache_kwarg_name(self_attn)
    records, handle = _record_kwargs(self_attn)
    enc = torch.tensor([[3, 7, 11, 15, 19]])
    dec = torch.tensor([[2, 5, 9, 13]])

    try:
        with warnings.catch_warnings(record=True) as caught, torch.no_grad():
            warnings.simplefilter("always")
            output = bridge.original_model(
                input_ids=enc,
                decoder_input_ids=dec,
                use_cache=True,
            )
    finally:
        handle.remove()

    cache = _output_cache(output)
    assert isinstance(cache, Cache)
    _assert_cache_reaches_callee(records, expected_name, cache)
    _assert_no_past_key_values_future_warning(caught)
