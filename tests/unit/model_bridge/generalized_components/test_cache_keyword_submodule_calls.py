"""HF submodule cache keywords must match the callee's declared forward signature."""

from __future__ import annotations

import copy
import inspect
import warnings

import torch
from transformers.cache_utils import Cache

from transformer_lens.model_bridge import TransformerBridge


def _tiny_glm_moe_dsa_bridge() -> TransformerBridge:
    from transformers import GlmMoeDsaConfig, GlmMoeDsaForCausalLM

    from transformer_lens.model_bridge.sources._bridge_builder import (
        build_bridge_from_module,
    )

    cfg = GlmMoeDsaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        q_lora_rank=16,
        kv_lora_rank=12,
        qk_nope_head_dim=8,
        qk_rope_head_dim=4,
        v_head_dim=8,
        first_k_dense_replace=1,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        max_position_embeddings=32,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
    )
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    hf = GlmMoeDsaForCausalLM(cfg).eval()
    return build_bridge_from_module(
        hf, "GlmMoeDsaForCausalLM", hf_config=copy.deepcopy(cfg), tokenizer=None, device="cpu"
    ).eval()


def _tiny_t5gemma2_bridge() -> TransformerBridge:
    from transformers import T5Gemma2Config, T5Gemma2ForConditionalGeneration
    from transformers.models.t5gemma2 import (
        T5Gemma2DecoderConfig,
        T5Gemma2EncoderConfig,
    )

    from transformer_lens.model_bridge.sources._bridge_builder import (
        build_bridge_from_module,
    )

    text_cfg = dict(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=32,
        sliding_window=8,
    )
    vision_cfg = dict(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        image_size=28,
        patch_size=14,
    )
    cfg = T5Gemma2Config(
        encoder=T5Gemma2EncoderConfig(text_config=text_cfg, vision_config=vision_cfg),
        decoder=T5Gemma2DecoderConfig(**dict(text_cfg, cross_attention_hidden_size=32)),
    )
    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    hf = T5Gemma2ForConditionalGeneration(cfg).eval()
    return build_bridge_from_module(
        hf,
        "T5Gemma2ForConditionalGeneration",
        hf_config=copy.deepcopy(cfg),
        tokenizer=None,
        device="cpu",
    ).eval()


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
    bridge = _tiny_glm_moe_dsa_bridge()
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
