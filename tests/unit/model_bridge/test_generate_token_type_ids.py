"""token_type_ids reach every generation step, extended as HF's generate extends them."""

import copy

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from transformer_lens.model_bridge.sources import build_bridge_from_module

TOKENS = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
TOKEN_TYPE_IDS = torch.tensor([[0, 0, 7, 7], [3, 3, 3, 9]])


@pytest.fixture(scope="module")
def models():
    # A wide init makes segment embeddings move the greedy choice within a few steps.
    config = GPT2Config(
        vocab_size=32, n_positions=32, n_embd=16, n_layer=2, n_head=2, initializer_range=0.5
    )
    config._attn_implementation = "eager"
    with torch.random.fork_rng():
        torch.manual_seed(1)
        model = GPT2LMHeadModel(config).eval()
    reference = copy.deepcopy(model)
    bridge = build_bridge_from_module(
        model, "GPT2LMHeadModel", hf_config=config, dtype=torch.float32, device="cpu"
    ).eval()
    return bridge, reference


def _compare(models, tokens, cached, **kwargs):
    bridge, reference = models
    with torch.no_grad():
        expected = reference.generate(
            tokens,
            attention_mask=torch.ones_like(tokens),
            max_new_tokens=6,
            do_sample=False,
            use_cache=cached,
            output_logits=True,
            return_dict_in_generate=True,
            pad_token_id=0,
            **kwargs,
        )
    result = bridge.generate(
        tokens,
        max_new_tokens=6,
        do_sample=False,
        stop_at_eos=False,
        verbose=False,
        use_past_kv_cache=cached,
        output_logits=True,
        **kwargs,
    )
    assert torch.equal(result.sequences, expected.sequences)
    for actual, reference_logits in zip(result.logits, expected.logits, strict=True):
        torch.testing.assert_close(actual, reference_logits, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("cached", [False, True])
def test_single_prompt_matches_hf(models, cached):
    _compare(models, TOKENS[:1], cached, token_type_ids=TOKEN_TYPE_IDS[:1])


@pytest.mark.parametrize("cached", [False, True])
def test_batch_with_different_segments_matches_hf(models, cached):
    _compare(models, TOKENS, cached, token_type_ids=TOKEN_TYPE_IDS)


@pytest.mark.parametrize("cached", [False, True])
def test_without_token_type_ids_matches_hf(models, cached):
    _compare(models, TOKENS, cached)


@pytest.mark.parametrize("cached", [False, True])
def test_inputs_embeds_matches_hf(models, cached):
    bridge, reference = models
    tokens, token_type_ids = TOKENS[:1], TOKEN_TYPE_IDS[:1]
    with torch.no_grad():
        embeds = reference.get_input_embeddings()(tokens)
        expected = reference.generate(
            inputs_embeds=embeds,
            token_type_ids=token_type_ids,
            attention_mask=torch.ones_like(tokens),
            max_new_tokens=6,
            do_sample=False,
            use_cache=cached,
            output_logits=True,
            return_dict_in_generate=True,
            pad_token_id=0,
        )
    result = bridge.generate(
        embeds,
        token_type_ids=token_type_ids,
        max_new_tokens=6,
        do_sample=False,
        stop_at_eos=False,
        verbose=False,
        use_past_kv_cache=cached,
        return_type="tokens",
        output_logits=True,
    )
    assert torch.equal(result.sequences, expected.sequences)
    for actual, reference_logits in zip(result.logits, expected.logits, strict=True):
        torch.testing.assert_close(actual, reference_logits, rtol=1e-4, atol=1e-4)
