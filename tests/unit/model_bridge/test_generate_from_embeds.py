"""Generation from inputs_embeds follows transformers' ``generate``."""

import copy

import pytest
import torch
from transformers import (
    FalconH1Config,
    FalconH1ForCausalLM,
    GPT2Config,
    GPT2LMHeadModel,
    LlamaConfig,
    LlamaForCausalLM,
    MambaConfig,
    MambaForCausalLM,
)

from transformer_lens.model_bridge.sources import build_bridge_from_module

STEPS = 5
TOKENS = torch.tensor([[3, 4, 5, 6, 7], [8, 9, 10, 11, 12]])
ONE_PADDED_ROW = [[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]]


def _config(name):
    common = dict(vocab_size=32, hidden_size=32, num_hidden_layers=2)
    if name == "llama":
        config = LlamaConfig(
            **common, intermediate_size=64, num_attention_heads=4, initializer_range=0.5
        )
        return LlamaForCausalLM, config
    if name == "gpt2":
        config = GPT2Config(
            vocab_size=32, n_positions=32, n_embd=32, n_layer=2, n_head=4, initializer_range=0.5
        )
        return GPT2LMHeadModel, config
    if name == "falcon_h1":
        config = FalconH1Config(
            **common,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            mamba_d_ssm=32,
            mamba_n_heads=4,
            mamba_d_head=8,
            mamba_d_state=8,
            embedding_multiplier=3.0,
        )
        return FalconH1ForCausalLM, config
    return MambaForCausalLM, MambaConfig(**common, state_size=4)


@pytest.fixture(scope="module")
def pair(request):
    """The bridge and an untouched copy of the model it wraps."""
    model_class, config = _config(request.param)
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = model_class(config).eval()
    reference = copy.deepcopy(model)
    bridge = build_bridge_from_module(
        model, model_class.__name__, hf_config=config, dtype=torch.float32, device="cpu"
    )
    return bridge.eval(), reference


def _embed(reference, tokens):
    with torch.no_grad():
        return reference.get_input_embeddings()(tokens)


def _hf_generate(reference, **kwargs):
    return reference.generate(
        max_new_tokens=STEPS,
        do_sample=False,
        eos_token_id=[],
        pad_token_id=0,
        output_logits=True,
        return_dict_in_generate=True,
        **kwargs,
    )


def _bridge_generate(bridge, embeds, **kwargs):
    return bridge.generate(
        embeds,
        max_new_tokens=STEPS,
        do_sample=False,
        stop_at_eos=False,
        return_type="tokens",
        output_logits=True,
        verbose=False,
        **kwargs,
    )


def _assert_same(actual, expected):
    assert torch.equal(actual.sequences, expected.sequences[:, -STEPS:])
    for step in range(STEPS):
        torch.testing.assert_close(
            actual.logits[step], expected.logits[step], rtol=1e-5, atol=2e-5, msg=f"step {step}"
        )


@pytest.mark.parametrize("pair", ["llama", "gpt2", "mamba"], indirect=True)
@pytest.mark.parametrize("use_cache", [True, False])
@pytest.mark.parametrize(
    "mask",
    [
        pytest.param(ONE_PADDED_ROW, id="one_padded_row"),
        pytest.param(ONE_PADDED_ROW[:1], id="one_mask_for_all_rows"),
    ],
)
def test_left_padded_embeds_match_hf(pair, mask, use_cache):
    bridge, reference = pair
    embeds, mask = _embed(reference, TOKENS), torch.tensor(mask)
    expected = _hf_generate(reference, inputs_embeds=embeds, attention_mask=mask.expand(2, -1))

    actual = _bridge_generate(bridge, embeds, attention_mask=mask, use_past_kv_cache=use_cache)

    _assert_same(actual, expected)


@pytest.mark.parametrize("pair", ["llama"], indirect=True)
@pytest.mark.parametrize("length", [4, 6])
def test_mask_of_another_length_is_refused(pair, length):
    bridge, reference = pair
    with pytest.raises(ValueError, match="attention_mask"):
        _bridge_generate(
            bridge,
            _embed(reference, TOKENS),
            attention_mask=torch.ones(2, length, dtype=torch.long),
        )


@pytest.mark.parametrize("pair", ["falcon_h1"], indirect=True)
def test_new_tokens_are_scaled_like_token_input(pair):
    """Falcon-H1 scales the embeddings it looks up, and takes inputs_embeds as they are."""
    bridge, reference = pair
    embeds = _embed(reference, TOKENS) * reference.config.embedding_multiplier
    expected = _hf_generate(reference, input_ids=TOKENS)

    _assert_same(_bridge_generate(bridge, embeds), expected)


@pytest.mark.parametrize("pair", ["llama"], indirect=True)
def test_hf_generate_takes_embeds(pair):
    bridge, reference = pair
    embeds, mask = _embed(reference, TOKENS), torch.tensor(ONE_PADDED_ROW)
    expected = _hf_generate(reference, inputs_embeds=embeds, attention_mask=mask)

    actual = bridge.hf_generate(
        embeds,
        attention_mask=mask,
        max_new_tokens=STEPS,
        do_sample=False,
        stop_at_eos=False,
        output_logits=True,
        pad_token_id=0,
    )

    _assert_same(actual, expected)
