"""input_to_embed honours an explicit padding_side for a token tensor, as forward does."""

import pytest
import torch
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.model_bridge.sources import build_bridge_from_module

PROMPTS = ["Hello world, this is a test of the thing", "Hi there"]


@pytest.fixture(scope="module")
def bridge():
    tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    config = GPT2Config(vocab_size=len(tokenizer), n_positions=64, n_embd=32, n_layer=2, n_head=4)
    config._attn_implementation = "eager"
    with torch.random.fork_rng():
        torch.manual_seed(0)
        model = GPT2LMHeadModel(config).eval()
    return build_bridge_from_module(
        model,
        "GPT2LMHeadModel",
        hf_config=config,
        dtype=torch.float32,
        device="cpu",
        tokenizer=tokenizer,
    ).eval()


def test_padding_side_on_token_tensor_reaches_the_resumed_run(bridge):
    tokens = bridge.to_tokens(PROMPTS, padding_side="left")
    with torch.no_grad():
        expected = bridge(tokens, padding_side="left")
        resid, _, _, mask = bridge.input_to_embed(tokens, padding_side="left")
        resumed = bridge(resid, start_at_layer=0, attention_mask=mask)
    assert mask is not None
    torch.testing.assert_close(resumed, expected, rtol=0, atol=1e-5)


@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_bidirectional_model_gets_forwards_mask_on_either_side(padding_side):
    """forward masks right padding on a bidirectional model too, so input_to_embed must."""
    bert = TransformerBridge.boot_transformers(
        "hf-internal-testing/tiny-random-BertForMaskedLM", device="cpu", dtype=torch.float32
    ).eval()
    tokens = bert.to_tokens(PROMPTS, padding_side=padding_side)
    with torch.no_grad():
        expected = bert(tokens, padding_side=padding_side)
        resid, _, _, mask = bert.input_to_embed(tokens, padding_side=padding_side)
        resumed = bert(resid, start_at_layer=0, attention_mask=mask)
    assert mask is not None and not bool(mask.all())
    torch.testing.assert_close(resumed, expected, rtol=0, atol=1e-5)
