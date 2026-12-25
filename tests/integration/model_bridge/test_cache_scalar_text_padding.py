"""Caching a single text prompt must not reinterpret its tokens as padding."""

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from transformer_lens.model_bridge.sources import build_bridge_from_module


@pytest.fixture(scope="module")
def bridge():
    vocab = {"[PAD]": 0, "[UNK]": 1, "a": 2, "b": 3, "[EOS]": 4}
    raw = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="[PAD]", unk_token="[UNK]", eos_token="[EOS]"
    )
    cfg = GPT2Config(vocab_size=16, n_positions=16, n_embd=16, n_layer=1, n_head=2)
    cfg._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3)
        hf = GPT2LMHeadModel(cfg).eval()
    return build_bridge_from_module(
        hf, "GPT2LMHeadModel", hf_config=cfg, tokenizer=tokenizer, device="cpu"
    ).eval()


@pytest.mark.parametrize("prompt", ["[PAD] a b", "a b"])
@pytest.mark.parametrize("explicit_mask", [False, True])
def test_cached_scalar_text_matches_direct_forward(bridge, prompt, explicit_mask):
    tokens = bridge.to_tokens(prompt, prepend_bos=False)
    mask = torch.ones_like(tokens) if explicit_mask else None
    if explicit_mask:
        mask[:, -1] = 0
    kwargs = dict(padding_side="left", prepend_bos=False, attention_mask=mask)
    with torch.no_grad():
        direct = bridge(prompt, **kwargs)
        cached, cache = bridge.run_with_cache(prompt, names_filter="hook_embed", **kwargs)

    torch.testing.assert_close(cached, direct)
    torch.testing.assert_close(cache.input_ids, tokens)


def test_cached_tensor_still_infers_left_padding(bridge):
    tokens = torch.tensor([[0, 2, 3]])
    with torch.no_grad():
        cached, _ = bridge.run_with_cache(tokens, names_filter="hook_embed", padding_side="left")
        masked = bridge(tokens, attention_mask=torch.tensor([[0, 1, 1]]))
        unmasked = bridge(tokens)

    torch.testing.assert_close(cached, masked)
    assert not torch.allclose(cached[:, -1], unmasked[:, -1])
