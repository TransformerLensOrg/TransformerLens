"""return_type="predictions" decodes [MASK] tokens or a next-sentence head.

A causal LM's tokenizer has no mask token, so ``input_ids == mask_token_id`` selected nothing
and the call returned an empty string, which reads as "the model predicted nothing".
"""

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from transformer_lens.model_bridge.sources._bridge_builder import (
    build_bridge_from_module,
)


def _causal_bridge_without_mask_token():
    vocab = {"<unk>": 0, "<bos>": 1, "<eos>": 2, "hello": 3, "world": 4}
    raw = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<eos>",
    )
    config = GPT2Config(vocab_size=len(vocab), n_positions=16, n_embd=16, n_layer=1, n_head=2)
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    return build_bridge_from_module(
        GPT2LMHeadModel(config).eval(),
        "GPT2LMHeadModel",
        hf_config=config,
        tokenizer=tokenizer,
        device="cpu",
    )


def test_predictions_on_a_tokenizer_without_mask_token_raises() -> None:
    bridge = _causal_bridge_without_mask_token()
    assert bridge.tokenizer.mask_token_id is None

    with pytest.raises(ValueError, match="mask token"):
        bridge(torch.tensor([[1, 3, 4]]), return_type="predictions")
