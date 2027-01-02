"""A BOS-only row keeps its BOS attended when BOS shares the pad token's id."""

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from transformer_lens import utilities as utils


def _tokenizer_with_bos_as_pad() -> PreTrainedTokenizerFast:
    words = ["<|endoftext|>"] + [f"w{i}" for i in range(9)]
    backend = Tokenizer(WordLevel({w: i for i, w in enumerate(words)}, unk_token="w0"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        unk_token="w0",
    )


@pytest.mark.parametrize("padding_side", ["right", "left"])
def test_mask_matches_tokenizer_mask_for_bos_only_row(padding_side: str) -> None:
    tokenizer = _tokenizer_with_bos_as_pad()
    encoded = tokenizer(
        ["<|endoftext|>", "<|endoftext|> w5 w6 w7"],
        return_tensors="pt",
        padding=True,
        padding_side=padding_side,
    )
    mask = utils.get_attention_mask(
        tokenizer, encoded["input_ids"], prepend_bos=True, padding_side=padding_side
    )
    assert mask.tolist() == encoded["attention_mask"].tolist()
