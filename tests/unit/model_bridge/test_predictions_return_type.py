"""return_type="predictions" decodes [MASK] tokens or a next-sentence head.

A causal LM's tokenizer has no mask token, so ``input_ids == mask_token_id`` selected nothing
and the call returned an empty string, which reads as "the model predicted nothing".
"""

import copy

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    BertConfig,
    BertForMaskedLM,
    GPT2Config,
    GPT2LMHeadModel,
    PreTrainedTokenizerFast,
)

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


def _masked_bridge_with_mask_token():
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "[MASK]": 4, "hello": 5, "world": 6}
    raw = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    raw.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )
    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=16,
    )
    torch.manual_seed(0)
    return build_bridge_from_module(
        BertForMaskedLM(config).eval(),
        "BertForMaskedLM",
        hf_config=copy.deepcopy(config),
        tokenizer=tokenizer,
        device="cpu",
    )


def test_predictions_on_a_masked_input_return_the_mask_prediction() -> None:
    bridge = _masked_bridge_with_mask_token()
    tokens = torch.tensor([[2, 5, 4, 6, 3]])  # [CLS] hello [MASK] world [SEP]

    with torch.no_grad():
        logits = bridge(tokens, return_type="logits")
        prediction = bridge(tokens, return_type="predictions")

    expected = bridge.tokenizer.decode(logits[0, 2].argmax(dim=-1))
    assert expected != ""
    assert prediction == expected


@pytest.mark.parametrize(
    "tokens",
    [
        torch.tensor([[2, 5, 6, 3]]),  # [CLS] hello world [SEP]: no [MASK]
        torch.tensor([[2, 5, 4, 3], [2, 5, 6, 3]]),  # second prompt of the batch has no [MASK]
    ],
    ids=["single-prompt", "batch-with-one-unmasked"],
)
def test_predictions_with_a_prompt_that_has_no_mask_raises(tokens: torch.Tensor) -> None:
    bridge = _masked_bridge_with_mask_token()
    assert bridge.tokenizer.mask_token_id is not None

    with pytest.raises(ValueError, match="no mask token"):
        bridge(tokens, return_type="predictions")
