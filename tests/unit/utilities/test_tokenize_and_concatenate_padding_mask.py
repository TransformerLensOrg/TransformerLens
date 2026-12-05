"""Padding added by tokenize_and_concatenate is masked, and evaluate_on_dataset leaves it unscored."""

import pytest
import torch
import torch.nn.functional as F
from datasets import Dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.evals import evaluate_on_dataset
from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.utilities import tokenize_and_concatenate

MAX_LENGTH = 16
DOCS = ["Hello there", "world"]


@pytest.fixture
def tokenizer():
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    assert tokenizer.pad_token is None, "GPT-2 pads with EOS"
    return tokenizer


def _real_tokens(tokenizer, add_bos_token: bool) -> list[int]:
    """The packed text before padding: docs joined by EOS, optionally behind BOS."""
    eos = tokenizer.eos_token_id
    tokens = [*tokenizer.encode(DOCS[0]), eos, *tokenizer.encode(DOCS[1])]
    return [tokenizer.bos_token_id, *tokens] if add_bos_token else tokens


def _pack(tokenizer, add_bos_token: bool = True, **kwargs):
    return tokenize_and_concatenate(
        Dataset.from_dict({"text": DOCS}),
        tokenizer,
        max_length=MAX_LENGTH,
        add_bos_token=add_bos_token,
        num_proc=None,
        **kwargs,
    )


@pytest.mark.parametrize("add_bos_token", [True, False])
def test_mask_marks_exactly_the_padding_when_eos_pads_and_occurs_in_text(
    tokenizer, add_bos_token: bool
) -> None:
    """EOS is the pad ID and also joins the docs (and is GPT-2's BOS); only the tail is masked."""
    real = _real_tokens(tokenizer, add_bos_token)
    n_pad = MAX_LENGTH - len(real)
    assert n_pad > 0
    assert tokenizer.eos_token_id in real

    row = _pack(tokenizer, add_bos_token)[0]

    assert row["tokens"].dtype == torch.int64
    assert row["tokens"].tolist() == real + [tokenizer.eos_token_id] * n_pad
    assert row["attention_mask"].tolist() == [1] * len(real) + [0] * n_pad


def test_mask_is_all_ones_on_unpadded_rows(tokenizer) -> None:
    """Rows cut from a long text carry no padding, and their tokens are the text itself."""
    text = "word " * 100
    result = tokenize_and_concatenate(
        Dataset.from_dict({"text": [text]}), tokenizer, max_length=MAX_LENGTH, num_proc=None
    )
    clean = tokenizer.encode(text)

    assert len(result) == len(clean) // (MAX_LENGTH - 1)
    for i, row in enumerate(result):
        chunk = clean[i * (MAX_LENGTH - 1) : (i + 1) * (MAX_LENGTH - 1)]
        assert row["tokens"].tolist() == [tokenizer.bos_token_id, *chunk]
        assert row["attention_mask"].tolist() == [1] * MAX_LENGTH


def test_streaming_rows_carry_the_mask(tokenizer) -> None:
    """The IterableDataset path yields the same mask as the arrow path."""
    real = _real_tokens(tokenizer, add_bos_token=True)
    iterable = Dataset.from_dict({"text": DOCS}).to_iterable_dataset()

    rows = list(
        tokenize_and_concatenate(
            iterable, tokenizer, streaming=True, max_length=MAX_LENGTH, set_format=False
        )
    )

    assert len(rows) == 1
    assert list(rows[0]["tokens"]) == real + [tokenizer.eos_token_id] * (MAX_LENGTH - len(real))
    assert list(rows[0]["attention_mask"]) == [1] * len(real) + [0] * (MAX_LENGTH - len(real))


def _bridge(d_vocab: int) -> TransformerBridge:
    cfg = TransformerBridgeConfig(
        d_model=16,
        d_head=4,
        n_heads=4,
        n_layers=1,
        n_ctx=MAX_LENGTH,
        d_vocab=d_vocab,
        d_mlp=32,
        act_fn="gelu",
        normalization_type="LN",
        seed=3,
        initializer_range=0.2,
        device="cpu",
    )
    return TransformerBridge.boot_native(cfg)


def _hand_loss(model: TransformerBridge, tokens: list[int]) -> float:
    """Mean next-token cross entropy over a sequence with no padding."""
    tokens_t = torch.tensor([tokens])
    logits = model(tokens_t, return_type="logits")
    return F.cross_entropy(logits[0, :-1], tokens_t[0, 1:]).item()


def test_evaluate_on_dataset_scores_only_real_tokens(tokenizer) -> None:
    """A padded row's loss equals the loss over its text alone."""
    model = _bridge(tokenizer.vocab_size)
    real = _real_tokens(tokenizer, add_bos_token=True)
    expected = _hand_loss(model, real)
    padded_loss = _hand_loss(model, _pack(tokenizer)[0]["tokens"].tolist())
    # The guard needs scoring the padding to move the loss well past the tolerance.
    assert abs(padded_loss - expected) > 0.1

    loss = evaluate_on_dataset(model, DataLoader(_pack(tokenizer), batch_size=1))

    assert loss == pytest.approx(expected, abs=1e-5)


def test_evaluate_on_dataset_accepts_a_tokens_only_dataset(tokenizer) -> None:
    """Datasets built without tokenize_and_concatenate need not carry a mask."""
    model = _bridge(tokenizer.vocab_size)
    tokens = tokenizer.encode("word " * MAX_LENGTH)[:MAX_LENGTH]
    dataset = Dataset.from_dict({"tokens": [tokens]})
    dataset.set_format(type="torch", columns=["tokens"])

    loss = evaluate_on_dataset(model, DataLoader(dataset, batch_size=1))

    assert loss == pytest.approx(_hand_loss(model, tokens), abs=1e-5)
