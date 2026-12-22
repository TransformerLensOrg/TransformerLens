"""Tests for ``keep_single_column`` and its use in ``tokenize_and_concatenate``."""

from datasets import Dataset, IterableDataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from transformer_lens import utilities as utils
from transformer_lens.utilities.hf_utils import keep_single_column


def _schemaless_iterable_dataset() -> IterableDataset:
    """An IterableDataset with no schema, as from_generator or streamed JSON give."""

    def generate():
        for i in range(3):
            yield {"text": "a b c d e f g h", "meta": i}

    dataset = IterableDataset.from_generator(generate)
    assert dataset.features is None
    return dataset


def _ragged_iterable_dataset() -> IterableDataset:
    """A schema-less IterableDataset whose later examples gain a column the first lacks."""

    def generate():
        yield {"text": "a b c d e f g h"}
        yield {"text": "a b c d e f g h", "meta": 1}
        yield {"text": "a b c d e f g h", "meta": 2}

    dataset = IterableDataset.from_generator(generate)
    assert dataset.features is None
    return dataset


# Three 8-token documents joined by EOS (id 2) give 26 tokens; with max_length=4 each row is a BOS
# (id 1) plus 3 tokens, so 24 tokens fill exactly 8 rows.
_EXPECTED_ROWS = [
    [1, 3, 4, 5],
    [1, 6, 7, 8],
    [1, 9, 10, 2],
    [1, 3, 4, 5],
    [1, 6, 7, 8],
    [1, 9, 10, 2],
    [1, 3, 4, 5],
    [1, 6, 7, 8],
]


def _tokenizer() -> PreTrainedTokenizerFast:
    vocab = {token: i for i, token in enumerate(["<unk>", "<s>", "</s>", *"abcdefgh"])}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="<unk>", bos_token="<s>", eos_token="</s>"
    )


def test_keep_single_column_arrow_dataset():
    dataset = Dataset.from_dict({"text": ["x"], "meta": [1], "other": [2]})
    assert keep_single_column(dataset, "text").column_names == ["text"]


def test_keep_single_column_iterable_dataset_without_features():
    result = keep_single_column(_schemaless_iterable_dataset(), "text")
    assert [list(example) for example in result] == [["text"]] * 3


def test_tokenize_and_concatenate_iterable_dataset_without_features():
    result = utils.tokenize_and_concatenate(
        _schemaless_iterable_dataset(),
        _tokenizer(),
        streaming=True,
        max_length=4,
        set_format=False,
    )
    examples = list(result)
    assert all("text" not in example and "meta" not in example for example in examples)
    assert [list(example["tokens"]) for example in examples] == _EXPECTED_ROWS


def test_keep_single_column_iterable_dataset_with_ragged_columns():
    result = keep_single_column(_ragged_iterable_dataset(), "text")
    assert list(result) == [{"text": "a b c d e f g h"}] * 3


def test_tokenize_and_concatenate_iterable_dataset_with_ragged_columns():
    result = utils.tokenize_and_concatenate(
        _ragged_iterable_dataset(),
        _tokenizer(),
        streaming=True,
        max_length=4,
        set_format=False,
    )
    examples = list(result)
    assert all("text" not in example and "meta" not in example for example in examples)
    assert [list(example["tokens"]) for example in examples] == _EXPECTED_ROWS
