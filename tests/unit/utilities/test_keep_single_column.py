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
    rows = [example["tokens"] for example in result]
    assert len(rows) > 0
    assert all(len(row) == 4 for row in rows)
