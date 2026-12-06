"""tokenize_utils.

This module contains utility functions related to tokenization
"""

from __future__ import annotations

import os
from copy import deepcopy
from typing import Any, Optional, Sequence, cast

import einops
import numpy as np
import torch
from datasets.arrow_dataset import Dataset
from datasets.iterable_dataset import IterableDataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase, PreTrainedTokenizerFast

from transformer_lens.utilities.hf_utils import keep_single_column
from transformer_lens.utilities.tensors import get_cumsum_along_dim


def readout_token_exclusions(
    tokenizer: Any, vocab_size: int, *, keep_token_ids: Sequence[int] = ()
) -> list[int]:
    """Ids whose individual decode contains no Unicode letter or digit.

    Scan the LM-head width, not ``len(tokenizer)``, to include padded output
    rows that decode to an empty string. Special tokens are treated like any
    other decoded text. ``keep_token_ids`` spares scored symbols (e.g. ``+``).
    This builds a ranking policy; it does not modify the tokenizer or logits.
    """
    if (
        isinstance(vocab_size, bool)
        or not isinstance(vocab_size, (int, np.integer))
        or vocab_size < 1
    ):
        raise ValueError("vocab_size must be a positive integer")
    kept = set()
    for token in keep_token_ids:
        if (
            isinstance(token, bool)
            or not isinstance(token, (int, np.integer))
            or not 0 <= token < vocab_size
        ):
            raise ValueError("keep_token_ids must contain integer ids within vocab_size")
        kept.add(int(token))
    if callable(getattr(tokenizer, "batch_decode", None)):
        decoded = tokenizer.batch_decode([[token] for token in range(vocab_size)])
    else:
        decoded = [tokenizer.decode([token]) for token in range(vocab_size)]
    return [
        token
        for token, text in enumerate(decoded)
        if token not in kept and not any(char.isalnum() for char in text)
    ]


def tokenize_and_concatenate(
    dataset: Dataset | IterableDataset,
    tokenizer: PreTrainedTokenizerBase,
    streaming: bool = False,
    max_length: int = 1024,
    column_name: str = "text",
    add_bos_token: bool = True,
    num_proc: Optional[int] = 10,
    set_format: bool = True,
) -> Dataset | IterableDataset:
    """Tokenize each document, join with token-level EOS between docs, and reshape into ``(batch, sequence_length)`` rows.

    Useful for training language models on a large text corpus without per-doc
    truncation or padding. Absolute-position-embedding models also benefit by
    avoiding early-token bias (e.g. news articles starting with "CNN").

    Args:
        dataset: The dataset to tokenize. Accepts both arrow ``Dataset`` and
            ``IterableDataset`` (e.g. when loaded with ``streaming=True``).
        tokenizer (PreTrainedTokenizerBase): The tokenizer. Must have ``bos_token_id`` and ``eos_token_id``.
        streaming (bool, optional): If True, avoids parallelism. Defaults to False.
        max_length (int, optional): The length of the context window of the sequence. Defaults to 1024.
        column_name (str, optional): The name of the text column in the dataset. Defaults to 'text'.
        add_bos_token (bool, optional): Whether to prepend ``bos_token_id`` to each output row. Defaults to True.
        num_proc (int, optional): Number of processes for parallel tokenization. ``None``
            runs in-process -- datasets forks a dill-pickling pool for any int, 1 included.
            Ignored when ``streaming=True``. Defaults to 10.
        set_format (bool, optional): If True, calls ``set_format(type="torch")`` on the result. Set False
            for ``IterableDataset`` (which doesn't support format setting); wrap the output in
            ``(torch.LongTensor(ex["tokens"]) for ex in tokenized_dataset)`` instead. Defaults to True.

    Returns:
        Tokenized dataset with a ``"tokens"`` column of token sequences and an ``"attention_mask"``
        column that is 0 on padding and 1 elsewhere. If a batch has too few tokens to fill one
        row, it is padded with the tokenizer's pad ID, or its EOS ID if no pad token is
        configured. Returns the same dataset type as the input.
    """
    dataset = keep_single_column(dataset, column_name)
    padding_id = tokenizer.pad_token_id
    if padding_id is None:
        # Adding a pad token here would give it an ID the model may have no embedding for.
        padding_id = tokenizer.eos_token_id
    seq_len = max_length - 1 if add_bos_token else max_length
    if seq_len < 1:
        # A row needs room for one text token; the BOS token takes one slot of max_length.
        raise ValueError(
            f"max_length must be at least {2 if add_bos_token else 1} "
            f"(add_bos_token={add_bos_token}), got {max_length}."
        )

    # Long docs legitimately exceed model_max_length; we slice into rows after.
    _deprecation_warnings_saved = None
    if hasattr(tokenizer, "deprecation_warnings"):
        _deprecation_warnings_saved = tokenizer.deprecation_warnings.copy()
        tokenizer.deprecation_warnings[
            "sequence-length-is-longer-than-the-specified-maximum"
        ] = False

    def tokenize_function(examples: Any) -> dict[str, np.ndarray]:
        text = examples[column_name]
        assert tokenizer.eos_token is not None, "Tokenizer must have an EOS token."
        empty = {
            "tokens": np.array([], dtype=np.int64),
            "attention_mask": np.array([], dtype=np.int64),
        }
        if not text:
            return empty

        # Per-doc tokenization with explicit token-level EOS — string chunking
        # could cut tokens mid-doc (#1133); add_special_tokens=False prevents
        # SentencePiece tokenizers from scattering auto-BOS/EOS per call.
        encoded = tokenizer(text, add_special_tokens=False)["input_ids"]
        eos_id = tokenizer.eos_token_id
        pieces: list[np.ndarray] = []
        for i, row in enumerate(encoded):
            pieces.append(np.asarray(row, dtype=np.int64))
            if i < len(encoded) - 1:
                pieces.append(np.array([eos_id], dtype=np.int64))
        if not pieces:
            return empty
        tokens = np.concatenate(pieces)
        num_tokens = len(tokens)

        if num_tokens < seq_len:
            num_batches = 1
            tokens = tokens[:seq_len]
            # Marked by position: the pad ID can be EOS, which also occurs in the text.
            attention_mask = (np.arange(seq_len) < len(tokens)).astype(np.int64)
            if len(tokens) < seq_len:
                tokens = np.concatenate(
                    [tokens, np.full(seq_len - len(tokens), padding_id)], axis=0
                )
        else:
            num_batches = num_tokens // seq_len
            tokens = tokens[: seq_len * num_batches]
            attention_mask = np.ones(seq_len * num_batches, dtype=np.int64)

        tokens = einops.rearrange(
            tokens, "(batch seq) -> batch seq", batch=num_batches, seq=seq_len
        )
        attention_mask = attention_mask.reshape(num_batches, seq_len)
        if add_bos_token:
            prefix = np.full((num_batches, 1), tokenizer.bos_token_id)
            tokens = np.concatenate([prefix, tokens], axis=1)
            attention_mask = np.concatenate(
                [np.ones((num_batches, 1), dtype=np.int64), attention_mask], axis=1
            )
        return {"tokens": tokens, "attention_mask": attention_mask}

    try:
        # IterableDataset.map() rejects `num_proc` outright (even None), so we
        # spread the kwarg conditionally rather than always passing it.
        tokenized_dataset = dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=[column_name],
            **({"num_proc": num_proc} if not streaming else {}),
        )
    finally:
        if _deprecation_warnings_saved is not None:
            tokenizer.deprecation_warnings.clear()
            tokenizer.deprecation_warnings.update(_deprecation_warnings_saved)
    if set_format:
        tokenized_dataset.set_format(type="torch", columns=["tokens", "attention_mask"])
    return tokenized_dataset


def _enable_bos_in_memory(tokenizer: PreTrainedTokenizerBase) -> PreTrainedTokenizerBase:
    """BOS-enabled copy of an in-memory fast tokenizer; unchanged if slow or a token has ':'."""
    if not isinstance(tokenizer, PreTrainedTokenizerFast):
        return tokenizer
    tokenizer_with_bos = deepcopy(tokenizer)
    try:
        # The setter rebuilds the post-processor; the stubs declare the property read-only.
        cast(Any, tokenizer_with_bos).add_bos_token = True
    except ValueError:
        return tokenizer
    return tokenizer_with_bos


def get_tokenizer_with_bos(tokenizer: PreTrainedTokenizerBase) -> PreTrainedTokenizerBase:
    """
    Returns the tokenizer initialized with add_bos_token=True.
    Such a tokenizer should be set as the default tokenizer because the tokenization of some
    tokenizers like LlamaTokenizer are different when bos token is automatically/manually
    prepended.

    Note: For tokenizers without a BOS token (e.g., T5), this returns the original tokenizer
    unchanged since add_bos_token=True would fail in transformers v5+ when bos_token is None.

    Note: For tokenizers built in memory (no ``name_or_path`` to reload from), BOS is enabled
    on a copy of the tokenizer; the original is returned when that is not possible.

    Args:
        tokenizer (PreTrainedTokenizerBase): The tokenizer to initialize with add_bos_token=True.

    Returns:
        PreTrainedTokenizerBase: The tokenizer initialized with add_bos_token=True,
            or the original tokenizer if it has no BOS token.
    """
    # If the tokenizer has no BOS token, we can't set add_bos_token=True
    # This is the case for T5 and other encoder-decoder models
    if tokenizer.bos_token is None:
        return tokenizer

    init_kwargs = deepcopy(tokenizer.init_kwargs)
    # Tokenizers built in memory have no ``name_or_path`` entry and nothing to reload.
    pretrained_model_name_or_path = init_kwargs.pop("name_or_path", None) or tokenizer.name_or_path
    add_bos_token = init_kwargs.pop("add_bos_token", None)
    if add_bos_token is None:
        add_bos_token = getattr(tokenizer, "add_bos_token", False)

    if add_bos_token:
        tokenizer_with_bos = tokenizer
    elif not pretrained_model_name_or_path:
        return _enable_bos_in_memory(tokenizer)
    else:
        huggingface_token = os.environ.get("HF_TOKEN", "")
        try:
            tokenizer_with_bos = AutoTokenizer.from_pretrained(
                pretrained_model_name_or_path,
                add_bos_token=True,
                token=huggingface_token if len(huggingface_token) > 0 else None,
                **init_kwargs,
            )
        except ValueError:
            # tokenizers' TemplateProcessing cannot express special tokens
            # containing ':' (e.g. Seed-OSS's <seed:bos>), so add_bos_token=True
            # crashes when rebuilding the post-processor. Keep the original
            # tokenizer — such models do not auto-prepend BOS anyway.
            return tokenizer
        # Preserve padding_side from the original tokenizer, since AutoTokenizer.from_pretrained
        # resets it to the HuggingFace default (usually "right"). Without this, callers who
        # explicitly set tokenizer.padding_side = "left" before passing the tokenizer in would
        # have that setting silently discarded. See issue #801.
        tokenizer_with_bos.padding_side = tokenizer.padding_side

    return tokenizer_with_bos


def get_input_with_manually_prepended_bos(
    bos_token: Optional[str], input: str | list[str]
) -> str | list[str]:
    """
    Manually prepends the bos token to the input.

    Args:
        bos_token (Optional[str]): The BOS token to prepend, or None for a tokenizer
            that has none (e.g. BERT, T5).
        input (str | list[str]): The input to prepend the bos token to.

    Returns:
        str | list[str]: The input with the bos token manually prepended, or unchanged
            when there is no BOS token to prepend.
    """
    if bos_token is None:
        # Nothing to prepend. Callers reach this when prepend_bos is asked for and
        # cfg.tokenizer_prepends_bos is False — correctly so for a BOS-less tokenizer,
        # since detect_tokenizer_bos_eos() requires a bos_token_id. Concatenating
        # would raise a TypeError naming neither the tokenizer nor the flag.
        return input

    if isinstance(input, str):
        input = bos_token + input
    else:
        input = [bos_token + string for string in input]
    return input


def get_tokens_with_bos_removed(
    tokenizer: PreTrainedTokenizerBase,
    tokens: torch.Tensor,
    padding_side: str | None = None,
) -> torch.Tensor:
    """
    Removes the bos token from the beginning of each sequence in `tokens`.
    The last dimension of `tokens` must be the sequence length.

    Args:
        tokenizer (PreTrainedTokenizerBase): The tokenizer used to tokenize the input.
        tokens (torch.Tensor): The tokenized input.
        padding_side: The side used to pad ``tokens``. Defaults to the tokenizer setting.

    Returns:
        torch.Tensor: The tokenized input with the bos token removed.
    """
    if tokenizer.bos_token_id is None:
        # Nothing to remove (#1628). Callers reach this when cfg.tokenizer_prepends_bos
        # says the tokenizer prepends a BOS but the tokenizer has none — a stale
        # flag, since detect_tokenizer_bos_eos() requires a bos_token_id. Trusting
        # it here would drop a real first token under right padding ([CLS] for a
        # BERT tokenizer), and compare tokens against None under left padding.
        return tokens

    if padding_side is None:
        padding_side = tokenizer.padding_side

    if padding_side == "right":
        return tokens[..., 1:]

    else:
        bos_removed_shape = list(tokens.shape)
        bos_removed_shape[-1] -= 1

        if tokenizer.pad_token_id is None:
            n_leading_pads = torch.zeros(tokens.shape[:-1], dtype=torch.long, device=tokens.device)
        else:
            is_not_pad_token = tokens.ne(tokenizer.pad_token_id)
            is_leading_pad = get_cumsum_along_dim(is_not_pad_token, -1, reverse=False) == 0
            n_leading_pads = is_leading_pad.sum(-1)

        if tokenizer.bos_token_id == tokenizer.pad_token_id:
            # The prepended BOS is the last of the leading pads.
            real_bos_positions = n_leading_pads - 1
            has_bos = n_leading_pads > 0
        else:
            # The prepended token is the first non-pad one; CLS counts as it does in
            # detect_tokenizer_bos_eos, so BERT-style tokenizers drop [CLS] here too.
            leading_ids = [tokenizer.bos_token_id]
            cls_token_id = getattr(tokenizer, "cls_token_id", None)
            if isinstance(cls_token_id, int):
                leading_ids.append(cls_token_id)
            real_bos_positions = n_leading_pads
            has_bos = n_leading_pads < tokens.shape[-1]
            if tokens.shape[-1] > 0:
                first_real = tokens.gather(
                    -1, n_leading_pads.clamp(max=tokens.shape[-1] - 1).unsqueeze(-1)
                ).squeeze(-1)
                has_bos &= torch.isin(first_real, torch.tensor(leading_ids, device=tokens.device))

        if not bool(has_bos.all()):
            # Dropping a column from such a row would remove a real token (or index
            # out of bounds), and keeping it would leave the rows ragged.
            raise ValueError(
                f"Cannot remove BOS: {int((~has_bos).sum())} left-padded row(s) do not start "
                f"with the BOS token (id {tokenizer.bos_token_id}) after their padding. "
                "Rows passed here must each carry the BOS the tokenizer prepends."
            )

        tokens = tokens.scatter(dim=-1, index=real_bos_positions.unsqueeze(-1), value=-100)
        return tokens[tokens != -100].view(*bos_removed_shape)


def get_attention_mask(
    tokenizer: PreTrainedTokenizerBase,
    tokens: torch.Tensor,
    prepend_bos: bool,
    padding_side: str | None = None,
) -> torch.Tensor:
    """
    Computes the attention mask for the tokenized input.
    NOTE: Only the leftmost leading pads (when `padding_side == left`)
    or rightmost trailing pads (when `padding_side == right`) are
    considered as real pad tokens that should not be attended.

    Args:
        tokenizer (PreTrainedTokenizerBase): The tokenizer used for tokenization.
        tokens (torch.Tensor): The tokenized input.
        prepend_bos (bool): If True, a BOS token is prepended to the input.
        padding_side: The side used to pad ``tokens``. Defaults to the tokenizer setting.

    Returns:
        torch.Tensor: The attention mask for the input.
    """

    # Default to attending every token; pad positions are zeroed below.
    attention_mask = torch.ones_like(tokens)
    if tokenizer is None:
        return attention_mask
    if padding_side is None:
        padding_side = tokenizer.padding_side
    is_not_pad_token = tokens.ne(tokenizer.pad_token_id)

    if padding_side == "right":
        # Zero-out the rightmost trailing pad tokens
        is_trailing_pad = get_cumsum_along_dim(is_not_pad_token, -1, reverse=True) == 0
        attention_mask[is_trailing_pad] = 0

        # A BOS-only row otherwise reads as all trailing padding
        if prepend_bos and tokenizer.bos_token_id == tokenizer.pad_token_id and tokens.shape[-1]:
            attention_mask[..., 0] = 1
    else:
        # Zero-out the leftmost leading pad tokens
        is_leading_pad = get_cumsum_along_dim(is_not_pad_token, -1, reverse=False) == 0
        attention_mask[is_leading_pad] = 0

        # Unmask BOS when it shares the same ID as pad token
        if prepend_bos and tokenizer.bos_token_id == tokenizer.pad_token_id:
            pad_bos_positions = is_leading_pad.sum(-1) - 1
            attention_mask[torch.arange(attention_mask.shape[0]), pad_bos_positions] = 1

    return attention_mask
