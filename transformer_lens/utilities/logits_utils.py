"""logits_utils.

This module contains utility functions related to logits
"""

from __future__ import annotations

from typing import Any, Optional

import torch
from jaxtyping import Float, Int


def logits_to_df(
    logits: Float[torch.Tensor, "d_vocab"],
    tokenizer: Optional[Any] = None,
    top_k: Optional[int] = None,
) -> Any:  # pandas.DataFrame; left as Any so beartype doesn't resolve a lazy import at runtime.
    """Convert a 1-D logit vector into a sortable DataFrame for inspection.

    Returns a frame with columns ``token_index``, ``token_string`` (when
    ``tokenizer`` is given), ``logit``, ``log_prob``, ``probability``, sorted by
    descending probability. ``top_k`` truncates to the highest-probability rows.

    Args:
        logits: 1-D tensor of shape [d_vocab]; raw model logits for one position.
        tokenizer: Optional HF tokenizer used to materialise ``token_string``;
            when ``None``, the column is omitted.
        top_k: Optional cap on the number of returned rows. Must be positive.
    """
    if top_k is not None and top_k <= 0:
        # A negative cap would slice off the lowest rows instead of truncating.
        raise ValueError(f"top_k must be greater than 0, got {top_k}.")
    # Lazy import — keeps `import transformer_lens` free of pandas's
    # warnings unless logits_to_df is actually called.
    import pandas as pd

    log_probs = torch.log_softmax(logits.float(), dim=-1)
    probs = log_probs.exp()
    order = torch.argsort(probs, descending=True)
    if top_k is not None:
        order = order[:top_k]

    indices = order.cpu().tolist()
    data: dict = {"token_index": indices}
    if tokenizer is not None:
        data["token_string"] = [tokenizer.decode([i]) for i in indices]
    data["logit"] = logits[order].detach().cpu().tolist()
    data["log_prob"] = log_probs[order].detach().cpu().tolist()
    data["probability"] = probs[order].detach().cpu().tolist()
    return pd.DataFrame(data)


def _apply_repetition_penalty(
    logits: Float[torch.Tensor, "batch d_vocab"],
    tokens: Int[torch.Tensor, "batch pos"],
    penalty: float,
) -> Float[torch.Tensor, "batch d_vocab"]:
    """Apply HuggingFace-style repetition penalty to logits.

    For each token that has appeared in the sequence, positive logits are divided
    by the penalty and negative logits are multiplied by it.

    Args:
        logits: Logits tensor of shape [batch, d_vocab]
        tokens: Token IDs of shape [batch, pos]
        penalty: Repetition penalty value (1.0 = no penalty)

    Returns:
        Modified logits tensor
    """
    logits = logits.clone()
    for batch_idx in range(logits.shape[0]):
        unique_tokens = tokens[batch_idx].unique()
        score = logits[batch_idx, unique_tokens]
        # Divide positive logits, multiply negative logits
        logits[batch_idx, unique_tokens] = torch.where(score > 0, score / penalty, score * penalty)
    return logits


def sample_logits(
    final_logits: Float[torch.Tensor, "batch d_vocab"],
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    temperature: float = 1.0,
    freq_penalty: float = 0.0,
    repetition_penalty: float = 1.0,
    tokens: Optional[Int[torch.Tensor, "batch pos"]] = None,
) -> Int[torch.Tensor, "batch"]:
    """
    Sample from the logits, in order to generate text

    final_logits has shape [batch, vocab_size]
    We divide the logits by temperature before softmaxing and sampling - high temperature = more uniform, low = more argmaxy. Temp = 0.0 is greedy sampling; a negative temperature raises ValueError.
    We apply top_k and top_p filtering to the logits, to encourage diversity. top_k = 10 means we only sample from the 10 most likely tokens. top_p = 0.9 means we only sample from the top 90% of tokens, and then renormalise the distribution. If both are set, top_k is applied first and top_p then filters what is left, as in HuggingFace. By default we apply neither and just sample from the full distribution.

    Frequency penalty is a penalty on the probability of a token, proportional to the number of times it has been generated so far. This encourages the model to generate new tokens, rather than repeating itself. It is a hyperparameter, and should be tuned. It is applied to the logits before sampling. If this is non-zero it is required to input the input_tokens. It must be non-negative (a negative value raises ValueError), and it has no effect on greedy (temperature 0.0) sampling.

    Repetition penalty (HuggingFace-style) divides positive logits by the penalty value and multiplies negative logits by it for any token that has appeared in the sequence. A value of 1.0 means no penalty. Values > 1.0 discourage repetition. It must be positive (zero or a negative value raises ValueError). This is applied before temperature scaling.

    When ``top_k`` exceeds the vocabulary size it is clamped to the vocabulary size (matching HuggingFace), rather than raising an error.

    Sampling runs in float32, as in HuggingFace, so float16 and bfloat16 logits keep the same top_k and top_p set as float32 scores.
    """
    if freq_penalty < 0:
        # The penalty is applied only when positive, so a negative value would
        # otherwise be a silent no-op rather than a frequency bonus.
        raise ValueError(f"freq_penalty must be non-negative, got {freq_penalty}.")
    if temperature < 0:
        # A negative temperature flips the logits' sign and samples the least likely tokens.
        raise ValueError(f"temperature must be non-negative, got {temperature}.")
    if repetition_penalty <= 0:
        # Zero divides logits by zero (NaN) and a negative value flips their signs.
        raise ValueError(f"repetition_penalty must be positive, got {repetition_penalty}.")
    if top_k is not None:
        # Checked before the greedy branch, so an invalid filter is never silently ignored.
        assert top_k > 0, "top_k has to be greater than 0"
    if top_p is not None:
        assert 1.0 >= top_p > 0.0, "top_p has to be in (0, 1]"
    if temperature == 0.0:
        # Greedy sampling - still apply repetition penalty before argmax
        if repetition_penalty != 1.0 and tokens is not None:
            final_logits = _apply_repetition_penalty(final_logits, tokens, repetition_penalty)
        return final_logits.argmax(dim=-1)
    else:
        # Sample from the distribution

        # HuggingFace casts the scores to float32 before every warper. In half precision the
        # top_p softmax underflows tail probabilities, so the cutoff would drop tokens.
        final_logits = final_logits.to(torch.float32)

        # Apply repetition penalty before temperature scaling
        if repetition_penalty != 1.0 and tokens is not None:
            final_logits = _apply_repetition_penalty(final_logits, tokens, repetition_penalty)

        final_logits = final_logits / temperature
        if freq_penalty > 0:
            assert tokens is not None, "Must provide input_tokens if applying a frequency penalty"
            assert (
                len(tokens.shape) == 2
            ), "Frequency penalty do not support input in the form of embeddings"
            for batch_index in range(final_logits.shape[0]):
                # torch.bincount returns a tensor of length d_vocab, with the number of occurrences of each token in the tokens.
                final_logits[batch_index] = final_logits[
                    batch_index
                ] - freq_penalty * torch.bincount(
                    tokens[batch_index], minlength=final_logits.shape[-1]
                )
        if top_k is not None:
            # Clamp top_k to the vocab size so a large value does not raise
            # "selected index k out of range" (matches HuggingFace's
            # TopKLogitsWarper, which does top_k = min(top_k, logits.size(-1))).
            top_k = min(top_k, final_logits.shape[-1])
            top_logits, top_idx = final_logits.topk(top_k, dim=-1)
            indices_to_remove = final_logits < top_logits[..., -1].unsqueeze(-1)
            final_logits = final_logits.masked_fill(indices_to_remove, -float("inf"))
        # top_p after top_k, as HuggingFace applies them; generate's HF paths do the same.
        if top_p is not None:
            # Same cutoff as HuggingFace's TopPLogitsWarper: sort ascending and drop the
            # tokens whose cumulative mass is at most 1 - top_p, so a token that brings
            # the kept mass exactly to top_p ends the set. Always keep the top token.
            sorted_logits, sorted_indices = torch.sort(final_logits, descending=False)
            cumulative_probs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
            sorted_indices_to_remove = cumulative_probs <= (1 - top_p)
            sorted_indices_to_remove[..., -1] = False
            indices_to_remove = sorted_indices_to_remove.scatter(
                -1, sorted_indices, sorted_indices_to_remove
            )
            final_logits = final_logits.masked_fill(indices_to_remove, -float("inf"))

        return torch.distributions.categorical.Categorical(logits=final_logits).sample()
