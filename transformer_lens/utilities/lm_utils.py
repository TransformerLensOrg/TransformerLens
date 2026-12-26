"""lm_utils.

This module contains utility functions related to language models
"""

from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int


def lm_cross_entropy_loss(
    logits: Float[torch.Tensor, "batch pos d_vocab"],
    tokens: Int[torch.Tensor, "batch pos"],
    attention_mask: Optional[
        Union[Bool[torch.Tensor, "batch pos"], Int[torch.Tensor, "batch pos"]]
    ] = None,
    per_token: bool = False,
) -> Union[Float[torch.Tensor, ""], Float[torch.Tensor, "batch pos-1"]]:
    """Cross entropy loss for the language model, gives the loss for predicting the NEXT token.

    Args:
        logits (torch.Tensor): Logits. Shape [batch, pos, d_vocab]
        tokens (torch.Tensor[int64]): Input tokens. Shape [batch, pos]
        attention_mask (torch.Tensor[int64 or bool], optional): Attention mask. Shape [batch, pos].
            A prediction is ignored if either token in the pair is masked. Ignored predictions
            contribute zero gradient to their logits, even for non-finite logits. Defaults to None.
        per_token (bool, optional): If True, return one loss per next-token prediction with
            shape ``[batch, seq - 1]``. By default, return the mean over valid predictions.

    Returns:
        The per-token losses or their mean. The mean is computed and returned in at least
        float32 (float32 for half-precision logits), since a float16 sum can overflow.
    """
    next_token_mask = None
    if attention_mask is not None:
        assert attention_mask.shape == tokens.shape, (
            "attention_mask must have the same shape as tokens, "
            f"got {tuple(attention_mask.shape)} and {tuple(tokens.shape)}"
        )
        # Ignore token positions which are masked out or where the next token is masked out
        # (generally padding tokens)
        next_token_mask = torch.logical_and(attention_mask[:, :-1], attention_mask[:, 1:])
        n_tokens = next_token_mask.sum().item()
    else:
        n_tokens = tokens[..., 1:].numel()

    # log_softmax backward uses the saved output even for zero upstream gradients.
    # Exclude unused rows first so NaNs there cannot leak into the logits' gradients.
    if torch.is_grad_enabled() and logits.requires_grad:
        prediction_logits = logits[..., :-1, :]
        if next_token_mask is not None and n_tokens < next_token_mask.numel():
            prediction_logits = prediction_logits.masked_fill(~next_token_mask[..., None], 0.0)
        log_probs = F.log_softmax(prediction_logits, dim=-1)
    else:
        # Avoid materializing a sliced or masked copy of the logits during inference.
        log_probs = F.log_softmax(logits, dim=-1)[..., :-1, :]

    # Each row predicts the next token. Masked rows contribute zero loss.
    predicted_log_probs = log_probs.gather(dim=-1, index=tokens[..., 1:, None])[..., 0]
    if next_token_mask is not None:
        predicted_log_probs = predicted_log_probs.masked_fill(~next_token_mask, 0.0)
    if per_token:
        return -predicted_log_probs
    # The sum can overflow in float16 even when the mean fits.
    sum_dtype = torch.promote_types(predicted_log_probs.dtype, torch.float32)
    total = predicted_log_probs.sum(dtype=sum_dtype)
    return -total / n_tokens


def lm_accuracy(
    logits: Float[torch.Tensor, "batch pos d_vocab"],
    tokens: Int[torch.Tensor, "batch pos"],
    per_token: bool = False,
) -> Union[Float[torch.Tensor, ""], Bool[torch.Tensor, "batch pos-1"]]:
    """Cross-Entropy Accuracy for Language Modelling. We measure the accuracy on the logits for predicting the NEXT token.

    If per_token is True, returns the boolean for top 1 accuracy for each token in the batch. Note that this has size [batch, seq_len-1], as we cannot predict the first token.
    """
    top_prediction = logits.argmax(dim=-1)
    correct_matches = top_prediction[:, :-1] == tokens[:, 1:]
    if per_token:
        return correct_matches
    else:
        return correct_matches.sum() / correct_matches.numel()
