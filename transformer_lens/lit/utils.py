"""Utility functions for the LIT integration module.

This module provides helper functions for converting between TransformerLens
data structures and LIT-compatible formats, as well as other utilities.

References:
    - LIT API: https://pair-code.github.io/lit/documentation/api
    - TransformerLens: https://github.com/TransformerLensOrg/TransformerLens
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

logger = logging.getLogger(__name__)

_NUMPY_FLOAT_DTYPES = (torch.float16, torch.float32, torch.float64)


def check_lit_installed() -> bool:
    """Check if LIT (lit-nlp) is installed.

    Returns:
        bool: True if LIT is installed, False otherwise.
    """
    try:
        import lit_nlp  # noqa: F401

        return True
    except ImportError:
        return False


def tensor_to_numpy(
    tensor: Union[torch.Tensor, np.ndarray, None],
) -> Optional[np.ndarray]:
    """Convert a PyTorch tensor to a NumPy array.

    LIT expects all data to be in NumPy format, so this helper ensures
    proper conversion with detach and CPU transfer.

    Args:
        tensor: PyTorch tensor or None.

    Returns:
        NumPy array or None if input was None.
    """
    if tensor is None:
        return None
    if isinstance(tensor, np.ndarray):
        return tensor
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.detach().cpu()
        # NumPy has no bfloat16 or float8 dtypes.
        if tensor.is_floating_point() and tensor.dtype not in _NUMPY_FLOAT_DTYPES:
            tensor = tensor.float()
        return tensor.numpy()
    raise TypeError(f"Expected torch.Tensor or np.ndarray, got {type(tensor)}")


def numpy_to_tensor(
    array: Union[np.ndarray, torch.Tensor, None],
    device: Optional[Union[str, torch.device]] = None,
    dtype: Optional[torch.dtype] = None,
) -> Optional[torch.Tensor]:
    """Convert a NumPy array to a PyTorch tensor.

    Args:
        array: NumPy array or None.
        device: Target device for the tensor.
        dtype: Target dtype for the tensor.

    Returns:
        PyTorch tensor or None if input was None.
    """
    if array is None:
        return None
    if isinstance(array, torch.Tensor):
        tensor = array
    else:
        tensor = torch.from_numpy(array)

    if dtype is not None:
        tensor = tensor.to(dtype)
    if device is not None:
        tensor = tensor.to(device)
    return tensor


def get_tokens_from_model(
    model: Any,
    text: str,
    prepend_bos: Optional[bool] = None,
    truncate: bool = True,
    max_length: Optional[int] = None,
) -> Tuple[List[str], torch.Tensor]:
    """Get tokens and token IDs from a TransformerLens model.

    Args:
        model: TransformerLens model with tokenizer.
        text: Input text to tokenize.
        prepend_bos: Whether to prepend the BOS token. None uses the model's default.
        truncate: Whether to truncate to max_length.
        max_length: Maximum sequence length.

    Returns:
        Tuple of (token strings, token ID tensor).

    Raises:
        ValueError: If model has no tokenizer.
    """
    if model.tokenizer is None:
        raise ValueError("Model must have a tokenizer to convert text to tokens")

    token_ids = model.to_tokens(text, prepend_bos=prepend_bos, truncate=truncate)

    if max_length is not None and token_ids.shape[1] > max_length:
        token_ids = token_ids[:, :max_length]

    token_strings = model.tokenizer.convert_ids_to_tokens(token_ids.squeeze(0).tolist())

    return token_strings, token_ids.squeeze(0)


def clean_token_string(token: str) -> str:
    """Clean a token string for display.

    Handles common tokenizer artifacts like:
    - Ġ (GPT-2 style space prefix)
    - ▁ (SentencePiece space prefix)
    - ## (BERT style subword prefix)

    Args:
        token: Raw token string from tokenizer.

    Returns:
        Cleaned token string for display.
    """
    # Handle GPT-2/RoBERTa style space encoding
    if token.startswith("Ġ"):
        return "▁" + token[1:]  # Use Unicode space indicator
    # Handle SentencePiece
    if token.startswith("▁"):
        return token  # Already in preferred format
    # Handle BERT style
    if token.startswith("##"):
        return token[2:]  # Remove ## prefix
    return token


def clean_token_strings(tokens: List[str]) -> List[str]:
    """Clean a list of token strings for display.

    Args:
        tokens: List of raw token strings.

    Returns:
        List of cleaned token strings.
    """
    return [clean_token_string(t) for t in tokens]


def extract_attention_from_cache(
    cache: Any,
    layer: int,
    head: Optional[int] = None,
    batch_idx: int = 0,
) -> Optional[np.ndarray]:
    """Extract attention patterns from an activation cache.

    Args:
        cache: TransformerLens ActivationCache object.
        layer: Layer index to extract from.
        head: Optional head index. If None, returns all heads.
        batch_idx: Batch index to extract.

    Returns:
        Attention pattern as numpy array.
        Shape: [query_pos, key_pos] if head specified
        Shape: [num_heads, query_pos, key_pos] if head is None
    """
    attn_pattern = cache[f"blocks.{layer}.attn.hook_pattern"]

    # Remove batch dimension
    if attn_pattern.dim() == 4:
        attn_pattern = attn_pattern[batch_idx]

    # attn_pattern shape: [num_heads, query_pos, key_pos]
    if head is not None:
        attn_pattern = attn_pattern[head]

    return tensor_to_numpy(attn_pattern)


def extract_embeddings_from_cache(
    cache: Any,
    layer: int,
    position: str = "all",
    batch_idx: int = 0,
) -> Optional[np.ndarray]:
    """Extract embeddings from a specific layer in the activation cache.

    Args:
        cache: TransformerLens ActivationCache object.
        layer: Layer index to extract from.
        position: "all" for all positions, "first" for CLS-like, "last" for final token.
        batch_idx: Batch index to extract.

    Returns:
        Embeddings as numpy array.
    """
    resid = cache[f"blocks.{layer}.hook_resid_post"]

    # Remove batch dimension
    if resid.dim() == 3:
        resid = resid[batch_idx]

    # resid shape: [seq_len, d_model]
    if position == "first":
        embeddings = resid[0]
    elif position == "last":
        embeddings = resid[-1]
    elif position == "mean":
        embeddings = resid.mean(dim=0)
    else:  # "all"
        embeddings = resid

    return tensor_to_numpy(embeddings)


def check_decoder_only_for_salience(model: Any) -> None:
    """Raise ValueError for encoder-decoder models, which token salience does not support."""
    config = getattr(getattr(model, "original_model", None), "config", None)
    # `is True` so a mock's auto-created attribute does not count as encoder-decoder.
    if getattr(config, "is_encoder_decoder", False) is True:
        raise ValueError(
            "Token salience is implemented for decoder-only models; encoder-decoder "
            "models are not supported (the gradient would cover only the encoder input)"
        )


def compute_token_gradients(
    model: Any,
    text: str,
    target_idx: Optional[int] = None,
    prepend_bos: Optional[bool] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], List[str]]:
    """Compute token-level gradients for salience.

    Uses the gradient of the target logit with respect to the embedding
    component's output to compute importance scores. The model's forward applies
    all subsequent processing, including positions and normalization.

    Args:
        model: TransformerLens model.
        text: Input text.
        target_idx: Index of the target token. Its logit at the previous
                   position is the salience target. Negative values count
                   from the end. If None, uses the last token.
        prepend_bos: Whether to prepend BOS token. None uses the model's default.

    Returns:
        Tuple of (grad_l2, grad_dot_input, tokens) where:
        - grad_l2: L2 norm of gradients per token [seq_len]
        - grad_dot_input: Gradient dot input embedding per token [seq_len]
        - tokens: List of token strings

    Raises:
        ValueError: If the model is encoder-decoder, or target_idx does not point
            to a token after the first one.
    """
    check_decoder_only_for_salience(model)
    # Tokenize
    tokens, token_ids = get_tokens_from_model(model, text, prepend_bos=prepend_bos)
    token_ids = token_ids.unsqueeze(0).to(model.cfg.device)
    seq_len = token_ids.shape[1]

    # Determine target: the token at target_idx, predicted from the position before it
    if target_idx is None:
        target_idx = seq_len - 1  # Last token
    elif target_idx < 0:
        target_idx += seq_len
    if not 1 <= target_idx < seq_len:
        raise ValueError(
            f"target_idx must point to a token after the first one, got {target_idx} "
            f"for {seq_len} tokens"
        )

    input_embeds: Optional[torch.Tensor] = None

    def capture_embeddings(out: torch.Tensor, hook: Any) -> torch.Tensor:
        nonlocal input_embeds
        input_embeds = out.detach().clone().requires_grad_(True)
        return input_embeds

    with torch.enable_grad():
        # hook_embed can alias post-normalization embeddings (e.g. Bloom).
        logits = model.run_with_hooks(token_ids, fwd_hooks=[("embed.hook_out", capture_embeddings)])

        # Get target logit and compute gradient
        target_logit = logits[0, target_idx - 1, token_ids[0, target_idx]]
        # autograd.grad, unlike backward(), leaves no .grad buffers on the model's parameters.
        embed_grad = (
            None
            if input_embeds is None
            else torch.autograd.grad(target_logit, input_embeds, allow_unused=True)[0]
        )

    if input_embeds is None or embed_grad is None:
        raise RuntimeError("embed.hook_out did not run, so no embedding gradient was captured")
    gradients = embed_grad[0]  # [seq_len, d_model]

    # Compute gradient L2 norm per token
    grad_l2 = torch.norm(gradients, dim=-1)  # [seq_len]

    # Compute gradient dot input
    grad_dot_input = (gradients * input_embeds[0].detach()).sum(dim=-1)  # [seq_len]

    return (
        tensor_to_numpy(grad_l2),
        tensor_to_numpy(grad_dot_input),
        tokens,
    )


def get_top_k_predictions(
    logits: torch.Tensor,
    tokenizer: Any,
    k: int = 10,
    position: int = -1,
    batch_idx: int = 0,
) -> List[Tuple[str, float]]:
    """Get top-k token predictions with their probabilities.

    Args:
        logits: Model logits tensor.
        tokenizer: HuggingFace tokenizer.
        k: Number of top predictions to return.
        position: Position index to get predictions for.
        batch_idx: Batch index.

    Returns:
        List of (token_string, probability) tuples.
    """
    pos_logits = logits[batch_idx, position]  # [d_vocab]

    probs = torch.softmax(pos_logits, dim=-1)

    top_probs, top_indices = torch.topk(probs, k)

    # Convert to strings
    results = []
    for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
        token_str = tokenizer.decode([idx])
        results.append((token_str, prob))

    return results


def validate_input_example(
    example: Dict[str, Any],
    required_fields: List[str],
) -> bool:
    """Validate that an input example has all required fields.

    Args:
        example: Input example dictionary.
        required_fields: List of required field names.

    Returns:
        True if valid, False otherwise.
    """
    for field in required_fields:
        if field not in example:
            logger.warning(f"Missing required field '{field}' in input example")
            return False
    return True


def batch_examples(
    examples: List[Dict[str, Any]],
    batch_size: int,
) -> List[List[Dict[str, Any]]]:
    """Split examples into batches.

    Args:
        examples: List of example dictionaries.
        batch_size: Size of each batch.

    Returns:
        List of batches, where each batch is a list of examples.
    """
    return [examples[i : i + batch_size] for i in range(0, len(examples), batch_size)]


def unbatch_outputs(
    batched_outputs: Dict[str, np.ndarray],
) -> List[Dict[str, Any]]:
    """Split batched outputs into individual examples.

    Takes a dictionary with batched arrays and returns a list of
    dictionaries with individual arrays.

    Args:
        batched_outputs: Dictionary mapping field names to batched arrays.

    Returns:
        List of dictionaries, one per example.
    """
    if not batched_outputs:
        return []

    # Get batch size from first array
    first_key = next(iter(batched_outputs))
    batch_size = len(batched_outputs[first_key])

    # Split into individual examples
    results = []
    for i in range(batch_size):
        example_output = {}
        for key, value in batched_outputs.items():
            if isinstance(value, (np.ndarray, torch.Tensor)):
                example_output[key] = value[i]
            elif isinstance(value, list):
                example_output[key] = value[i]
            else:
                example_output[key] = value
        results.append(example_output)

    return results


def get_hook_name_for_layer(template: str, layer: int, **kwargs) -> str:
    """Generate a hook point name from a template.

    Args:
        template: Hook name template with {layer} placeholder.
        layer: Layer index.
        **kwargs: Additional template parameters.

    Returns:
        Formatted hook point name.
    """
    return template.format(layer=layer, **kwargs)


def filter_cache_by_pattern(
    cache: Any,
    pattern: str,
) -> Dict[str, torch.Tensor]:
    """Filter activation cache entries by hook name pattern.

    Args:
        cache: TransformerLens ActivationCache.
        pattern: Pattern to match (e.g., "attn.hook_pattern" will match
                all attention pattern hooks).

    Returns:
        Dictionary of matching cache entries.
    """
    return {name: value for name, value in cache.items() if pattern in name}


def get_model_info(model: Any) -> Dict[str, Any]:
    """Extract relevant model information for LIT display.

    Args:
        model: TransformerLens model.

    Returns:
        Dictionary with model metadata.
    """
    cfg = model.cfg
    return {
        "model_name": cfg.model_name,
        "n_layers": cfg.n_layers,
        "n_heads": cfg.n_heads,
        "d_model": cfg.d_model,
        "d_head": cfg.d_head,
        "d_mlp": cfg.d_mlp,
        "d_vocab": cfg.d_vocab,
        "n_ctx": cfg.n_ctx,
        "act_fn": cfg.act_fn,
        "normalization_type": cfg.normalization_type,
        "positional_embedding_type": cfg.positional_embedding_type,
    }
