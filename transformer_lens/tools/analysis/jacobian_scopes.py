r"""Token-level Jacobian Scopes from `Liu et al. (2026)
<https://arxiv.org/abs/2601.16407v5>`_.

For the post-normalization hidden vector :math:`y` predicting the next token
and each input embedding :math:`x_t`, the score is
:math:`\|v^\top \partial y / \partial x_t\|_2` (equations 1 and 2).
The three scopes differ only in the direction :math:`v` at the prediction.
They measure local sensitivity at the current prompt and require no fitting.

With :math:`W` the unembedding in vocabulary-by-hidden order (``model.W_U.T``)
and :math:`p` the next-token probabilities, the directions are the target row of
:math:`W` (Semantic), :math:`y/\|y\|_2` (Temperature), and the principal unit
eigenvector of :math:`W^\top(\mathrm{diag}(p)-pp^\top)W` (Fisher).
"""

from dataclasses import dataclass
from typing import Any, Sequence

import torch
from jaxtyping import Float, Int

from transformer_lens.tools.analysis._model_state import (
    compute_dtype,
    require_eval_mode,
    require_int,
    to_token_ids,
)
from transformer_lens.tools.analysis.jacobian_lens import _require_raw_bridge
from transformer_lens.utilities.activation_functions import softcap_enabled
from transformer_lens.utilities.quantization import require_readable_weight

_SCOPES = ("semantic", "temperature", "fisher")
_EMBED = "embed.hook_out"
_HIDDEN = "ln_final.hook_out"


@dataclass(frozen=True)
class JacobianScopesResult:
    """Raw influence scores, with one column per input token including any BOS.

    Scores are detached and use float32, or float64 for double-precision
    embeddings. Unrequested scores and their associated metadata are ``None``.
    To recover the rank-one contribution to the information trace in
    equation 8, compute ``fisher_eigenvalue[:, None] * fisher.square()``.
    """

    #: Token IDs used for the forward pass.
    tokens: Int[torch.Tensor, "batch pos"]
    #: Column indices of the prediction states in each row of tokens.
    positions: Int[torch.Tensor, "batch"]
    #: Output token explained by Semantic Scope in each row.
    target_ids: Int[torch.Tensor, "batch"] | None
    #: Sensitivity of the target logit (equation 4).
    semantic: Float[torch.Tensor, "batch pos"] | None
    #: Sensitivity of the effective inverse temperature (equation 10).
    temperature: Float[torch.Tensor, "batch pos"] | None
    #: Sensitivity along the unit principal Fisher direction (equation 6).
    fisher: Float[torch.Tensor, "batch pos"] | None
    #: Leading eigenvalue of the hidden-space Fisher matrix.
    fisher_eigenvalue: Float[torch.Tensor, "batch"] | None


def _inputs(
    model: Any,
    input: str | list[str] | torch.Tensor,
    attention_mask: torch.Tensor | None,
    position: int,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Resolve positions in unpadded coordinates, preserving the tokenizer's mask."""
    if isinstance(input, torch.Tensor):
        tokens = input
    elif attention_mask is not None:
        raise ValueError("Pass attention_mask only with token IDs.")
    elif isinstance(input, str):
        tokens = model.to_tokens(input)
    elif input:
        tokens, attention_mask = model._to_tokens_and_mask(input)
    else:
        raise ValueError("input must contain at least one prompt")

    if tokens.ndim == 1:
        tokens = tokens.unsqueeze(0)
    if tokens.ndim != 2 or not tokens.numel() or tokens.dtype not in (torch.int32, torch.int64):
        raise ValueError("input must be nonempty integer token IDs of shape [pos] or [batch, pos]")
    if tokens.min() < 0 or tokens.max() >= model.cfg.d_vocab:
        raise ValueError("input token IDs are out of range for the embedding vocabulary")
    tokens = tokens.to(device=model.cfg.device, dtype=torch.long)
    batch, length = tokens.shape
    position = require_int(position, "position", minimum=-length, maximum=length - 1)
    if attention_mask is None:
        positions = tokens.new_full((batch,), position % length)
    else:
        if attention_mask.ndim == 1:
            attention_mask = attention_mask.unsqueeze(0)
        if (
            attention_mask.shape != tokens.shape
            or not ((attention_mask == 0) | (attention_mask == 1)).all()
        ):
            raise ValueError("attention_mask must match the tokens and contain only zeros and ones")
        attention_mask = attention_mask.to(device=tokens.device, dtype=torch.long)
        lengths = attention_mask.sum(dim=1)
        if ((position < -lengths) | (position >= lengths)).any():
            raise ValueError("position is out of range for an unpadded input")
        offsets = position % lengths
        positions = (attention_mask.cumsum(dim=1) == offsets[:, None] + 1).long().argmax(dim=1)
    return tokens, attention_mask, positions


def _prediction_states(
    model: Any,
    tokens: torch.Tensor,
    mask: torch.Tensor | None,
    positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep the embedding-to-hidden graph and only the selected rows of logits."""
    captured: dict[str, torch.Tensor] = {}

    def capture(activation: torch.Tensor, hook: Any) -> torch.Tensor:
        if hook.name in captured:
            raise ValueError(f"Expected {hook.name} to fire only once per forward")
        if activation.ndim != 3 or activation.shape[:2] != tokens.shape:
            raise ValueError(f"Expected {hook.name} to have shape [batch, pos, width]")
        if hook.name == _EMBED:
            # Root the graph at each occurrence, even with tied or frozen weights.
            activation = activation.detach().requires_grad_(True)
        captured[hook.name] = activation
        return activation

    hooks = [(_EMBED, capture), (_HIDDEN, capture)]
    with model.hooks(fwd_hooks=hooks):
        output = model(tokens, attention_mask=mask, use_cache=False)
        if _EMBED not in captured or _HIDDEN not in captured:
            raise ValueError(f"jacobian_scopes requires both {_EMBED} and {_HIDDEN} to fire")
    hidden = captured[_HIDDEN]
    if not hidden.requires_grad:
        raise ValueError("jacobian_scopes requires a differentiable forward through the final norm")
    if output.shape != (*tokens.shape, model.W_U.shape[1]):
        raise ValueError("jacobian_scopes requires one vocabulary logit vector per input token")
    rows = torch.arange(tokens.shape[0], device=hidden.device)
    y = hidden[rows, positions.to(hidden.device)]
    logits = output.detach()[rows.to(output.device), positions.to(output.device)]
    return captured[_EMBED], y, logits


@torch.no_grad()
def _principal_fisher(
    logits: torch.Tensor, weights: torch.Tensor, chunk_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Leading unit eigenvector and eigenvalue of Eq. 5 for one prediction."""
    dtype = compute_dtype(weights.dtype)
    p = logits.to(device=weights.device, dtype=dtype).softmax(dim=-1)
    # Float32 softmax can miscount the mass of a long vocabulary tail.
    p.div_(p.sum())
    width = weights.shape[1]
    fisher = p.new_zeros((width, width))
    mean = p.new_zeros((width,))
    # Center before taking the Gram matrix to avoid cancellation for peaked predictions.
    origin = weights[p.argmax()].to(dtype)
    for rows, probs in zip(weights.split(chunk_size), p.split(chunk_size)):
        mean.addmv_((rows.to(dtype) - origin).T, probs)
    for rows, probs in zip(weights.split(chunk_size), p.split(chunk_size)):
        centered = (rows.to(dtype) - origin) - mean
        weighted = centered * probs.sqrt()[:, None]
        fisher.addmm_(weighted.T, weighted)
    if not fisher.isfinite().all():
        raise ValueError("Fisher Scope requires finite logits and unembedding weights")
    # Use the CPU eigensolver on MPS.
    values, vectors = torch.linalg.eigh(fisher.cpu() if fisher.is_mps else fisher)
    if values[-1] <= 0 or (
        width > 1 and values[-1] - values[-2] <= torch.finfo(dtype).eps * values[-1]
    ):
        raise ValueError("Fisher Scope requires a unique leading Fisher direction")
    # A view would keep every eigenvector alive for the rest of the batch.
    return vectors[:, -1].clone(), values[-1].clone()


@torch.enable_grad()
def jacobian_scopes(
    model: Any,
    input: str | list[str] | torch.Tensor,
    *,
    target: str | int | torch.Tensor | None = None,
    position: int = -1,
    scopes: str | Sequence[str] = _SCOPES,
    attention_mask: torch.Tensor | None = None,
    fisher_chunk_size: int = 4096,
) -> JacobianScopesResult:
    """Attribute one next-token prediction per prompt to its input embeddings.

    One forward pass is shared across scopes. Each requested scope uses one
    vector-Jacobian product without forming the full input-to-output Jacobian
    or accumulating gradients on model parameters.

    Args:
        model: Raw, causal decoder-only TransformerBridge in evaluation mode,
            with a direct final norm and linear unembedding. Frozen parameters
            are supported. Call outside ``torch.inference_mode()``.
        input: A prompt, list of prompts, or token IDs shaped ``[pos]`` or
            ``[batch, pos]``. Strings follow the Bridge's BOS setting.
        target: Semantic target as a single-token string, ID or one ID per
            batch row in a tensor. Defaults to the model's most likely token.
        position: Index among unmasked tokens, counting BOS when present.
            The state here predicts the *following* token. Negative indices
            count from the end, so -1 predicts a continuation of the prompt.
        scopes: Any of ``"semantic"``, ``"temperature"``, ``"fisher"``, or a
            sequence of these. Defaults to all three.
        attention_mask: Binary mask for padded tensor input, with 1 for real
            tokens. For lists of strings the tokenizer supplies the mask.
        fisher_chunk_size: Vocabulary rows per chunk when accumulating the
            exact hidden-space Fisher matrix. Its size is d_model squared.

    Returns:
        A :class:`JacobianScopesResult` with unsigned, unnormalized scores
        shaped ``[batch, pos]``. Each occurrence of a repeated token has its
        own score. Future positions in a causal model have zero influence.

    Raises:
        ValueError: If the prediction or a requested direction is undefined.
            Temperature requires a nonzero hidden state. Fisher requires a
            unique leading eigendirection. Semantic and Fisher require an
            unembedding without a nonlinear logit cap.

    Example::

        from transformer_lens import TransformerBridge
        from transformer_lens.tools.analysis import jacobian_scopes

        model = TransformerBridge.boot_transformers("gpt2", device="cpu")
        result = jacobian_scopes(model, "The capital of France is", target=" Paris")
        print(result.semantic, result.temperature, result.fisher)
    """
    if torch.is_inference_mode_enabled():
        raise ValueError("jacobian_scopes needs autograd. Call outside torch.inference_mode().")
    _require_raw_bridge(model, estimator="jacobian_scopes")
    require_eval_mode(model, operation="jacobian_scopes()")
    requested = (scopes,) if isinstance(scopes, str) else scopes
    selected = set(requested)
    if not selected or len(selected) != len(requested) or not selected.issubset(_SCOPES):
        raise ValueError(f"scopes must be a nonempty selection of distinct names from {_SCOPES}")
    if target is not None and "semantic" not in selected:
        raise ValueError("target only applies to the semantic scope")
    if softcap_enabled(model.cfg.output_logits_soft_cap) and selected != {"temperature"}:
        raise ValueError("Semantic and Fisher Scopes require a linear readout without a soft cap")
    chunk_size = require_int(fisher_chunk_size, "fisher_chunk_size")
    tokens, mask, positions = _inputs(model, input, attention_mask, position)
    batch = tokens.shape[0]
    target_ids = None
    if target is not None:
        if isinstance(target, torch.Tensor) and target.ndim and target.shape != (batch,):
            raise ValueError("target must be a single token or one token ID per batch row")
        target_ids = tokens.new_tensor(to_token_ids(model, target)).expand(batch)

    embeddings, y, logits = _prediction_states(model, tokens, mask, positions)
    directions: dict[str, torch.Tensor] = {}
    eigenvalue = None
    if "temperature" in selected:
        state = y.detach().to(compute_dtype(y.dtype))
        norm = state.norm(dim=-1, keepdim=True)
        if (norm == 0).any() or not norm.isfinite().all():
            raise ValueError("Temperature Scope requires a finite, nonzero hidden state")
        directions["temperature"] = state / norm
    if "semantic" in selected or "fisher" in selected:
        if not logits.isfinite().all():
            raise ValueError("Semantic and Fisher Scopes require finite logits")
        weights = (
            require_readable_weight(model.W_U, operation="compute Jacobian Scopes", owner=model)
            .detach()
            .T
        )
        scale = model.adapter.output_logits_scale()
        if "semantic" in selected:
            if target_ids is None:
                target_ids = logits.argmax(dim=-1).to(tokens.device)
            directions["semantic"] = weights[target_ids.to(weights.device)] * scale
        if "fisher" in selected:
            # A constant logit scale multiplies F by scale**2 and preserves its eigenvectors.
            if scale == 0:
                raise ValueError("Fisher Scope is undefined for a zero logit scale")
            pairs = [_principal_fisher(row, weights, chunk_size) for row in logits]
            directions["fisher"] = torch.stack([v for v, _ in pairs])
            eigenvalue = (
                torch.stack([value for _, value in pairs]).to(embeddings.device) * scale**2
            )
    scores = {}
    for i, (name, direction) in enumerate(directions.items()):
        # The direction is fixed at this prompt. Only y is differentiated.
        (grad,) = torch.autograd.grad(
            y,
            embeddings,
            grad_outputs=direction.to(y),
            retain_graph=i + 1 < len(directions),
            allow_unused=True,
        )
        if grad is None:
            raise ValueError("The final hidden state is disconnected from the token embeddings")
        scores[name] = torch.linalg.vector_norm(grad, dim=-1, dtype=compute_dtype(grad.dtype))
        if not scores[name].isfinite().all():
            raise ValueError(f"Non-finite {name} scores. Try running the model in float32.")
    return JacobianScopesResult(
        tokens=tokens,
        positions=positions,
        target_ids=target_ids,
        semantic=scores.get("semantic"),
        temperature=scores.get("temperature"),
        fisher=scores.get("fisher"),
        fisher_eigenvalue=eigenvalue,
    )
