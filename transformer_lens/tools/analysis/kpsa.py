"""Kernelized Parameter Sensitivity Atlas (KPSA) over MLP neurons.

`KPSA <https://arxiv.org/abs/2610.12737>`_ estimates which MLP neurons a scalar metric is most
sensitive to on a new context, from a forward pass alone. The sensitivity of neuron ``j`` in
block ``l`` is the squared gradient norm of the parameters it owns: its ``W_in`` column (and
``W_gate`` column), its ``b_in`` (and ``b_gate``) entry and its ``W_out`` row. Normalized over
all neurons, these energies form the context's sensitivity profile.

:func:`mlp_neuron_sensitivity` computes exact profiles, a whole batch per backward pass.
:class:`KPSA` measures them once on a set of source contexts and stores them in an atlas indexed
by an embedding of the context. A new context is embedded with one forward pass, and the atlas
returns the kernel-weighted average of the source profiles. With the default landmark kernel this
is one product with an ``[n_layers * d_mlp, n_prototypes]`` matrix, so the query cost does not
grow with the number of sources; ``kernel="exact"`` keeps every source profile instead.

Each row of ``tokens`` is one context whose last token is the target. The default metric is the
loss of predicting that token, and the default embedding joins the final residual at the
predicting position with the target token's embedding.

Example::

    from transformer_lens import TransformerBridge
    from transformer_lens.tools.analysis import KPSA, mlp_neuron_sensitivity

    model = TransformerBridge.boot_transformers("Qwen/Qwen3-0.6B-Base", device="cuda")
    atlas = KPSA(model).fit(source_batches)  # [batch, pos] token tensors, one backward pass each
    profile = atlas.sensitivity(tokens)  # [batch, n_layers, d_mlp], forward only
    scores, layers, neurons = atlas.top_neurons(tokens, k=86)
    exact = mlp_neuron_sensitivity(model, tokens)  # the backpropagation reference
"""

import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from jaxtyping import Float, Int

from transformer_lens.model_bridge.generalized_components.mlp import MLPBridge
from transformer_lens.tools.analysis._model_state import (
    compute_dtype,
    require_eval_mode,
    require_int,
)

Metric = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
QueryFn = Callable[[torch.Tensor], torch.Tensor]

# Hooks read per block: the MLP input, the gradients at the input projections' outputs and at
# the output projection's output, and the output projection's input (the neuron activations).
_ACTIVATIONS = {"x": "mlp.hook_in", "post": "mlp.out.hook_in"}
_GRADIENTS = {"in": "mlp.in.hook_out", "gate": "mlp.gate.hook_out", "out": "mlp.out.hook_out"}


def next_token_loss(
    logits: Float[torch.Tensor, "batch pos d_vocab"], tokens: Int[torch.Tensor, "batch pos"]
) -> Float[torch.Tensor, "batch"]:
    """Cross-entropy of each context's last token, predicted from the tokens before it."""
    return F.cross_entropy(
        logits[:, -2].to(compute_dtype(logits.dtype)), tokens[:, -1], reduction="none"
    )


def _mlp_hooks(model: Any) -> List[Dict[str, str]]:
    """Hook names per block; raises for blocks without a standard or gated MLP."""
    blocks = getattr(model, "blocks", None)
    if blocks is None:
        raise TypeError(f"KPSA needs a TransformerBridge, got {type(model).__name__}")
    names = []
    for layer, block in enumerate(blocks):
        mlp = getattr(block, "mlp", None)
        if not isinstance(mlp, MLPBridge) or not hasattr(mlp, "out"):
            raise NotImplementedError(
                f"KPSA supports standard and gated MLPs; block {layer} has "
                f"{type(mlp).__name__}, so its neurons have no single parameter group"
            )
        hooks = {role: f"blocks.{layer}.{name}" for role, name in _ACTIVATIONS.items()}
        hooks.update({role: f"blocks.{layer}.{name}" for role, name in _GRADIENTS.items()})
        if hooks["gate"] not in model.hook_dict:
            del hooks["gate"]
        names.append(hooks)
    return names


def _has_bias(model: Any, layer: int, projection: str) -> bool:
    module = getattr(model.blocks[layer].mlp, projection)
    return getattr(module, "bias", None) is not None


def mlp_neuron_sensitivity(
    model: Any,
    tokens: Int[torch.Tensor, "batch pos"],
    metric: Metric = next_token_loss,
) -> Float[torch.Tensor, "batch n_layers d_mlp"]:
    """Exact per-context squared gradient norm of every MLP neuron's parameters.

    For one context with scalar metric ``F``, the energy of neuron ``j`` is
    ``||dF/dW_in[:, j]||^2 + (dF/db_in[j])^2 + ||dF/dW_out[j]||^2`` (plus the ``W_gate`` and
    ``b_gate`` terms for gated MLPs). Each gradient is a sum over positions, so the energy equals
    ``d_j^T (X X^T + 1) d_j + a_j^T (G G^T) a_j``, where ``X`` holds the MLP inputs, ``d_j`` the
    gradient at the neuron's pre-activation, ``a_j`` its activation and ``G`` the gradient at the
    MLP output (the ``+ 1`` only with a bias). This gives every context of a batch from one
    backward pass, without per-example parameter gradients.

    Each row is one context. The default metric reads each row's last token, so batch contexts of
    equal length together.

    Args:
        model: A ``TransformerBridge`` with standard or gated MLPs, in evaluation mode. Raw and
            processed (compatibility mode) weights both work; energies refer to the weights the
            forward pass uses.
        tokens: Token ids ``[batch, pos]``.
        metric: Maps ``(logits, tokens)`` to one differentiable value per context, ``[batch]``.
            Defaults to :func:`next_token_loss`.

    Returns:
        Energies ``[batch, n_layers, d_mlp]``.
    """
    require_eval_mode(model, operation="mlp_neuron_sensitivity()")
    hooks = _mlp_hooks(model)
    store: List[Dict[str, torch.Tensor]] = [{} for _ in hooks]

    def save(layer: int, role: str) -> Callable:
        def hook(tensor: torch.Tensor, hook: Any) -> Optional[torch.Tensor]:
            if role in _ACTIVATIONS:
                store[layer][role] = tensor.detach()
                return None
            if not tensor.requires_grad:
                # Frozen parameters: differentiate from the activation instead.
                tensor = tensor.detach().requires_grad_(True)
            store[layer][role] = tensor
            return tensor

        return hook

    fwd_hooks = [
        (name, save(l, role)) for l, names in enumerate(hooks) for role, name in names.items()
    ]
    with torch.enable_grad(), model.hooks(fwd_hooks=fwd_hooks):
        logits = model(tokens)
        values = metric(logits, tokens)
        if values.shape != tokens.shape[:1]:
            raise ValueError(
                f"metric must return one value per context, shape {tuple(tokens.shape[:1])}, "
                f"got {tuple(values.shape)}"
            )
        for layer, names in enumerate(hooks):
            missing = [names[role] for role in names if role not in store[layer]]
            if missing:
                raise NotImplementedError(
                    f"block {layer}'s MLP did not run {missing}; KPSA needs the MLP input, "
                    "projection outputs and output-projection input of every block"
                )
        roles = [[role for role in names if role in _GRADIENTS] for names in hooks]
        targets = [store[l][role] for l, rs in enumerate(roles) for role in rs]
        grads = iter(torch.autograd.grad(values.sum(), targets))

    energies = []
    for layer, rs in enumerate(roles):
        grad = {role: next(grads) for role in rs}
        dtype = compute_dtype(store[layer]["x"].dtype)
        x = store[layer]["x"].to(dtype)
        a = store[layer]["post"].to(dtype)
        g = grad.pop("out").to(dtype)
        gram_x = x @ x.transpose(1, 2)
        energy = (a * ((g @ g.transpose(1, 2)) @ a)).sum(1)
        for projection, d in grad.items():
            d = d.to(dtype)
            gram = gram_x + 1 if _has_bias(model, layer, projection) else gram_x
            energy = energy + (d * (gram @ d)).sum(1)
        energies.append(energy)
    if len({e.shape[-1] for e in energies}) > 1:
        raise NotImplementedError("KPSA needs the same d_mlp in every block")
    return torch.stack(energies, 1)


def own_representation(model: Any) -> QueryFn:
    """Query embedding from the model itself.

    The final residual (after ``ln_final``) at the position that predicts the last token, joined
    with the last token's embedding; both parts are L2-normalized.

    Args:
        model: The ``TransformerBridge``.

    Returns:
        A function mapping tokens ``[batch, pos]`` to embeddings ``[batch, 2 * d_model]``.
    """

    def query_fn(tokens: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            # Stop before the unembedding, which would materialize logits for every position.
            resid = model(tokens, stop_at_layer=model.cfg.n_layers)[:, -2:-1]
            ln_final = getattr(model, "ln_final", None)
            hidden = (resid if ln_final is None else ln_final(resid))[:, 0]
            target = model.W_E[tokens[:, -1]]
        parts = (F.normalize(hidden.float(), dim=-1), F.normalize(target.float(), dim=-1))
        return torch.cat(parts, -1) / math.sqrt(2)

    return query_fn


def topk_energy_capture(
    scores: Float[torch.Tensor, "batch ..."], exact: Float[torch.Tensor, "batch ..."], k: int
) -> Float[torch.Tensor, "batch"]:
    """Share of the exact top-``k`` energy held by the ``k`` neurons ranked highest by ``scores``.

    Args:
        scores: Estimated sensitivities, e.g. from :meth:`KPSA.sensitivity`.
        exact: Energies or profiles from :func:`mlp_neuron_sensitivity`, same shape.
        k: Number of neurons.

    Returns:
        Values in ``[0, 1]`` per context; 1 means the estimate picks the exact top ``k``.
    """
    scores, exact = scores.flatten(1), exact.flatten(1).float()
    chosen = exact.gather(1, scores.topk(k, dim=1).indices).sum(1)
    return chosen / exact.topk(k, dim=1).values.sum(1).clamp_min(1e-30)


def _kmeans(x: torch.Tensor, k: int, seed: int, iters: int = 30) -> torch.Tensor:
    """Lloyd's k-means with k-means++ seeding."""
    generator = torch.Generator().manual_seed(seed)
    first = int(torch.randint(len(x), (1,), generator=generator))
    centers = [x[first]]
    d2 = (x - centers[0]).square().sum(1)
    for _ in range(1, k):
        probs = (d2 / d2.sum().clamp_min(1e-30)).cpu()
        index = int(torch.multinomial(probs, 1, generator=generator))
        centers.append(x[index])
        d2 = torch.minimum(d2, (x - x[index]).square().sum(1))
    c = torch.stack(centers)
    for _ in range(iters):
        assign = torch.cat([torch.cdist(chunk, c).argmin(1) for chunk in x.split(65536)])
        sums = torch.zeros_like(c).index_add_(0, assign, x)
        counts = torch.bincount(assign, minlength=k).to(x.dtype)[:, None]
        c = torch.where(counts > 0, sums / counts.clamp_min(1), c)
    return c


class KPSA:
    """Kernelized Parameter Sensitivity Atlas over the MLP neurons of a ``TransformerBridge``.

    Args:
        model: The model whose neurons are ranked, in evaluation mode.
        query_fn: Maps tokens ``[batch, pos]`` to query embeddings ``[batch, dim]``. Defaults to
            :func:`own_representation`; any encoder of the context works.
        metric: ``(logits, tokens) -> [batch]``, as in :func:`mlp_neuron_sensitivity`.
        kernel: ``"landmark"`` stores one ``[n_layers * d_mlp, n_prototypes]`` matrix over k-means
            prototypes of the source embeddings; ``"exact"`` keeps every source profile and
            weights all sources by an RBF kernel.
        n_prototypes: Number of k-means prototypes for the landmark kernel.
        bandwidth: RBF bandwidth as a fraction of the root median squared distance between source
            embeddings. Choose it on held-out contexts with :func:`topk_energy_capture`.
        seed: Seed for the k-means initialization.
    """

    def __init__(
        self,
        model: Any,
        query_fn: Optional[QueryFn] = None,
        metric: Metric = next_token_loss,
        kernel: str = "landmark",
        n_prototypes: int = 1024,
        bandwidth: float = 0.05,
        seed: int = 0,
    ) -> None:
        if kernel not in ("landmark", "exact"):
            raise ValueError(f"kernel must be 'landmark' or 'exact', got {kernel!r}")
        if not bandwidth > 0:
            raise ValueError(f"bandwidth must be positive, got {bandwidth!r}")
        _mlp_hooks(model)
        self.model = model
        self.query_fn = query_fn or own_representation(model)
        self.metric = metric
        self.kernel = kernel
        self.n_prototypes = require_int(n_prototypes, "n_prototypes")
        self.bandwidth = bandwidth
        self.seed = seed
        self.shape: Optional[Tuple[int, int]] = None
        self.bandwidth_sq: Optional[float] = None
        self.prototypes: Optional[torch.Tensor] = None
        self.atlas: Optional[torch.Tensor] = None
        self.source_embeddings: Optional[torch.Tensor] = None
        self.source_profiles: Optional[torch.Tensor] = None
        self.mean_profile: Optional[torch.Tensor] = None

    def _responses(self, z: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
        """Max-subtracted RBF responses, normalized per row (softmax weights for the exact kernel)."""
        assert self.bandwidth_sq is not None
        log_r = -torch.cdist(z, centers).square() / (2 * self.bandwidth_sq)
        if self.kernel == "exact":
            return log_r.softmax(1)
        return F.normalize(torch.exp(log_r - log_r.max(1, keepdim=True).values), dim=1)

    def fit(
        self,
        tokens: Union[Int[torch.Tensor, "n pos"], Iterable[Int[torch.Tensor, "batch pos"]]],
        batch_size: int = 16,
    ) -> "KPSA":
        """Build the atlas from source contexts.

        A forward pass over all sources gives their embeddings, the bandwidth and (for the
        landmark kernel) the prototypes; a second pass measures exact profiles batch by batch and
        adds them into the atlas, so the landmark kernel never holds more than one batch of
        profiles.

        Args:
            tokens: Source contexts as one ``[n, pos]`` tensor, or an iterable of ``[batch, pos]``
                batches (contexts of different lengths go in different batches).
            batch_size: Batch size when ``tokens`` is a single tensor.

        Returns:
            The fitted atlas.
        """
        require_eval_mode(self.model, operation="KPSA.fit()")
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.split(require_int(batch_size, "batch_size"))
        device = self.model.cfg.device
        batches = [batch.to(device) for batch in tokens]
        if not batches:
            raise ValueError("fit() needs at least one source context")
        with torch.no_grad():
            z = torch.cat([self.query_fn(batch).float() for batch in batches])
        n = len(z)
        generator = torch.Generator().manual_seed(self.seed)
        sample = z[torch.randperm(n, generator=generator)[:4000].to(z.device)]
        d2 = torch.pdist(sample).square()
        d2 = d2[d2 > 0]
        if d2.numel() == 0:
            raise ValueError("fit() needs at least two source contexts with different embeddings")
        self.bandwidth_sq = float(self.bandwidth**2 * d2.median())
        if self.kernel == "exact":
            # Every source embedding acts as its own prototype.
            self.prototypes = z
        else:
            self.prototypes = _kmeans(z, min(self.n_prototypes, n), self.seed)

        self.atlas = self.source_profiles = None
        total: Optional[torch.Tensor] = None
        profiles = []
        start = 0
        for batch in batches:
            energy = mlp_neuron_sensitivity(self.model, batch, self.metric)
            self.shape = (energy.shape[1], energy.shape[2])
            energy = energy.flatten(1).float().to(z.device)
            profile = energy / energy.sum(1, keepdim=True).clamp_min(1e-30)
            if total is None:
                total = torch.zeros(profile.shape[1], device=z.device)
                if self.kernel == "landmark":
                    self.atlas = torch.zeros(
                        profile.shape[1], len(self.prototypes), device=z.device
                    )
            total += profile.sum(0)
            if self.atlas is not None:
                weights = self._responses(z[start : start + len(batch)], self.prototypes)
                self.atlas.addmm_(profile.T, weights, alpha=1 / n)
            else:
                profiles.append(profile)
            start += len(batch)
        assert total is not None
        self.mean_profile = total / n
        if self.kernel == "exact":
            self.source_profiles = torch.cat(profiles)
        return self

    @torch.no_grad()
    def sensitivity(
        self, tokens: Int[torch.Tensor, "batch pos"]
    ) -> Float[torch.Tensor, "batch n_layers d_mlp"]:
        """Estimated sensitivity profiles for new contexts, without a backward pass.

        Args:
            tokens: Token ids ``[batch, pos]``.

        Returns:
            Profiles ``[batch, n_layers, d_mlp]`` that sum to 1 per context.
        """
        if self.prototypes is None or self.shape is None:
            raise RuntimeError("Call fit() before querying the atlas.")
        require_eval_mode(self.model, operation="KPSA.sensitivity()")
        z = self.query_fn(tokens.to(self.model.cfg.device)).float().to(self.prototypes.device)
        weights = self._responses(z, self.prototypes)
        if self.kernel == "exact":
            assert self.source_profiles is not None
            scores = weights @ self.source_profiles
        else:
            assert self.atlas is not None
            scores = weights @ self.atlas.T
        scores = scores / scores.sum(1, keepdim=True).clamp_min(1e-30)
        return scores.view(len(z), *self.shape)

    def top_neurons(
        self, tokens: Int[torch.Tensor, "batch pos"], k: int = 10
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The ``k`` neurons with the highest estimated sensitivity per context.

        Args:
            tokens: Token ids ``[batch, pos]``.
            k: Number of neurons.

        Returns:
            Scores, layer indices and neuron indices, each ``[batch, k]``.
        """
        profile = self.sensitivity(tokens)
        top = profile.flatten(1).topk(require_int(k, "k"), dim=1)
        d_mlp = profile.shape[-1]
        return top.values, top.indices // d_mlp, top.indices % d_mlp

    def state_dict(self) -> Dict[str, Any]:
        """Atlas tensors and settings; the model, query function and metric are not included."""
        keys = ("kernel", "n_prototypes", "bandwidth", "seed", "shape", "bandwidth_sq")
        tensors = ("prototypes", "atlas", "source_profiles", "mean_profile")
        state: Dict[str, Any] = {key: getattr(self, key) for key in keys}
        for key in tensors:
            value = getattr(self, key)
            state[key] = None if value is None else value.cpu()
        return state

    def load_state_dict(self, state: Dict[str, Any]) -> "KPSA":
        """Restore an atlas saved with ``torch.save(atlas.state_dict(), path)``."""
        n_layers, d_mlp = self.model.cfg.n_layers, self.model.cfg.d_mlp
        if tuple(state["shape"]) != (n_layers, d_mlp):
            raise ValueError(
                f"atlas is for MLP shape {tuple(state['shape'])}, model has {(n_layers, d_mlp)}"
            )
        device = self.model.cfg.device
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                value = value.to(device)
            setattr(self, key, tuple(value) if key == "shape" else value)
        return self
