"""Model-free attribution-patching unit tests on tiny Bridge toys with closed-form gradients."""

from __future__ import annotations

import itertools
import math
import re
from collections import Counter
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Callable, Iterator

import pytest
import torch
import torch.nn as nn

from transformer_lens.hook_points import HookPoint
from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.tools.analysis.attribution_patching import (
    AttributionResult,
    EdgeAttributionConfig,
    EdgeClass,
    FaithfulnessConfig,
    FaithfulnessResult,
    GradientCache,
    Node,
    NodeKind,
    _ablate_edges,
    _assert_edges_unique,
    _check_required_hooks,
    _edge_class,
    _edge_effects,
    _edge_hook_flags,
    _edge_hook_names,
    _EdgeGraph,
    _ensure_edge_hook_flags,
    _mean_writer_contributions,
    _node_effects,
    _normalize_circuit,
    _reader_hook_names,
    _required_hook_names,
    _writer_hook_name,
    _writer_hook_names,
    attribution_patch,
    cache_activation_and_gradient,
    capture_writer_outputs,
    enumerate_edges,
    enumerate_nodes,
    faithfulness,
)

D_MODEL = 4
D_VOCAB = 6
N_LAYERS = 2
SEQ_LEN = 3


class _LinearBlock(nn.Module):
    """Position-wise residual-linear block with a single output hook point."""

    def __init__(self, d_model: int, layer: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.linear = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        nn.init.normal_(self.linear.weight, std=0.2)
        self.hook_out = HookPoint()
        self.hook_out.name = f"blocks.{layer}.hook_out"

    def forward(self, residual: torch.Tensor) -> torch.Tensor:
        return self.hook_out(residual + self.linear(residual))


class _LinearToyBridge(TransformerBridge):
    """Tiny fully-linear ``TransformerBridge`` with Bridge-native hook points.

    The production constructor needs a Hugging Face model and an architecture
    adapter; unit tests only need the hook graph, a forward pass, and the
    ``hooks()`` context, so this subclass initializes ``nn.Module`` directly while
    keeping the concrete ``TransformerBridge`` isinstance contract. Every layer is
    linear and ``ln_final`` is the identity, so the residual->metric map is linear.
    """

    def __init__(self, *, dtype: torch.dtype = torch.float32) -> None:
        nn.Module.__init__(self)
        # TransformerBridge.__setattr__ registers HookPoints here; create it before
        # any HookPoint attribute is assigned.
        self._hook_registry: dict[str, HookPoint] = {}
        self.context_level = 0
        torch.manual_seed(0)
        self.cfg = SimpleNamespace(
            n_layers=N_LAYERS,
            d_model=D_MODEL,
            d_vocab=D_VOCAB,
            d_vocab_out=D_VOCAB,
            model_name="linear-toy-bridge",
            dtype=dtype,
            device="cpu",
        )
        self.compatibility_mode = False
        self._weights_processed = False
        self.forward_calls = 0
        self.embed = nn.Embedding(D_VOCAB, D_MODEL, dtype=dtype)
        nn.init.normal_(self.embed.weight, std=0.2)
        self.hook_embed = HookPoint()
        self.hook_embed.name = "hook_embed"
        self.blocks = nn.ModuleList(
            [_LinearBlock(D_MODEL, layer, dtype) for layer in range(N_LAYERS)]
        )
        self.ln_final = nn.Identity()
        self.unembed = nn.Linear(D_MODEL, D_VOCAB, bias=False, dtype=dtype)
        nn.init.normal_(self.unembed.weight, std=0.2)
        self.eval()

    @property
    def hook_dict(self) -> dict[str, HookPoint]:
        hooks: dict[str, HookPoint] = {"hook_embed": self.hook_embed}
        for layer, block in enumerate(self.blocks):
            hooks[f"blocks.{layer}.hook_out"] = block.hook_out
        return hooks

    def check_hooks_to_add(self, name: str) -> None:  # pragma: no cover - trivial
        del name

    def parameters(self, recurse: bool = True):  # type: ignore[override]
        # A production bridge delegates this to its wrapped HF model; this toy owns
        # its small modules directly, so enumerate the nn.Module tree.
        return nn.Module.parameters(self, recurse=recurse)

    def named_parameters(  # type: ignore[override]
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ):
        return nn.Module.named_parameters(
            self, prefix=prefix, recurse=recurse, remove_duplicate=remove_duplicate
        )

    def to_tokens(self, prompt: str) -> torch.Tensor:
        ids = [(3 * index + len(prompt)) % D_VOCAB for index in range(SEQ_LEN)]
        return torch.tensor([ids], dtype=torch.long)

    def forward(
        self, tokens: torch.Tensor, return_type: str | None = "logits"
    ) -> torch.Tensor | None:
        self.forward_calls += 1
        residual = self.hook_embed(self.embed(tokens))
        for block in self.blocks:
            residual = block(residual)
        if return_type is None:
            return None
        return self.unembed(self.ln_final(residual))

    @contextmanager
    def hooks(
        self,
        fwd_hooks: list[tuple[str, Any]] = [],
        bwd_hooks: list[tuple[str, Any]] = [],
        reset_hooks_end: bool = True,
        clear_contexts: bool = False,
    ) -> Iterator["_LinearToyBridge"]:
        del clear_contexts
        added: list[tuple[HookPoint, str, Any]] = []
        for direction, specs in (("fwd", fwd_hooks), ("bwd", bwd_hooks)):
            for name, hook_fn in specs:
                hook_point = self.hook_dict[name]
                added.append((hook_point, direction, hook_point.add_hook(hook_fn, dir=direction)))
        try:
            yield self
        finally:
            if reset_hooks_end:
                for hook_point, direction, handle in added:
                    handle.hook.remove()
                    handles = hook_point.fwd_hooks if direction == "fwd" else hook_point.bwd_hooks
                    if handle in handles:
                        handles.remove(handle)


def _metric_fn(answer: int, wrong: int) -> Callable[[torch.Tensor], torch.Tensor]:
    def metric(logits: torch.Tensor) -> torch.Tensor:
        return logits[0, -1, answer] - logits[0, -1, wrong]

    return metric


def test_gradient_cache_only_covers_filtered_names() -> None:
    model = _LinearToyBridge()
    tokens = model.to_tokens("prompt")
    metric = _metric_fn(answer=1, wrong=2)

    result = cache_activation_and_gradient(
        model, tokens, metric, names_filter=["blocks.0.hook_out"]
    )

    assert set(result.activations) == {"blocks.0.hook_out"}
    assert set(result.gradients) == {"blocks.0.hook_out"}
    grad = result.gradients["blocks.0.hook_out"]
    assert grad is not None
    assert grad.shape == result.activations["blocks.0.hook_out"].shape
    assert torch.isfinite(grad).all()


def test_gradient_cache_matches_closed_form_linear_gradient() -> None:
    model = _LinearToyBridge()
    tokens = model.to_tokens("prompt")
    answer, wrong = 1, 2
    metric = _metric_fn(answer, wrong)

    result = cache_activation_and_gradient(
        model, tokens, metric, names_filter=["blocks.0.hook_out"]
    )
    grad = result.gradients["blocks.0.hook_out"]

    # Closed form: metric = (u_a - u_b) . (I + W1) h0[-1]; blocks are position-wise
    # so the gradient is zero except at the final position.
    direction = model.unembed.weight[answer] - model.unembed.weight[wrong]  # [d_model]
    jac = torch.eye(D_MODEL) + model.blocks[1].linear.weight  # d h1 / d h0
    expected_last = jac.T @ direction
    expected = torch.zeros(1, SEQ_LEN, D_MODEL)
    expected[0, -1] = expected_last

    torch.testing.assert_close(grad, expected)


def test_gradient_cache_activation_only_skips_gradients() -> None:
    model = _LinearToyBridge()
    tokens = model.to_tokens("prompt")
    metric = _metric_fn(answer=1, wrong=2)

    result = cache_activation_and_gradient(
        model, tokens, metric, names_filter=["blocks.0.hook_out"], compute_gradient=False
    )

    # Activation-only pass: activations populated, every gradient left None.
    assert set(result.activations) == {"blocks.0.hook_out"}
    assert torch.isfinite(result.activations["blocks.0.hook_out"]).all()
    assert set(result.gradients) == {"blocks.0.hook_out"}
    assert result.gradients["blocks.0.hook_out"] is None


# ---------------------------------------------------------------------------
# Typed computational-graph node model
# ---------------------------------------------------------------------------

N_HEADS = 2
D_HEAD = 2


def _synthetic_node_cache(
    n_layers: int = N_LAYERS,
    seq_len: int = SEQ_LEN,
    n_heads: int = N_HEADS,
    d_head: int = D_HEAD,
    d_model: int = D_MODEL,
) -> GradientCache:
    """A cache whose keys/shapes carry the standard node-granularity hook points.

    Node enumeration only reads hook names and tensor shapes, so the contents can
    be zeros; this keeps the graph test model-free and independent of any forward
    pass.
    """
    activations: dict[str, torch.Tensor] = {"hook_embed": torch.zeros(1, seq_len, d_model)}
    for layer in range(n_layers):
        activations[f"blocks.{layer}.attn.hook_z"] = torch.zeros(1, seq_len, n_heads, d_head)
        activations[f"blocks.{layer}.hook_mlp_out"] = torch.zeros(1, seq_len, d_model)
    return GradientCache(
        activations=activations,
        gradients={name: None for name in activations},
        metric=torch.tensor(0.0),
    )


def _cfg_stub(n_layers: int = N_LAYERS) -> SimpleNamespace:
    return SimpleNamespace(cfg=SimpleNamespace(n_layers=n_layers))


def test_node_hook_name_and_key_validation() -> None:
    assert Node(kind="embed", position=0).hook_name == "hook_embed"
    assert (
        Node(kind="attn_head_out", layer=1, head=0, position=2).hook_name == "blocks.1.attn.hook_z"
    )
    assert Node(kind="mlp_out", layer=0, position=1).hook_name == "blocks.0.hook_mlp_out"

    # The typed key rejects malformed nodes rather than building a wrong graph.
    with pytest.raises(ValueError):
        Node(kind="embed", position=0, layer=0)
    with pytest.raises(ValueError):
        Node(kind="attn_head_out", layer=0, position=0)  # head missing
    with pytest.raises(ValueError):
        Node(kind="mlp_out", layer=0, head=0, position=0)  # head not allowed


def test_enumerate_nodes_returns_expected_keys() -> None:
    nodes = enumerate_nodes(_cfg_stub(), _synthetic_node_cache())

    # embed(pos) + per layer [head*pos attn-head-out + pos mlp-out]
    expected = SEQ_LEN + N_LAYERS * (N_HEADS * SEQ_LEN + SEQ_LEN)
    assert len(nodes) == expected
    assert len(set(nodes)) == expected  # nodes are unique + hashable

    embed_nodes = [n for n in nodes if n.kind == "embed"]
    assert {n.position for n in embed_nodes} == set(range(SEQ_LEN))
    assert all(n.layer is None and n.head is None for n in embed_nodes)

    attn_nodes = [n for n in nodes if n.kind == "attn_head_out"]
    assert {(n.layer, n.head) for n in attn_nodes} == {
        (layer, head) for layer in range(N_LAYERS) for head in range(N_HEADS)
    }

    mlp_nodes = [n for n in nodes if n.kind == "mlp_out"]
    assert {(n.layer, n.position) for n in mlp_nodes} == {
        (layer, pos) for layer in range(N_LAYERS) for pos in range(SEQ_LEN)
    }
    assert all(n.head is None for n in mlp_nodes)


def test_enumerate_nodes_raises_on_missing_hook() -> None:
    cache = _synthetic_node_cache()
    del cache.activations["blocks.1.hook_mlp_out"]

    with pytest.raises(ValueError, match="blocks.1.hook_mlp_out"):
        enumerate_nodes(_cfg_stub(), cache)


# ---------------------------------------------------------------------------
# Configuration and result API
# ---------------------------------------------------------------------------


def test_config_defaults_are_the_supported_node_sweep() -> None:
    config = EdgeAttributionConfig()
    assert config.granularity == "node"
    assert config.ig_steps == 1


def test_config_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="ig_steps"):
        EdgeAttributionConfig(ig_steps=0)


@pytest.mark.parametrize(
    "config, field_name, bad_value",
    [(EdgeAttributionConfig(), "granularity", "edges"), (FaithfulnessConfig(), "ablation", "zero")],
)
def test_config_rejects_unknown_modes(config: Any, field_name: str, bad_value: str) -> None:
    # Set after construction: under pytest the type-check hook would reject it at __init__ first.
    object.__setattr__(config, field_name, bad_value)
    with pytest.raises(ValueError, match=field_name):
        config.__post_init__()


def test_config_accepts_edge_granularity() -> None:
    config = EdgeAttributionConfig(granularity="edge")
    assert config.granularity == "edge"
    assert config.ig_steps == 1


def test_config_ig_steps_above_one_raises_not_implemented() -> None:
    with pytest.raises(NotImplementedError, match="integrated gradient"):
        EdgeAttributionConfig(ig_steps=5)


def test_top_nodes_ranks_by_effect_magnitude() -> None:
    small = Node(kind="embed", position=0)
    big_negative = Node(kind="mlp_out", layer=0, position=1)
    medium = Node(kind="attn_head_out", layer=1, head=0, position=2)
    result = AttributionResult(
        node_scores={small: 0.1, big_negative: -5.0, medium: 2.0},
    )

    ranked = result.top_nodes(k=2)
    assert [node for node, _ in ranked] == [big_negative, medium]

    # k beyond the node count returns every node, still magnitude-ordered.
    assert [node for node, _ in result.top_nodes(k=10)] == [big_negative, medium, small]


def test_top_edges_ranks_by_effect_magnitude() -> None:
    small = (Node(kind="embed", position=0), Node(kind="mlp_in", layer=0, position=0))
    big_negative = (
        Node(kind="embed", position=0),
        Node(kind="q_input", layer=0, head=0, position=0),
    )
    medium = (
        Node(kind="attn_head_out", layer=0, head=0, position=0),
        Node(kind="mlp_in", layer=1, position=0),
    )
    result = AttributionResult(
        node_scores={},
        edge_scores={small: 0.1, big_negative: -5.0, medium: 2.0},
    )

    ranked = result.top_edges(k=2)
    assert [(writer, reader) for writer, reader, _ in ranked] == [big_negative, medium]

    # k beyond the edge count returns every edge, still magnitude-ordered.
    full = result.top_edges(k=10)
    assert [(writer, reader) for writer, reader, _ in full] == [big_negative, medium, small]
    assert [score for _, _, score in full] == [-5.0, 2.0, 0.1]


def test_top_edges_empty_when_no_edge_sweep_has_run() -> None:
    result = AttributionResult(node_scores={})
    assert result.edge_scores == {}
    assert result.top_edges() == []


# ---------------------------------------------------------------------------
# Node attribution entry point
# ---------------------------------------------------------------------------


class _AttnMlpBlock(nn.Module):
    """A linear block exposing the ``hook_z`` and ``hook_mlp_out`` families nodes are read from."""

    def __init__(self, d_model: int, n_heads: int, d_head: int, layer: int, dtype: torch.dtype):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_head
        self.w_z = nn.Linear(d_model, n_heads * d_head, bias=False, dtype=dtype)
        self.w_o = nn.Linear(n_heads * d_head, d_model, bias=False, dtype=dtype)
        self.w_mlp = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        self.dropout = nn.Dropout(p=0.5)
        for linear in (self.w_z, self.w_o, self.w_mlp):
            nn.init.normal_(linear.weight, std=0.2)
        self.hook_z = HookPoint()
        self.hook_z.name = f"blocks.{layer}.attn.hook_z"
        self.hook_mlp_out = HookPoint()
        self.hook_mlp_out.name = f"blocks.{layer}.hook_mlp_out"

    def forward(self, residual: torch.Tensor) -> torch.Tensor:
        batch, seq, _ = residual.shape
        z = self.hook_z(self.w_z(residual).reshape(batch, seq, self.n_heads, self.d_head))
        attn_out = self.w_o(z.reshape(batch, seq, self.n_heads * self.d_head))
        residual = residual + self.dropout(attn_out)
        mlp_out = self.hook_mlp_out(self.w_mlp(residual))
        return residual + mlp_out


class _NodeGraphToyBridge(_LinearToyBridge):
    """A tiny ``TransformerBridge`` carrying the full node-granularity hook graph.

    Inherits ``_LinearToyBridge``'s ``hooks()`` / parameter plumbing but swaps in
    blocks with ``attn.hook_z`` + ``hook_mlp_out`` so ``attribution_patch`` can
    enumerate and score every node.
    """

    def __init__(self, *, dtype: torch.dtype = torch.float32) -> None:
        nn.Module.__init__(self)
        self._hook_registry: dict[str, HookPoint] = {}
        self.context_level = 0
        torch.manual_seed(0)
        self.cfg = SimpleNamespace(
            n_layers=N_LAYERS,
            d_model=D_MODEL,
            d_vocab=D_VOCAB,
            d_vocab_out=D_VOCAB,
            model_name="node-graph-toy-bridge",
            dtype=dtype,
            device="cpu",
        )
        self.compatibility_mode = False
        self._weights_processed = False
        self.forward_calls = 0
        self.embed = nn.Embedding(D_VOCAB, D_MODEL, dtype=dtype)
        nn.init.normal_(self.embed.weight, std=0.2)
        self.hook_embed = HookPoint()
        self.hook_embed.name = "hook_embed"
        self.blocks = nn.ModuleList(
            [_AttnMlpBlock(D_MODEL, N_HEADS, D_HEAD, layer, dtype) for layer in range(N_LAYERS)]
        )
        self.ln_final = nn.Identity()
        self.unembed = nn.Linear(D_MODEL, D_VOCAB, bias=False, dtype=dtype)
        nn.init.normal_(self.unembed.weight, std=0.2)
        self.eval()

    @property
    def hook_dict(self) -> dict[str, HookPoint]:
        hooks: dict[str, HookPoint] = {"hook_embed": self.hook_embed}
        for layer, block in enumerate(self.blocks):
            hooks[f"blocks.{layer}.attn.hook_z"] = block.hook_z
            hooks[f"blocks.{layer}.hook_mlp_out"] = block.hook_mlp_out
        return hooks

    def forward(
        self, tokens: torch.Tensor, return_type: str | None = "logits"
    ) -> torch.Tensor | None:
        self.forward_calls += 1
        residual = self.hook_embed(self.embed(tokens))
        for block in self.blocks:
            residual = block(residual)
        if return_type is None:
            return None
        return self.unembed(self.ln_final(residual))


def _expected_node_count() -> int:
    return SEQ_LEN + N_LAYERS * (N_HEADS * SEQ_LEN + SEQ_LEN)


def test_gradient_cache_defaults_to_the_node_hook_set() -> None:
    """``names_filter=None`` caches the node hook set, not every hook point.

    On a real Bridge, "every hook point" raises: ``hook_dict`` exposes gated points
    (``hook_mlp_in``, ``attn.hook_result``, split-QKV inputs) that ``add_hook``
    rejects unless the matching ``set_use_*`` flag is on. The default filter falls
    back to the node graph's hook set so it works out of the box.
    """
    model = _NodeGraphToyBridge()
    tokens = torch.tensor([[1, 2, 3]])
    metric = _metric_fn(answer=1, wrong=2)

    result = cache_activation_and_gradient(model, tokens, metric)

    expected = {
        "hook_embed",
        "blocks.0.attn.hook_z",
        "blocks.0.hook_mlp_out",
        "blocks.1.attn.hook_z",
        "blocks.1.hook_mlp_out",
    }
    assert set(result.activations) == expected
    assert set(result.gradients) == expected


def test_attribution_patch_scores_every_node_with_finite_values() -> None:
    model = _NodeGraphToyBridge()
    clean = torch.tensor([[1, 2, 3]])
    corrupt = torch.tensor([[3, 2, 1]])

    result = attribution_patch(model, clean, corrupt, _metric_fn(answer=1, wrong=2))

    assert isinstance(result, AttributionResult)
    assert len(result.node_scores) == _expected_node_count()
    assert all(isinstance(score, float) for score in result.node_scores.values())
    assert all(math.isfinite(score) for score in result.node_scores.values())
    assert result.edge_scores == {}
    # top_nodes ranks the scored graph by magnitude.
    assert len(result.top_nodes(k=3)) == 3


def test_attribution_patch_averages_scores_across_the_batch() -> None:
    model = _NodeGraphToyBridge()
    clean = torch.tensor([[1, 2, 3], [0, 4, 5]])
    corrupt = torch.tensor([[3, 2, 1], [5, 4, 0]])
    metric = _metric_fn(answer=1, wrong=2)

    batched = attribution_patch(model, clean, corrupt, metric)
    per_example = [
        attribution_patch(model, clean[i : i + 1], corrupt[i : i + 1], metric) for i in range(2)
    ]

    assert set(batched.node_scores) == set(per_example[0].node_scores)
    for node in batched.node_scores:
        expected = (per_example[0].node_scores[node] + per_example[1].node_scores[node]) / 2
        assert batched.node_scores[node] == pytest.approx(expected)


def test_attribution_patch_raises_on_token_length_mismatch() -> None:
    model = _NodeGraphToyBridge()
    clean = torch.tensor([[1, 2, 3]])
    corrupt = torch.tensor([[1, 2]])

    with pytest.raises(ValueError, match="same length"):
        attribution_patch(model, clean, corrupt, _metric_fn(answer=1, wrong=2))


def test_attribution_patch_raises_on_batch_size_mismatch() -> None:
    model = _NodeGraphToyBridge()
    clean = torch.tensor([[1, 2, 3], [3, 2, 1]])
    corrupt = torch.tensor([[3, 2, 1]])

    with pytest.raises(ValueError, match="same number of prompt pairs"):
        attribution_patch(model, clean, corrupt, _metric_fn(answer=1, wrong=2))


def test_attribution_patch_rejects_model_in_training_mode() -> None:
    model = _NodeGraphToyBridge()
    model.train()
    tokens = torch.tensor([[1, 2, 3]])

    with pytest.raises(ValueError, match=r"model\.eval\(\)"):
        attribution_patch(model, tokens, tokens, _metric_fn(answer=1, wrong=2))
    assert model.training is True
    assert model.forward_calls == 0


def test_attribution_patch_rejects_nested_submodule_in_training_mode() -> None:
    model = _NodeGraphToyBridge()
    model.blocks[1].dropout.train()
    tokens = torch.tensor([[1, 2, 3]])
    assert model.training is False
    assert model.blocks[1].training is False

    with pytest.raises(ValueError, match=r"model\.eval\(\)"):
        attribution_patch(model, tokens, tokens, _metric_fn(answer=1, wrong=2))
    assert model.training is False
    assert model.blocks[1].training is False
    assert model.blocks[1].dropout.training is True
    assert model.forward_calls == 0


def test_attribution_patch_rejects_hidden_original_model_training_mode() -> None:
    model = _NodeGraphToyBridge()
    original_model = nn.Sequential(nn.Linear(D_MODEL, D_MODEL))
    original_model.eval()
    original_model[0].train()
    model.__dict__["original_model"] = original_model
    tokens = torch.tensor([[1, 2, 3]])

    with pytest.raises(ValueError, match="original_model"):
        attribution_patch(model, tokens, tokens, _metric_fn(answer=1, wrong=2))
    assert original_model.training is False
    assert original_model[0].training is True
    assert model.forward_calls == 0


def test_attribution_patch_identical_inputs_are_exactly_zero_in_eval_mode() -> None:
    model = _NodeGraphToyBridge()
    tokens = torch.tensor([[1, 2, 3]])

    result = attribution_patch(model, tokens, tokens, _metric_fn(answer=1, wrong=2))

    assert result.node_scores
    assert all(score == 0.0 for score in result.node_scores.values())


# ---------------------------------------------------------------------------
# Linear-model reconstruction identity
# ---------------------------------------------------------------------------
#
# ``_NodeGraphToyBridge`` is fully linear, so first-order node scores are exact and the
# identities below hold at a tight ``atol``.


def _metric_delta(
    model: _NodeGraphToyBridge,
    clean: torch.Tensor,
    corrupt: torch.Tensor,
    metric_fn: Callable[[torch.Tensor], torch.Tensor],
) -> float:
    with torch.no_grad():
        return float(metric_fn(model(clean)) - metric_fn(model(corrupt)))


def _patch_node_toward_clean(
    model: _NodeGraphToyBridge,
    corrupt: torch.Tensor,
    node: Node,
    clean_activations: dict[str, torch.Tensor],
    metric_fn: Callable[[torch.Tensor], torch.Tensor],
) -> float:
    """Run the corrupt forward with ``node``'s activation replaced by its clean value."""
    clean_value = clean_activations[node.hook_name]

    def hook(tensor: torch.Tensor, *, hook: Any) -> torch.Tensor:
        del hook
        if node.kind == "attn_head_out":
            tensor[0, node.position, node.head] = clean_value[0, node.position, node.head]
        else:
            tensor[0, node.position] = clean_value[0, node.position]
        return tensor

    with torch.no_grad(), model.hooks(fwd_hooks=[(node.hook_name, hook)]):
        return float(metric_fn(model(corrupt)))


def test_linear_reconstruction_identity_holds_on_a_complete_cut() -> None:
    """Node attribution reconstructs ``m(clean) - m(corrupt)`` exactly on a complete cut.

    Summing every node overcounts (downstream writes contain upstream ones); embed alone is a cut.
    """
    model = _NodeGraphToyBridge()
    clean = torch.tensor([[1, 2, 3]])
    corrupt = torch.tensor([[3, 2, 1]])
    metric = _metric_fn(answer=1, wrong=2)

    result = attribution_patch(model, clean, corrupt, metric)
    embed_reconstruction = sum(
        score for node, score in result.node_scores.items() if node.kind == "embed"
    )

    assert embed_reconstruction == pytest.approx(
        _metric_delta(model, clean, corrupt, metric), abs=1e-6
    )


def test_linear_single_node_patch_matches_score_and_sign() -> None:
    """Patching one node corrupt->clean moves the metric by exactly its score.

    For a linear model the first-order attribution of a single node equals the exact
    effect of patching only that node from its corrupt value to its clean value
    (everything upstream held at corrupt). This pins the sign/direction convention
    end to end across all three node families: a positive score corresponds to the
    metric moving in the positive direction under the denoising patch.
    """
    model = _NodeGraphToyBridge()
    clean = torch.tensor([[1, 2, 3]])
    corrupt = torch.tensor([[3, 2, 1]])
    metric = _metric_fn(answer=1, wrong=2)

    # names_filter=None defaults to the node hook set, which for this toy is every hook.
    clean_cache = cache_activation_and_gradient(model, clean, metric)
    result = attribution_patch(model, clean, corrupt, metric)
    with torch.no_grad():
        m_corrupt = float(metric(model(corrupt)))

    covered: set[str] = set()
    for node, score in result.top_nodes(k=len(result.node_scores)):
        delta_m = _patch_node_toward_clean(model, corrupt, node, clean_cache.activations, metric)
        delta_m -= m_corrupt
        assert delta_m == pytest.approx(score, abs=1e-6)
        if abs(score) > 1e-6:
            assert (delta_m > 0) == (score > 0)  # denoising sign convention
        covered.add(node.kind)

    assert covered == {"embed", "attn_head_out", "mlp_out"}


# ---------------------------------------------------------------------------
# The denoising convention on a nonlinear model
# ---------------------------------------------------------------------------
#
# Every toy bridge above is linear, so its Jacobian is input-independent and the
# clean and corrupt runs share a gradient. That hides the "gradient is taken from
# the corrupt run" half of the denoising convention: repointing ``_node_effects``
# at ``clean_cache.gradients`` would leave every linear test green.
# ``_NonlinearNodeGraphToyBridge`` adds a GELU MLP so the two runs' gradients
# diverge, which makes the corrupt-vs-clean choice observable.


class _NonlinearAttnMlpBlock(_AttnMlpBlock):
    """``_AttnMlpBlock`` with a GELU MLP so the residual->metric map is nonlinear.

    The extra ``w_mlp_in`` + GELU make ``d(metric)/d(activation)`` input-dependent,
    so the clean and corrupt runs no longer share a Jacobian. Without a
    nonlinearity the two caches hold identical gradients and which run the score
    reads from cannot be told apart.
    """

    def __init__(self, d_model: int, n_heads: int, d_head: int, layer: int, dtype: torch.dtype):
        super().__init__(d_model, n_heads, d_head, layer, dtype)
        self.w_mlp_in = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        nn.init.normal_(self.w_mlp_in.weight, std=0.6)

    def forward(self, residual: torch.Tensor) -> torch.Tensor:
        batch, seq, _ = residual.shape
        z = self.hook_z(self.w_z(residual).reshape(batch, seq, self.n_heads, self.d_head))
        residual = residual + self.w_o(z.reshape(batch, seq, self.n_heads * self.d_head))
        hidden = torch.nn.functional.gelu(self.w_mlp_in(residual))
        mlp_out = self.hook_mlp_out(self.w_mlp(hidden))
        return residual + mlp_out


class _NonlinearNodeGraphToyBridge(_NodeGraphToyBridge):
    """``_NodeGraphToyBridge`` whose MLPs carry a GELU, so gradients are input-dependent.

    Reuses the parent's hook graph and ``hooks()`` plumbing but swaps the linear
    blocks for :class:`_NonlinearAttnMlpBlock`, giving the clean and corrupt runs
    genuinely different gradients.
    """

    def __init__(self, *, dtype: torch.dtype = torch.float32) -> None:
        super().__init__(dtype=dtype)
        torch.manual_seed(1)
        self.blocks = nn.ModuleList(
            [
                _NonlinearAttnMlpBlock(D_MODEL, N_HEADS, D_HEAD, layer, dtype)
                for layer in range(N_LAYERS)
            ]
        )
        self.eval()


def test_nonlinear_node_scores_read_the_corrupt_run_gradient() -> None:
    """On a nonlinear model the score reads the corrupt run's gradient, not the clean one.

    Linear toys share one Jacobian across both runs, so only a nonlinear model can pin this.
    """
    model = _NonlinearNodeGraphToyBridge()
    clean = torch.tensor([[1, 2, 3]])
    corrupt = torch.tensor([[3, 2, 1]])
    metric = _metric_fn(answer=1, wrong=2)

    # Both caches carry gradients so the two conventions can be contrasted directly.
    clean_cache = cache_activation_and_gradient(model, clean, metric)
    corrupt_cache = cache_activation_and_gradient(model, corrupt, metric)
    nodes = enumerate_nodes(model, corrupt_cache)

    # Fixture guard: the nonlinearity must actually make the runs' gradients differ,
    # otherwise this test would silently pass on a still-linear model.
    assert any(
        not torch.allclose(clean_cache.gradients[name], corrupt_cache.gradients[name])
        for name in corrupt_cache.gradients
    )

    result = attribution_patch(model, clean, corrupt, metric)

    # attribution_patch scores the corrupt-gradient convention...
    corrupt_grad_scores = _node_effects(clean_cache, corrupt_cache, nodes)
    for node in nodes:
        assert result.node_scores[node] == pytest.approx(corrupt_grad_scores[node])

    # ...which genuinely diverges from the clean-gradient convention (same delta,
    # clean run's gradient). If _node_effects read the clean gradient instead, the
    # two would coincide and this assertion would fail.
    clean_grad_scores = _node_effects(
        clean_cache,
        GradientCache(
            activations=corrupt_cache.activations,
            gradients=clean_cache.gradients,
            metric=corrupt_cache.metric,
        ),
        nodes,
    )
    assert any(
        corrupt_grad_scores[node] != pytest.approx(clean_grad_scores[node]) for node in nodes
    )

    # Behavioural pin, independent of _node_effects: a single-node corrupt->clean
    # patch moves the metric in the score's direction. The estimate is first-order
    # on a nonlinear model, so assert the sign (not the exact value) across every
    # non-negligible node and confirm at least one was actually checked.
    with torch.no_grad():
        m_corrupt = float(metric(model(corrupt)))
    checked = 0
    for node, score in result.top_nodes(k=len(result.node_scores)):
        if abs(score) < 1e-3:
            continue
        delta_m = _patch_node_toward_clean(model, corrupt, node, clean_cache.activations, metric)
        delta_m -= m_corrupt
        assert (delta_m > 0) == (score > 0)  # denoising sign convention
        checked += 1
    assert checked > 0


# ---------------------------------------------------------------------------
# Edge-granularity hook requirements
# ---------------------------------------------------------------------------
#
# Edges into and out of an attention head read hook points a node sweep never
# needs: the per-head ``attn.hook_result`` (writer) and the split
# ``attn.hook_q_input``/``hook_k_input``/``hook_v_input`` (reader). Both
# families exist on the Bridge unconditionally but only fire once their owning
# config flag is on.


class _GatedEdgeHookBlock(nn.Module):
    """A block exposing the per-head hook points edge granularity reads.

    ``hook_result`` and the split ``hook_q_input``/``hook_k_input``/
    ``hook_v_input`` mirror the real Bridge's fire-time gating: the HookPoints
    exist unconditionally, but the block only calls them when the matching
    ``cfg`` flag is on, so their activation is absent from a cache built while
    the flag is off rather than present with a placeholder value.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_head: int,
        layer: int,
        dtype: torch.dtype,
        cfg: SimpleNamespace,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_heads = n_heads
        self.d_head = d_head
        self.w_z = nn.Linear(d_model, n_heads * d_head, bias=False, dtype=dtype)
        self.w_o = nn.Linear(n_heads * d_head, d_model, bias=False, dtype=dtype)
        self.w_mlp = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        for linear in (self.w_z, self.w_o, self.w_mlp):
            nn.init.normal_(linear.weight, std=0.2)
        self.hook_z = HookPoint()
        self.hook_z.name = f"blocks.{layer}.attn.hook_z"
        self.hook_mlp_out = HookPoint()
        self.hook_mlp_out.name = f"blocks.{layer}.hook_mlp_out"
        self.hook_result = HookPoint()
        self.hook_result.name = f"blocks.{layer}.attn.hook_result"
        self.hook_q_input = HookPoint()
        self.hook_q_input.name = f"blocks.{layer}.attn.hook_q_input"
        self.hook_k_input = HookPoint()
        self.hook_k_input.name = f"blocks.{layer}.attn.hook_k_input"
        self.hook_v_input = HookPoint()
        self.hook_v_input.name = f"blocks.{layer}.attn.hook_v_input"

    def forward(self, residual: torch.Tensor) -> torch.Tensor:
        batch, seq, d_model = residual.shape
        if self.cfg.use_split_qkv_input:
            per_head_residual = residual.unsqueeze(-2).expand(batch, seq, self.n_heads, d_model)
            self.hook_q_input(per_head_residual)
            self.hook_k_input(per_head_residual)
            self.hook_v_input(per_head_residual)

        z = self.hook_z(self.w_z(residual).reshape(batch, seq, self.n_heads, self.d_head))
        if self.cfg.use_attn_result:
            # Distributive over per-head weight slicing: summing this per-head
            # decomposition equals self.w_o(z_flat) exactly (no bias term to split).
            w_o_per_head = self.w_o.weight.reshape(d_model, self.n_heads, self.d_head).permute(
                1, 2, 0
            )
            per_head_out = self.hook_result(torch.einsum("bshd,hdm->bshm", z, w_o_per_head))
            attn_out = per_head_out.sum(dim=-2)
        else:
            attn_out = self.w_o(z.reshape(batch, seq, self.n_heads * self.d_head))

        residual = residual + attn_out
        mlp_out = self.hook_mlp_out(self.w_mlp(residual))
        return residual + mlp_out


class _EdgeHookToyBridge(_LinearToyBridge):
    """A tiny ``TransformerBridge`` whose blocks carry the edge-granularity hook points.

    ``cfg.use_attn_result``/``cfg.use_split_qkv_input`` default to ``False``,
    matching a real Bridge; ``set_use_attn_result``/``set_use_split_qkv_input``
    toggle them.
    """

    def __init__(self, *, dtype: torch.dtype = torch.float32) -> None:
        nn.Module.__init__(self)
        self._hook_registry: dict[str, HookPoint] = {}
        self.context_level = 0
        torch.manual_seed(0)
        self.cfg = SimpleNamespace(
            n_layers=N_LAYERS,
            d_model=D_MODEL,
            d_vocab=D_VOCAB,
            d_vocab_out=D_VOCAB,
            model_name="edge-hook-toy-bridge",
            dtype=dtype,
            device="cpu",
            use_attn_result=False,
            use_split_qkv_input=False,
            use_hook_mlp_in=False,
            use_attn_in=False,
        )
        self.compatibility_mode = False
        self._weights_processed = False
        self.embed = nn.Embedding(D_VOCAB, D_MODEL, dtype=dtype)
        nn.init.normal_(self.embed.weight, std=0.2)
        self.hook_embed = HookPoint()
        self.hook_embed.name = "hook_embed"
        self.blocks = nn.ModuleList(
            [
                _GatedEdgeHookBlock(D_MODEL, N_HEADS, D_HEAD, layer, dtype, self.cfg)
                for layer in range(N_LAYERS)
            ]
        )
        self.ln_final = nn.Identity()
        self.unembed = nn.Linear(D_MODEL, D_VOCAB, bias=False, dtype=dtype)
        nn.init.normal_(self.unembed.weight, std=0.2)
        self.eval()

    @property
    def hook_dict(self) -> dict[str, HookPoint]:
        hooks: dict[str, HookPoint] = {"hook_embed": self.hook_embed}
        for layer, block in enumerate(self.blocks):
            hooks[f"blocks.{layer}.attn.hook_z"] = block.hook_z
            hooks[f"blocks.{layer}.hook_mlp_out"] = block.hook_mlp_out
            hooks[f"blocks.{layer}.attn.hook_result"] = block.hook_result
            hooks[f"blocks.{layer}.attn.hook_q_input"] = block.hook_q_input
            hooks[f"blocks.{layer}.attn.hook_k_input"] = block.hook_k_input
            hooks[f"blocks.{layer}.attn.hook_v_input"] = block.hook_v_input
        return hooks

    def forward(
        self, tokens: torch.Tensor, return_type: str | None = "logits"
    ) -> torch.Tensor | None:
        residual = self.hook_embed(self.embed(tokens))
        for block in self.blocks:
            residual = block(residual)
        if return_type is None:
            return None
        return self.unembed(self.ln_final(residual))

    def set_use_attn_result(self, use_attn_result: bool) -> None:
        self.cfg.use_attn_result = use_attn_result

    def set_use_split_qkv_input(self, use_split_qkv_input: bool) -> None:
        if use_split_qkv_input and self.cfg.use_attn_in:
            raise ValueError("use_split_qkv_input and use_attn_in are mutually exclusive.")
        self.cfg.use_split_qkv_input = use_split_qkv_input

    def set_use_hook_mlp_in(self, use_hook_mlp_in: bool) -> None:
        self.cfg.use_hook_mlp_in = use_hook_mlp_in

    def set_use_attn_in(self, use_attn_in: bool) -> None:
        if use_attn_in and self.cfg.use_split_qkv_input:
            raise ValueError("use_attn_in and use_split_qkv_input are mutually exclusive.")
        self.cfg.use_attn_in = use_attn_in


def test_required_hook_names_edge_granularity_adds_per_head_families() -> None:
    node_names = set(_required_hook_names(N_LAYERS))
    edge_names = set(_required_hook_names(N_LAYERS, granularity="edge"))

    assert node_names < edge_names
    for layer in range(N_LAYERS):
        assert f"blocks.{layer}.attn.hook_result" in edge_names
        assert f"blocks.{layer}.attn.hook_q_input" in edge_names
        assert f"blocks.{layer}.attn.hook_k_input" in edge_names
        assert f"blocks.{layer}.attn.hook_v_input" in edge_names


def test_ensure_edge_hook_flags_enables_required_bridge_flags() -> None:
    model = _EdgeHookToyBridge()
    assert model.cfg.use_attn_result is False
    assert model.cfg.use_split_qkv_input is False
    assert model.cfg.use_hook_mlp_in is False

    _ensure_edge_hook_flags(model)

    assert model.cfg.use_attn_result is True
    assert model.cfg.use_split_qkv_input is True
    assert model.cfg.use_hook_mlp_in is True


def test_edge_hook_flags_enables_required_flags_inside_the_scope() -> None:
    model = _EdgeHookToyBridge()
    assert model.cfg.use_attn_result is False
    assert model.cfg.use_split_qkv_input is False
    assert model.cfg.use_hook_mlp_in is False

    with _edge_hook_flags(model):
        assert model.cfg.use_attn_result is True
        assert model.cfg.use_split_qkv_input is True
        assert model.cfg.use_hook_mlp_in is True


def test_edge_hook_flags_restore_prior_state_on_exit() -> None:
    model = _EdgeHookToyBridge()

    with _edge_hook_flags(model):
        pass

    assert model.cfg.use_attn_result is False
    assert model.cfg.use_split_qkv_input is False
    assert model.cfg.use_hook_mlp_in is False


def test_edge_hook_flags_leave_already_enabled_flags_enabled() -> None:
    model = _EdgeHookToyBridge()
    model.set_use_attn_result(True)
    model.set_use_hook_mlp_in(True)

    with _edge_hook_flags(model):
        assert model.cfg.use_attn_result is True
        assert model.cfg.use_hook_mlp_in is True

    assert model.cfg.use_attn_result is True
    assert model.cfg.use_hook_mlp_in is True
    assert model.cfg.use_split_qkv_input is False


def test_edge_hook_flags_restore_flags_when_the_body_raises() -> None:
    model = _EdgeHookToyBridge()

    with pytest.raises(RuntimeError, match="sweep exploded"):
        with _edge_hook_flags(model):
            raise RuntimeError("sweep exploded")

    assert model.cfg.use_attn_result is False
    assert model.cfg.use_split_qkv_input is False
    assert model.cfg.use_hook_mlp_in is False
    assert model.cfg.use_attn_in is False


def test_edge_hook_flags_tolerate_a_caller_with_use_attn_in_set() -> None:
    model = _EdgeHookToyBridge()
    model.set_use_attn_in(True)
    assert model.cfg.use_attn_in is True

    with _edge_hook_flags(model):
        # use_attn_in is mutually exclusive with use_split_qkv_input, so the
        # scope must clear it before enabling the split input.
        assert model.cfg.use_attn_in is False
        assert model.cfg.use_split_qkv_input is True

    assert model.cfg.use_attn_in is True
    assert model.cfg.use_split_qkv_input is False


def test_edge_hook_flags_populate_the_per_head_cache() -> None:
    model = _EdgeHookToyBridge()
    _ensure_edge_hook_flags(model)
    tokens = model.to_tokens("prompt")
    metric = _metric_fn(answer=1, wrong=2)
    edge_names = _required_hook_names(N_LAYERS, granularity="edge")

    cache = cache_activation_and_gradient(model, tokens, metric, names_filter=edge_names)

    assert set(cache.activations) == set(edge_names)
    for layer in range(N_LAYERS):
        assert cache.activations[f"blocks.{layer}.attn.hook_result"].shape == (
            1,
            SEQ_LEN,
            N_HEADS,
            D_MODEL,
        )
        for input_hook in ("hook_q_input", "hook_k_input", "hook_v_input"):
            assert cache.activations[f"blocks.{layer}.attn.{input_hook}"].shape == (
                1,
                SEQ_LEN,
                N_HEADS,
                D_MODEL,
            )

    # No missing hook points: the shared check is a no-op.
    _check_required_hooks(cache, edge_names, "edge graph", "hint unused when nothing is missing")


def test_missing_edge_hook_raises_instead_of_silently_shrinking_the_graph() -> None:
    model = _EdgeHookToyBridge()  # flags left off: per-head hooks never fire
    tokens = model.to_tokens("prompt")
    metric = _metric_fn(answer=1, wrong=2)
    edge_names = _required_hook_names(N_LAYERS, granularity="edge")

    cache = cache_activation_and_gradient(model, tokens, metric, names_filter=edge_names)

    assert "blocks.0.attn.hook_result" not in cache.activations

    with pytest.raises(ValueError, match="attn.hook_result"):
        _check_required_hooks(cache, edge_names, "edge graph", "enable use_attn_result.")


# ---------------------------------------------------------------------------
# Edge enumeration in the typed graph
# ---------------------------------------------------------------------------
#
# An edge u -> v carries writer u's residual-stream contribution into reader
# v's input. Readers are the per-head split-QKV inputs (q_input/k_input/
# v_input) and the MLP entry (mlp_in); writers are the existing node kinds
# (embed, attn_head_out, mlp_out). At a fixed sequence position, a reader
# connects to every writer that precedes it in the residual stream so far --
# the graph never mixes across positions, matching the per-position Node key.


def _synthetic_edge_cache(
    n_layers: int = N_LAYERS,
    seq_len: int = SEQ_LEN,
    n_heads: int = N_HEADS,
    d_head: int = D_HEAD,
    d_model: int = D_MODEL,
) -> GradientCache:
    """A cache whose keys/shapes carry the edge-granularity hook points.

    Edge enumeration only reads hook names and tensor shapes, so the contents
    can be zeros; this keeps the graph test model-free and independent of any
    forward pass.
    """
    cache = _synthetic_node_cache(
        n_layers=n_layers, seq_len=seq_len, n_heads=n_heads, d_head=d_head, d_model=d_model
    )
    for layer in range(n_layers):
        cache.activations[f"blocks.{layer}.attn.hook_result"] = torch.zeros(
            1, seq_len, n_heads, d_model
        )
        for input_hook in ("hook_q_input", "hook_k_input", "hook_v_input"):
            cache.activations[f"blocks.{layer}.attn.{input_hook}"] = torch.zeros(
                1, seq_len, n_heads, d_model
            )
        cache.activations[f"blocks.{layer}.hook_mlp_in"] = torch.zeros(1, seq_len, d_model)
    cache.activations[f"blocks.{n_layers - 1}.hook_resid_post"] = torch.zeros(1, seq_len, d_model)
    cache.gradients = {name: None for name in cache.activations}
    return cache


def test_reader_node_hook_name_and_key_validation() -> None:
    assert (
        Node(kind="q_input", layer=0, head=1, position=2).hook_name == "blocks.0.attn.hook_q_input"
    )
    assert (
        Node(kind="k_input", layer=1, head=0, position=0).hook_name == "blocks.1.attn.hook_k_input"
    )
    assert (
        Node(kind="v_input", layer=0, head=0, position=0).hook_name == "blocks.0.attn.hook_v_input"
    )
    assert Node(kind="mlp_in", layer=1, position=0).hook_name == "blocks.1.hook_mlp_in"

    # The typed key rejects malformed reader nodes rather than building a wrong graph.
    with pytest.raises(ValueError):
        Node(kind="q_input", layer=0, position=0)  # head missing
    with pytest.raises(ValueError):
        Node(kind="mlp_in", layer=0, head=0, position=0)  # head not allowed


def _expected_edge_count(n_layers: int, n_heads: int, seq_len: int) -> int:
    """Independent count of writer -> reader pairs for the dense per-position graph.

    At each position, a reader connects to every writer enumerated so far: the
    three per-head QKV readers at a layer see everything upstream of that
    layer's attention, and the MLP reader additionally sees that layer's own
    attention writes. After the layers, the terminal logits reader connects to
    every writer available at that position.
    """
    total_per_position = 0
    available = 1  # embed
    for _ in range(n_layers):
        total_per_position += 3 * n_heads * available  # q/k/v readers
        available += n_heads  # this layer's attn_head_out writers
        total_per_position += available  # mlp_in reader
        available += 1  # this layer's mlp_out writer
    total_per_position += available  # logits reader sees every writer
    return seq_len * total_per_position


def test_enumerate_edges_returns_expected_writer_reader_pairs() -> None:
    cache = _synthetic_edge_cache()
    edges = enumerate_edges(_cfg_stub(), cache)

    assert len(edges) == _expected_edge_count(N_LAYERS, N_HEADS, SEQ_LEN)
    assert len(set(edges)) == len(edges)  # no duplicate (u, v) pairs
    assert all(writer.position == reader.position for writer, reader in edges)

    # embed is the first writer at its position, so every reader at that
    # position has a direct edge from it.
    readers_at_0 = {reader for writer, reader in edges if writer.position == 0}
    for reader in readers_at_0:
        assert (Node(kind="embed", position=0), reader) in edges

    # the final layer's MLP output reaches the terminal logits reader, so it is
    # a writer in this graph even though no per-layer reader sees it.
    terminal_writer = Node(kind="mlp_out", layer=N_LAYERS - 1, position=0)
    logits_reader = Node(kind="logits", layer=N_LAYERS - 1, position=0)
    assert (terminal_writer, logits_reader) in edges


def test_enumerate_edges_connects_every_final_writer_to_the_logits_reader() -> None:
    cache = _synthetic_edge_cache()
    edges = enumerate_edges(_cfg_stub(), cache)

    for position in range(SEQ_LEN):
        logits_reader = Node(kind="logits", layer=N_LAYERS - 1, position=position)
        writers_to_logits = {writer for writer, reader in edges if reader == logits_reader}

        expected = {Node(kind="embed", position=position)}
        for layer in range(N_LAYERS):
            for head in range(N_HEADS):
                expected.add(Node(kind="attn_head_out", layer=layer, head=head, position=position))
            expected.add(Node(kind="mlp_out", layer=layer, position=position))

        assert writers_to_logits == expected
        # the logits reader is a reader only; it never appears as a writer.
        assert all(writer != logits_reader for writer, _ in edges)


def test_enumerate_edges_raises_on_missing_reader_hook() -> None:
    cache = _synthetic_edge_cache()
    del cache.activations["blocks.0.hook_mlp_in"]

    with pytest.raises(ValueError, match="blocks.0.hook_mlp_in"):
        enumerate_edges(_cfg_stub(), cache)


def test_assert_edges_unique_raises_on_duplicate() -> None:
    reader = Node(kind="mlp_in", layer=0, position=0)
    writer = Node(kind="embed", position=0)

    with pytest.raises(ValueError, match="more than once"):
        _assert_edges_unique([(writer, reader), (writer, reader)])


def test_enumerate_edges_drops_same_layer_heads_from_mlp_reader_on_parallel_attn_mlp() -> None:
    cache = _synthetic_edge_cache()
    parallel_stub = SimpleNamespace(cfg=SimpleNamespace(n_layers=N_LAYERS, parallel_attn_mlp=True))

    edges = enumerate_edges(parallel_stub, cache)
    _assert_edges_unique(edges)

    for position in range(SEQ_LEN):
        # A layer's own heads do not feed that layer's MLP: it reads the layer
        # input, not the post-attention residual.
        for layer in range(N_LAYERS):
            mlp_reader = Node(kind="mlp_in", layer=layer, position=position)
            for head in range(N_HEADS):
                same_layer_head = Node(
                    kind="attn_head_out", layer=layer, head=head, position=position
                )
                assert (same_layer_head, mlp_reader) not in edges

        # Cross-layer head -> mlp_in and terminal ->logits edges are unaffected.
        upstream_head = Node(kind="attn_head_out", layer=0, head=0, position=position)
        assert (upstream_head, Node(kind="mlp_in", layer=1, position=position)) in edges
        logits_reader = Node(kind="logits", layer=N_LAYERS - 1, position=position)
        assert (upstream_head, logits_reader) in edges

    # The sequential graph does keep the same-layer head -> mlp_in edge dropped here.
    sequential_edges = enumerate_edges(_cfg_stub(), cache)
    head0 = Node(kind="attn_head_out", layer=0, head=0, position=0)
    assert (head0, Node(kind="mlp_in", layer=0, position=0)) in sequential_edges
    assert (head0, Node(kind="mlp_in", layer=0, position=0)) not in edges


@pytest.mark.parametrize("parallel", [False, True])
def test_edge_graph_is_the_collection_of_its_edges(parallel: bool) -> None:
    stub = SimpleNamespace(cfg=SimpleNamespace(n_layers=N_LAYERS, parallel_attn_mlp=parallel))
    graph = _EdgeGraph.from_cache(stub, _synthetic_edge_cache())
    expected = _toy_ablation_edges(parallel)

    assert list(graph) == expected
    assert len(graph) == len(expected)
    class_counts = Counter(_edge_class(edge) for edge in expected)
    assert list(graph.class_counts().items()) == list(class_counts.items())

    # Every pair of nodes, with one position, layer and head beyond the graph on each side.
    nodes = [
        Node(kind, position, layer=layer, head=head)
        for kinds, layers, heads in (
            (["embed"], [None], [None]),
            (["attn_head_out", "q_input", "k_input", "v_input"], range(3), range(-1, 3)),
            (["mlp_out", "mlp_in", "logits"], range(3), [None]),
        )
        for kind, layer, head in itertools.product(kinds, layers, heads)
        for position in range(-1, SEQ_LEN + 1)
    ]
    assert {edge for edge in itertools.product(nodes, nodes) if edge in graph} == set(expected)


# ---------------------------------------------------------------------------
# Edge attribution scoring
# ---------------------------------------------------------------------------
#
# Unlike _GatedEdgeHookBlock's discarded probes, _EdgeScoringBlock feeds every reader hook into
# the forward, so each edge gets a real, distinguishable gradient.


class _EdgeScoringBlock(nn.Module):
    """A block whose split-QKV inputs and MLP entry are read, not just probed.

    Each head's z is a linear combination of that head's own hook_q_input /
    hook_k_input / hook_v_input, through independent per-head weights, so an
    edge into one input family is distinguishable from an edge into another.
    Whether a cfg flag is on only changes whether the corresponding HookPoint
    fires (and so whether it is visible in a cache); the per-head
    decomposition of the residual is distributive, so the computed value is
    identical either way, mirroring _GatedEdgeHookBlock's hook_result split.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_head: int,
        layer: int,
        dtype: torch.dtype,
        cfg: SimpleNamespace,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_heads = n_heads
        self.d_head = d_head
        self.w_q = nn.Linear(d_model, n_heads * d_head, bias=False, dtype=dtype)
        self.w_k = nn.Linear(d_model, n_heads * d_head, bias=False, dtype=dtype)
        self.w_v = nn.Linear(d_model, n_heads * d_head, bias=False, dtype=dtype)
        self.w_o = nn.Linear(n_heads * d_head, d_model, bias=False, dtype=dtype)
        self.w_mlp = nn.Linear(d_model, d_model, bias=False, dtype=dtype)
        for linear in (self.w_q, self.w_k, self.w_v, self.w_o, self.w_mlp):
            nn.init.normal_(linear.weight, std=0.2)
        self.hook_z = HookPoint()
        self.hook_z.name = f"blocks.{layer}.attn.hook_z"
        self.hook_mlp_out = HookPoint()
        self.hook_mlp_out.name = f"blocks.{layer}.hook_mlp_out"
        self.hook_result = HookPoint()
        self.hook_result.name = f"blocks.{layer}.attn.hook_result"
        self.hook_q_input = HookPoint()
        self.hook_q_input.name = f"blocks.{layer}.attn.hook_q_input"
        self.hook_k_input = HookPoint()
        self.hook_k_input.name = f"blocks.{layer}.attn.hook_k_input"
        self.hook_v_input = HookPoint()
        self.hook_v_input.name = f"blocks.{layer}.attn.hook_v_input"
        self.hook_mlp_in = HookPoint()
        self.hook_mlp_in.name = f"blocks.{layer}.hook_mlp_in"
        self.hook_resid_post = HookPoint()
        self.hook_resid_post.name = f"blocks.{layer}.hook_resid_post"

    def forward(self, residual: torch.Tensor) -> torch.Tensor:
        batch, seq, d_model = residual.shape
        layer_input = residual
        per_head_residual = residual.unsqueeze(-2).expand(batch, seq, self.n_heads, d_model)
        if self.cfg.use_split_qkv_input:
            q_input = self.hook_q_input(per_head_residual)
            k_input = self.hook_k_input(per_head_residual)
            v_input = self.hook_v_input(per_head_residual)
        else:
            q_input = k_input = v_input = per_head_residual

        w_q_per_head = self.w_q.weight.reshape(self.n_heads, self.d_head, d_model)
        w_k_per_head = self.w_k.weight.reshape(self.n_heads, self.d_head, d_model)
        w_v_per_head = self.w_v.weight.reshape(self.n_heads, self.d_head, d_model)
        z = self.hook_z(
            torch.einsum("bshm,hdm->bshd", q_input, w_q_per_head)
            + torch.einsum("bshm,hdm->bshd", k_input, w_k_per_head)
            + torch.einsum("bshm,hdm->bshd", v_input, w_v_per_head)
        )

        w_o_per_head = self.w_o.weight.reshape(d_model, self.n_heads, self.d_head).permute(1, 2, 0)
        per_head_out_raw = self._attention_output(torch.einsum("bshd,hdm->bshm", z, w_o_per_head))
        if self.cfg.use_attn_result:
            per_head_out = self.hook_result(per_head_out_raw)
        else:
            per_head_out = per_head_out_raw
        residual = residual + self._attention_write(per_head_out.sum(dim=-2))

        mlp_in = layer_input if self.cfg.parallel_attn_mlp else residual
        mlp_in = self.hook_mlp_in(mlp_in) if self.cfg.use_hook_mlp_in else mlp_in
        mlp_out = self.hook_mlp_out(self.w_mlp(mlp_in))
        return self.hook_resid_post(residual + mlp_out)

    def _attention_output(self, per_head_out: torch.Tensor) -> torch.Tensor:
        """Transform the per-head attention output before the residual; identity here."""
        return per_head_out

    def _attention_write(self, summed: torch.Tensor) -> torch.Tensor:
        """The summed head output as the residual stream receives it; identity here."""
        return summed


class _NonlinearEdgeScoringBlock(_EdgeScoringBlock):
    """``_EdgeScoringBlock`` with a GELU on the attention output path.

    Without it, any circuit holding every edge into the logits reader recovers the metric outright.
    """

    def _attention_output(self, per_head_out: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.gelu(per_head_out)


class _EdgeScoringToyBridge(_LinearToyBridge):
    """A tiny ``TransformerBridge`` whose edge-granularity hooks all sit on the data path.

    Every reader hook point (``hook_q_input``/``hook_k_input``/``hook_v_input``,
    ``hook_mlp_in``) and writer hook point (``hook_result``) that
    :func:`enumerate_edges` connects is read by the forward computation itself,
    so ``cache_activation_and_gradient``'s backward hooks capture real,
    per-edge gradients.
    """

    def __init__(self, *, dtype: torch.dtype = torch.float32) -> None:
        nn.Module.__init__(self)
        self._hook_registry: dict[str, HookPoint] = {}
        self.context_level = 0
        torch.manual_seed(0)
        self.cfg = SimpleNamespace(
            n_layers=N_LAYERS,
            d_model=D_MODEL,
            d_vocab=D_VOCAB,
            d_vocab_out=D_VOCAB,
            model_name="edge-scoring-toy-bridge",
            dtype=dtype,
            device="cpu",
            parallel_attn_mlp=False,
            use_attn_result=False,
            use_split_qkv_input=False,
            use_hook_mlp_in=False,
        )
        self.compatibility_mode = False
        self._weights_processed = False
        self.embed = nn.Embedding(D_VOCAB, D_MODEL, dtype=dtype)
        nn.init.normal_(self.embed.weight, std=0.2)
        self.hook_embed = HookPoint()
        self.hook_embed.name = "hook_embed"
        self.blocks = nn.ModuleList(
            [
                _EdgeScoringBlock(D_MODEL, N_HEADS, D_HEAD, layer, dtype, self.cfg)
                for layer in range(N_LAYERS)
            ]
        )
        self.ln_final = nn.Identity()
        self.unembed = nn.Linear(D_MODEL, D_VOCAB, bias=False, dtype=dtype)
        nn.init.normal_(self.unembed.weight, std=0.2)
        self.eval()

    @property
    def hook_dict(self) -> dict[str, HookPoint]:
        hooks: dict[str, HookPoint] = {"hook_embed": self.hook_embed}
        for layer, block in enumerate(self.blocks):
            hooks[f"blocks.{layer}.attn.hook_z"] = block.hook_z
            hooks[f"blocks.{layer}.hook_mlp_out"] = block.hook_mlp_out
            hooks[f"blocks.{layer}.attn.hook_result"] = block.hook_result
            hooks[f"blocks.{layer}.attn.hook_q_input"] = block.hook_q_input
            hooks[f"blocks.{layer}.attn.hook_k_input"] = block.hook_k_input
            hooks[f"blocks.{layer}.attn.hook_v_input"] = block.hook_v_input
            hooks[f"blocks.{layer}.hook_mlp_in"] = block.hook_mlp_in
            hooks[f"blocks.{layer}.hook_resid_post"] = block.hook_resid_post
        return hooks

    def forward(
        self, tokens: torch.Tensor, return_type: str | None = "logits"
    ) -> torch.Tensor | None:
        residual = self.hook_embed(self.embed(tokens))
        for block in self.blocks:
            residual = block(residual)
        if return_type is None:
            return None
        return self.unembed(self.ln_final(residual))

    def set_use_attn_result(self, use_attn_result: bool) -> None:
        self.cfg.use_attn_result = use_attn_result

    def set_use_split_qkv_input(self, use_split_qkv_input: bool) -> None:
        self.cfg.use_split_qkv_input = use_split_qkv_input

    def set_use_hook_mlp_in(self, use_hook_mlp_in: bool) -> None:
        self.cfg.use_hook_mlp_in = use_hook_mlp_in


class _NonlinearEdgeScoringToyBridge(_EdgeScoringToyBridge):
    """``_EdgeScoringToyBridge`` whose attention output passes through a GELU."""

    def __init__(self, *, dtype: torch.dtype = torch.float32) -> None:
        super().__init__(dtype=dtype)
        torch.manual_seed(1)
        self.blocks = nn.ModuleList(
            [
                _NonlinearEdgeScoringBlock(D_MODEL, N_HEADS, D_HEAD, layer, dtype, self.cfg)
                for layer in range(N_LAYERS)
            ]
        )
        # The parent's eval() ran before these blocks existed, so they would
        # otherwise start in training mode and trip require_eval_mode.
        self.eval()


def test_attribution_patch_edge_granularity_scores_every_edge_with_finite_values() -> None:
    model = _EdgeScoringToyBridge()
    clean = torch.tensor([[1, 2, 3]])
    corrupt = torch.tensor([[3, 2, 1]])
    metric = _metric_fn(answer=1, wrong=2)

    result = attribution_patch(
        model, clean, corrupt, metric, config=EdgeAttributionConfig(granularity="edge")
    )

    assert isinstance(result, AttributionResult)
    assert len(result.edge_scores) == _expected_edge_count(N_LAYERS, N_HEADS, SEQ_LEN)
    assert all(isinstance(score, float) for score in result.edge_scores.values())
    assert all(math.isfinite(score) for score in result.edge_scores.values())

    top = result.top_edges(k=5)
    assert len(top) == 5
    magnitudes = [abs(score) for _, _, score in top]
    assert magnitudes == sorted(magnitudes, reverse=True)
    for writer, reader, score in top:
        assert (writer, reader) in result.edge_scores
        assert result.edge_scores[(writer, reader)] == score


def test_attribution_patch_edge_aggregation_reconstructs_direct_node_scores() -> None:
    """A writer's edge-score aggregate equals its direct node score, exactly.

    A writer reaches the metric through every edge enumerate_edges gives it,
    including the edge to the terminal logits reader. That final edge carries the
    writer's direct skip-connection contribution -- the part of its residual write
    that no per-layer reader consumes, only the final readout does -- so the
    aggregate over a writer's outgoing edges is its whole first-order effect and
    equals the direct node score. This holds for every writer, including the final
    layer's MLP output, whose only outgoing edge is the one to the logits reader.
    """
    model = _EdgeScoringToyBridge()
    clean = torch.tensor([[1, 2, 3]])
    corrupt = torch.tensor([[3, 2, 1]])
    metric = _metric_fn(answer=1, wrong=2)

    edge_result = attribution_patch(
        model, clean, corrupt, metric, config=EdgeAttributionConfig(granularity="edge")
    )
    node_result = attribution_patch(
        model, clean, corrupt, metric, config=EdgeAttributionConfig(granularity="node")
    )

    # The final layer's MLP output now has an outgoing edge (to the logits
    # reader), so it appears in the edge aggregate rather than being absent.
    terminal_writer = Node(kind="mlp_out", layer=N_LAYERS - 1, position=0)
    assert terminal_writer in edge_result.node_scores

    assert set(edge_result.node_scores) == set(node_result.node_scores)
    for node, direct_score in node_result.node_scores.items():
        assert edge_result.node_scores[node] == pytest.approx(direct_score, abs=1e-5)


def _naive_edge_effects(
    clean_cache: GradientCache,
    corrupt_cache: GradientCache,
    edges: list[tuple[Node, Node]],
) -> dict[tuple[Node, Node], float]:
    """Per-edge reference score, recomputed the unbatched way for every edge.

    One clean-minus-corrupt subtraction and one ``float((delta_vec *
    grad_vec).sum())`` per edge, so any drift in the batched
    :func:`_edge_effects` shows up as a mismatch against this.
    """
    scores: dict[tuple[Node, Node], float] = {}
    for writer, reader in edges:
        writer_name = _writer_hook_name(writer)
        delta = clean_cache.activations[writer_name] - corrupt_cache.activations[writer_name]
        if writer.kind == "attn_head_out":
            delta_vec = delta[0, writer.position, writer.head]
        else:
            delta_vec = delta[0, writer.position]
        grad = corrupt_cache.gradients[reader.hook_name]
        assert grad is not None
        if reader.kind in ("q_input", "k_input", "v_input"):
            grad_vec = grad[0, reader.position, reader.head]
        else:
            grad_vec = grad[0, reader.position]
        scores[(writer, reader)] = float((delta_vec * grad_vec).sum())
    return scores


def test_edge_effects_scores_logits_reader_edges_with_finite_signed_values() -> None:
    """Every writer -> logits edge is scored, finite, and at least one is nonzero.

    The logits reader takes its gradient at the final ``hook_resid_post`` and
    contracts over ``d_model`` at the readout position, so a writer's direct
    path to the output is a real edge with a genuine signed score rather than a
    structural zero.
    """
    model = _EdgeScoringToyBridge()
    _ensure_edge_hook_flags(model)
    clean = torch.tensor([[1, 2, 3]])
    corrupt = torch.tensor([[3, 2, 1]])
    metric = _metric_fn(answer=1, wrong=2)
    edge_hook_names = _edge_hook_names(N_LAYERS)

    clean_cache = cache_activation_and_gradient(
        model, clean, metric, names_filter=edge_hook_names, compute_gradient=False
    )
    corrupt_cache = cache_activation_and_gradient(
        model, corrupt, metric, names_filter=edge_hook_names
    )
    edges = enumerate_edges(model, corrupt_cache)
    scores = _edge_effects(clean_cache, corrupt_cache, edges)
    reference = _naive_edge_effects(clean_cache, corrupt_cache, edges)

    logits_edges = [(writer, reader) for writer, reader in edges if reader.kind == "logits"]
    assert logits_edges  # the terminal reader closes the graph
    for edge in logits_edges:
        assert math.isfinite(scores[edge])
        assert scores[edge] == pytest.approx(reference[edge], abs=1e-6)

    # The readout position is the one _metric_fn reads, so the direct paths there
    # carry a genuine, signed effect, not a structural zero.
    readout = SEQ_LEN - 1
    assert any(abs(scores[edge]) > 1e-6 for edge in logits_edges if edge[1].position == readout)


def test_edge_effects_batched_scores_match_the_naive_per_edge_reference() -> None:
    """The batched scorer reproduces the unbatched per-edge scores exactly.

    _edge_effects caches each writer's delta once and scores each reader's
    incoming edges with one batched product. Pinning it to the plain per-edge
    reference guards against a future change to that batching silently shifting
    any edge's score.
    """
    model = _EdgeScoringToyBridge()
    _ensure_edge_hook_flags(model)
    clean = torch.tensor([[1, 2, 3]])
    corrupt = torch.tensor([[3, 2, 1]])
    metric = _metric_fn(answer=1, wrong=2)
    edge_hook_names = _edge_hook_names(N_LAYERS)

    clean_cache = cache_activation_and_gradient(
        model, clean, metric, names_filter=edge_hook_names, compute_gradient=False
    )
    corrupt_cache = cache_activation_and_gradient(
        model, corrupt, metric, names_filter=edge_hook_names
    )
    edges = enumerate_edges(model, corrupt_cache)

    batched = _edge_effects(clean_cache, corrupt_cache, edges)
    reference = _naive_edge_effects(clean_cache, corrupt_cache, edges)

    assert set(batched) == set(reference)
    for edge in reference:
        assert batched[edge] == pytest.approx(reference[edge], abs=1e-6)


def test_attribution_patch_edge_sweep_restores_caller_hook_flags() -> None:
    """An edge sweep leaves the caller's per-head hook flags as it found them.

    attribution_patch enables use_attn_result / use_split_qkv_input /
    use_hook_mlp_in only for the duration of its caching loop, so a caller whose
    later forwards should not materialize the per-head tensors gets its flags
    back once the sweep returns.
    """
    model = _EdgeScoringToyBridge()
    assert model.cfg.use_attn_result is False
    assert model.cfg.use_split_qkv_input is False
    assert model.cfg.use_hook_mlp_in is False

    attribution_patch(
        model,
        torch.tensor([[1, 2, 3]]),
        torch.tensor([[3, 2, 1]]),
        _metric_fn(answer=1, wrong=2),
        config=EdgeAttributionConfig(granularity="edge"),
    )

    assert model.cfg.use_attn_result is False
    assert model.cfg.use_split_qkv_input is False
    assert model.cfg.use_hook_mlp_in is False


# ---------------------------------------------------------------------------
# Exact-patch parity and mutation-checked reconstruction
# ---------------------------------------------------------------------------
#
# A single-edge activation patch must match _edge_effects' estimate, and mutating one writer's
# captured contribution must move only that writer's edges.


def _edge_writer_delta_vector(
    clean_cache: GradientCache, corrupt_cache: GradientCache, writer: Node
) -> torch.Tensor:
    """The writer's own residual-stream delta at its position (and head, if any)."""
    name = _writer_hook_name(writer)
    delta = clean_cache.activations[name] - corrupt_cache.activations[name]
    if writer.kind == "attn_head_out":
        return delta[0, writer.position, writer.head]
    return delta[0, writer.position]


def test_edge_scores_sum_to_the_readers_direct_input_change() -> None:
    """Summed incoming-edge scores equal a reader's own first-order input-change score.

    A reader's cached input is the running sum of every writer enumerate_edges
    connects to it, so its clean-minus-corrupt delta is exactly the sum of
    those writers' individual deltas -- an algebraic identity of the residual
    stream's additive construction, independent of anything downstream of the
    reader (linear or not). Dotting each side with the reader's gradient and
    comparing must therefore match to floating-point precision.
    """
    model = _EdgeScoringToyBridge()
    _ensure_edge_hook_flags(model)
    clean = torch.tensor([[1, 2, 3]])
    corrupt = torch.tensor([[3, 2, 1]])
    metric = _metric_fn(answer=1, wrong=2)
    edge_hook_names = _edge_hook_names(N_LAYERS)

    clean_cache = cache_activation_and_gradient(
        model, clean, metric, names_filter=edge_hook_names, compute_gradient=False
    )
    corrupt_cache = cache_activation_and_gradient(
        model, corrupt, metric, names_filter=edge_hook_names
    )
    edges = enumerate_edges(model, corrupt_cache)
    _assert_edges_unique(edges)
    edge_scores = _edge_effects(clean_cache, corrupt_cache, edges)

    readers = {reader for _writer, reader in edges}
    checked = 0
    for reader in readers:
        name = reader.hook_name
        delta = clean_cache.activations[name] - corrupt_cache.activations[name]
        grad = corrupt_cache.gradients[name]
        assert grad is not None
        if reader.kind in ("q_input", "k_input", "v_input"):
            delta_vec = delta[0, reader.position, reader.head]
            grad_vec = grad[0, reader.position, reader.head]
        else:
            delta_vec = delta[0, reader.position]
            grad_vec = grad[0, reader.position]
        direct_score = float((delta_vec * grad_vec).sum())

        edge_sum = sum(
            score for (_writer, edge_reader), score in edge_scores.items() if edge_reader == reader
        )
        assert edge_sum == pytest.approx(direct_score, abs=1e-6)
        checked += 1

    assert checked > 0


def _assert_mutation_only_changes_the_perturbed_writers_edges(
    edges: list[tuple[Node, Node]],
    writer: Node,
    perturbation: torch.Tensor,
    baseline_scores: dict[tuple[Node, Node], float],
    mutated_scores: dict[tuple[Node, Node], float],
    corrupt_cache: GradientCache,
) -> None:
    """Assert a single-writer perturbation moved exactly that writer's edges, never a sibling's."""
    changed = 0
    moved = 0
    for edge in edges:
        edge_writer, reader = edge
        if edge_writer == writer:
            grad = corrupt_cache.gradients[reader.hook_name]
            assert grad is not None
            if reader.kind in ("q_input", "k_input", "v_input"):
                grad_vec = grad[0, reader.position, reader.head]
            else:
                grad_vec = grad[0, reader.position]
            shift = float((perturbation * grad_vec).sum())
            expected = baseline_scores[edge] + shift
            # Cancellation in float32 needs an absolute tolerance.
            assert mutated_scores[edge] == pytest.approx(expected, abs=1e-6)
            changed += 1
            if abs(shift) > 1e-6:
                assert mutated_scores[edge] != pytest.approx(baseline_scores[edge])
                moved += 1
        else:
            assert mutated_scores[edge] == baseline_scores[edge]

    assert changed > 0
    assert moved > 0  # the perturbation genuinely shifts scores at the readout position


def test_edge_effects_mutation_only_changes_the_perturbed_writers_edges() -> None:
    """Perturbing one writer's captured contribution changes only that writer's edges.

    ``_edge_effects`` reads each edge's writer delta and reader gradient from
    two independently indexed tensors (writer position/head, reader
    position/head). A slicing bug that mixed up either index could leak a
    perturbation into an edge whose writer was never touched, or fail to move
    an edge whose writer was. Perturbing a single head's slice of a shared
    per-head tensor also exercises the narrower case: sibling heads and
    positions inside the *same* cached tensor must stay untouched.
    """
    model = _EdgeScoringToyBridge()
    _ensure_edge_hook_flags(model)
    clean = torch.tensor([[1, 2, 3]])
    corrupt = torch.tensor([[3, 2, 1]])
    metric = _metric_fn(answer=1, wrong=2)
    edge_hook_names = _edge_hook_names(N_LAYERS)

    clean_cache = cache_activation_and_gradient(
        model, clean, metric, names_filter=edge_hook_names, compute_gradient=False
    )
    corrupt_cache = cache_activation_and_gradient(
        model, corrupt, metric, names_filter=edge_hook_names
    )
    edges = enumerate_edges(model, corrupt_cache)
    _assert_edges_unique(edges)
    baseline_scores = _edge_effects(clean_cache, corrupt_cache, edges)

    # The perturbed writer sits at the readout position (the one _metric_fn reads).
    # This toy is position-wise, so a writer at any other position feeds only
    # zero reader gradients and its edge scores stay zero under any perturbation;
    # placing the writer at the readout position makes the mutation actually move
    # the scores, so the test cannot pass on an all-zeros _edge_effects.
    writer = Node(kind="attn_head_out", layer=0, head=0, position=SEQ_LEN - 1)
    assert any(edge_writer == writer for edge_writer, _reader in edges)

    perturbation = torch.full((D_MODEL,), 0.37, dtype=clean_cache.activations["hook_embed"].dtype)
    writer_name = _writer_hook_name(writer)
    perturbed_activations = dict(clean_cache.activations)
    perturbed_activations[writer_name] = perturbed_activations[writer_name].clone()
    perturbed_activations[writer_name][0, writer.position, writer.head] += perturbation
    perturbed_clean_cache = GradientCache(
        activations=perturbed_activations,
        gradients=clean_cache.gradients,
        metric=clean_cache.metric,
    )

    mutated_scores = _edge_effects(perturbed_clean_cache, corrupt_cache, edges)

    _assert_mutation_only_changes_the_perturbed_writers_edges(
        edges, writer, perturbation, baseline_scores, mutated_scores, corrupt_cache
    )


# ---------------------------------------------------------------------------
# Exact-patch parity
# ---------------------------------------------------------------------------
#
# generic_activation_patch (transformer_lens/patching.py) replaces indexed
# activation slices with clean-cache values; a single-edge patch instead adds
# one writer's delta to a reader's input, so it is driven directly through the
# same hooks() mechanism generic_activation_patch uses internally.


def _patch_edge_toward_clean(
    model: _EdgeScoringToyBridge,
    corrupt: torch.Tensor,
    reader: Node,
    writer_delta: torch.Tensor,
    metric_fn: Callable[[torch.Tensor], torch.Tensor],
) -> float:
    """Run the corrupt forward with only one writer's contribution to `reader` patched toward clean.

    Adds `writer_delta` into the reader's cached input at its position, leaving
    every other writer's contribution to that same reader -- and the rest of
    the corrupt run -- untouched. This is the exact single-edge intervention
    _edge_effects estimates to first order.
    """

    def hook(tensor: torch.Tensor, *, hook: Any) -> torch.Tensor:
        del hook
        tensor = tensor.clone()
        tensor[0, reader.position] = tensor[0, reader.position] + writer_delta
        return tensor

    with torch.no_grad(), model.hooks(fwd_hooks=[(reader.hook_name, hook)]):
        return float(metric_fn(model(corrupt)))


def test_exact_edge_patch_matches_edge_effects_sign_and_magnitude() -> None:
    """A genuine single-edge activation patch matches _edge_effects' estimate.

    On this fully linear toy Bridge the first-order estimate is exact, so both
    sign and magnitude match; a nonlinear model would only be expected to
    match in sign.

    The scored reader sits at the readout position (the one _metric_fn reads).
    This toy is position-wise and the clean/corrupt tokens agree at the interior
    positions, so an edge scored anywhere else would compare zero against zero
    and pass even on an all-zeros _edge_effects; at the readout position the
    tokens differ and the reader gradient is nonzero, so the scores are genuine.
    """
    model = _EdgeScoringToyBridge()
    _ensure_edge_hook_flags(model)
    clean = torch.tensor([[1, 2, 3]])
    corrupt = torch.tensor([[3, 2, 1]])
    metric = _metric_fn(answer=1, wrong=2)
    edge_hook_names = _edge_hook_names(N_LAYERS)

    clean_cache = cache_activation_and_gradient(
        model, clean, metric, names_filter=edge_hook_names, compute_gradient=False
    )
    corrupt_cache = cache_activation_and_gradient(
        model, corrupt, metric, names_filter=edge_hook_names
    )
    edges = enumerate_edges(model, corrupt_cache)
    edge_scores = _edge_effects(clean_cache, corrupt_cache, edges)

    reader = Node(kind="mlp_in", layer=1, position=SEQ_LEN - 1)
    writers = [writer for writer, edge_reader in edges if edge_reader == reader]
    assert {writer.kind for writer in writers} == {"embed", "attn_head_out", "mlp_out"}

    with torch.no_grad():
        m_corrupt = float(metric(model(corrupt)))

    nonzero = 0
    for writer in writers:
        writer_delta = _edge_writer_delta_vector(clean_cache, corrupt_cache, writer)
        patched_metric = _patch_edge_toward_clean(model, corrupt, reader, writer_delta, metric)

        exact_delta_m = patched_metric - m_corrupt
        score = edge_scores[(writer, reader)]
        assert exact_delta_m == pytest.approx(score, abs=1e-5)
        if abs(score) > 1e-6:
            assert (exact_delta_m > 0) == (score > 0)
            nonzero += 1

    assert nonzero > 0  # the readout position mixes tokens, so the edges are not zeros


# ---------------------------------------------------------------------------
# Multi-pair edge averaging and the head -> logits ranking
# ---------------------------------------------------------------------------
#
# The edge branch slices, accumulates, and divides per-pair edge scores by the
# batch exactly as the node branch does. A two-pair sweep whose pairs score
# differently guards that arithmetic: scoring only the first pair, or dropping
# the / batch divide, no longer averages to the right value. The terminal logits
# reader also makes a head's direct-to-output path a rankable edge, which
# top_edges could never return before the reader existed.


def test_attribution_patch_edge_granularity_averages_scores_across_the_batch() -> None:
    """Edge scores are the per-pair mean, mirroring the node-granularity averaging.

    The two pairs score differently, so the batched result equals neither pair
    alone; a loop that scored only the first pair, or skipped the / batch divide,
    would fail both the mean check and the not-equal-to-either check.
    """
    model = _EdgeScoringToyBridge()
    clean = torch.tensor([[1, 2, 3], [0, 4, 5]])
    corrupt = torch.tensor([[3, 2, 1], [5, 4, 0]])
    metric = _metric_fn(answer=1, wrong=2)
    config = EdgeAttributionConfig(granularity="edge")

    batched = attribution_patch(model, clean, corrupt, metric, config=config)
    per_example = [
        attribution_patch(model, clean[i : i + 1], corrupt[i : i + 1], metric, config=config)
        for i in range(2)
    ]

    assert set(batched.edge_scores) == set(per_example[0].edge_scores)

    differs = 0
    for edge in batched.edge_scores:
        first = per_example[0].edge_scores[edge]
        second = per_example[1].edge_scores[edge]
        assert batched.edge_scores[edge] == pytest.approx((first + second) / 2)
        if first != pytest.approx(second):
            differs += 1
    assert differs > 0  # the pairs genuinely differ, so the / batch divide is exercised

    # The batched result matches neither single pair: exact float equality would
    # hold only if the loop scored one pair or skipped the divide.
    assert batched.edge_scores != per_example[0].edge_scores
    assert batched.edge_scores != per_example[1].edge_scores


def test_top_edges_can_surface_a_head_to_logits_edge() -> None:
    """top_edges can now return a head -> logits edge, previously impossible.

    Before the terminal logits reader existed, no writer had an edge to the
    output, so a head's direct-to-output path was never an edge and top_edges
    could never rank it. With the reader in the graph every head gains a
    ->logits edge that competes for the ranking like any other, with a genuine
    signed score at the readout position rather than a structural zero.
    """
    model = _EdgeScoringToyBridge()
    clean = torch.tensor([[1, 2, 3]])
    corrupt = torch.tensor([[3, 2, 1]])
    metric = _metric_fn(answer=1, wrong=2)

    result = attribution_patch(
        model, clean, corrupt, metric, config=EdgeAttributionConfig(granularity="edge")
    )

    ranked = result.top_edges(k=len(result.edge_scores))
    head_to_logits = [
        (writer, reader, score)
        for writer, reader, score in ranked
        if writer.kind == "attn_head_out" and reader.kind == "logits"
    ]
    assert head_to_logits  # the terminal reader gives every head a ->logits edge

    # At least one carries a real signed effect, so the ranking is not over zeros.
    assert any(abs(score) > 1e-6 for _writer, _reader, score in head_to_logits)


# ---------------------------------------------------------------------------
# Writer-output capture (forward-only)
# ---------------------------------------------------------------------------
#
# Forward-only and filtered to the writer families: the opposite contract from
# cache_activation_and_gradient.


def test_writer_hook_names_cover_the_three_writer_families() -> None:
    names = _writer_hook_names(N_LAYERS)

    assert names[0] == "hook_embed"
    for layer in range(N_LAYERS):
        assert f"blocks.{layer}.attn.hook_result" in names
        assert f"blocks.{layer}.hook_mlp_out" in names
    assert not any("hook_q_input" in name for name in names)
    assert not any("hook_mlp_in" in name for name in names)
    assert not any(name.endswith("attn.hook_z") for name in names)


def test_reader_hook_names_cover_the_reader_input_families() -> None:
    names = _reader_hook_names(N_LAYERS)

    for layer in range(N_LAYERS):
        for input_hook in ("hook_q_input", "hook_k_input", "hook_v_input"):
            assert f"blocks.{layer}.attn.{input_hook}" in names
        assert f"blocks.{layer}.hook_mlp_in" in names
    assert not any("hook_result" in name for name in names)
    assert not any("hook_mlp_out" in name for name in names)


def test_capture_writer_outputs_populates_only_the_writer_family() -> None:
    model = _EdgeScoringToyBridge()
    tokens = model.to_tokens("prompt")

    with _edge_hook_flags(model):
        captured = capture_writer_outputs(model, tokens)

    assert set(captured) == set(_writer_hook_names(N_LAYERS))
    assert "blocks.0.attn.hook_q_input" not in captured
    assert "blocks.0.hook_mlp_in" not in captured
    assert "blocks.0.attn.hook_z" not in captured

    assert captured["hook_embed"].shape == (1, SEQ_LEN, D_MODEL)
    for layer in range(N_LAYERS):
        assert captured[f"blocks.{layer}.attn.hook_result"].shape == (
            1,
            SEQ_LEN,
            N_HEADS,
            D_MODEL,
        )
        assert captured[f"blocks.{layer}.hook_mlp_out"].shape == (
            1,
            SEQ_LEN,
            D_MODEL,
        )


def test_capture_writer_outputs_returns_detached_tensors() -> None:
    model = _EdgeScoringToyBridge()
    tokens = model.to_tokens("prompt")

    with _edge_hook_flags(model):
        captured = capture_writer_outputs(model, tokens)

    for tensor in captured.values():
        assert not tensor.requires_grad
        assert tensor.grad_fn is None


def test_capture_writer_outputs_raises_when_the_filter_matches_nothing() -> None:
    model = _EdgeScoringToyBridge()
    tokens = model.to_tokens("prompt")

    with pytest.raises(ValueError, match="matched no hook points"):
        capture_writer_outputs(model, tokens, names_filter=["blocks.0.not_a_hook"])


def test_capture_writer_outputs_needs_no_grad() -> None:
    """The capture runs with autograd off, where the gradient helper refuses."""
    model = _EdgeScoringToyBridge()
    tokens = model.to_tokens("prompt")
    metric = _metric_fn(answer=1, wrong=2)

    with _edge_hook_flags(model), torch.no_grad():
        captured = capture_writer_outputs(model, tokens)
        assert set(captured) == set(_writer_hook_names(N_LAYERS))

        with pytest.raises(ValueError, match="autograd"):
            cache_activation_and_gradient(model, tokens, metric)


# ---------------------------------------------------------------------------
# Reader-input rewrite (edge ablation core)
# ---------------------------------------------------------------------------
#
# Partial circuits need independent reader and logit references; boundary circuits alone
# cannot expose incorrect upstream corrections.


def _ablation_replacement(
    model: _EdgeScoringToyBridge, tokens: torch.Tensor
) -> dict[str, torch.Tensor]:
    """The value standing in for an ablated writer: the corrupt run's own."""
    with _edge_hook_flags(model):
        return capture_writer_outputs(model, tokens)


def test_ablating_the_full_circuit_reproduces_the_clean_metric() -> None:
    """Keeping every edge leaves each reader's input untouched."""
    model = _EdgeScoringToyBridge()
    _ensure_edge_hook_flags(model)
    clean = torch.tensor([[1, 2, 3]])
    corrupt = torch.tensor([[3, 2, 1]])
    metric = _metric_fn(answer=1, wrong=2)
    edge_hook_names = _edge_hook_names(N_LAYERS)

    corrupt_cache = cache_activation_and_gradient(
        model, corrupt, metric, names_filter=edge_hook_names
    )
    clean_cache = cache_activation_and_gradient(
        model, clean, metric, names_filter=edge_hook_names, compute_gradient=False
    )
    edges = _EdgeGraph.from_cache(model, corrupt_cache)
    replacements = _ablation_replacement(model, corrupt)

    with _edge_hook_flags(model):
        ablated_logits = _ablate_edges(model, clean, edges, edges, replacements)

    ablated = float(metric(ablated_logits))
    assert ablated == pytest.approx(float(clean_cache.metric), abs=1e-6)
    # The pair genuinely differs, so this cannot pass on a degenerate pair.
    assert ablated != pytest.approx(float(corrupt_cache.metric), abs=1e-6)


def test_ablation_installs_one_hook_per_reader_hook_point() -> None:
    """Each reader node is corrected once, not once per incoming edge (which would overshoot)."""
    model = _EdgeScoringToyBridge()
    _ensure_edge_hook_flags(model)
    tokens = model.to_tokens("prompt")
    metric = _metric_fn(answer=1, wrong=2)
    edge_hook_names = _edge_hook_names(N_LAYERS)

    corrupt_cache = cache_activation_and_gradient(
        model, tokens, metric, names_filter=edge_hook_names
    )
    edges = _EdgeGraph.from_cache(model, corrupt_cache)
    replacements = _ablation_replacement(model, tokens)

    readers = {reader for _writer, reader in edges}
    assert len(readers) > 0
    # Readers with several incoming edges would get several hooks under a per-edge scheme.
    crowded = {
        reader
        for reader in readers
        if len([writer for writer, edge_reader in edges if edge_reader == reader]) > 1
    }
    assert crowded

    # The ablation's hooks live only during its forward, so count them from a root pre-hook.
    counts: dict[str, int] = {}

    def snapshot(_module: nn.Module, _args: tuple) -> None:
        for reader in readers:
            counts[reader.hook_name] = len(model.hook_dict[reader.hook_name].fwd_hooks)

    handle = model.register_forward_pre_hook(snapshot)
    try:
        with _edge_hook_flags(model):
            _ablate_edges(model, tokens, edges, [], replacements)
    finally:
        handle.remove()

    # The one hook corrects every reader node at its hook point, whatever their number of edges.
    assert counts == {reader.hook_name: 1 for reader in readers}
    assert sum(counts.values()) < len(readers) < len(edges)


def _toy_ablation_edges(parallel: bool = False) -> list[tuple[Node, Node]]:
    """Explicit topology for the two-layer, two-head toy, sequential unless ``parallel``."""
    edges: list[tuple[Node, Node]] = []
    for position in range(SEQ_LEN):
        writers = [
            Node("embed", position),
            Node("attn_head_out", position, layer=0, head=0),
            Node("attn_head_out", position, layer=0, head=1),
            Node("mlp_out", position, layer=0),
            Node("attn_head_out", position, layer=1, head=0),
            Node("attn_head_out", position, layer=1, head=1),
            Node("mlp_out", position, layer=1),
        ]
        kinds: tuple[NodeKind, ...] = ("q_input", "k_input", "v_input")
        for layer, upstream, post_attention in ((0, 1, 3), (1, 4, 6)):
            for kind in kinds:
                for head in range(N_HEADS):
                    reader = Node(kind, position, layer=layer, head=head)
                    edges.extend((writer, reader) for writer in writers[:upstream])
            reader = Node("mlp_in", position, layer=layer)
            seen_by_mlp = upstream if parallel else post_attention
            edges.extend((writer, reader) for writer in writers[:seen_by_mlp])
        reader = Node("logits", position, layer=1)
        edges.extend((writer, reader) for writer in writers)
    return edges


@torch.no_grad()
def _functional_toy_ablation(
    model: _EdgeScoringToyBridge,
    tokens: torch.Tensor,
    excluded: set[tuple[Node, Node]],
    replacements: dict[Node, torch.Tensor],
) -> tuple[torch.Tensor, dict[Node, torch.Tensor], dict[Node, torch.Tensor]]:
    """Evaluate the linear toy by summing edge values, without invoking hooks."""
    writers: dict[Node, torch.Tensor] = {}
    readers: dict[Node, torch.Tensor] = {}

    def read(reader: Node, available: list[Node]) -> torch.Tensor:
        value = torch.stack(
            [
                replacements[writer] if (writer, reader) in excluded else writers[writer]
                for writer in available
            ]
        ).sum(dim=0)
        readers[reader] = value
        return value

    outputs = []
    for position in range(tokens.shape[1]):
        embed = Node("embed", position)
        writers[embed] = model.embed.weight[tokens[0, position]]
        available = [embed]
        for layer, block in enumerate(model.blocks):
            heads = []
            for head in range(N_HEADS):
                z = torch.zeros(D_HEAD, dtype=model.cfg.dtype)
                projections: tuple[tuple[NodeKind, torch.Tensor], ...] = (
                    ("q_input", block.w_q.weight),
                    ("k_input", block.w_k.weight),
                    ("v_input", block.w_v.weight),
                )
                for kind, weight in projections:
                    reader = Node(kind, position, layer=layer, head=head)
                    z += weight[head * D_HEAD : (head + 1) * D_HEAD] @ read(reader, available)
                writer = Node("attn_head_out", position, layer=layer, head=head)
                writers[writer] = block.w_o.weight[:, head * D_HEAD : (head + 1) * D_HEAD] @ z
                heads.append(writer)
            available.extend(heads)
            reader = Node("mlp_in", position, layer=layer)
            writer = Node("mlp_out", position, layer=layer)
            writers[writer] = block.w_mlp.weight @ read(reader, available)
            available.append(writer)
        final = read(Node("logits", position, layer=1), available)
        outputs.append(model.unembed.weight @ final)
    return torch.stack(outputs).unsqueeze(0), writers, readers


def _toy_replacement_tensors(writers: dict[Node, torch.Tensor]) -> dict[str, torch.Tensor]:
    tensors = {"hook_embed": torch.stack([writers[Node("embed", p)] for p in range(SEQ_LEN)])[None]}
    for layer in range(N_LAYERS):
        tensors[f"blocks.{layer}.attn.hook_result"] = torch.stack(
            [
                torch.stack(
                    [writers[Node("attn_head_out", p, layer=layer, head=h)] for h in range(N_HEADS)]
                )
                for p in range(SEQ_LEN)
            ]
        )[None]
        tensors[f"blocks.{layer}.hook_mlp_out"] = torch.stack(
            [writers[Node("mlp_out", p, layer=layer)] for p in range(SEQ_LEN)]
        )[None]
    return tensors


def _observed_toy_ablation(
    model: _EdgeScoringToyBridge,
    clean: torch.Tensor,
    circuit: list[tuple[Node, Node]],
    replacements: dict[Node, torch.Tensor],
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[torch.Tensor, dict[Node, torch.Tensor]]:
    observed: dict[Node, torch.Tensor] = {}
    original_hooks = model.hooks
    edges = _toy_ablation_edges()

    def observer(reader: Node) -> Callable[..., None]:
        def capture(tensor: torch.Tensor, *, hook: Any) -> None:
            del hook
            if reader.head is None:
                observed[reader] = tensor[0, reader.position].clone()
            else:
                observed[reader] = tensor[0, reader.position, reader.head].clone()

        return capture

    @contextmanager
    def hooks(fwd_hooks: list[tuple[str, Any]], **kwargs: Any) -> Iterator[Any]:
        # Observers run after all corrections sharing the reader's hook point.
        observers = [
            (reader.hook_name, observer(reader))
            for reader in dict.fromkeys(reader for _, reader in edges)
        ]
        with original_hooks(fwd_hooks=fwd_hooks + observers, **kwargs):
            yield model

    with monkeypatch.context() as patch, _edge_hook_flags(model):
        patch.setattr(model, "hooks", hooks)
        graph = _EdgeGraph.from_cache(model, _synthetic_edge_cache())
        logits = _ablate_edges(model, clean, graph, circuit, _toy_replacement_tensors(replacements))
    return logits, observed


@pytest.mark.parametrize("kind", ["q_input", "k_input", "v_input", "mlp_in", "logits"])
@pytest.mark.parametrize("head,position", [(0, 0), (1, 2)])
def test_partial_ablation_matches_functional_toy_reference(
    kind: NodeKind, head: int, position: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _EdgeScoringToyBridge(dtype=torch.float64)
    clean = torch.tensor([[1, 2, 3]])
    corrupt = torch.tensor([[3, 2, 1]])
    edges = _toy_ablation_edges()
    assert edges == enumerate_edges(model, _synthetic_edge_cache())
    clean_logits, clean_writers, clean_readers = _functional_toy_ablation(model, clean, set(), {})
    corrupt_logits, replacements, _ = _functional_toy_ablation(model, corrupt, set(), {})
    with torch.no_grad():
        torch.testing.assert_close(clean_logits, model(clean))
        torch.testing.assert_close(corrupt_logits, model(corrupt))
    writer = Node("attn_head_out", position, layer=0, head=head)
    reader = Node(kind, position, layer=1, head=head if kind.endswith("input") else None)
    excluded = {(writer, reader)}
    assert excluded <= set(edges)
    assert not torch.allclose(clean_writers[writer], replacements[writer])
    circuit = [edge for edge in edges if edge not in excluded]
    expected, _, expected_readers = _functional_toy_ablation(model, clean, excluded, replacements)
    actual, observed = _observed_toy_ablation(model, clean, circuit, replacements, monkeypatch)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    assert not torch.allclose(actual, clean_logits)
    assert not torch.allclose(observed[reader], clean_readers[reader])
    assert observed.keys() == expected_readers.keys()
    for node, value in expected_readers.items():
        torch.testing.assert_close(observed[node], value, atol=1e-12, rtol=1e-12)


def test_sparse_partial_ablation_matches_functional_toy_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _EdgeScoringToyBridge(dtype=torch.float64)
    clean = torch.tensor([[1, 2, 3]])
    corrupt = torch.tensor([[3, 2, 1]])
    edges = _toy_ablation_edges()
    clean_logits, _, _ = _functional_toy_ablation(model, clean, set(), {})
    corrupt_logits, replacements, _ = _functional_toy_ablation(model, corrupt, set(), {})
    circuit = edges[::2]
    excluded = set(edges) - set(circuit)
    expected, _, readers = _functional_toy_ablation(model, clean, excluded, replacements)
    actual, observed = _observed_toy_ablation(model, clean, circuit, replacements, monkeypatch)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    assert not torch.allclose(actual, clean_logits)
    assert not torch.allclose(actual, corrupt_logits)
    for reader, value in readers.items():
        torch.testing.assert_close(observed[reader], value, atol=1e-12, rtol=1e-12)


def test_coupled_partial_ablation_uses_intervened_live_writers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _EdgeScoringToyBridge(dtype=torch.float64)
    clean = torch.tensor([[1, 2, 3]])
    corrupt = torch.tensor([[3, 2, 1]])
    edges = _toy_ablation_edges()
    clean_logits, clean_writers, clean_readers = _functional_toy_ablation(model, clean, set(), {})
    _, replacements, _ = _functional_toy_ablation(model, corrupt, set(), {})
    embed = Node("embed", 2)
    writer = Node("attn_head_out", 2, layer=0, head=0)
    downstream = Node("v_input", 2, layer=1, head=1)
    excluded = {
        (embed, Node("q_input", 2, layer=0, head=0)),
        (writer, Node("k_input", 2, layer=1, head=0)),
    }
    circuit = [edge for edge in edges if edge not in excluded]
    assert (writer, downstream) in circuit
    expected, live_writers, readers = _functional_toy_ablation(model, clean, excluded, replacements)
    actual, observed = _observed_toy_ablation(model, clean, circuit, replacements, monkeypatch)
    shift = live_writers[writer] - clean_writers[writer]
    assert not torch.allclose(shift, torch.zeros_like(shift))
    mlp = Node("mlp_out", 2, layer=0)
    mlp_shift = live_writers[mlp] - clean_writers[mlp]
    torch.testing.assert_close(readers[downstream], clean_readers[downstream] + shift + mlp_shift)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    assert not torch.allclose(actual, clean_logits)
    for reader, value in readers.items():
        torch.testing.assert_close(observed[reader], value, atol=1e-12, rtol=1e-12)


def test_ablation_replacement_mutation_isolates_direct_reader_slices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _EdgeScoringToyBridge(dtype=torch.float64)
    clean = torch.tensor([[1, 2, 3]])
    corrupt = torch.tensor([[3, 2, 1]])
    edges = _toy_ablation_edges()
    _, replacements, _ = _functional_toy_ablation(model, corrupt, set(), {})
    writer = Node("attn_head_out", 2, layer=0, head=1)
    excluded_readers = {
        Node("q_input", 2, layer=1, head=0),
        Node("k_input", 2, layer=1, head=1),
        Node("v_input", 2, layer=1, head=0),
    }
    excluded = {(writer, reader) for reader in excluded_readers}
    circuit = [edge for edge in edges if edge not in excluded]
    perturbation = torch.tensor([0.37, -0.19, 0.23, -0.41], dtype=torch.float64)
    mutated = dict(replacements)
    mutated[writer] = replacements[writer] + perturbation
    _, baseline = _observed_toy_ablation(model, clean, circuit, replacements, monkeypatch)
    logits, observed = _observed_toy_ablation(model, clean, circuit, mutated, monkeypatch)
    expected, _, readers = _functional_toy_ablation(model, clean, excluded, mutated)
    torch.testing.assert_close(logits, expected, atol=1e-12, rtol=1e-12)
    for reader, value in readers.items():
        torch.testing.assert_close(observed[reader], value, atol=1e-12, rtol=1e-12)
        # Later MLP and logits readers can change through causal propagation.
        if reader.kind in ("q_input", "k_input", "v_input"):
            shift = perturbation if reader in excluded_readers else torch.zeros_like(perturbation)
            torch.testing.assert_close(
                observed[reader] - baseline[reader], shift, atol=1e-12, rtol=1e-12
            )


def _node_slice(node: Node, tensor: torch.Tensor) -> torch.Tensor:
    return tensor[0, node.position] if node.head is None else tensor[0, node.position, node.head]


def _per_edge_ablation(
    model: _EdgeScoringToyBridge,
    tokens: torch.Tensor,
    excluded: list[tuple[Node, Node]],
    replacements: dict[str, torch.Tensor],
) -> torch.Tensor:
    """The plain form of the ablation: one update of the reader's own slice per excluded edge."""
    live: dict[str, torch.Tensor] = {}

    def capture(tensor: torch.Tensor, *, hook: Any) -> None:
        live[hook.name] = tensor.clone()

    def rebuild(tensor: torch.Tensor, *, hook: Any) -> torch.Tensor:
        rebuilt = tensor.clone()
        for writer, reader in excluded:
            if reader.hook_name == hook.name:
                name = _writer_hook_name(writer)
                value = _node_slice(reader, rebuilt)
                value -= _node_slice(writer, live[name])
                value += _node_slice(writer, replacements[name])
        return rebuilt

    fwd_hooks = [(name, capture) for name in _writer_hook_names(N_LAYERS)]
    fwd_hooks += [(name, rebuild) for name in {reader.hook_name for _, reader in excluded}]
    with torch.no_grad(), _edge_hook_flags(model), model.hooks(fwd_hooks=fwd_hooks):
        return model(tokens)


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("kept", ["nothing", "random", "one class", "everything"])
def test_ablation_equals_one_update_per_edge_to_the_last_bit(parallel: bool, kept: str) -> None:
    model = _EdgeScoringToyBridge()
    model.cfg.parallel_attn_mlp = parallel
    clean, corrupt = torch.tensor([[1, 2, 3]]), torch.tensor([[3, 2, 1]])
    replacements = _ablation_replacement(model, corrupt)
    edges = _toy_ablation_edges(parallel)
    circuit = {
        "nothing": [],
        "random": _random_edge_sets(edges, len(edges) // 3, draws=1, seed=0)[0],
        "one class": [edge for edge in edges if _edge_class(edge) == "into_v"],
        "everything": edges,
    }[kept]
    excluded = [edge for edge in edges if edge not in circuit]
    graph = _EdgeGraph.from_cache(model, _synthetic_edge_cache())

    expected = _per_edge_ablation(model, clean, excluded, replacements)
    with _edge_hook_flags(model):
        assert torch.equal(_ablate_edges(model, clean, graph, circuit, replacements), expected)
    assert torch.equal(expected, model(clean)) == (kept == "everything")


def test_ablation_refuses_a_circuit_edge_outside_the_graph() -> None:
    model = _EdgeScoringToyBridge()
    tokens = torch.tensor([[1, 2, 3]])
    graph = _EdgeGraph.from_cache(model, _synthetic_edge_cache())
    edge = (Node("embed", 1), Node("mlp_in", 0, layer=0))

    with _edge_hook_flags(model), pytest.raises(ValueError, match="not in the graph"):
        _ablate_edges(model, tokens, graph, [edge], _ablation_replacement(model, tokens))


def test_ablation_names_the_edge_whose_writer_was_not_captured() -> None:
    model = _EdgeScoringToyBridge()
    tokens = torch.tensor([[1, 2, 3]])
    replacements = _ablation_replacement(model, tokens)
    del replacements["blocks.0.hook_mlp_out"]
    graph = _EdgeGraph.from_cache(model, _synthetic_edge_cache())
    writer, reader = Node("mlp_out", 2, layer=0), Node("k_input", 2, layer=1, head=1)
    circuit = [edge for edge in graph if edge != (writer, reader)]

    message = re.escape(f"cannot ablate the edge from {writer} into {reader}: no contribution")
    with _edge_hook_flags(model), pytest.raises(ValueError, match=message):
        _ablate_edges(model, tokens, graph, circuit, replacements)


def test_ablation_raises_when_a_writer_contribution_was_not_captured() -> None:
    """An uncaptured writer raises rather than silently skipping the correction."""
    model = _EdgeScoringToyBridge()
    _ensure_edge_hook_flags(model)
    tokens = model.to_tokens("prompt")
    metric = _metric_fn(answer=1, wrong=2)
    edge_hook_names = _edge_hook_names(N_LAYERS)

    corrupt_cache = cache_activation_and_gradient(
        model, tokens, metric, names_filter=edge_hook_names
    )
    edges = _EdgeGraph.from_cache(model, corrupt_cache)

    with _edge_hook_flags(model), pytest.raises(ValueError, match="no contribution captured"):
        _ablate_edges(model, tokens, edges, [], {})


# ---------------------------------------------------------------------------
# Faithfulness (public API)
# ---------------------------------------------------------------------------
#
# Keeping nothing returns the corrupt run even when upstream rebuilds are wrong, so writer
# drops are checked against patching those writers' own outputs instead.


def _faithfulness_toy() -> tuple[_EdgeScoringToyBridge, torch.Tensor, torch.Tensor, Callable]:
    model = _EdgeScoringToyBridge()
    clean = torch.tensor([[1, 2, 3]])
    corrupt = torch.tensor([[3, 2, 1]])
    return model, clean, corrupt, _metric_fn(answer=1, wrong=2)


def _graph_edges(model: _EdgeScoringToyBridge, corrupt: torch.Tensor, metric: Callable) -> list:
    _ensure_edge_hook_flags(model)
    with _edge_hook_flags(model):
        corrupt_cache = cache_activation_and_gradient(
            model, corrupt, metric, names_filter=_edge_hook_names(N_LAYERS)
        )
        return enumerate_edges(model, corrupt_cache)


def test_faithfulness_recovers_the_full_metric_for_the_full_circuit() -> None:
    model, clean, corrupt, metric = _faithfulness_toy()
    edges = _graph_edges(model, corrupt, metric)

    report = faithfulness(model, clean, corrupt, metric, edges)

    assert isinstance(report, FaithfulnessResult)
    assert report.recovered == pytest.approx(1.0, abs=1e-6)
    assert report.circuit_size == len(edges)
    assert report.total_edges == len(edges)


@torch.no_grad()
def _writer_patch_recovery(
    model: _EdgeScoringToyBridge,
    clean: torch.Tensor,
    corrupt: torch.Tensor,
    metric: Callable[[torch.Tensor], torch.Tensor],
    hook_name: str,
    index: tuple,
) -> float:
    """Recovered fraction when ``hook_name[index]`` takes its corrupt value on the clean run."""
    captured: dict[str, torch.Tensor] = {}

    def capture(tensor: torch.Tensor, *, hook: Any) -> None:
        del hook
        captured["corrupt"] = tensor.clone()

    def patch(tensor: torch.Tensor, *, hook: Any) -> torch.Tensor:
        del hook
        patched = tensor.clone()
        patched[index] = captured["corrupt"][index]
        return patched

    with model.hooks(fwd_hooks=[(hook_name, capture)]):
        corrupt_metric = float(metric(model(corrupt)))
    with model.hooks(fwd_hooks=[(hook_name, patch)]):
        patched_metric = float(metric(model(clean)))
    clean_metric = float(metric(model(clean)))
    return (patched_metric - corrupt_metric) / (clean_metric - corrupt_metric)


def _summed_logit_diff(logits: torch.Tensor) -> torch.Tensor:
    return (logits[0, :, 1] - logits[0, :, 2]).sum()


_ALL = slice(None)
# (writer kind, layer, heads, dropped positions, output hook, index). Embed drops one position,
# since all of them is the corrupt run; layer-0 heads share a hook, so their corrections combine.
_WRITER_DROPS: dict[str, tuple[Any, ...]] = {
    "L0H1": ("attn_head_out", 0, [1], range(SEQ_LEN), "blocks.0.attn.hook_z", (0, _ALL, 1)),
    "L0_mlp": ("mlp_out", 0, [None], range(SEQ_LEN), "blocks.0.hook_mlp_out", (0, _ALL)),
    "embed_pos0": ("embed", None, [None], [0], "hook_embed", (0, 0)),
    "L1H1": ("attn_head_out", 1, [1], range(SEQ_LEN), "blocks.1.attn.hook_z", (0, _ALL, 1)),
    "L0H1_pos2": ("attn_head_out", 0, [1], [2], "blocks.0.attn.hook_z", (0, 2, 1)),
    "L0_heads_pos12": (
        "attn_head_out",
        0,
        [0, 1],
        range(1, SEQ_LEN),
        "blocks.0.attn.hook_z",
        (0, slice(1, None), _ALL),
    ),
}


@pytest.mark.parametrize("bridge", [_EdgeScoringToyBridge, _NonlinearEdgeScoringToyBridge])
@pytest.mark.parametrize("drop", list(_WRITER_DROPS))
def test_faithfulness_writer_drop_matches_patching_the_writer_output(
    bridge: type[_EdgeScoringToyBridge], drop: str
) -> None:
    """Dropping writers' out-edges recovers what patching those writers' own outputs does.

    The metric reads every position, so a mishandled edge at any position moves it.
    """
    model = bridge()
    clean = torch.tensor([[1, 2, 3]])
    corrupt = torch.tensor([[4, 1, 5]])
    metric = _summed_logit_diff
    kind, layer, heads, positions, _, _ = _WRITER_DROPS[drop]
    dropped = {
        Node(kind, position, layer=layer, head=head) for head in heads for position in positions
    }
    edges = _graph_edges(model, corrupt, metric)
    circuit = [edge for edge in edges if edge[0] not in dropped]
    assert len(circuit) < len(edges)

    report = faithfulness(model, clean, corrupt, metric, circuit)

    references = {
        name: _writer_patch_recovery(model, clean, corrupt, metric, hook_name, index)
        for name, (*_, hook_name, index) in _WRITER_DROPS.items()
    }
    reference = references.pop(drop)
    assert report.recovered == pytest.approx(reference, abs=1e-5)
    # Dropping nothing recovers 1, dropping everything 0, and dropping another
    # listed writer its own reference; none of those can match this one.
    assert reference != pytest.approx(0.0, abs=1e-2)
    assert reference != pytest.approx(1.0, abs=1e-2)
    assert all(reference != pytest.approx(other, abs=1e-2) for other in references.values())


def test_faithfulness_full_and_corrupt_metrics_match_direct_evaluation() -> None:
    model, clean, corrupt, metric = _faithfulness_toy()

    report = faithfulness(model, clean, corrupt, metric, [])

    with torch.no_grad():
        assert report.full_metric == pytest.approx(float(metric(model(clean))), abs=1e-6)
        assert report.corrupt_metric == pytest.approx(float(metric(model(corrupt))), abs=1e-6)
    # The pair genuinely separates, so the recovered fraction is well defined.
    assert report.full_metric != pytest.approx(report.corrupt_metric)


@pytest.mark.parametrize("config", [FaithfulnessConfig(), FaithfulnessConfig(ablation="mean")])
def test_faithfulness_is_forward_only_and_preserves_parameter_gradients(
    config: FaithfulnessConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, clean, corrupt, metric = _faithfulness_toy()
    circuit = _toy_ablation_edges()[::2]
    mean_tokens = _toy_mean_calibration() if config.ablation == "mean" else None
    baseline = faithfulness(model, clean, corrupt, metric, circuit, config, mean_tokens=mean_tokens)
    parameters = list(model.parameters())
    for index, parameter in enumerate(parameters):
        parameter.grad = torch.full_like(parameter, 0.17) if index % 2 else None
    saved = [None if parameter.grad is None else parameter.grad.clone() for parameter in parameters]

    def forbidden_backward(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("faithfulness must not request a backward pass")

    def forward_metric(logits: torch.Tensor) -> torch.Tensor:
        assert not logits.requires_grad
        return metric(logits)

    monkeypatch.setattr(torch.autograd, "grad", forbidden_backward)
    monkeypatch.setattr(torch.Tensor, "backward", forbidden_backward)
    for enabled in (False, True):
        with torch.set_grad_enabled(enabled):
            report = faithfulness(
                model, clean, corrupt, forward_metric, circuit, config, mean_tokens=mean_tokens
            )
        assert report == baseline
        for parameter, previous in zip(parameters, saved):
            if previous is None:
                assert parameter.grad is None
            else:
                torch.testing.assert_close(parameter.grad, previous, atol=0, rtol=0)


def test_faithfulness_defaults_to_corrupt_ablation() -> None:
    assert FaithfulnessConfig().ablation == "corrupt"


def test_faithfulness_mean_ablation_requires_calibration() -> None:
    model, clean, corrupt, metric = _faithfulness_toy()
    with pytest.raises(ValueError, match="mean_tokens"):
        faithfulness(model, clean, corrupt, metric, [], FaithfulnessConfig(ablation="mean"))


def _toy_mean_calibration() -> torch.Tensor:
    return torch.tensor([[0, 4, 5], [2, 5, 0], [4, 0, 2]])


def _functional_mean_writers(
    model: _EdgeScoringToyBridge, calibration: torch.Tensor
) -> dict[Node, torch.Tensor]:
    examples = [_functional_toy_ablation(model, row[None], set(), {})[1] for row in calibration]
    return {
        writer: torch.stack([example[writer] for example in examples]).mean(dim=0)
        for writer in examples[0]
    }


def test_mean_writer_contributions_preserve_positions_and_heads() -> None:
    model = _EdgeScoringToyBridge(dtype=torch.float64)
    calibration = _toy_mean_calibration()
    expected = _toy_replacement_tensors(_functional_mean_writers(model, calibration))
    first = _toy_replacement_tensors(_functional_toy_ablation(model, calibration[:1], set(), {})[1])
    with _edge_hook_flags(model):
        actual = _mean_writer_contributions(model, calibration)
    assert actual.keys() == expected.keys()
    for name, value in actual.items():
        assert value.shape == expected[name].shape
        assert value.shape[0] == 1
        assert value.shape[1] == calibration.shape[1]
        assert value.dtype == torch.float64
        assert value.device == calibration.device
        assert not value.requires_grad
        torch.testing.assert_close(value, expected[name], atol=1e-12, rtol=1e-12)
        assert not torch.allclose(value, first[name])


@pytest.mark.parametrize("budget", [0, 3, None])
def test_faithfulness_mean_ablation_matches_functional_reference(budget: int | None) -> None:
    model = _EdgeScoringToyBridge(dtype=torch.float64)
    clean = torch.tensor([[1, 2, 3]])
    corrupt = torch.tensor([[3, 2, 1]])
    calibration = _toy_mean_calibration()
    edges = _toy_ablation_edges()
    readout = [edge for edge in edges if edge[1] == Node("logits", SEQ_LEN - 1, layer=1)]
    circuit = edges if budget is None else readout[:budget]
    replacements = _functional_mean_writers(model, calibration)
    clean_logits, _, _ = _functional_toy_ablation(model, clean, set(), {})
    corrupt_logits, _, _ = _functional_toy_ablation(model, corrupt, set(), {})
    expected_logits, _, _ = _functional_toy_ablation(
        model, clean, set(edges) - set(circuit), replacements
    )
    metric = _metric_fn(1, 2)
    expected = float(
        (metric(expected_logits) - metric(corrupt_logits))
        / (metric(clean_logits) - metric(corrupt_logits))
    )
    report = faithfulness(
        model,
        clean,
        corrupt,
        metric,
        circuit,
        FaithfulnessConfig(ablation="mean"),
        mean_tokens=calibration,
    )
    assert report.recovered == pytest.approx(expected, abs=1e-12)
    assert report.full_metric == pytest.approx(float(metric(clean_logits)), abs=1e-12)
    assert report.corrupt_metric == pytest.approx(float(metric(corrupt_logits)), abs=1e-12)
    if budget is None:
        assert report.recovered == pytest.approx(1.0, abs=1e-12)
    elif budget == 0:
        mean_final = sum(
            value for writer, value in replacements.items() if writer.position == clean.shape[1] - 1
        )
        mean_logits = model.unembed.weight.detach() @ mean_final
        torch.testing.assert_close(expected_logits[0, -1], mean_logits, atol=1e-12, rtol=1e-12)
    else:
        empty_logits, _, _ = _functional_toy_ablation(model, clean, set(edges), replacements)
        assert not torch.allclose(expected_logits[0, -1], empty_logits[0, -1])
        assert not torch.allclose(expected_logits[0, -1], clean_logits[0, -1])


def test_faithfulness_mean_ablation_differs_from_corrupt_ablation() -> None:
    model, clean, corrupt, metric = _faithfulness_toy()
    edges = _toy_ablation_edges()
    circuit = edges[::2]
    calibration = _toy_mean_calibration()
    corrupt_report = faithfulness(model, clean, corrupt, metric, circuit)
    mean_report = faithfulness(
        model,
        clean,
        corrupt,
        metric,
        circuit,
        config=FaithfulnessConfig(ablation="mean"),
        mean_tokens=calibration,
    )
    expected_logits, _, _ = _functional_toy_ablation(
        model, clean, set(edges) - set(circuit), _functional_mean_writers(model, calibration)
    )
    expected = (float(metric(expected_logits)) - corrupt_report.corrupt_metric) / (
        corrupt_report.full_metric - corrupt_report.corrupt_metric
    )
    assert mean_report.recovered == pytest.approx(expected, abs=1e-6)
    assert corrupt_report.recovered != pytest.approx(mean_report.recovered)
    assert corrupt_report.full_metric == pytest.approx(mean_report.full_metric)
    assert corrupt_report.corrupt_metric == pytest.approx(mean_report.corrupt_metric)


def test_mean_calibration_does_not_depend_on_evaluated_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, clean, corrupt, metric = _faithfulness_toy()
    calibration = _toy_mean_calibration()
    captured: list[tuple[torch.Tensor, dict[str, torch.Tensor]]] = []

    def capture(model: Any, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        values = capture_writer_outputs(model, tokens)
        captured.append((tokens.clone(), {name: value.clone() for name, value in values.items()}))
        return values

    monkeypatch.setattr(
        "transformer_lens.tools.analysis.attribution_patching.capture_writer_outputs", capture
    )
    for clean, corrupt in (
        (clean, corrupt),
        (torch.tensor([[0, 2, 5]]), torch.tensor([[5, 2, 0]])),
    ):
        faithfulness(
            model,
            clean,
            corrupt,
            metric,
            _toy_ablation_edges()[::2],
            FaithfulnessConfig(ablation="mean"),
            mean_tokens=calibration,
        )
    assert len(captured) == 2 * len(calibration)
    for index, row in enumerate(calibration):
        first_tokens, first_values = captured[index]
        second_tokens, second_values = captured[index + len(calibration)]
        torch.testing.assert_close(first_tokens, row[None], atol=0, rtol=0)
        torch.testing.assert_close(second_tokens, row[None], atol=0, rtol=0)
        for name in first_values:
            torch.testing.assert_close(first_values[name], second_values[name], atol=0, rtol=0)


@pytest.mark.parametrize(
    "tokens,error",
    [
        (torch.empty(0, SEQ_LEN, dtype=torch.long), "at least one"),
        (torch.tensor([0, 4, 5]), "2D"),
        (torch.tensor([[[0, 4, 5]]]), "2D"),
        (torch.tensor([[0, 4]]), "same sequence length"),
        (torch.tensor([[0.0, 4.0, 5.0]]), "dtype"),
        (torch.tensor([[0, 4, 5]], dtype=torch.int16), "dtype"),
        (torch.tensor([[True, False, True]]), "dtype"),
        (torch.empty(1, SEQ_LEN, device="meta", dtype=torch.long), "same device"),
        (torch.tensor([[0, 4, 5], [1, 2, 3]]), "evaluated.*endpoint"),
        (torch.tensor([[0, 4, 5], [3, 2, 1]]), "evaluated.*endpoint"),
    ],
)
def test_mean_calibration_rejects_invalid_tokens_without_forward(
    tokens: torch.Tensor,
    error: str,
) -> None:
    model, clean, corrupt, metric = _faithfulness_toy()
    model.set_use_attn_result(True)
    before = _mean_toy_hook_state(model)

    def forbidden_forward(*args: Any) -> None:
        raise AssertionError("invalid calibration must be rejected before a forward")

    handle = model.register_forward_pre_hook(forbidden_forward)
    try:
        with pytest.raises(ValueError, match=error):
            faithfulness(
                model,
                clean,
                corrupt,
                metric,
                [],
                FaithfulnessConfig(ablation="mean"),
                mean_tokens=tokens,
            )
        assert _mean_toy_hook_state(model) == before
    finally:
        handle.remove()


def test_corrupt_ablation_rejects_mean_calibration() -> None:
    model, clean, corrupt, metric = _faithfulness_toy()
    with pytest.raises(ValueError, match="only accepted with mean ablation"):
        faithfulness(model, clean, corrupt, metric, [], mean_tokens=_toy_mean_calibration())


def test_mean_calibration_accepts_int32_token_ids() -> None:
    model, clean, corrupt, metric = _faithfulness_toy()
    config = FaithfulnessConfig(ablation="mean")
    first = faithfulness(
        model, clean, corrupt, metric, [], config, mean_tokens=_toy_mean_calibration()
    )
    second = faithfulness(
        model,
        clean,
        corrupt,
        metric,
        [],
        config,
        mean_tokens=_toy_mean_calibration().to(torch.int32),
    )
    assert first == second


def _mean_toy_hook_state(model: _EdgeScoringToyBridge) -> tuple:
    return (
        tuple(
            getattr(model.cfg, name)
            for name in ("use_attn_result", "use_split_qkv_input", "use_hook_mlp_in")
        ),
        {
            name: (
                tuple(id(handle) for handle in point.fwd_hooks),
                tuple(id(handle) for handle in point.bwd_hooks),
            )
            for name, point in model.hook_dict.items()
        },
    )


@pytest.mark.parametrize("failure", ["capture", "metric"])
def test_mean_calibration_restores_hooks_after_error(failure: str) -> None:
    model, clean, corrupt, metric = _faithfulness_toy()
    calibration = _toy_mean_calibration()
    model.set_use_attn_result(True)
    calls = 0

    def capture_guard(tensor: torch.Tensor, *, hook: Any) -> None:
        nonlocal calls
        calls += 1
        if failure == "capture" and calls == 3:
            raise RuntimeError("calibration capture failed")

    def checked_metric(logits: torch.Tensor) -> torch.Tensor:
        if failure == "metric" and calls == 6:
            raise RuntimeError("mean metric failed")
        return metric(logits)

    with model.hooks(fwd_hooks=[("hook_embed", capture_guard)]):
        before = _mean_toy_hook_state(model)
        with pytest.raises(RuntimeError, match="failed"):
            faithfulness(
                model,
                clean,
                corrupt,
                checked_metric,
                _toy_ablation_edges()[::2],
                FaithfulnessConfig(ablation="mean"),
                mean_tokens=calibration,
            )
        assert _mean_toy_hook_state(model) == before


def test_faithfulness_accepts_top_edges_output() -> None:
    """A ranked edge list feeds straight in, scores and all."""
    model, clean, corrupt, metric = _faithfulness_toy()
    ranked = attribution_patch(
        model, clean, corrupt, metric, config=EdgeAttributionConfig(granularity="edge")
    ).top_edges(k=5)

    report = faithfulness(model, clean, corrupt, metric, ranked)

    assert report.circuit_size == len(ranked)
    assert math.isfinite(report.recovered)


def test_faithfulness_raises_on_an_edge_outside_the_graph() -> None:
    model, clean, corrupt, metric = _faithfulness_toy()
    # The graph never mixes positions, so a cross-position pair is not an edge.
    bogus = (Node(kind="embed", position=1), Node(kind="mlp_in", layer=0, position=0))

    with pytest.raises(ValueError, match="not in the graph"):
        faithfulness(model, clean, corrupt, metric, [bogus])


@pytest.mark.parametrize(
    "unknown",
    [
        pytest.param((Node("embed", 1), Node("logits", 0, layer=1)), id="across-positions"),
        pytest.param(
            (Node("mlp_out", 0, layer=1), Node("q_input", 0, layer=1, head=0)), id="later-layer"
        ),
        pytest.param((Node("embed", SEQ_LEN), Node("logits", SEQ_LEN, layer=1)), id="past-the-end"),
    ],
)
def test_faithfulness_names_the_first_edge_outside_the_graph(unknown: tuple[Node, Node]) -> None:
    model, clean, corrupt, metric = _faithfulness_toy()
    known = _toy_ablation_edges()[0]
    reversed_edge = (known[1], known[0])

    message = re.escape(f"2 edge(s) that are not in the graph, starting with {unknown};")
    with pytest.raises(ValueError, match=message):
        faithfulness(model, clean, corrupt, metric, [known, unknown, reversed_edge])


def test_faithfulness_raises_when_the_metric_gap_is_zero() -> None:
    model, clean, _, metric = _faithfulness_toy()

    with pytest.raises(ValueError, match="same metric"):
        faithfulness(model, clean, clean, metric, [])


def test_faithfulness_raises_on_token_length_mismatch() -> None:
    model, _, corrupt, metric = _faithfulness_toy()
    shorter = torch.tensor([[1, 2]])

    with pytest.raises(ValueError, match="same length"):
        faithfulness(model, shorter, corrupt, metric, [])


def test_faithfulness_raises_on_more_than_one_pair() -> None:
    """Batched input is rejected rather than silently half-ablated."""
    model, clean, corrupt, metric = _faithfulness_toy()
    batched_clean = torch.cat([clean, clean], dim=0)
    batched_corrupt = torch.cat([corrupt, corrupt], dim=0)

    with pytest.raises(ValueError, match="one clean/corrupt pair at a time"):
        faithfulness(model, batched_clean, batched_corrupt, metric, [])


@pytest.mark.parametrize(
    ("operation", "method"),
    [("attribution_patch", "Attribution patching"), ("faithfulness", "Faithfulness")],
)
@pytest.mark.parametrize(
    ("clean", "corrupt", "message"),
    [
        (torch.tensor([1, 2, 3]), torch.tensor([[3, 2, 1]]), r"{operation} expects 2D"),
        (
            torch.tensor([[1, 2, 3], [3, 2, 1]]),
            torch.tensor([[3, 2, 1]]),
            "same number of prompt pairs",
        ),
        (torch.tensor([[1, 2, 3]]), torch.tensor([[3, 2]]), "same length.*{method} aligns"),
    ],
)
def test_both_entry_points_reject_malformed_pairs_in_their_own_words(
    operation: str, method: str, clean: torch.Tensor, corrupt: torch.Tensor, message: str
) -> None:
    model, _, _, metric = _faithfulness_toy()
    match = message.format(operation=operation, method=method)
    with pytest.raises(ValueError, match=match):
        if operation == "attribution_patch":
            attribution_patch(model, clean, corrupt, metric)
        else:
            faithfulness(model, clean, corrupt, metric, [])


def test_faithfulness_rejects_model_in_training_mode() -> None:
    model, clean, corrupt, metric = _faithfulness_toy()
    model.train()

    with pytest.raises(ValueError, match="evaluation mode"):
        faithfulness(model, clean, corrupt, metric, [])


def test_faithfulness_restores_caller_hook_flags() -> None:
    model, clean, corrupt, metric = _faithfulness_toy()
    assert model.cfg.use_attn_result is False
    assert model.cfg.use_split_qkv_input is False
    assert model.cfg.use_hook_mlp_in is False

    faithfulness(model, clean, corrupt, metric, [])

    assert model.cfg.use_attn_result is False
    assert model.cfg.use_split_qkv_input is False
    assert model.cfg.use_hook_mlp_in is False


def test_faithfulness_restores_hook_flags_when_it_raises() -> None:
    model, clean, corrupt, metric = _faithfulness_toy()
    bogus = (Node(kind="embed", position=1), Node(kind="mlp_in", layer=0, position=0))

    with pytest.raises(ValueError, match="not in the graph"):
        faithfulness(model, clean, corrupt, metric, [bogus])

    assert model.cfg.use_attn_result is False
    assert model.cfg.use_split_qkv_input is False
    assert model.cfg.use_hook_mlp_in is False


def test_faithfulness_recovery_is_graded_not_binary() -> None:
    """A partial circuit lands strictly between the corrupt and clean metrics.

    Dropping every edge out of layer 0's MLP at the readout position cuts that writer's
    paths to the metric and keeps all others, so this toy recovers about 0.47. A subset
    with no complete path into ``logits`` would recover exactly 0, leaving the sign to rounding.
    The numeric bounds reflect this seeded float32 draw (float64 recovers about 1.05).
    """
    model, clean, corrupt, metric = _faithfulness_toy()
    edges = _graph_edges(model, corrupt, metric)
    partial = [
        edge
        for edge in edges
        if not (
            edge[0].kind == "mlp_out" and edge[0].layer == 0 and edge[0].position == SEQ_LEN - 1
        )
    ]
    assert len(partial) < len(edges)
    assert any(edge[1].kind == "logits" for edge in partial)

    report = faithfulness(model, clean, corrupt, metric, partial)

    assert 0.1 < report.recovered < 0.9
    assert report.circuit_size == len(partial)


# ---------------------------------------------------------------------------
# Edge-class breakout
# ---------------------------------------------------------------------------
#
# Class removal stays inside the evaluated circuit, with a shared baseline.


def test_edge_class_partitions_edges_exhaustively_and_without_overlap() -> None:
    model, clean, corrupt, metric = _faithfulness_toy()
    edges = _graph_edges(model, corrupt, metric)

    classes = [_edge_class(edge) for edge in edges]

    # Every edge maps to exactly one class, and the classes partition the graph.
    assert set(classes) == {"into_qk", "into_v", "into_mlp", "into_logits"}
    assert len(classes) == len(edges)

    report = faithfulness(model, clean, corrupt, metric, [])
    assert sum(report.edge_class_counts.values()) == report.total_edges
    assert set(report.edge_class_counts) == set(classes)


def test_edge_class_maps_each_reader_kind_to_its_class() -> None:
    writer = Node(kind="embed", position=0)

    assert _edge_class((writer, Node(kind="q_input", layer=0, head=0, position=0))) == "into_qk"
    assert _edge_class((writer, Node(kind="k_input", layer=0, head=0, position=0))) == "into_qk"
    assert _edge_class((writer, Node(kind="v_input", layer=0, head=0, position=0))) == "into_v"
    assert _edge_class((writer, Node(kind="mlp_in", layer=0, position=0))) == "into_mlp"
    assert _edge_class((writer, Node(kind="logits", layer=0, position=0))) == "into_logits"

    # A writer kind is not a reader, so it has no class.
    with pytest.raises(ValueError, match="no edge class"):
        _edge_class((writer, Node(kind="mlp_out", layer=0, position=0)))


@pytest.mark.parametrize("config", [FaithfulnessConfig(), FaithfulnessConfig(ablation="mean")])
def test_edge_class_empty_circuit_is_aggregate(config: FaithfulnessConfig) -> None:
    model, clean, corrupt, metric = _faithfulness_toy()
    calibration = _toy_mean_calibration() if config.ablation == "mean" else None
    report = faithfulness(model, clean, corrupt, metric, [], config, mean_tokens=calibration)
    assert report.edge_class_recovered
    assert all(value == report.recovered for value in report.edge_class_recovered.values())


def test_edge_class_recovered_reconciles_with_the_aggregate() -> None:
    model, clean, corrupt, metric = _faithfulness_toy()
    edges = _graph_edges(model, corrupt, metric)

    report = faithfulness(model, clean, corrupt, metric, edges)

    assert set(report.edge_class_recovered) == {
        "into_qk",
        "into_v",
        "into_mlp",
        "into_logits",
    }
    for edge_class, recovered in report.edge_class_recovered.items():
        assert math.isfinite(recovered), f"non-finite recovery for {edge_class}"
        assert report.edge_class_counts[edge_class] > 0
    # Keeping every edge is the aggregate, so the full-circuit report recovers the whole gap.
    assert report.recovered == pytest.approx(1.0, abs=1e-6)


_CLASS_READER_KINDS: dict[EdgeClass, tuple[NodeKind, ...]] = {
    "into_qk": ("q_input", "k_input"),
    "into_v": ("v_input",),
    "into_mlp": ("mlp_in",),
    "into_logits": ("logits",),
}


def _functional_circuit_recovery(
    model: _EdgeScoringToyBridge,
    clean: torch.Tensor,
    corrupt: torch.Tensor,
    circuit: list[tuple[Node, Node]],
    replacements: dict[Node, torch.Tensor],
) -> float:
    clean_logits, _, _ = _functional_toy_ablation(model, clean, set(), {})
    corrupt_logits, _, _ = _functional_toy_ablation(model, corrupt, set(), {})
    logits, _, _ = _functional_toy_ablation(
        model, clean, set(_toy_ablation_edges()) - set(circuit), replacements
    )
    metric = _metric_fn(1, 2)
    return float(
        (metric(logits) - metric(corrupt_logits)) / (metric(clean_logits) - metric(corrupt_logits))
    )


@pytest.mark.parametrize("edge_class", list(_CLASS_READER_KINDS))
@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("config", [FaithfulnessConfig(), FaithfulnessConfig(ablation="mean")])
def test_edge_class_removal_matches_functional_candidate_reference(
    edge_class: EdgeClass,
    partial: bool,
    config: FaithfulnessConfig,
) -> None:
    model = _EdgeScoringToyBridge(dtype=torch.float64)
    clean = torch.tensor([[1, 2, 3]])
    corrupt = torch.tensor([[3, 2, 1]])
    edges = _toy_ablation_edges()
    circuit = edges[::2] if partial else edges
    calibration = _toy_mean_calibration() if config.ablation == "mean" else None
    replacements = (
        _functional_mean_writers(model, calibration)
        if calibration is not None
        else _functional_toy_ablation(model, corrupt, set(), {})[1]
    )
    report = faithfulness(
        model, clean, corrupt, _metric_fn(1, 2), circuit, config, mean_tokens=calibration
    )
    kinds = _CLASS_READER_KINDS[edge_class]
    reduced = [edge for edge in circuit if edge[1].kind not in kinds]
    expected = _functional_circuit_recovery(model, clean, corrupt, reduced, replacements)
    assert report.edge_class_recovered[edge_class] == pytest.approx(expected, abs=1e-12)
    assert report.recovered == pytest.approx(
        _functional_circuit_recovery(model, clean, corrupt, circuit, replacements), abs=1e-12
    )
    assert report.edge_class_counts[edge_class] == sum(edge[1].kind in kinds for edge in edges)


@pytest.mark.parametrize("config", [FaithfulnessConfig(), FaithfulnessConfig(ablation="mean")])
def test_edge_class_absent_from_candidate_reuses_aggregate(
    config: FaithfulnessConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, clean, corrupt, metric = _faithfulness_toy()
    circuit = [edge for edge in _toy_ablation_edges() if edge[1].kind == "logits"][:3]
    calibration = _toy_mean_calibration() if config.ablation == "mean" else None
    calls: list[list[tuple[Node, Node]]] = []

    def ablate(
        model: Any, tokens: torch.Tensor, graph: _EdgeGraph, kept: list, replacements: dict
    ) -> torch.Tensor:
        calls.append(list(kept))
        return _ablate_edges(model, tokens, graph, kept, replacements)

    monkeypatch.setattr(
        "transformer_lens.tools.analysis.attribution_patching._ablate_edges", ablate
    )
    report = faithfulness(model, clean, corrupt, metric, circuit, config, mean_tokens=calibration)
    assert calls == [circuit, []]
    for edge_class in ("into_qk", "into_v", "into_mlp"):
        assert report.edge_class_recovered[edge_class] == report.recovered
    assert sum(report.edge_class_counts.values()) == report.total_edges


@pytest.mark.parametrize("config", [FaithfulnessConfig(), FaithfulnessConfig(ablation="mean")])
def test_edge_class_breakout_changes_with_candidate(config: FaithfulnessConfig) -> None:
    model = _EdgeScoringToyBridge(dtype=torch.float64)
    clean = torch.tensor([[1, 2, 3]])
    corrupt = torch.tensor([[3, 2, 1]])
    calibration = _toy_mean_calibration() if config.ablation == "mean" else None
    replacements = (
        _functional_mean_writers(model, calibration)
        if calibration is not None
        else _functional_toy_ablation(model, corrupt, set(), {})[1]
    )
    q_edge = (Node("embed", 2), Node("q_input", 2, layer=0, head=0))
    logits = Node("logits", 2, layer=1)
    circuits = [
        [q_edge, (Node("embed", 2), logits)],
        [q_edge, (Node("mlp_out", 2, layer=0), logits)],
    ]
    expected = [
        _functional_circuit_recovery(model, clean, corrupt, circuit[1:], replacements)
        for circuit in circuits
    ]
    assert expected[0] != pytest.approx(expected[1], abs=1e-12)
    for circuit, value in zip(circuits, expected):
        report = faithfulness(
            model, clean, corrupt, _metric_fn(1, 2), circuit, config, mean_tokens=calibration
        )
        assert report.edge_class_recovered["into_qk"] == pytest.approx(value, abs=1e-12)


@pytest.mark.parametrize("ranked", [False, True])
@pytest.mark.parametrize("config", [FaithfulnessConfig(), FaithfulnessConfig(ablation="mean")])
def test_faithfulness_duplicate_circuit_entries_are_equivalent(
    ranked: bool,
    config: FaithfulnessConfig,
) -> None:
    model, clean, corrupt, metric = _faithfulness_toy()
    circuit = _toy_ablation_edges()[::2]
    calibration = _toy_mean_calibration() if config.ablation == "mean" else None
    duplicates = circuit[:2] + circuit + circuit[:1]
    entries = [(writer, reader, float(index)) for index, (writer, reader) in enumerate(duplicates)]
    assert _normalize_circuit(entries if ranked else duplicates) == circuit
    reference = faithfulness(
        model, clean, corrupt, metric, circuit, config, mean_tokens=calibration
    )
    actual = faithfulness(
        model,
        clean,
        corrupt,
        metric,
        entries if ranked else duplicates,
        config,
        mean_tokens=calibration,
    )
    assert actual == reference
    assert actual.circuit_size == len(circuit)


# ---------------------------------------------------------------------------
# Random-edge-set baseline
# ---------------------------------------------------------------------------
#
# Nonlinear on purpose: on a linear toy any circuit holding every logits edge recovers outright.


def _random_edge_sets(
    edges: list[tuple[Node, Node]], size: int, draws: int, seed: int
) -> list[list[tuple[Node, Node]]]:
    """``draws`` distinct random edge sets of ``size`` edges, from a fixed seed."""
    generator = torch.Generator().manual_seed(seed)
    return [
        [edges[index] for index in torch.randperm(len(edges), generator=generator)[:size].tolist()]
        for _ in range(draws)
    ]


def test_random_edge_set_recovers_markedly_less_than_the_attribution_circuit() -> None:
    """The ranked circuit beats random edge sets of the same size by a wide margin."""
    model = _NonlinearEdgeScoringToyBridge()
    clean = torch.tensor([[1, 2, 3]])
    corrupt = torch.tensor([[3, 2, 1]])
    metric = _metric_fn(answer=1, wrong=2)

    result = attribution_patch(
        model, clean, corrupt, metric, config=EdgeAttributionConfig(granularity="edge")
    )
    edges = list(result.edge_scores)
    budget = 8
    ranked = result.top_edges(k=budget)
    ranked_report = faithfulness(model, clean, corrupt, metric, ranked)

    random_reports = [
        faithfulness(model, clean, corrupt, metric, circuit)
        for circuit in _random_edge_sets(edges, budget, draws=3, seed=0)
    ]
    random_recovered = [report.recovered for report in random_reports]
    best_random = max(random_recovered)

    # If every random set recovered the whole gap, the comparison would be vacuous.
    assert all(value < 1.0 for value in random_recovered), random_recovered
    assert ranked_report.recovered > best_random + 0.2, (
        f"ranked recovered {ranked_report.recovered:.4f} vs random "
        f"{[round(value, 4) for value in random_recovered]}"
    )


def test_random_edge_set_baseline_is_reproducible_under_a_fixed_seed() -> None:
    model = _NonlinearEdgeScoringToyBridge()
    clean = torch.tensor([[1, 2, 3]])
    corrupt = torch.tensor([[3, 2, 1]])
    metric = _metric_fn(answer=1, wrong=2)

    result = attribution_patch(
        model, clean, corrupt, metric, config=EdgeAttributionConfig(granularity="edge")
    )
    edges = list(result.edge_scores)

    first = _random_edge_sets(edges, 8, draws=3, seed=0)
    second = _random_edge_sets(edges, 8, draws=3, seed=0)

    assert first == second
    # Different seeds give different draws, so the seed is actually used.
    assert first != _random_edge_sets(edges, 8, draws=3, seed=1)


class _ResidualWriteEdgeScoringBlock(_EdgeScoringBlock):
    """``_EdgeScoringBlock`` whose summed head output is transformed before the residual add.

    ``"bias"`` adds a constant, ``"rms"`` RMS-normalizes each position, ``"scale"`` halves it,
    ``"parallel"`` adds a second mixer's output that bypasses ``hook_attn_out``.
    """

    def __init__(
        self, layer: int, cfg: SimpleNamespace, *, write: str, marker: bool, dtype: torch.dtype
    ) -> None:
        super().__init__(D_MODEL, N_HEADS, D_HEAD, layer, dtype, cfg)
        self.write = write
        self.output_bias = torch.linspace(0.5, 1.0, D_MODEL, dtype=dtype)
        self.hook_attn_out = HookPoint()
        self.hook_attn_out.name = f"blocks.{layer}.hook_attn_out"
        if marker:
            # The records BlockBridge keeps for a post-norm, a scaled residual or a parallel mixer.
            self.submodules = {"attn": nn.Identity(), "ln1": nn.Identity()}
            if write == "rms":
                self.submodules["ln1_post"] = nn.Identity()
                self.hook_aliases = {"hook_attn_out": "ln1_post.hook_out"}
            elif write == "scale":
                self.residual_contribution_scale = 0.5
            elif write == "parallel":
                self.submodules["mamba"] = nn.Identity()

    def _attention_write(self, summed: torch.Tensor) -> torch.Tensor:
        if self.write == "parallel":
            return self.hook_attn_out(summed) + torch.tanh(summed)
        if self.write == "bias":
            written = summed + self.output_bias
        elif self.write == "rms":
            written = summed * torch.rsqrt(summed.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        else:
            written = summed * 0.5
        return self.hook_attn_out(written)


class _ResidualWriteEdgeScoringToyBridge(_EdgeScoringToyBridge):
    """``_EdgeScoringToyBridge`` built from :class:`_ResidualWriteEdgeScoringBlock` layers."""

    def __init__(
        self, *, write: str, marker: bool = False, dtype: torch.dtype = torch.float32
    ) -> None:
        super().__init__(dtype=dtype)
        torch.manual_seed(2)
        self.blocks = nn.ModuleList(
            [
                _ResidualWriteEdgeScoringBlock(
                    layer, self.cfg, write=write, marker=marker, dtype=dtype
                )
                for layer in range(N_LAYERS)
            ]
        )
        self.forward_calls = 0
        self.eval()

    @property
    def hook_dict(self) -> dict[str, HookPoint]:
        hooks = super().hook_dict
        for layer, block in enumerate(self.blocks):
            hooks[f"blocks.{layer}.hook_attn_out"] = block.hook_attn_out
        return hooks

    def forward(
        self, tokens: torch.Tensor, return_type: str | None = "logits"
    ) -> torch.Tensor | None:
        self.forward_calls += 1
        return super().forward(tokens, return_type=return_type)


_NON_ADDITIVE = "normalized or scaled before the residual add.*not a head's residual contribution"
_TRANSFORMED_WRITES = ["rms", "scale"]
_DECLARED_WRITES = [*_TRANSFORMED_WRITES, "parallel"]


def _residual_write_inputs() -> tuple[torch.Tensor, torch.Tensor, Callable]:
    return torch.tensor([[1, 2, 3]]), torch.tensor([[3, 2, 1]]), _metric_fn(answer=1, wrong=2)


@pytest.mark.parametrize("write", _DECLARED_WRITES)
def test_edge_attribution_refuses_a_declared_residual_write_transform_before_any_forward(
    write: str,
) -> None:
    model = _ResidualWriteEdgeScoringToyBridge(write=write, marker=True)
    clean, corrupt, metric = _residual_write_inputs()

    with pytest.raises(ValueError, match=_NON_ADDITIVE):
        attribution_patch(
            model, clean, corrupt, metric, config=EdgeAttributionConfig(granularity="edge")
        )
    assert model.forward_calls == 0


@pytest.mark.parametrize("write", _DECLARED_WRITES)
def test_faithfulness_refuses_a_declared_residual_write_transform_before_any_forward(
    write: str,
) -> None:
    model = _ResidualWriteEdgeScoringToyBridge(write=write, marker=True)
    clean, corrupt, metric = _residual_write_inputs()

    with pytest.raises(ValueError, match=_NON_ADDITIVE):
        faithfulness(model, clean, corrupt, metric, [])
    assert model.forward_calls == 0


@pytest.mark.parametrize("write", _TRANSFORMED_WRITES)
def test_edge_attribution_refuses_an_undeclared_residual_write_transform_before_the_backward(
    write: str,
) -> None:
    """Without the structural record, the clean cache's head sum still exposes the transform."""
    model = _ResidualWriteEdgeScoringToyBridge(write=write)
    clean, corrupt, metric = _residual_write_inputs()

    with pytest.raises(ValueError, match=_NON_ADDITIVE):
        attribution_patch(
            model, clean, corrupt, metric, config=EdgeAttributionConfig(granularity="edge")
        )
    assert model.forward_calls == 1


@pytest.mark.parametrize("write", _TRANSFORMED_WRITES)
def test_faithfulness_refuses_an_undeclared_residual_write_transform(write: str) -> None:
    model = _ResidualWriteEdgeScoringToyBridge(write=write)
    clean, corrupt, metric = _residual_write_inputs()

    with pytest.raises(ValueError, match=_NON_ADDITIVE):
        faithfulness(model, clean, corrupt, metric, [])
    assert model.forward_calls == 1


@pytest.mark.parametrize("marker", [True, False])
@pytest.mark.parametrize("write", _TRANSFORMED_WRITES)
def test_node_attribution_still_scores_a_transformed_residual_write(
    write: str, marker: bool
) -> None:
    model = _ResidualWriteEdgeScoringToyBridge(write=write, marker=marker)
    clean, corrupt, metric = _residual_write_inputs()

    result = attribution_patch(model, clean, corrupt, metric)

    assert len(result.node_scores) == _expected_node_count()
    assert all(math.isfinite(score) for score in result.node_scores.values())
    assert any(score != 0.0 for score in result.node_scores.values())


def test_a_constant_attention_output_offset_keeps_edge_scoring_exact() -> None:
    """An output bias belongs to no head, so the guard must accept it and edges stay exact."""
    model = _ResidualWriteEdgeScoringToyBridge(write="bias")
    clean, corrupt, metric = _residual_write_inputs()

    edge_result = attribution_patch(
        model, clean, corrupt, metric, config=EdgeAttributionConfig(granularity="edge")
    )
    node_result = attribution_patch(model, clean, corrupt, metric)
    report = faithfulness(model, clean, corrupt, metric, [])

    assert set(edge_result.node_scores) == set(node_result.node_scores)
    for node, direct_score in node_result.node_scores.items():
        assert edge_result.node_scores[node] == pytest.approx(direct_score, abs=1e-5)
    assert report.recovered == pytest.approx(0.0, abs=1e-6)


class _ForwardCountingEdgeScoringToyBridge(_EdgeScoringToyBridge):
    """``_EdgeScoringToyBridge`` that counts its forwards."""

    def __init__(self) -> None:
        super().__init__()
        self.forward_calls = 0

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        self.forward_calls += 1
        return super().forward(*args, **kwargs)


_UNDECLARED = object()


def _declare_kv_heads(
    model: _EdgeScoringToyBridge,
    monkeypatch: pytest.MonkeyPatch,
    scalar: Any,
    per_layer: list[int | None] | None,
) -> None:
    """Give the toy's cfg the head-count fields a GQA Bridge carries; it declares none itself."""
    if scalar is _UNDECLARED:
        return
    monkeypatch.setattr(model.cfg, "n_heads", N_HEADS, raising=False)
    monkeypatch.setattr(model.cfg, "n_key_value_heads", scalar, raising=False)
    monkeypatch.setattr(model.cfg, "per_layer_num_key_value_heads", per_layer, raising=False)


def _grouped_kv_refusal(layer: int) -> str:
    return (
        rf"blocks\.{layer} has n_key_value_heads=1 for n_heads={N_HEADS} \(GQA/MQA\).*"
        r"edge granularity and faithfulness are unsupported.*granularity=\"node\"\)\) is available"
    )


# (scalar n_key_value_heads, per-layer counts, first grouped layer)
_GROUPED_KV = [
    pytest.param(1, None, 0, id="scalar"),
    pytest.param(None, [N_HEADS, 1], 1, id="per-layer"),
    pytest.param(N_HEADS, [None, 1], 1, id="per-layer-over-matching-scalar"),
    pytest.param(1, [N_HEADS, None], 1, id="none-entry-falls-back-to-scalar"),
    pytest.param(1, [N_HEADS], 1, id="short-list-falls-back-to-scalar"),
]


@pytest.mark.parametrize("scalar, per_layer, layer", _GROUPED_KV)
def test_edge_attribution_refuses_grouped_kv_heads_before_any_forward(
    monkeypatch: pytest.MonkeyPatch, scalar: Any, per_layer: list | None, layer: int
) -> None:
    model = _ForwardCountingEdgeScoringToyBridge()
    _declare_kv_heads(model, monkeypatch, scalar, per_layer)
    clean, corrupt, metric = _residual_write_inputs()

    with pytest.raises(ValueError, match=_grouped_kv_refusal(layer)):
        attribution_patch(
            model, clean, corrupt, metric, config=EdgeAttributionConfig(granularity="edge")
        )
    assert model.forward_calls == 0


@pytest.mark.parametrize("scalar, per_layer, layer", _GROUPED_KV)
def test_faithfulness_refuses_grouped_kv_heads_before_any_forward(
    monkeypatch: pytest.MonkeyPatch, scalar: Any, per_layer: list | None, layer: int
) -> None:
    model = _ForwardCountingEdgeScoringToyBridge()
    _declare_kv_heads(model, monkeypatch, scalar, per_layer)
    clean, corrupt, metric = _residual_write_inputs()

    with pytest.raises(ValueError, match=_grouped_kv_refusal(layer)):
        faithfulness(model, clean, corrupt, metric, [])
    assert model.forward_calls == 0


def test_grouped_kv_refusal_skips_a_block_without_attention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hybrid's SSM block inherits the scalar K/V count, so the refusal names the attn block."""
    model = _ForwardCountingEdgeScoringToyBridge()
    _declare_kv_heads(model, monkeypatch, 1, None)
    mixer_only = {"ln1": nn.Identity(), "mixer": nn.Identity()}
    monkeypatch.setattr(model.blocks[0], "submodules", mixer_only, raising=False)
    clean, corrupt, metric = _residual_write_inputs()

    with pytest.raises(ValueError, match=_grouped_kv_refusal(1)):
        attribution_patch(
            model, clean, corrupt, metric, config=EdgeAttributionConfig(granularity="edge")
        )
    with pytest.raises(ValueError, match=_grouped_kv_refusal(1)):
        faithfulness(model, clean, corrupt, metric, [])
    assert model.forward_calls == 0


@pytest.mark.parametrize(
    "scalar, per_layer",
    [
        pytest.param(_UNDECLARED, None, id="undeclared"),
        pytest.param(None, None, id="scalar-none"),
        pytest.param(N_HEADS, None, id="scalar-equal"),
        pytest.param(1, [N_HEADS, N_HEADS], id="per-layer-overrides-grouped-scalar"),
    ],
)
def test_edge_scoring_is_unchanged_when_kv_heads_match_query_heads(
    monkeypatch: pytest.MonkeyPatch, scalar: Any, per_layer: list | None
) -> None:
    reference, clean, corrupt, metric = _faithfulness_toy()
    expected = attribution_patch(
        reference, clean, corrupt, metric, config=EdgeAttributionConfig(granularity="edge")
    )
    expected_report = faithfulness(reference, clean, corrupt, metric, [])
    model, *_ = _faithfulness_toy()
    _declare_kv_heads(model, monkeypatch, scalar, per_layer)

    result = attribution_patch(
        model, clean, corrupt, metric, config=EdgeAttributionConfig(granularity="edge")
    )
    report = faithfulness(model, clean, corrupt, metric, [])

    assert result.edge_scores
    assert result == expected
    assert report == expected_report


def test_node_attribution_still_scores_grouped_kv_heads(monkeypatch: pytest.MonkeyPatch) -> None:
    model, clean, corrupt, metric = _faithfulness_toy()
    _declare_kv_heads(model, monkeypatch, 1, None)

    result = attribution_patch(model, clean, corrupt, metric)

    assert len(result.node_scores) == _expected_node_count()
    assert all(math.isfinite(score) for score in result.node_scores.values())
    assert any(score != 0.0 for score in result.node_scores.values())
