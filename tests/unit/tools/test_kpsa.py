"""Tests for KPSA on tiny randomly initialised in-memory bridges."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    LlamaConfig,
    LlamaForCausalLM,
    Phi3Config,
    Phi3ForCausalLM,
)

from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.model_bridge.sources._bridge_builder import (
    build_bridge_from_module,
)
from transformer_lens.tools.analysis import KPSA as exported_kpsa
from transformer_lens.tools.analysis.kpsa import (
    KPSA,
    mlp_neuron_sensitivity,
    next_token_loss,
    topk_energy_capture,
)

D_MODEL, D_MLP, N_LAYERS, VOCAB = 32, 48, 2, 100


def _tiny_gpt2(compat: bool) -> TransformerBridge:
    torch.manual_seed(0)
    config = GPT2Config(
        n_layer=N_LAYERS,
        n_head=4,
        n_embd=D_MODEL,
        n_inner=D_MLP,
        vocab_size=VOCAB,
        n_positions=16,
        initializer_range=0.1,
    )
    hf_model = GPT2LMHeadModel(config).to(torch.float64).eval()
    model = build_bridge_from_module(
        hf_model, "GPT2LMHeadModel", hf_config=config, tokenizer=None, device="cpu"
    )
    if compat:
        model.enable_compatibility_mode()
    return model.eval()


def _tiny_llama(compat: bool) -> TransformerBridge:
    torch.manual_seed(0)
    config = LlamaConfig(
        hidden_size=D_MODEL,
        intermediate_size=D_MLP,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=4,
        vocab_size=VOCAB,
        max_position_embeddings=16,
        initializer_range=0.1,
    )
    config._attn_implementation = "eager"
    hf_model = LlamaForCausalLM(config).to(torch.float64).eval()
    model = build_bridge_from_module(
        hf_model,
        "LlamaForCausalLM",
        hf_config=config,
        tokenizer=None,
        device="cpu",
        dtype=torch.float64,
    )
    if compat:
        model.enable_compatibility_mode()
    return model.eval()


def _tiny_phi3() -> TransformerBridge:
    """Fused gate_up_proj, split by the bridge into its gate and in projections."""
    torch.manual_seed(0)
    config = Phi3Config(
        hidden_size=D_MODEL,
        intermediate_size=D_MLP,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=VOCAB,
        max_position_embeddings=16,
        pad_token_id=0,
    )
    config._attn_implementation = "eager"
    hf_model = Phi3ForCausalLM(config).to(torch.float64).eval()
    model = build_bridge_from_module(
        hf_model,
        "Phi3ForCausalLM",
        hf_config=config,
        tokenizer=None,
        device="cpu",
        dtype=torch.float64,
    )
    return model.eval()


BRIDGES = {
    "gpt2": lambda: _tiny_gpt2(False),
    "gpt2-compat": lambda: _tiny_gpt2(True),
    "llama": lambda: _tiny_llama(False),
    "llama-compat": lambda: _tiny_llama(True),
    "phi3": _tiny_phi3,
}


def _tokens(n: int = 3, seed: int = 0, pos: int = 6) -> torch.Tensor:
    return torch.randint(VOCAB, (n, pos), generator=torch.Generator().manual_seed(seed))


def _neuron_parameters(model: TransformerBridge, layer: int):
    """(parameter, axis of the neuron index) for every parameter one MLP neuron owns."""
    mlp = model.blocks[layer].mlp
    out = []
    for name in ("gate", "in", "out"):
        projection = getattr(mlp, name, None)
        if projection is None:
            continue
        for param in (projection.weight, None if name == "out" else projection.bias):
            if param is not None:
                out.append((param, list(param.shape).index(D_MLP)))
    return out


def _reference(model: TransformerBridge, tokens: torch.Tensor) -> torch.Tensor:
    """Per-context parameter gradients, one backward pass each."""
    rows = []
    for i in range(len(tokens)):
        loss = next_token_loss(model(tokens[i : i + 1]), tokens[i : i + 1]).sum()
        layers = []
        for layer in range(N_LAYERS):
            params = _neuron_parameters(model, layer)
            grads = torch.autograd.grad(loss, [p for p, _ in params], retain_graph=True)
            energy = torch.zeros(D_MLP, dtype=torch.float64)
            for grad, (_, axis) in zip(grads, params):
                energy += grad.square().movedim(axis, 0).reshape(D_MLP, -1).sum(1)
            layers.append(energy)
        rows.append(torch.stack(layers))
    return torch.stack(rows)


@pytest.mark.parametrize("name", list(BRIDGES))
def test_batched_energy_matches_per_context_parameter_gradients(name):
    model = BRIDGES[name]()
    tokens = _tokens()
    energy = mlp_neuron_sensitivity(model, tokens)
    assert energy.shape == (3, N_LAYERS, D_MLP)
    torch.testing.assert_close(energy, _reference(model, tokens), rtol=1e-8, atol=1e-12)


def test_no_hooks_or_parameter_gradients_are_left_behind():
    model = _tiny_llama(False)
    mlp_neuron_sensitivity(model, _tokens())
    assert all(p.grad is None for p in model.parameters())
    assert all(not hook_point.fwd_hooks for hook_point in model.hook_dict.values())


def test_frozen_parameters_give_the_same_energy():
    model = _tiny_gpt2(False)
    tokens = _tokens()
    expected = mlp_neuron_sensitivity(model, tokens)
    for param in model.parameters():
        param.requires_grad_(False)
    with torch.no_grad():
        frozen = mlp_neuron_sensitivity(model, tokens)
    torch.testing.assert_close(frozen, expected)


def test_metric_must_return_one_value_per_context():
    model = _tiny_gpt2(False)
    with pytest.raises(ValueError, match="one value per context"):
        mlp_neuron_sensitivity(model, _tokens(), metric=lambda logits, tokens: logits.sum())


def test_training_mode_is_rejected():
    model = _tiny_gpt2(False).train()
    with pytest.raises(ValueError, match="evaluation"):
        mlp_neuron_sensitivity(model, _tokens())


def test_blocks_without_an_mlp_bridge_are_rejected():
    model = SimpleNamespace(blocks=[SimpleNamespace(mlp=nn.Linear(2, 2))], hook_dict={})
    with pytest.raises(NotImplementedError, match="block 0"):
        KPSA(model)


@pytest.mark.parametrize("kernel", ["exact", "landmark"])
def test_a_tiny_bandwidth_returns_the_source_profiles(kernel):
    model = _tiny_llama(False)
    sources = _tokens(n=8)
    atlas = KPSA(model, kernel=kernel, n_prototypes=8, bandwidth=1e-3).fit(sources, batch_size=3)
    energy = mlp_neuron_sensitivity(model, sources)
    expected = energy / energy.sum((1, 2), keepdim=True)
    torch.testing.assert_close(atlas.sensitivity(sources).double(), expected, rtol=1e-4, atol=1e-6)


def test_landmark_profiles_are_normalized_and_rank_neurons():
    model = _tiny_gpt2(False)
    atlas = KPSA(model, n_prototypes=4, bandwidth=0.5).fit(_tokens(n=12), batch_size=5)
    assert atlas.atlas is not None and atlas.atlas.shape == (N_LAYERS * D_MLP, 4)
    queries = _tokens(n=2, seed=1)
    profile = atlas.sensitivity(queries)
    assert profile.shape == (2, N_LAYERS, D_MLP)
    torch.testing.assert_close(profile.sum((1, 2)), torch.ones(2))
    scores, layers, neurons = atlas.top_neurons(queries, k=5)
    torch.testing.assert_close(scores, profile[torch.arange(2)[:, None], layers, neurons])
    assert torch.equal(scores, profile.flatten(1).topk(5).values)


def test_state_dict_round_trip():
    model = _tiny_gpt2(False)
    atlas = KPSA(model, n_prototypes=4).fit([_tokens(n=4), _tokens(n=4, seed=2, pos=5)])
    restored = KPSA(model).load_state_dict(atlas.state_dict())
    queries = _tokens(n=2, seed=1)
    torch.testing.assert_close(restored.sensitivity(queries), atlas.sensitivity(queries))


def test_custom_metric_and_query_fn():
    model = _tiny_gpt2(False)

    def last_logit(logits, tokens):
        return logits[:, -1, 7]

    def mean_embedding(tokens):
        return model.W_E[tokens].mean(1).float()

    atlas = KPSA(model, query_fn=mean_embedding, metric=last_logit, n_prototypes=3)
    profile = atlas.fit(_tokens(n=6)).sensitivity(_tokens(n=2, seed=1))
    assert profile.shape == (2, N_LAYERS, D_MLP)


def test_energy_capture_of_the_exact_ranking_is_one():
    exact = torch.rand(4, N_LAYERS, D_MLP)
    torch.testing.assert_close(topk_energy_capture(exact, exact, 10), torch.ones(4))
    assert (topk_energy_capture(-exact, exact, 10) < 1).all()


def test_public_analysis_exports():
    assert exported_kpsa is KPSA
