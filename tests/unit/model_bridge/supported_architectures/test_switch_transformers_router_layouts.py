"""SwitchTransformers router hooks on both of transformers' router return orders.

Up to 5.17 the top-1 router returns ``(probs, dispatch_mask, probs)`` and never the
raw logits; from 5.18 it returns ``(dispatch_mask, probs, logits)``. Stand-in routers
reproduce each order so both are exercised on any installed transformers.
"""

import copy

import pytest
import torch
from torch import nn
from transformers import (
    SwitchTransformersConfig,
    SwitchTransformersForConditionalGeneration,
)

from tests.unit.model_bridge.supported_architectures.helpers import make_bridge_cfg
from transformer_lens.model_bridge.bridge_core import BridgeCore
from transformer_lens.model_bridge.sources import build_bridge_from_module
from transformer_lens.model_bridge.supported_architectures.switch_transformers import (
    SwitchTransformersArchitectureAdapter,
)

D_MODEL, NUM_EXPERTS, BATCH, SEQ = 16, 4, 2, 3


class _Top1Router(nn.Module):
    """A capacity-free top-1 router in the old (flattened tokens) or the new layout."""

    def __init__(self, new_order: bool) -> None:
        super().__init__()
        self.new_order = new_order
        self.classifier = nn.Linear(D_MODEL, NUM_EXPERTS, bias=False)

    def forward(self, hidden_states: torch.Tensor):
        logits = self.classifier(hidden_states)
        probs, index = logits.softmax(dim=-1).max(dim=-1, keepdim=True)
        mask = nn.functional.one_hot(index, NUM_EXPERTS)
        if self.new_order:
            return mask.squeeze(-2), probs, logits
        return probs, mask, probs


def _router():
    adapter = SwitchTransformersArchitectureAdapter(
        make_bridge_cfg("SwitchTransformersForConditionalGeneration")
    )
    return adapter.component_mapping["encoder_blocks"].submodules["mlp"].submodules["gate"]


def _run(new_order: bool, edit=None) -> tuple[dict, tuple, tuple, torch.Tensor, nn.Module]:
    torch.manual_seed(0)
    component = _Top1Router(new_order)
    hidden = torch.randn(BATCH, SEQ, D_MODEL) if new_order else torch.randn(BATCH * SEQ, D_MODEL)
    expected = component(hidden)
    router = _router()
    router.set_original_component(component)
    seen: dict = {}
    for leaf in ("hook_out", "hook_expert_weights", "hook_expert_indices"):
        point = getattr(router, leaf, None)
        if point is not None:
            point.add_hook(lambda value, hook, leaf=leaf: seen.__setitem__(leaf, value))
    if edit is not None:
        router.hook_out.add_hook(lambda value, hook: edit(value))
    return seen, router(hidden), expected, component.classifier(hidden), router


@pytest.mark.parametrize("new_order", [False, True])
def test_hook_out_holds_the_raw_logits(new_order: bool) -> None:
    seen, returned, expected, logits, _ = _run(new_order)
    assert seen["hook_out"].shape[-1] == NUM_EXPERTS
    torch.testing.assert_close(seen["hook_out"], logits)
    assert all(torch.equal(a, b) for a, b in zip(returned, expected))


@pytest.mark.parametrize("new_order", [False, True])
def test_hook_expert_indices_holds_the_dispatch_mask(new_order: bool) -> None:
    seen, returned, expected, _, _ = _run(new_order)
    mask = expected[0] if new_order else expected[1].squeeze(-2)
    assert not seen["hook_expert_indices"].is_floating_point()
    assert torch.equal(seen["hook_expert_indices"], mask)
    assert "hook_expert_weights" not in seen
    assert returned[0 if new_order else 1].shape == expected[0 if new_order else 1].shape


@pytest.mark.parametrize("new_order", [False, True])
def test_router_hooks_share_the_token_layout_pos_slice_expects(new_order: bool) -> None:
    seen, _, _, _, router = _run(new_order)
    # Old routers see [batch * pos, ...] (no position axis); new ones [batch, pos, ...].
    expected_dim = 1 if new_order else None
    for leaf in ("hook_out", "hook_expert_indices"):
        value = seen[leaf]
        assert value.ndim == (3 if new_order else 2)
        assert BridgeCore._pos_slice_dim(leaf, getattr(router, leaf), value.ndim) == expected_dim


@pytest.mark.parametrize("new_order", [False, True])
def test_hook_out_edit_reroutes_and_reweights(new_order: bool) -> None:
    _, clean, _, logits, _ = _run(new_order)
    target = (logits.argmax(dim=-1) + 1) % NUM_EXPERTS
    boost = 10.0 * nn.functional.one_hot(target, NUM_EXPERTS)
    _, returned, _, _, _ = _run(new_order, edit=lambda value: value + boost)
    mask = returned[0] if new_order else returned[1].squeeze(-2)
    assert torch.equal(mask.argmax(dim=-1), target)
    edited_probs = (logits + boost).softmax(dim=-1).max(dim=-1, keepdim=True).values
    # The weight the sparse MLP applies: element 1 from 5.18, element 2 before.
    applied = returned[1] if new_order else returned[2]
    torch.testing.assert_close(applied, edited_probs)
    assert not torch.allclose(applied, clean[1] if new_order else clean[2])


def _switch_pair() -> tuple:
    cfg = SwitchTransformersConfig(
        vocab_size=64,
        d_model=32,
        d_kv=8,
        d_ff=64,
        expert_capacity=64,
        num_layers=2,
        num_sparse_encoder_layers=2,
        num_decoder_layers=2,
        num_sparse_decoder_layers=2,
        num_heads=4,
        num_experts=NUM_EXPERTS,
    )
    torch.manual_seed(0)
    hf_model = SwitchTransformersForConditionalGeneration(cfg).eval()
    reference = copy.deepcopy(hf_model)
    bridge = build_bridge_from_module(
        hf_model,
        "SwitchTransformersForConditionalGeneration",
        hf_config=copy.deepcopy(cfg),
        tokenizer=None,
        device="cpu",
    ).eval()
    return bridge, reference


TOKENS = torch.tensor([[5, 17, 42, 9, 33]])
DECODER_TOKENS = torch.tensor([[0, 7, 11]])
HOOK = "encoder_blocks.1.mlp.gate.hook_out"


def _reference_logits(reference: nn.Module, classifier_hook=None) -> tuple[torch.Tensor, list]:
    classifier = reference.encoder.block[1].layer[1].mlp.router.classifier
    seen: list = []

    def capture(_module, _args, output):
        output = classifier_hook(output) if classifier_hook is not None else output
        seen.append(output)
        return output

    handle = classifier.register_forward_hook(capture)
    try:
        with torch.no_grad():
            logits = reference(input_ids=TOKENS, decoder_input_ids=DECODER_TOKENS).logits
    finally:
        handle.remove()
    return logits, seen


def test_real_model_hook_out_is_the_classifier_output() -> None:
    bridge, reference = _switch_pair()
    expected, (classifier_out,) = _reference_logits(reference)
    with torch.no_grad():
        logits, cache = bridge.run_with_cache(TOKENS, decoder_input=DECODER_TOKENS)
    torch.testing.assert_close(logits, expected)
    assert cache[HOOK].shape[-1] == NUM_EXPERTS
    torch.testing.assert_close(cache[HOOK], classifier_out)
    mask = cache["encoder_blocks.1.mlp.gate.hook_expert_indices"]
    assert not mask.is_floating_point()
    assert torch.equal(mask.argmax(dim=-1).reshape(-1), classifier_out.argmax(dim=-1).reshape(-1))


def test_real_model_hook_out_edit_matches_the_same_edit_in_hf() -> None:
    bridge, reference = _switch_pair()
    clean, _ = _reference_logits(reference)

    def reroute(value: torch.Tensor) -> torch.Tensor:
        return value + 10.0 * nn.functional.one_hot(
            (value.argmax(dim=-1) + 1) % NUM_EXPERTS, NUM_EXPERTS
        )

    expected, _ = _reference_logits(reference, reroute)
    with torch.no_grad():
        actual = bridge.run_with_hooks(
            TOKENS,
            decoder_input=DECODER_TOKENS,
            fwd_hooks=[(HOOK, lambda value, hook: reroute(value))],
        )
    assert (expected - clean).abs().max() > 1e-2
    torch.testing.assert_close(actual, expected)


def test_real_model_pos_slice_follows_the_router_layout() -> None:
    bridge, _ = _switch_pair()
    names = [HOOK, "encoder_blocks.1.mlp.gate.hook_expert_indices"]
    with torch.no_grad():
        _, full = bridge.run_with_cache(TOKENS, decoder_input=DECODER_TOKENS, names_filter=names)
        _, sliced = bridge.run_with_cache(
            TOKENS, decoder_input=DECODER_TOKENS, names_filter=names, pos_slice=[0, 2]
        )
    for name in names:
        if full[name].ndim == 2:
            assert torch.equal(sliced[name], full[name])
        else:
            assert torch.equal(sliced[name], full[name][:, [0, 2]])
