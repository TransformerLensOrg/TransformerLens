"""In-place edits on a layer's ``attn.hook_cos`` / ``attn.hook_sin`` stay in that layer.

Hugging Face computes the rotary (cos, sin) tables once per forward and hands the
same tensors to every layer. A hook that edited ``blocks.0.attn.hook_cos`` in place
used to rewrite the table every later layer reads, while a hook that returned a new
tensor changed layer 0 only. Model-wide edits belong on ``rotary_emb.hook_cos``.
"""

import pytest
import torch
from torch.nn.modules.module import (
    register_module_forward_hook,
    register_module_forward_pre_hook,
)

from transformer_lens.model_bridge import TransformerBridge

MODEL = "EleutherAI/pythia-14m"


@pytest.fixture(scope="module")
def bridge():
    return TransformerBridge.boot_transformers(MODEL, device="cpu")


@pytest.fixture(scope="module")
def tokens(bridge):
    return bridge.to_tokens("The quick brown fox jumps over the lazy dog")


def _scale_in_place(act: torch.Tensor, hook: object) -> torch.Tensor:
    act.mul_(0.5)
    return act


def _scale_new(act: torch.Tensor, hook: object) -> torch.Tensor:
    return act * 0.5


@pytest.mark.parametrize("table", ["hook_cos", "hook_sin"])
def test_in_place_edit_leaves_other_layers_tables(bridge, tokens, table: str) -> None:
    last = f"blocks.{bridge.cfg.n_layers - 1}.attn.{table}"
    _, base = bridge.run_with_cache(tokens, names_filter=last)
    seen = {}

    def grab(act: torch.Tensor, hook: object) -> None:
        seen["last"] = act.detach().clone()

    bridge.run_with_hooks(
        tokens, fwd_hooks=[(f"blocks.0.attn.{table}", _scale_in_place), (last, grab)]
    )
    torch.testing.assert_close(seen["last"], base[last], atol=0, rtol=0)


def _attach_torch_hook(point: torch.nn.Module, how: str):
    """Attach an in-place edit to ``point`` without going through ``HookPoint.add_hook``."""

    def edit(module: torch.nn.Module, args: tuple, output: object = None) -> None:
        if module is point:
            args[0].mul_(0.5)

    if how == "forward":
        return point.register_forward_hook(edit)
    if how == "forward_pre":
        return point.register_forward_pre_hook(edit)
    if how == "global_forward":
        return register_module_forward_hook(edit)
    return register_module_forward_pre_hook(edit)


@pytest.mark.parametrize("how", ["forward", "forward_pre", "global_forward", "global_forward_pre"])
@pytest.mark.parametrize("table", ["hook_cos", "hook_sin"])
def test_torch_hook_edit_stays_in_layer(bridge, tokens, table: str, how: str) -> None:
    name = f"blocks.0.attn.{table}"
    expected = bridge.run_with_hooks(tokens, fwd_hooks=[(name, _scale_new)])
    handle = _attach_torch_hook(getattr(bridge.blocks[0].attn, table), how)
    try:
        actual = bridge(tokens)
    finally:
        handle.remove()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("table", ["hook_cos", "hook_sin"])
def test_in_place_and_returned_edits_match(bridge, tokens, table: str) -> None:
    name = f"blocks.0.attn.{table}"
    in_place = bridge.run_with_hooks(tokens, fwd_hooks=[(name, _scale_in_place)])
    returned = bridge.run_with_hooks(tokens, fwd_hooks=[(name, _scale_new)])
    torch.testing.assert_close(in_place, returned, atol=0, rtol=0)
    assert not torch.allclose(returned, bridge(tokens))


def test_read_only_table_hook_keeps_logits(bridge, tokens) -> None:
    seen = []

    def read(act: torch.Tensor, hook: object) -> None:
        seen.append(hook.name)

    logits = bridge.run_with_hooks(tokens, fwd_hooks=[("blocks.0.attn.hook_cos", read)])
    assert seen
    assert torch.equal(logits, bridge(tokens))
