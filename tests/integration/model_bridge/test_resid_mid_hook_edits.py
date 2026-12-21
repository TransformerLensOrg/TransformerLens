"""Edits returned by a ``hook_resid_mid`` hook reach the residual stream.

``hook_resid_mid`` aliases ``ln2.hook_in``. Hugging Face blocks add the MLP output
to their own reference to the mid residual, so a hook that returned a new tensor
used to change only the MLP's input: patching resid_mid at a position gave the same
result as patching mlp_out there, and ``get_act_patch_resid_mid`` returned the
mlp_out sweep. The MLP is position-wise, so patching resid_mid at (layer, pos) must
match patching resid_post at (layer, pos).
"""

import pytest
import torch

LAYER = 1
POS = 10
CLEAN = "When John and Mary went to the store, John gave a drink to"
CORRUPT = "When John and Mary went to the store, Mary gave a drink to"


@pytest.fixture(params=["gpt2_bridge", "gpt2_bridge_compat"])
def bridge(request):
    return request.getfixturevalue(request.param)


def _patch_hook(clean_act: torch.Tensor, in_place: bool):
    def hook(act: torch.Tensor, hook: object) -> torch.Tensor:
        if not in_place:
            act = act.clone()
        act[:, POS] = clean_act[:, POS]
        return act

    return hook


@pytest.mark.parametrize("in_place", [True, False])
def test_resid_mid_patch_matches_resid_post_patch(bridge, in_place: bool) -> None:
    clean = bridge.to_tokens(CLEAN)
    corrupt = bridge.to_tokens(CORRUPT)
    _, cache = bridge.run_with_cache(clean)

    def run(name: str) -> torch.Tensor:
        logits = bridge.run_with_hooks(
            corrupt, fwd_hooks=[(name, _patch_hook(cache[name], in_place))]
        )
        return logits[:, -1]

    via_resid_mid = run(f"blocks.{LAYER}.hook_resid_mid")
    via_resid_post = run(f"blocks.{LAYER}.hook_resid_post")
    via_mlp_out = run(f"blocks.{LAYER}.hook_mlp_out")

    torch.testing.assert_close(via_resid_mid, via_resid_post, atol=1e-3, rtol=1e-4)
    assert not torch.allclose(via_resid_mid, via_mlp_out, atol=1e-2)


def test_resid_mid_replacement_reaches_resid_post(bridge) -> None:
    tokens = bridge.to_tokens(CLEAN)
    _, base = bridge.run_with_cache(tokens)
    direction = torch.randn(bridge.cfg.d_model, generator=torch.Generator().manual_seed(0))
    mid = f"blocks.{LAYER}.hook_resid_mid"

    with bridge.hooks(fwd_hooks=[(mid, lambda act, hook: act + direction)]):
        _, steered = bridge.run_with_cache(tokens)

    post = f"blocks.{LAYER}.hook_resid_post"
    mlp_out = f"blocks.{LAYER}.hook_mlp_out"
    torch.testing.assert_close(steered[mid], base[mid] + direction, atol=1e-4, rtol=1e-4)
    # resid_mid + mlp_out == resid_post must still hold after the edit.
    torch.testing.assert_close(steered[mid] + steered[mlp_out], steered[post], atol=1e-3, rtol=1e-4)


def test_resid_mid_edit_backward(bridge) -> None:
    tokens = bridge.to_tokens(CLEAN)
    scale = torch.tensor(1.5, requires_grad=True)

    def rescale(act: torch.Tensor, hook: object) -> torch.Tensor:
        # The norm makes autograd save act, so the write-back must not overwrite it.
        norm = act.norm(dim=-1, keepdim=True)
        return act / norm * (norm * scale)

    loss = bridge.run_with_hooks(
        tokens, return_type="loss", fwd_hooks=[(f"blocks.{LAYER}.hook_resid_mid", rescale)]
    )
    loss.backward()
    assert scale.grad is not None
    assert torch.isfinite(scale.grad) and scale.grad != 0


def test_read_only_resid_mid_hook_keeps_logits(bridge) -> None:
    tokens = bridge.to_tokens(CLEAN)
    expected = bridge(tokens)
    seen = []

    def read(act: torch.Tensor, hook: object) -> None:
        seen.append(act.shape)

    logits = bridge.run_with_hooks(tokens, fwd_hooks=[(f"blocks.{LAYER}.hook_resid_mid", read)])
    assert seen
    assert torch.equal(logits, expected)


def test_backward_hook_sees_full_resid_mid_gradient(bridge) -> None:
    tokens = bridge.to_tokens(CLEAN)
    mid = f"blocks.{LAYER}.hook_resid_mid"
    probe = torch.zeros(bridge.cfg.d_model, requires_grad=True)

    def add_probe(act: torch.Tensor, hook: object) -> torch.Tensor:
        # In place, so the probe sits on the residual stream with or without the fix.
        act.add_(probe)
        return act

    bridge.run_with_hooks(tokens, return_type="loss", fwd_hooks=[(mid, add_probe)]).backward()
    expected = probe.grad

    def grad_seen(fwd_hooks: list) -> torch.Tensor:
        grads = []

        def grab(grad: torch.Tensor, hook: object) -> None:
            grads.append(grad.detach().sum(dim=(0, 1)))

        loss = bridge.run_with_hooks(
            tokens, return_type="loss", fwd_hooks=fwd_hooks, bwd_hooks=[(mid, grab)]
        )
        loss.backward()
        return grads[0]

    bare = grad_seen([])
    observed = grad_seen([(mid, lambda act, hook: None)])
    torch.testing.assert_close(bare, expected, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(observed, expected, atol=1e-5, rtol=1e-4)


def test_standalone_ln2_call_leaves_its_input_alone(bridge) -> None:
    ln2 = bridge.blocks[LAYER].ln2
    x = torch.randn(1, 4, bridge.cfg.d_model, requires_grad=True)
    before = x.detach().clone()
    with bridge.hooks(fwd_hooks=[(f"blocks.{LAYER}.hook_resid_mid", lambda act, hook: act * 2)]):
        ln2(x)
    assert torch.equal(x.detach(), before)


def test_resid_mid_edit_keeps_tensor_saved_by_mlp_in_hook(bridge) -> None:
    tokens = bridge.to_tokens(CLEAN)
    mid = f"blocks.{LAYER}.hook_resid_mid"
    _, base = bridge.run_with_cache(tokens, names_filter=mid)
    use_hook_mlp_in = bridge.cfg.use_hook_mlp_in
    aux, seen = [], []

    def record_aux_loss(act: torch.Tensor, hook: object) -> None:
        # Autograd saves act for the square's backward; the activation is not replaced.
        seen.append(act.detach().clone())
        aux.append(act.square().mean())

    bridge.set_use_hook_mlp_in(True)
    try:
        loss = bridge.run_with_hooks(
            tokens,
            return_type="loss",
            fwd_hooks=[
                (f"blocks.{LAYER}.hook_mlp_in", record_aux_loss),
                (mid, lambda act, hook: act + 0.01),
            ],
        )
        (loss + aux[0]).backward()
    finally:
        bridge.set_use_hook_mlp_in(use_hook_mlp_in)
    torch.testing.assert_close(seen[0], base[mid] + 0.01, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("mlp_in_hook", ["replace", "backward"])
def test_resid_mid_edit_does_not_depend_on_mlp_in_hooks(bridge, mlp_in_hook: str) -> None:
    tokens = bridge.to_tokens(CLEAN)
    mid, mlp_in = f"blocks.{LAYER}.hook_resid_mid", f"blocks.{LAYER}.hook_mlp_in"
    steer = (mid, lambda act, hook: act + 1.0)
    use_hook_mlp_in = bridge.cfg.use_hook_mlp_in

    bridge.set_use_hook_mlp_in(True)
    try:
        expected = bridge.run_with_hooks(tokens, fwd_hooks=[steer])
        if mlp_in_hook == "replace":
            hooks = dict(fwd_hooks=[(mlp_in, lambda act, hook: act.clone()), steer])
        else:
            hooks = dict(fwd_hooks=[steer], bwd_hooks=[(mlp_in, lambda grad, hook: None)])
        actual = bridge.run_with_hooks(tokens, **hooks)
    finally:
        bridge.set_use_hook_mlp_in(use_hook_mlp_in)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("how", ["forward", "forward_pre"])
def test_torch_hook_edit_reaches_resid_post(bridge, how: str) -> None:
    tokens = bridge.to_tokens(CLEAN)
    mid = f"blocks.{LAYER}.hook_resid_mid"
    expected = bridge.run_with_hooks(tokens, fwd_hooks=[(mid, lambda act, hook: act + 1.0)])

    point = bridge.blocks[LAYER].ln2.hook_in
    if how == "forward":
        handle = point.register_forward_hook(lambda module, args, output: output + 1.0)
    else:
        handle = point.register_forward_pre_hook(lambda module, args: (args[0] + 1.0,))
    try:
        actual = bridge(tokens)
    finally:
        handle.remove()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
