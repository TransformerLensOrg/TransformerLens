"""dt_proj hooks of the Mamba-1 mixers fire on transformers >= 5.15."""

from __future__ import annotations

import copy
import functools
import sys
import threading

import pytest
import torch
import torch.nn.functional as F

from tests.unit.model_bridge.supported_architectures.helpers import make_bridge_cfg
from transformer_lens.factories.architecture_adapter_factory import (
    ArchitectureAdapterFactory,
)
from transformer_lens.model_bridge.component_setup import setup_submodules
from transformer_lens.model_bridge.generalized_components import LinearBridge
from transformer_lens.model_bridge.generalized_components.ssm_mixer import (
    route_dt_proj_matmul,
)

RANK, CHANNELS = 3, 8
GRAD_MODES = {
    "no_grad": torch.no_grad,
    "inference": torch.inference_mode,
    "grad": torch.enable_grad,
}


# --- Stand-in mixer shaped like transformers >= 5.15 --------------------------------


def mamba_selective_scan(dt, delta_bias=None, during=None):
    """Stand-in for transformers' scan: adds the bias, then the softplus."""
    if during is not None:
        during()
    if delta_bias is not None:
        dt = dt + delta_bias.to(dt.dtype)[..., None]
    return F.softplus(dt)


class _InlineDtMixer(torch.nn.Module):
    """Computes dt as transformers >= 5.15 does: inline product, bias added by the scan."""

    def __init__(self) -> None:
        super().__init__()
        self.dt_proj = torch.nn.Linear(RANK, CHANNELS)
        self.other = torch.nn.Linear(RANK, CHANNELS)

    def forward(
        self,
        time_step: torch.Tensor,
        use_other: bool = False,
        during=None,
        before=None,
        quantized: bool = False,
    ):
        if before is not None:
            before()  # as a hook on an earlier submodule of the mixer would
        proj = self.other if use_other else self.dt_proj
        if quantized:  # transformers' branch for quantized weights calls the module
            dt = (proj(time_step) - proj.bias).transpose(1, 2)
        else:
            dt = proj.weight @ time_step.transpose(1, 2)  # [batch, channels, seq]
        return mamba_selective_scan(dt, proj.bias.float(), during=during)


class _WrappedForwardMixer(_InlineDtMixer):
    # inspect.unwrap cannot see through this, as with force_accelerate_hooks on transformers 5.15.
    forward = functools.partialmethod(_InlineDtMixer.forward)


def _bridged_inline_mixer(mixer_cls=_InlineDtMixer):
    torch.manual_seed(0)
    mixer = mixer_cls()
    reference = copy.deepcopy(mixer)
    dt_proj = LinearBridge(name="dt_proj")
    dt_proj.set_original_component(mixer.dt_proj)
    mixer.dt_proj = dt_proj
    return mixer, reference, dt_proj


def _record(store: dict, name: str):
    def hook(tensor, hook):
        store[name] = tensor.detach().clone()
        return tensor

    return hook


def _keep(store: dict, name: str):
    """Keep the hooked tensor itself, so that gradients can be taken with respect to it."""

    def hook(tensor, hook):
        store[name] = tensor

    return hook


@pytest.mark.parametrize("grad_mode", ["no_grad", "inference"])
def test_route_fires_dt_proj_hooks_bit_exact(grad_mode) -> None:
    mixer, reference, dt_proj = _bridged_inline_mixer()
    seen: dict = {}
    dt_proj.hook_in.add_hook(_record(seen, "in"))
    dt_proj.hook_out.add_hook(_record(seen, "out"))
    time_step = torch.randn(2, 5, RANK)
    with GRAD_MODES[grad_mode]():
        with route_dt_proj_matmul(mixer, "dt_proj"):
            out = mixer(time_step)
        expected = reference(time_step)
    torch.testing.assert_close(out, expected, rtol=0.0, atol=0.0)
    torch.testing.assert_close(seen["in"], time_step, rtol=0.0, atol=0.0)
    # hook_out holds what dt_proj(time_step) returns.
    torch.testing.assert_close(seen["out"], reference.dt_proj(time_step))


def test_route_keeps_the_hooked_tensors_in_the_autograd_graph() -> None:
    mixer, reference, dt_proj = _bridged_inline_mixer()
    seen: dict = {}
    dt_proj.hook_in.add_hook(_keep(seen, "in"))
    dt_proj.hook_out.add_hook(_keep(seen, "out"))
    time_step = torch.randn(2, 5, RANK, requires_grad=True)
    with route_dt_proj_matmul(mixer, "dt_proj"):
        out = mixer(time_step)
    torch.testing.assert_close(out, reference(time_step), rtol=0.0, atol=0.0)
    grad_in, grad_out = torch.autograd.grad(out.sum(), [seen["in"], seen["out"]])

    ref_in = time_step.detach().clone().requires_grad_()
    ref_out = reference.dt_proj(ref_in)
    ref_grad_in, ref_grad_out = torch.autograd.grad(F.softplus(ref_out).sum(), [ref_in, ref_out])
    torch.testing.assert_close(grad_in, ref_grad_in)
    torch.testing.assert_close(grad_out, ref_grad_out)


@pytest.mark.parametrize("backward_hook", [False, True], ids=["grad", "backward_hook"])
def test_route_with_grad_keeps_the_scan_input_bit_exact(monkeypatch, backward_hook) -> None:
    mixer, reference, dt_proj = _bridged_inline_mixer()
    mixer.bfloat16()
    reference.bfloat16()
    grads: dict = {}
    if backward_hook:
        dt_proj.hook_out.add_hook(_record(grads, "out"), dir="bwd")
    scanned: list = []

    def recording_scan(dt, delta_bias=None, during=None):
        scanned.append(dt + delta_bias.to(dt.dtype)[..., None])
        return F.softplus(scanned[-1])

    monkeypatch.setattr(sys.modules[__name__], "mamba_selective_scan", recording_scan)
    # In bfloat16, ((dt + bias) - bias) + bias differs from dt + bias for a few of these elements.
    time_step = torch.randn(16, 512, RANK).bfloat16().requires_grad_()
    with route_dt_proj_matmul(mixer, "dt_proj"):
        mixer(time_step).sum().backward()
    reference(time_step)
    torch.testing.assert_close(scanned[0], scanned[1], rtol=0.0, atol=0.0)
    if backward_hook:
        assert grads["out"].shape == (16, 512, CHANNELS)


def test_route_under_inference_mode_keeps_the_scan_input_bit_exact(monkeypatch) -> None:
    mixer, reference, dt_proj = _bridged_inline_mixer()
    mixer.bfloat16()
    reference.bfloat16()
    seen: dict = {}
    dt_proj.hook_out.add_hook(_record(seen, "out"))
    scanned: list = []

    def recording_scan(dt, delta_bias=None, during=None):
        scanned.append(dt + delta_bias.to(dt.dtype)[..., None])
        return F.softplus(scanned[-1])

    monkeypatch.setattr(sys.modules[__name__], "mamba_selective_scan", recording_scan)
    # bfloat16 as above, where the bias round trip changes some elements; a NaN is no edit either.
    time_step = torch.randn(16, 512, RANK).bfloat16()
    time_step[0, 0, 0] = float("nan")
    with torch.inference_mode():
        with route_dt_proj_matmul(mixer, "dt_proj"):
            mixer(time_step)
        reference(time_step)
    torch.testing.assert_close(scanned[0], scanned[1], rtol=0.0, atol=0.0, equal_nan=True)
    assert seen["out"].shape == (16, 512, CHANNELS)


@pytest.mark.parametrize("transform", ["jvp", "jacfwd"])
@pytest.mark.parametrize("wrt", ["input", "hook_out"])
def test_route_carries_forward_mode_derivatives(wrt, transform) -> None:
    """Unedited hooks keep transformers' product, which must still carry jvp tangents."""
    mixer, reference, dt_proj = _bridged_inline_mixer()
    time_step = torch.randn(2, 5, RANK)
    if wrt == "input":
        primal = time_step
        expected_fn = reference
    else:  # the hook returns a tensor with the hooked values and its own tangent
        # Integers make the product exact, so these values equal the ones hooked under jvp.
        time_step = torch.randint(-3, 4, (2, 5, RANK)).float()
        with torch.no_grad():
            dt_proj.original_component.weight.copy_(torch.randint(-3, 4, (CHANNELS, RANK)))
        seen: dict = {}
        dt_proj.hook_out.add_hook(_record(seen, "out"))
        with torch.no_grad(), route_dt_proj_matmul(mixer, "dt_proj"):
            mixer(time_step)
        dt_proj.hook_out.remove_hooks()
        primal = seen["out"]
        expected_fn = lambda x: F.softplus(x).transpose(1, 2)  # noqa: E731

    def routed(x):
        if wrt == "input":
            inputs = x
        else:
            dt_proj.hook_out.add_hook(lambda tensor, hook: x)
            inputs = time_step
        with route_dt_proj_matmul(mixer, "dt_proj"):
            return mixer(inputs)

    if transform == "jvp":
        tangent = torch.randn_like(primal)
        got = torch.func.jvp(routed, (primal,), (tangent,))
        expected = torch.func.jvp(expected_fn, (primal,), (tangent,))
    else:
        got = torch.func.jacfwd(routed)(primal)
        expected = torch.func.jacfwd(expected_fn)(primal)
    torch.testing.assert_close(got, expected)


def test_route_detached_hook_out_stops_the_gradient() -> None:
    mixer, reference, dt_proj = _bridged_inline_mixer()
    dt_proj.hook_out.add_hook(lambda tensor, hook: tensor.detach())
    time_step = torch.randn(2, 5, RANK, requires_grad=True)
    with route_dt_proj_matmul(mixer, "dt_proj"):
        out = mixer(time_step)
    torch.testing.assert_close(out, reference(time_step), rtol=0.0, atol=0.0)
    out.sum().backward()
    assert time_step.grad is None
    assert dt_proj.original_component.weight.grad is None


def test_route_finds_the_scan_behind_a_wrapped_forward() -> None:
    mixer, reference, dt_proj = _bridged_inline_mixer(_WrappedForwardMixer)
    seen: dict = {}
    dt_proj.hook_out.add_hook(_record(seen, "out"))
    time_step = torch.randn(2, 5, RANK)
    with torch.no_grad(), route_dt_proj_matmul(mixer, "dt_proj"):
        out = mixer(time_step)
    torch.testing.assert_close(out, reference(time_step), rtol=0.0, atol=0.0)
    torch.testing.assert_close(seen["out"], reference.dt_proj(time_step))


def _fill_in_place(tensor, hook):
    tensor.fill_(0.5)


def _fill_through_data(tensor, hook):
    tensor.data.fill_(0.5)


PATCHES = {
    "returned": lambda tensor, hook: torch.full_like(tensor, 0.5),
    "in_place": _fill_in_place,
    "data": _fill_through_data,
}


@pytest.mark.parametrize("patch", PATCHES)
@pytest.mark.parametrize("grad_mode", GRAD_MODES)
def test_route_hook_out_patch_reaches_output(grad_mode, patch) -> None:
    mixer, _, dt_proj = _bridged_inline_mixer()
    dt_proj.hook_out.add_hook(PATCHES[patch])
    with GRAD_MODES[grad_mode](), route_dt_proj_matmul(mixer, "dt_proj"):
        out = mixer(torch.randn(2, 5, RANK))
    torch.testing.assert_close(out, F.softplus(torch.full_like(out, 0.5)))


def test_route_hook_in_patch_reaches_output() -> None:
    mixer, reference, dt_proj = _bridged_inline_mixer()
    dt_proj.hook_in.add_hook(lambda tensor, hook: torch.zeros_like(tensor))
    with torch.no_grad(), route_dt_proj_matmul(mixer, "dt_proj"):
        out = mixer(torch.randn(2, 5, RANK))
    torch.testing.assert_close(out, reference(torch.zeros(2, 5, RANK)), rtol=0.0, atol=0.0)


def test_route_leaves_other_matmuls_alone() -> None:
    mixer, reference, dt_proj = _bridged_inline_mixer()
    seen: dict = {}
    dt_proj.hook_in.add_hook(_record(seen, "in"))
    time_step = torch.randn(2, 5, RANK)
    with torch.no_grad(), route_dt_proj_matmul(mixer, "dt_proj"):
        out = mixer(time_step, use_other=True)
    torch.testing.assert_close(out, reference(time_step, use_other=True), rtol=0.0, atol=0.0)
    assert seen == {}


@pytest.mark.parametrize("quantized", [False, True], ids=["inline", "quantized"])
def test_route_ends_at_the_scan(quantized) -> None:
    mixer, _, dt_proj = _bridged_inline_mixer()
    calls = []
    dt_proj.hook_in.add_hook(lambda tensor, hook: calls.append(hook.name))
    weight = dt_proj.original_component.weight
    modes_before = torch.overrides._get_current_function_mode_stack()
    modes_in_scan = []

    def in_scan() -> None:
        modes_in_scan.append(torch.overrides._get_current_function_mode_stack())
        weight @ torch.randn(2, RANK, 5)

    scan_before = sys.modules[__name__].mamba_selective_scan
    with torch.no_grad():
        with route_dt_proj_matmul(mixer, "dt_proj"):
            mixer(torch.randn(2, 5, RANK), during=in_scan, quantized=quantized)
        in_scan()
    assert len(calls) == 1
    assert modes_in_scan == [modes_before, modes_before]
    assert sys.modules[__name__].mamba_selective_scan is scan_before


def test_route_cleans_up_after_an_error() -> None:
    mixer, _, dt_proj = _bridged_inline_mixer()
    calls = []

    def fail(tensor, hook):
        calls.append(hook.name)
        raise RuntimeError("hook failed")

    dt_proj.hook_in.add_hook(fail)
    scan_before = sys.modules[__name__].mamba_selective_scan
    with pytest.raises(RuntimeError, match="hook failed"):
        with torch.no_grad(), route_dt_proj_matmul(mixer, "dt_proj"):
            mixer(torch.randn(2, 5, RANK))
    dt_proj.original_component.weight @ torch.randn(2, RANK, 5)
    assert len(calls) == 1
    assert sys.modules[__name__].mamba_selective_scan is scan_before


def test_route_keeps_concurrent_forwards_apart() -> None:
    """Thread B's route outlives A's: B's dt_proj hook still fires and the scan is put back."""
    mixer_a, reference, dt_proj_a = _bridged_inline_mixer()
    mixer_b, _, dt_proj_b = _bridged_inline_mixer()
    seen: dict = {}
    dt_proj_a.hook_in.add_hook(_record(seen, "a"))
    dt_proj_b.hook_in.add_hook(_record(seen, "b"))
    time_step = torch.randn(2, 5, RANK)
    scan_before = sys.modules[__name__].mamba_selective_scan
    a_entered, b_entered, a_left = threading.Event(), threading.Event(), threading.Event()
    outputs: dict = {}
    errors: list = []

    def run_a() -> None:
        try:
            with torch.no_grad(), route_dt_proj_matmul(mixer_a, "dt_proj"):
                a_entered.set()
                assert b_entered.wait(10)
                outputs["a"] = mixer_a(time_step)
        except BaseException as exc:  # surfaced in the main thread below
            errors.append(exc)
        finally:
            a_entered.set()
            a_left.set()

    def run_b() -> None:
        try:
            assert a_entered.wait(10)
            with torch.no_grad(), route_dt_proj_matmul(mixer_b, "dt_proj"):
                b_entered.set()
                assert a_left.wait(10)
                outputs["b"] = mixer_b(time_step)
        except BaseException as exc:  # surfaced in the main thread below
            errors.append(exc)
        finally:
            b_entered.set()

    threads = [threading.Thread(target=run_a), threading.Thread(target=run_b)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert not errors, errors
    assert set(seen) == {"a", "b"}
    with torch.no_grad():
        expected = reference(time_step)
    torch.testing.assert_close(outputs["a"], expected, rtol=0.0, atol=0.0)
    torch.testing.assert_close(outputs["b"], expected, rtol=0.0, atol=0.0)
    assert sys.modules[__name__].mamba_selective_scan is scan_before


@pytest.mark.parametrize("quantized", [False, True], ids=["inline", "quantized"])
@pytest.mark.parametrize("inner", ["same", "other", "unbridged"])
@pytest.mark.parametrize("start", ["mixer", "dt_proj"])
def test_route_nested_forward_hooks_only_its_own_product(start, inner, quantized) -> None:
    """Each nested forward fires its own dt_proj hooks once, at its own depth."""
    mixer, reference, dt_proj = _bridged_inline_mixer()
    bridges = {"outer": dt_proj}
    if inner == "same":
        inner_mixer = mixer
    elif inner == "other":
        inner_mixer, _, bridges["inner"] = _bridged_inline_mixer()
    else:  # no route of its own, as a plain HF model run from a hook
        inner_mixer = copy.deepcopy(reference)
    time_step = torch.randn(2, 5, RANK)
    fired: list = []
    outputs: dict = {}
    depth = 0

    def run_inner() -> None:
        nonlocal depth
        if depth == 0:
            depth = 1
            with route_dt_proj_matmul(inner_mixer, "dt_proj"):
                outputs["inner"] = inner_mixer(time_step, quantized=quantized)
            depth = 0

    def record(label: str, side: str):
        return lambda tensor, hook: fired.append((depth, label, side))

    for label, bridge in bridges.items():
        bridge.hook_in.add_hook(record(label, "in"))
        bridge.hook_out.add_hook(record(label, "out"))
    if start == "dt_proj":
        dt_proj.hook_out.add_hook(lambda tensor, hook: run_inner())
    modes_before = torch.overrides._get_current_function_mode_stack()
    scan_before = sys.modules[__name__].mamba_selective_scan
    with torch.no_grad():
        with route_dt_proj_matmul(mixer, "dt_proj"):
            before = run_inner if start == "mixer" else None
            outputs["outer"] = mixer(time_step, before=before, quantized=quantized)
        expected = reference(time_step, quantized=quantized)

    inner_fired = {
        "same": [(1, "outer", "in"), (1, "outer", "out")],
        "other": [(1, "inner", "in"), (1, "inner", "out")],
        "unbridged": [],
    }
    assert sorted(fired) == [(0, "outer", "in"), (0, "outer", "out")] + inner_fired[inner]
    torch.testing.assert_close(outputs["outer"], expected, rtol=0.0, atol=0.0)
    torch.testing.assert_close(outputs["inner"], expected, rtol=0.0, atol=0.0)
    assert torch.overrides._get_current_function_mode_stack() == modes_before
    assert sys.modules[__name__].mamba_selective_scan is scan_before


def test_route_is_a_no_op_without_a_dt_proj_bridge() -> None:
    torch.manual_seed(0)
    mixer = _InlineDtMixer()
    time_step = torch.randn(2, 5, RANK)
    with torch.no_grad():
        expected = mixer(time_step)
        with route_dt_proj_matmul(mixer, "dt_proj"):
            torch.testing.assert_close(mixer(time_step), expected, rtol=0.0, atol=0.0)


# --- Real HF mixers, wired as the adapters wire them --------------------------------


def _wire(arch: str, hf_module):
    adapter = ArchitectureAdapterFactory.select_architecture_adapter(
        make_bridge_cfg(arch, d_model=32, n_heads=4, d_head=8)
    )
    bridge = copy.deepcopy(adapter.component_mapping["blocks"].submodules["mixer"])
    bridge.set_original_component(hf_module)
    setup_submodules(bridge, adapter, hf_module)
    return bridge


def _mamba():
    from transformers import MambaConfig
    from transformers.models.mamba.modeling_mamba import MambaMixer

    cfg = MambaConfig(
        hidden_size=32, state_size=8, expand=2, conv_kernel=4, num_hidden_layers=2, vocab_size=64
    )
    return MambaMixer(cfg, layer_idx=0)


def _falcon_mamba():
    from transformers import FalconMambaConfig, FalconMambaForCausalLM

    cfg = FalconMambaConfig(
        hidden_size=32, state_size=8, expand=2, conv_kernel=4, num_hidden_layers=2, vocab_size=64
    )
    # Built through the model: FalconMambaMixer(cfg, 0) alone fails in its weight init.
    return FalconMambaForCausalLM(cfg).backbone.layers[0].mixer


def _jamba():
    from transformers import JambaConfig
    from transformers.models.jamba.modeling_jamba import JambaMambaMixer

    cfg = JambaConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=64,
        mamba_d_state=8,
        mamba_d_conv=4,
        mamba_expand=2,
        mamba_dt_rank=4,
        use_mamba_kernels=False,
    )
    return JambaMambaMixer(cfg, layer_idx=0)


HF_MIXERS = [
    pytest.param("MambaForCausalLM", _mamba, id="mamba"),
    pytest.param("FalconMambaForCausalLM", _falcon_mamba, id="falcon_mamba"),
    pytest.param("JambaForCausalLM", _jamba, id="jamba"),
]


@pytest.mark.parametrize("grad_mode", ["no_grad", "inference"])
@pytest.mark.parametrize("arch,build", HF_MIXERS)
def test_hf_mixer_dt_proj_hooks_bit_exact(arch, build, grad_mode) -> None:
    torch.manual_seed(0)
    hf_module = build().eval()
    reference = copy.deepcopy(hf_module)
    bridge = _wire(arch, hf_module)
    seen: dict = {}
    bridge.dt_proj.hook_in.add_hook(_record(seen, "in"))
    bridge.dt_proj.hook_out.add_hook(_record(seen, "out"))

    x = torch.randn(2, 7, 32)
    with GRAD_MODES[grad_mode]():
        out = bridge(x)
        expected = reference(x)

    torch.testing.assert_close(out, expected, rtol=0.0, atol=0.0)
    linear = bridge.dt_proj.original_component
    assert seen["in"].shape == (2, 7, linear.in_features)
    assert seen["out"].shape == (2, 7, linear.out_features)
    with GRAD_MODES[grad_mode]():  # inference tensors cannot enter autograd
        torch.testing.assert_close(seen["out"], F.linear(seen["in"], linear.weight, linear.bias))


@pytest.mark.parametrize("arch,build", HF_MIXERS)
def test_hf_mixer_dt_proj_hook_gradients_match_hf(arch, build) -> None:
    torch.manual_seed(0)
    hf_module = build().eval()
    reference = copy.deepcopy(hf_module)
    bridge = _wire(arch, hf_module)
    seen: dict = {}
    bridge.dt_proj.hook_in.add_hook(_keep(seen, "in"))
    bridge.dt_proj.hook_out.add_hook(_keep(seen, "out"))

    x = torch.randn(2, 7, 32)
    out = bridge(x)
    expected = reference(x)
    torch.testing.assert_close(out, expected, rtol=0.0, atol=0.0)
    grad_in, grad_out = torch.autograd.grad(out.sum(), [seen["in"], seen["out"]])
    expected.sum().backward()

    # By the chain rule through dt_proj, the hooked gradients give HF's dt_proj gradients.
    linear = reference.dt_proj
    weight_grad = torch.einsum("bsc,bsr->cr", grad_out, seen["in"])
    torch.testing.assert_close(weight_grad, linear.weight.grad)
    torch.testing.assert_close(grad_out.sum(dim=(0, 1)), linear.bias.grad)
    torch.testing.assert_close(grad_in, grad_out @ linear.weight)


@pytest.mark.parametrize("arch,build", HF_MIXERS)
def test_hf_mixer_jvp_matches_hf(arch, build) -> None:
    torch.manual_seed(0)
    hf_module = build().eval()
    reference = copy.deepcopy(hf_module)
    bridge = _wire(arch, hf_module)

    x = torch.randn(2, 7, 32)
    tangent = torch.randn_like(x)
    out, out_tangent = torch.func.jvp(bridge, (x,), (tangent,))
    expected, expected_tangent = torch.func.jvp(reference, (x,), (tangent,))
    torch.testing.assert_close(out, expected, rtol=0.0, atol=0.0)
    torch.testing.assert_close(out_tangent, expected_tangent)


@pytest.mark.parametrize("arch,build", HF_MIXERS)
def test_hf_mixer_hook_out_patch_reaches_output(arch, build) -> None:
    torch.manual_seed(0)
    hf_module = build().eval()
    reference = copy.deepcopy(hf_module)
    bridge = _wire(arch, hf_module)
    bridge.dt_proj.hook_out.add_hook(lambda tensor, hook: tensor - 5.0)

    x = torch.randn(2, 7, 32)
    with torch.no_grad():
        assert not torch.allclose(bridge(x), reference(x))
