"""Tiny from_config DINOv2 tests: CI stand-in for the slow real-weights parity file."""

import copy
import warnings

import pytest
import torch
from transformers import (
    AutoModel,
    Dinov2Config,
    Dinov2WithRegistersConfig,
    PreTrainedConfig,
)

from transformer_lens.model_bridge.sources import build_bridge_from_module

N_LAYERS = 2
# The checkpoints use 4; another ratio shows mlp_ratio reaches the adapter.
MLP_RATIO = 3
N_REGISTERS = 2
ATOL = 1e-5


def _config(variant: str) -> PreTrainedConfig:
    kwargs = dict(
        hidden_size=32,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=4,
        mlp_ratio=MLP_RATIO,
        image_size=28,
        patch_size=7,
    )
    if variant == "registers":
        # At the default 0.02 a register edit moves the patches by about ATOL or less.
        return Dinov2WithRegistersConfig(
            num_register_tokens=N_REGISTERS, initializer_range=0.2, **kwargs
        )
    return Dinov2Config(use_swiglu_ffn=variant == "swiglu", **kwargs)


@pytest.fixture(scope="module", params=["plain", "swiglu", "registers"])
def reference(request):
    torch.manual_seed(0)
    model = AutoModel.from_config(_config(request.param), attn_implementation="eager").eval()
    # HF initializes biases to zero and each layer scale to a constant, which would hide
    # a misplaced hook or fold. It also zeroes the registers, which get no position
    # embedding, so they would stay equal to each other in every layer.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("lambda1"):
                param.uniform_(0.5, 1.5)
            elif name.endswith(("bias", "register_tokens")):
                param.uniform_(-0.5, 0.5)
    return model


def _bridge(reference):
    return build_bridge_from_module(
        copy.deepcopy(reference),
        type(reference).__name__,
        hf_config=copy.deepcopy(reference.config),
        tokenizer=None,
        dtype=torch.float32,
        device="cpu",
    )


@pytest.fixture(scope="module")
def bridge(reference):
    return _bridge(reference)


@pytest.fixture(scope="module")
def pixel_values():
    # 35x42 is off the 28x28 grid the position embeddings were built for.
    return torch.randn(2, 3, 35, 42, generator=torch.Generator().manual_seed(1))


@pytest.fixture(scope="module")
def run(bridge, pixel_values):
    with torch.no_grad():
        return bridge.run_with_cache(pixel_values)


class TestDinov2TinyBridgeCreation:
    def test_d_mlp_matches_hf_mlp_width(self, bridge):
        assert bridge.cfg.d_mlp == bridge.blocks[0].mlp.out.original_component.in_features


class TestDinov2TinyForwardEquivalence:
    def test_forward_matches_hf(self, reference, pixel_values, run):
        out, _ = run
        with torch.no_grad():
            expected = reference(pixel_values=pixel_values).last_hidden_state
        torch.testing.assert_close(out, expected, rtol=0, atol=ATOL)


class TestDinov2TinyHFDelegation:
    def test_bridges_are_installed_in_the_hf_modules(self, bridge):
        layer = bridge.original_model.encoder.layer[0]
        attention = layer.attention
        # transformers 5.18 flattened Dinov2Attention; before it, _Dinov2AttentionBridge
        # calls attention.attention and attention.output itself.
        if hasattr(attention, "q_proj"):
            q, o = attention.q_proj, attention.o_proj
        else:
            q, o = attention.attention.query, attention.output.dense
        assert bridge.blocks[0].attn.q is q
        assert bridge.blocks[0].attn.o is o
        assert bridge.blocks[0].ls1 is layer.layer_scale1
        assert bridge.blocks[0].ls2 is layer.layer_scale2


class TestDinov2TinyHookShapes:
    def test_head_and_neuron_hooks_fire_with_expected_shapes(self, bridge, run):
        out, cache = run
        batch, seq, _ = out.shape
        heads = (batch, seq, bridge.cfg.n_heads, bridge.cfg.d_head)
        for i in range(N_LAYERS):
            for name in ("hook_q", "hook_k", "hook_v", "hook_z"):
                assert cache[f"blocks.{i}.attn.{name}"].shape == heads
            assert cache[f"blocks.{i}.mlp.hook_post"].shape == (batch, seq, bridge.cfg.d_mlp)


class TestDinov2TinyLayerScale:
    def test_residual_stream_is_the_sum_of_hooked_writes(self, run):
        _, cache = run
        for i in range(N_LAYERS):
            resid_mid = cache[f"blocks.{i}.hook_resid_pre"] + cache[f"blocks.{i}.hook_attn_out"]
            torch.testing.assert_close(cache[f"blocks.{i}.hook_resid_mid"], resid_mid)
            resid_post = resid_mid + cache[f"blocks.{i}.hook_mlp_out"]
            torch.testing.assert_close(cache[f"blocks.{i}.hook_resid_post"], resid_post)

    @pytest.mark.parametrize("expand_neurons", [True, False])
    @pytest.mark.parametrize("mlp_input", [False, True])
    @pytest.mark.parametrize("layer", range(N_LAYERS))
    def test_decomposition_sums_to_the_residual_it_decomposes(
        self, run, layer, mlp_input, expand_neurons
    ):
        _, cache = run
        stack = cache.get_full_resid_decomposition(
            layer, mlp_input=mlp_input, expand_neurons=expand_neurons
        )
        target = "hook_resid_mid" if mlp_input else "hook_resid_pre"
        torch.testing.assert_close(stack.sum(0), cache[f"blocks.{layer}.{target}"])

    def test_full_decomposition_sums_to_the_final_residual(self, run):
        _, cache = run
        final = cache[f"blocks.{N_LAYERS - 1}.hook_resid_post"]
        torch.testing.assert_close(cache.get_full_resid_decomposition().sum(0), final)
        # The projected path folds W_out into the direction before expanding neurons.
        directions = torch.randn(final.shape[-1], 3, generator=torch.Generator().manual_seed(2))
        projected = cache.get_full_resid_decomposition(
            apply_ln=True, project_output_onto=directions
        )
        expected = cache.apply_ln_to_stack(final[None], N_LAYERS)[0] @ directions
        torch.testing.assert_close(projected.sum(0), expected)

    def test_weight_processing_leaves_layer_scaled_writes_uncentered(self, reference, pixel_values):
        bridge = _bridge(reference)
        # fold_ln and center_unembed need an unembedding, which a bare encoder lacks.
        with pytest.warns(UserWarning, match="center_writing_weights"):
            bridge.process_weights(fold_ln=False, center_unembed=False)
        with torch.no_grad():
            expected = reference(pixel_values=pixel_values).last_hidden_state
            torch.testing.assert_close(bridge(pixel_values), expected, rtol=0, atol=ATOL)


def _uniform_pattern(pattern, hook):
    return torch.full_like(pattern, 1.0 / pattern.shape[-1])


def _attend_to_cls(pattern, hook):
    edited = torch.zeros_like(pattern)
    edited[..., 0] = 1.0
    return edited


def _discarded_edit_warnings(caught) -> list[str]:
    return [str(w.message) for w in caught if "edit is discarded" in str(w.message)]


class TestDinov2TinyAttentionPattern:
    def test_hook_pattern_matches_hf_attentions(self, reference, pixel_values, run):
        _, cache = run
        with torch.no_grad():
            attentions = reference(pixel_values=pixel_values, output_attentions=True).attentions
        for i in range(N_LAYERS):
            torch.testing.assert_close(cache[f"blocks.{i}.attn.hook_pattern"], attentions[i])

    def test_hook_attn_scores_hold_the_pre_softmax_scores(self, bridge, run):
        _, cache = run
        d_head = bridge.cfg.d_head
        for i in range(N_LAYERS):
            q, k = cache[f"blocks.{i}.attn.hook_q"], cache[f"blocks.{i}.attn.hook_k"]
            scores = torch.einsum("bqhd,bkhd->bhqk", q, k) * d_head**-0.5
            torch.testing.assert_close(cache[f"blocks.{i}.attn.hook_attn_scores"], scores)
            torch.testing.assert_close(
                cache[f"blocks.{i}.attn.hook_attn_scores"].softmax(-1),
                cache[f"blocks.{i}.attn.hook_pattern"],
            )

    def test_pattern_edit_reaches_the_output(self, bridge, pixel_values):
        # Attending only to CLS makes every position's z the CLS token's value.
        with torch.no_grad(), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            clean = bridge(pixel_values)
            with bridge.hooks(fwd_hooks=[("blocks.0.attn.hook_pattern", _attend_to_cls)]):
                edited, cache = bridge.run_with_cache(pixel_values)
        assert _discarded_edit_warnings(caught) == []
        v = cache["blocks.0.attn.hook_v"]
        torch.testing.assert_close(cache["blocks.0.attn.hook_z"], v[:, :1].expand_as(v))
        assert not torch.allclose(edited, clean)

    def test_scores_edit_reaches_the_output(self, bridge, pixel_values):
        # Zero scores softmax to the same uniform pattern.
        with torch.no_grad(), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            zeroed = bridge.run_with_hooks(
                pixel_values,
                fwd_hooks=[("blocks.0.attn.hook_attn_scores", lambda t, hook: torch.zeros_like(t))],
            )
            uniform = bridge.run_with_hooks(
                pixel_values, fwd_hooks=[("blocks.0.attn.hook_pattern", _uniform_pattern)]
            )
        assert _discarded_edit_warnings(caught) == []
        torch.testing.assert_close(zeroed, uniform, rtol=0, atol=0)

    def test_backward_hooks_fire_on_scores_and_pattern(self, bridge, pixel_values):
        grads = {}

        def record(grad, hook):
            grads[hook.name] = grad

        out = bridge.run_with_hooks(
            pixel_values.clone().requires_grad_(True),
            bwd_hooks=[
                ("blocks.0.attn.hook_attn_scores", record),
                ("blocks.0.attn.hook_pattern", record),
            ],
        )
        out.sum().backward()
        assert sorted(grads) == ["blocks.0.attn.hook_attn_scores", "blocks.0.attn.hook_pattern"]


# HF inserts the registers between CLS and the patches.
REGISTERS = slice(1, 1 + N_REGISTERS)
PATCHES = slice(1 + N_REGISTERS, None)

# Bridge hook -> (HF module, whether its input or output is the tensor the hook names).
# Every site is after block 0's attention: until then the registers are the same for each
# image, and swapping them between images changes nothing.
REGISTER_SWAP_SITES = {
    "blocks.0.hook_attn_out": ("encoder.layer.0.layer_scale1", "output"),
    "blocks.0.hook_resid_mid": ("encoder.layer.0.norm2", "input"),
    "blocks.0.hook_mlp_out": ("encoder.layer.0.layer_scale2", "output"),
    "blocks.0.hook_resid_post": ("encoder.layer.1", "input"),
    "blocks.1.hook_resid_pre": ("encoder.layer.1", "input"),
}


def _swap_registers(act, hook):
    edited = act.clone()
    edited[:, REGISTERS] = act[:, REGISTERS].flip(0)
    return edited


def _hf_with_swapped_registers(reference, pixel_values, path, side):
    """The same swap from a plain PyTorch hook. It writes in place, so at norm2 it also
    reaches the residual HF adds the MLP output to."""

    def swap(module, args, output=None):
        act = args[0] if side == "input" else output
        act[:, REGISTERS] = act[:, REGISTERS].flip(0)

    module = reference.get_submodule(path)
    register = module.register_forward_pre_hook if side == "input" else module.register_forward_hook
    handle = register(swap)
    try:
        return reference(pixel_values=pixel_values).last_hidden_state
    finally:
        handle.remove()


@pytest.mark.parametrize("reference", ["registers"], indirect=True)
class TestDinov2TinyRegisterInterventions:
    def test_registers_follow_cls_and_enter_block_0_image_independent(self, reference, run):
        _, cache = run
        registers = cache["blocks.0.hook_resid_pre"][:, REGISTERS]
        assert torch.equal(registers, reference.embeddings.register_tokens.expand_as(registers))

    @pytest.mark.parametrize("hook_name", REGISTER_SWAP_SITES)
    def test_swap_between_images_matches_a_pytorch_hook_on_hf(
        self, reference, bridge, pixel_values, run, hook_name
    ):
        clean, _ = run
        with torch.no_grad():
            expected = _hf_with_swapped_registers(
                reference, pixel_values, *REGISTER_SWAP_SITES[hook_name]
            )
            out = bridge.run_with_hooks(pixel_values, fwd_hooks=[(hook_name, _swap_registers)])
        torch.testing.assert_close(out, expected, rtol=0, atol=ATOL)
        # Block 1's attention carries the swap from the registers to the patches.
        assert (out - clean)[:, PATCHES].abs().max() > 100 * ATOL
