"""Attention hooks on tiny from_config ViT, DeiT and SigLIP encoders.

An edit to the pattern or the scores is checked against HF: with every query reading the
same mix of values, what the edit should do is feed that mix to HF's output projection.
"""

import copy
import warnings
from typing import Any, Callable

import pytest
import torch
from transformers import (
    AutoModel,
    DeiTConfig,
    Dinov2Config,
    PreTrainedConfig,
    SiglipVisionConfig,
    ViTConfig,
)

from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.model_bridge.sources import build_bridge_from_module

N_LAYERS = 2
N_HEADS = 4
SCORES = "blocks.0.attn.hook_attn_scores"
PATTERN = "blocks.0.attn.hook_pattern"
SHAPE: dict[str, Any] = dict(
    hidden_size=32,
    num_hidden_layers=N_LAYERS,
    num_attention_heads=N_HEADS,
    intermediate_size=48,
    image_size=28,
    patch_size=7,
)
CONFIGS: dict[str, Callable[[], PreTrainedConfig]] = {
    "ViTModel": lambda: ViTConfig(attention_probs_dropout_prob=0.3, **SHAPE),
    "DeiTModel": lambda: DeiTConfig(attention_probs_dropout_prob=0.3, **SHAPE),
    "SiglipVisionModel": lambda: SiglipVisionConfig(attention_dropout=0.3, **SHAPE),
}


def _assert_output_is_exactly_hfs(reference: Any, pixel_values: torch.Tensor) -> None:
    with torch.no_grad():
        output = _bridge(reference)(pixel_values)
        expected = reference(pixel_values).last_hidden_state
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


def _bridge(reference: Any) -> Any:
    return build_bridge_from_module(
        copy.deepcopy(reference),
        type(reference).__name__,
        hf_config=copy.deepcopy(reference.config),
        tokenizer=None,
        dtype=reference.dtype,
        device="cpu",
    )


@pytest.fixture(scope="module", params=list(CONFIGS))
def reference(request):
    torch.manual_seed(0)
    model = AutoModel.from_config(CONFIGS[request.param](), attn_implementation="eager")
    model.config.architectures = [request.param]
    # HF's initial Q and K are too small to tell the pattern from a uniform one.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight")):
                param.normal_(std=0.3)
    return model.eval()


@pytest.fixture(scope="module")
def bridge(reference):
    return _bridge(reference)


@pytest.fixture(scope="module")
def pixel_values():
    return torch.randn(2, 3, 28, 28, generator=torch.Generator().manual_seed(1))


@pytest.fixture(scope="module")
def cache(bridge, pixel_values):
    with torch.no_grad():
        return bridge.run_with_cache(pixel_values)[1]


def _hf_attention(model: Any, layer: int) -> Any:
    """The HF attention module of one layer, and its output projection."""
    if hasattr(model, "encoder"):
        attention = model.encoder.layers[layer].self_attn
        return attention, attention.out_proj
    attention = model.layers[layer].attention
    return attention, attention.o_proj


def _hf_with_mixed_values(
    model: Any, pixel_values: torch.Tensor, mix: Callable[[torch.Tensor], torch.Tensor]
) -> torch.Tensor:
    """HF's output when every query of layer 0 reads ``mix`` of the values."""
    attention, out_proj = _hf_attention(model, 0)
    values = []
    handles = [
        attention.v_proj.register_forward_hook(lambda _m, _args, out: values.append(out)),
        out_proj.register_forward_pre_hook(
            lambda _m, args: (mix(values[-1]).expand_as(args[0]).contiguous(),)
        ),
    ]
    try:
        with torch.no_grad():
            return model(pixel_values).last_hidden_state
    finally:
        for handle in handles:
            handle.remove()


def _attend_to_first_token(pattern: torch.Tensor, hook: Any) -> torch.Tensor:
    edited = torch.zeros_like(pattern)
    edited[..., 0] = 1.0
    return edited


def _zero(scores: torch.Tensor, hook: Any) -> torch.Tensor:
    return torch.zeros_like(scores)


class TestVisionAttentionForwardEquivalence:
    # HF softmaxes in float32 whatever the model's dtype, which float64 shows.
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
    def test_output_is_exactly_hfs_eager_output(self, reference, pixel_values, dtype):
        _assert_output_is_exactly_hfs(copy.deepcopy(reference).to(dtype), pixel_values.to(dtype))

    @pytest.mark.parametrize("attn_implementation", ["eager", "sdpa"])
    def test_padding_masks_are_applied(self, reference, pixel_values, attn_implementation):
        """HF passes additive masks to an eager module and boolean ones to an sdpa module."""
        if isinstance(reference.config, SiglipVisionConfig):
            pytest.skip("HF's SigLIP vision model takes no 2D attention mask")
        reference = copy.deepcopy(reference)
        reference.set_attn_implementation(attn_implementation)
        with torch.no_grad():
            unmasked = reference(pixel_values).last_hidden_state
            mask = torch.ones(unmasked.shape[:2], dtype=torch.long)
            mask[:, -3:] = 0
            expected = reference(pixel_values, attention_mask=mask).last_hidden_state
            output = _bridge(reference)(pixel_values, attention_mask=mask)
        assert (expected - unmasked).abs().max() > 1e-2
        torch.testing.assert_close(output, expected)

    @pytest.mark.parametrize(
        "attn_implementation, visible, hidden",
        [
            ("eager", 0.0, torch.finfo(torch.float32).min),
            ("sdpa", True, False),
            ("sdpa", 0.0, -torch.inf),
        ],
        ids=["eager", "sdpa-boolean", "sdpa-additive"],
    )
    def test_fully_masked_queries_match_hf(
        self, reference, pixel_values, attn_implementation, visible, hidden
    ):
        """For a query that may see no key, HF's eager attention averages the values; sdpa gives 0."""
        reference = copy.deepcopy(reference)
        reference.set_attn_implementation(attn_implementation)
        with torch.no_grad():
            n_tokens = reference(pixel_values).last_hidden_state.shape[1]
            mask = torch.full((2, 1, n_tokens, n_tokens), visible)
            mask[0] = hidden
            expected = reference(pixel_values, attention_mask=mask).last_hidden_state
            output, cache = _bridge(reference).run_with_cache(pixel_values, attention_mask=mask)
        torch.testing.assert_close(output, expected)
        masked, valid = cache[PATTERN].sum(dim=-1)
        torch.testing.assert_close(valid, torch.ones_like(valid))
        torch.testing.assert_close(masked, torch.full_like(masked, attn_implementation == "eager"))

    def test_dinov2_softmaxes_in_the_models_dtype(self, pixel_values):
        torch.manual_seed(0)
        config = Dinov2Config(**{k: v for k, v in SHAPE.items() if k != "intermediate_size"})
        reference = AutoModel.from_config(config, attn_implementation="eager").eval().double()
        _assert_output_is_exactly_hfs(reference, pixel_values.double())

    def test_training_mode_applies_hfs_attention_dropout(self, reference, pixel_values):
        reference = copy.deepcopy(reference)
        bridge = _bridge(reference)
        with torch.no_grad():
            without_dropout = reference(pixel_values).last_hidden_state
            torch.manual_seed(5)
            output = bridge.train()(pixel_values)
            torch.manual_seed(5)
            expected = reference.train()(pixel_values).last_hidden_state
        assert not torch.allclose(expected, without_dropout)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)


class TestVisionAttentionHFDelegation:
    def test_hf_still_collects_the_attentions(self, reference, pixel_values):
        """HF records output_attentions with a forward hook on the module the bridge wraps."""
        bridge = TransformerBridge.boot_transformers(
            "offline-tiny-vision", hf_model=copy.deepcopy(reference), device="cpu"
        )
        with torch.no_grad():
            expected = reference(pixel_values, output_attentions=True).attentions
            actual = bridge.original_model(pixel_values, output_attentions=True).attentions
        assert len(expected) == N_LAYERS
        assert len(actual) == N_LAYERS
        for got, want in zip(actual, expected):
            torch.testing.assert_close(got, want)


class TestVisionAttentionHooks:
    def test_hook_pattern_matches_hf_attentions(self, reference, pixel_values, cache):
        with torch.no_grad():
            attentions = reference(pixel_values, output_attentions=True).attentions
        assert len(attentions) == N_LAYERS
        for i, attention in enumerate(attentions):
            torch.testing.assert_close(cache[f"blocks.{i}.attn.hook_pattern"], attention)

    def test_hook_attn_scores_hold_the_pre_softmax_scores(self, bridge, cache):
        for i in range(N_LAYERS):
            q, k = cache[f"blocks.{i}.attn.hook_q"], cache[f"blocks.{i}.attn.hook_k"]
            scores = torch.einsum("bqhd,bkhd->bhqk", q, k) * bridge.cfg.d_head**-0.5
            torch.testing.assert_close(cache[f"blocks.{i}.attn.hook_attn_scores"], scores)

    @pytest.mark.parametrize(
        "hook_name, edit, mix",
        [
            (PATTERN, _attend_to_first_token, lambda v: v[:, :1]),
            # Zero scores softmax to a uniform pattern, which averages the values.
            (SCORES, _zero, lambda v: v.mean(dim=1, keepdim=True)),
        ],
        ids=["pattern", "scores"],
    )
    def test_edit_matches_the_same_edit_on_hf(
        self, reference, bridge, pixel_values, hook_name, edit, mix
    ):
        with torch.no_grad(), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            clean = bridge(pixel_values)
            edited = bridge.run_with_hooks(pixel_values, fwd_hooks=[(hook_name, edit)])
        assert not [w for w in caught if "edit is discarded" in str(w.message)]
        assert (edited - clean).abs().max() > 1e-2
        torch.testing.assert_close(edited, _hf_with_mixed_values(reference, pixel_values, mix))

    def test_backward_hooks_see_the_gradient(self, bridge, pixel_values):
        grads = {}

        def record(grad: torch.Tensor, hook: Any) -> None:
            grads[hook.name] = grad

        output = bridge.run_with_hooks(
            pixel_values.clone().requires_grad_(True),
            bwd_hooks=[(SCORES, record), (PATTERN, record)],
        )
        output.square().sum().backward()
        assert sorted(grads) == [SCORES, PATTERN]
        assert all(grad.abs().max() > 0 for grad in grads.values())
