"""Attention hooks on the CLIP and SigLIP towers of tiny from_config multimodal models."""

import copy
import warnings
from typing import Any, Callable

import pytest
import torch
from transformers import (
    CLIPVisionConfig,
    Gemma3Config,
    Gemma3ForConditionalGeneration,
    Gemma3TextConfig,
    Idefics3Config,
    Idefics3ForConditionalGeneration,
    LlamaConfig,
    LlavaConfig,
    LlavaForConditionalGeneration,
    SiglipVisionConfig,
)

from tests.integration.model_bridge.helpers import patched_hf_softmax
from transformer_lens.model_bridge.sources import build_bridge_from_module

N_LAYERS = 2
# Not the text model's 2 heads, so taking them from the wrong config shows.
N_VISION_HEADS = 4
SCORES = "vision_encoder.encoder_layers.0.attn.hook_attn_scores"
PATTERN = "vision_encoder.encoder_layers.0.attn.hook_pattern"
VISION: dict[str, Any] = dict(
    hidden_size=32,
    intermediate_size=48,
    num_hidden_layers=N_LAYERS,
    num_attention_heads=N_VISION_HEADS,
    image_size=16,
    patch_size=4,
    attention_dropout=0.3,
)
TEXT: dict[str, Any] = dict(
    vocab_size=32,
    hidden_size=16,
    intermediate_size=32,
    num_hidden_layers=1,
    num_attention_heads=2,
    num_key_value_heads=2,
    head_dim=8,
    max_position_embeddings=32,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
)


def _llava(vision_config: Any) -> Any:
    return LlavaForConditionalGeneration(
        LlavaConfig(
            text_config=LlamaConfig(**TEXT), vision_config=vision_config, image_token_index=31
        )
    )


def _gemma3() -> Any:
    return Gemma3ForConditionalGeneration(
        Gemma3Config(
            text_config=Gemma3TextConfig(sliding_window=8, **TEXT).to_dict(),
            vision_config=SiglipVisionConfig(vision_use_head=False, **VISION).to_dict(),
            mm_tokens_per_image=4,
            image_token_index=31,
        )
    )


def _idefics3() -> Any:
    return Idefics3ForConditionalGeneration(
        Idefics3Config(
            text_config=LlamaConfig(**TEXT).to_dict(),
            vision_config=VISION,
            scale_factor=2,
            image_token_id=31,
        )
    )


MODELS: dict[str, Callable[[], Any]] = {
    "llava-clip": lambda: _llava(CLIPVisionConfig(**VISION)),
    "llava-siglip": lambda: _llava(SiglipVisionConfig(vision_use_head=False, **VISION)),
    "gemma3": _gemma3,
    "idefics3": _idefics3,
}
PIXELS = torch.randn(2, 3, 16, 16, generator=torch.Generator().manual_seed(1))


def _bridge(reference: Any) -> Any:
    return build_bridge_from_module(
        copy.deepcopy(reference),
        type(reference).__name__,
        hf_config=copy.deepcopy(reference.config),
        tokenizer=None,
        dtype=reference.dtype,
        device="cpu",
    )


@pytest.fixture(scope="module", params=list(MODELS))
def reference(request):
    torch.manual_seed(0)
    model = MODELS[request.param]()
    model.set_attn_implementation("eager")
    model.config.architectures = [type(model).__name__]
    # HF's initial Q and K are too small to tell the pattern from a uniform one.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight")):
                param.normal_(std=0.3)
    return model.eval()


@pytest.fixture(scope="module")
def bridge(reference):
    return _bridge(reference)


def _tower(model: Any) -> Any:
    """The vision tower of a plain HF model or of the one a bridge wraps."""
    inner = model.model
    return inner.vision_model if hasattr(inner, "vision_model") else inner.vision_tower


def _features(model: Any, **kwargs: Any) -> torch.Tensor:
    dtype = next(model.parameters()).dtype
    with torch.no_grad():
        return _tower(model)(PIXELS.to(dtype), **kwargs).last_hidden_state


def _attend_to_first_patch(pattern: torch.Tensor, hook: Any = None) -> torch.Tensor:
    edited = torch.zeros_like(pattern)
    edited[..., 0] = 1.0
    return edited


def _double(scores: torch.Tensor, hook: Any = None) -> torch.Tensor:
    return scores * 2


# HF softmaxes in float32 whatever the model's dtype, which float64 shows.
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
def test_features_are_exactly_hfs_eager_features(reference, dtype):
    reference = copy.deepcopy(reference).to(dtype)
    features = _features(_bridge(reference).original_model)
    torch.testing.assert_close(features, _features(reference), rtol=0, atol=0)


@pytest.mark.parametrize("attn_implementation", ["eager", "sdpa"])
def test_idefics3_padding_masks_are_applied(attn_implementation):
    """HF passes additive masks to an eager module and boolean ones to an sdpa module."""
    torch.manual_seed(0)
    reference = _idefics3().eval()
    reference.set_attn_implementation(attn_implementation)
    mask = torch.ones(2, 4, 4, dtype=torch.bool)
    mask[1, 2:] = False
    features = _features(_bridge(reference).original_model, patch_attention_mask=mask)
    torch.testing.assert_close(features, _features(reference, patch_attention_mask=mask))


def test_training_mode_applies_hfs_attention_dropout(reference):
    reference = copy.deepcopy(reference)
    wrapped = _bridge(reference).original_model
    without_dropout = _features(reference)
    torch.manual_seed(5)
    features = _features(wrapped.train())
    torch.manual_seed(5)
    expected = _features(reference.train())
    assert not torch.allclose(expected, without_dropout)
    torch.testing.assert_close(features, expected, rtol=0, atol=0)


def test_hooks_hold_hfs_scores_and_pattern(reference, bridge):
    seen = {}

    def record(value: torch.Tensor, hook: Any) -> None:
        seen[hook.name] = value

    attns = [f"vision_encoder.encoder_layers.{i}.attn" for i in range(N_LAYERS)]
    names = [f"{attn}.{hook}" for attn in attns for hook in ("hook_attn_scores", "hook_pattern")]
    with bridge.hooks(fwd_hooks=[(name, record) for name in names]):
        _features(bridge.original_model)
    with patched_hf_softmax() as hf_scores:
        _features(reference)
    assert len(hf_scores) == N_LAYERS
    for attn, scores in zip(attns, hf_scores):
        assert scores.shape[1] == N_VISION_HEADS
        assert torch.equal(seen[f"{attn}.hook_attn_scores"], scores)
        assert torch.equal(seen[f"{attn}.hook_pattern"], scores.softmax(-1))


@pytest.mark.parametrize(
    "hook_name, edit, hf_edit",
    [
        (PATTERN, _attend_to_first_patch, {"edit_pattern": _attend_to_first_patch}),
        (SCORES, _double, {"edit_scores": _double}),
    ],
    ids=["pattern", "scores"],
)
def test_edit_matches_the_same_edit_on_hf(reference, bridge, hook_name, edit, hf_edit):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with bridge.hooks(fwd_hooks=[(hook_name, edit)]):
            edited = _features(bridge.original_model)
    assert not [w for w in caught if "edit is discarded" in str(w.message)]
    assert (edited - _features(reference)).abs().max() > 1e-2
    with patched_hf_softmax(**hf_edit):
        expected = _features(reference)
    torch.testing.assert_close(edited, expected, rtol=0, atol=0)


def test_an_edit_reaches_the_language_models_logits():
    torch.manual_seed(0)
    bridge = _bridge(MODELS["llava-clip"]().eval())
    # 16 patches fill the 16 image tokens.
    tokens = torch.tensor([[1] + [31] * 16 + [7, 8]])
    with torch.no_grad():
        clean = bridge(tokens, pixel_values=PIXELS[:1])
        edited = bridge.run_with_hooks(
            tokens, pixel_values=PIXELS[:1], fwd_hooks=[(PATTERN, _attend_to_first_patch)]
        )
    assert (edited - clean)[:, -1].abs().max() > 0


def test_backward_hooks_see_the_gradient(bridge):
    grads = {}

    def record(grad: torch.Tensor, hook: Any) -> None:
        grads[hook.name] = grad

    with bridge.hooks(bwd_hooks=[(SCORES, record), (PATTERN, record)]):
        features = _tower(bridge.original_model)(PIXELS).last_hidden_state
        features.square().sum().backward()
    bridge.zero_grad()
    assert sorted(grads) == [SCORES, PATTERN]
    assert all(grad.abs().max() > 0 for grad in grads.values())
