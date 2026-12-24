"""Attention hooks on a tiny from_config AST audio classifier, checked against HF."""

import copy
import warnings
from typing import Any

import pytest
import torch
from transformers import ASTConfig, ASTForAudioClassification

from tests.integration.model_bridge.helpers import patched_hf_softmax
from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.model_bridge.sources import build_bridge_from_module

N_LAYERS = 2
SCORES = "blocks.0.attn.hook_attn_scores"
PATTERN = "blocks.0.attn.hook_pattern"
SPECTROGRAM = torch.randn(2, 32, 16, generator=torch.Generator().manual_seed(1))


def _bridge(reference: Any) -> Any:
    return build_bridge_from_module(
        copy.deepcopy(reference),
        type(reference).__name__,
        hf_config=copy.deepcopy(reference.config),
        tokenizer=None,
        dtype=reference.dtype,
        device="cpu",
    )


@pytest.fixture(scope="module")
def reference():
    torch.manual_seed(0)
    config = ASTConfig(
        hidden_size=32,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=4,
        intermediate_size=48,
        attention_probs_dropout_prob=0.3,
        patch_size=8,
        frequency_stride=8,
        time_stride=8,
        max_length=32,
        num_mel_bins=16,
        num_labels=3,
        attn_implementation="eager",
        architectures=["ASTForAudioClassification"],
    )
    model = ASTForAudioClassification(config)
    # HF's initial Q and K are too small to tell the pattern from a uniform one.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight")):
                param.normal_(std=0.3)
    return model.eval()


@pytest.fixture(scope="module")
def bridge(reference):
    return _bridge(reference)


def _logits(model: Any) -> torch.Tensor:
    """HF's logits, from a plain HF model or the one a bridge wraps."""
    with torch.no_grad():
        return model(SPECTROGRAM.to(next(model.parameters()).dtype)).logits


def _attend_to_first_token(pattern: torch.Tensor, hook: Any = None) -> torch.Tensor:
    edited = torch.zeros_like(pattern)
    edited[..., 0] = 1.0
    return edited


def _double(scores: torch.Tensor, hook: Any = None) -> torch.Tensor:
    return scores * 2


# HF softmaxes in float32 whatever the model's dtype, which float64 shows.
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
def test_output_matches_hfs_eager_output(reference, dtype):
    reference = copy.deepcopy(reference).to(dtype)
    output = _logits(_bridge(reference).original_model)
    torch.testing.assert_close(output, _logits(reference))


@pytest.mark.parametrize("attn_implementation", ["eager", "sdpa"])
def test_padding_masks_are_applied(reference, attn_implementation):
    """HF passes additive masks to an eager module and boolean ones to an sdpa module."""
    reference = copy.deepcopy(reference)
    reference.set_attn_implementation(attn_implementation)
    encoder = reference.audio_spectrogram_transformer
    wrapped = _bridge(reference).original_model.audio_spectrogram_transformer
    with torch.no_grad():
        unmasked = encoder(SPECTROGRAM).last_hidden_state
        mask = torch.ones(unmasked.shape[:2], dtype=torch.long)
        mask[:, -3:] = 0
        expected = encoder(SPECTROGRAM, attention_mask=mask).last_hidden_state
        output = wrapped(SPECTROGRAM, attention_mask=mask).last_hidden_state
    assert (expected - unmasked).abs().max() > 1e-2
    torch.testing.assert_close(output, expected)


def test_training_mode_applies_hfs_attention_dropout(reference):
    reference = copy.deepcopy(reference)
    wrapped = _bridge(reference).original_model
    without_dropout = _logits(reference)
    torch.manual_seed(5)
    output = _logits(wrapped.train())
    torch.manual_seed(5)
    expected = _logits(reference.train())
    assert not torch.allclose(expected, without_dropout)
    torch.testing.assert_close(output, expected)


def test_hf_still_collects_the_attentions(reference, monkeypatch):
    """HF records output_attentions with a forward hook on the module the bridge wraps."""
    monkeypatch.setattr(
        "transformers.AutoFeatureExtractor.from_pretrained", lambda *args, **kwargs: None
    )
    bridge = TransformerBridge.boot_transformers(
        "offline-tiny-ast", hf_model=copy.deepcopy(reference), device="cpu"
    )
    with torch.no_grad():
        expected = copy.deepcopy(reference)(SPECTROGRAM, output_attentions=True).attentions
        actual = bridge.original_model(SPECTROGRAM, output_attentions=True).attentions
    assert len(expected) == len(actual) == N_LAYERS
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want)


def test_hooks_hold_hfs_scores_and_pattern(reference, bridge):
    with torch.no_grad():
        _, cache = bridge.run_with_cache(SPECTROGRAM)
    with patched_hf_softmax() as hf_scores:
        _logits(reference)
    assert len(hf_scores) == N_LAYERS
    for i, scores in enumerate(hf_scores):
        torch.testing.assert_close(cache[f"blocks.{i}.attn.hook_attn_scores"], scores)
        torch.testing.assert_close(cache[f"blocks.{i}.attn.hook_pattern"], scores.softmax(-1))


@pytest.mark.parametrize(
    "hook_name, edit, hf_edit",
    [
        (PATTERN, _attend_to_first_token, {"edit_pattern": _attend_to_first_token}),
        (SCORES, _double, {"edit_scores": _double}),
    ],
    ids=["pattern", "scores"],
)
def test_edit_matches_the_same_edit_on_hf(reference, bridge, hook_name, edit, hf_edit):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with bridge.hooks(fwd_hooks=[(hook_name, edit)]):
            edited = _logits(bridge.original_model)
    assert not [w for w in caught if "edit is discarded" in str(w.message)]
    assert (edited - _logits(reference)).abs().max() > 1e-3
    with patched_hf_softmax(**hf_edit):
        expected = _logits(reference)
    torch.testing.assert_close(edited, expected)


def test_backward_hooks_see_the_gradient(bridge):
    grads = {}

    def record(grad: torch.Tensor, hook: Any) -> None:
        grads[hook.name] = grad

    with bridge.hooks(bwd_hooks=[(SCORES, record), (PATTERN, record)]):
        bridge.original_model(SPECTROGRAM).logits.square().sum().backward()
    bridge.zero_grad()
    assert sorted(grads) == [SCORES, PATTERN]
    assert all(grad.abs().max() > 0 for grad in grads.values())
