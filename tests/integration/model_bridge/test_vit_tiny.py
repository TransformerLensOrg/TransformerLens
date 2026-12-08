"""Tiny from_config ViT and DeiT tests: compatibility mode with its default processing.

The real-checkpoint suite (test_vit_adapter.py) covers forward parity and hooks. These
random-weight models, bare and with a classifier, check that enable_compatibility_mode()
folds and centers without changing the outputs (#2122), with no Hub download.
"""
import copy

import pytest
import torch
from transformers import (
    DeiTConfig,
    DeiTForImageClassification,
    DeiTModel,
    ViTConfig,
    ViTForImageClassification,
    ViTModel,
)

from transformer_lens.model_bridge.sources._bridge_builder import (
    build_bridge_from_module,
)

D_MODEL = 32
BARE = [(ViTConfig, ViTModel), (DeiTConfig, DeiTModel)]
CLASSIFIERS = [
    (ViTConfig, ViTForImageClassification),
    (DeiTConfig, DeiTForImageClassification),
]


def _model_id(param):
    return param[1].__name__


def _compat_pair(config_class, model_class):
    """Fresh tiny model with non-trivial LayerNorm affine and q/v biases (so folding has
    something to move), an unwrapped copy, and a bridge over the original."""
    torch.manual_seed(0)
    cfg = config_class(
        hidden_size=D_MODEL,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        image_size=32,
        patch_size=8,
        num_labels=5,
        attn_implementation="eager",
    )
    cfg.architectures = [model_class.__name__]
    model = model_class(cfg).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "layernorm" in name or name.endswith(("q_proj.bias", "v_proj.bias")):
                param.add_(0.3 * torch.randn_like(param))
    reference = copy.deepcopy(model)
    bridge = build_bridge_from_module(
        model,
        architecture=model_class.__name__,
        hf_config=copy.deepcopy(model.config),
        device="cpu",
        model_name="offline-tiny-vit",
    )
    return bridge, reference


def _processed(request):
    bridge, reference = _compat_pair(*request.param)
    bridge.enable_compatibility_mode(disable_warnings=True)
    return bridge, reference


@pytest.fixture(scope="module")
def pixel_values():
    torch.manual_seed(1)
    return torch.randn(2, 3, 32, 32)


@pytest.fixture(scope="module", params=BARE, ids=_model_id)
def bare(request):
    return _processed(request)


@pytest.fixture(scope="module", params=CLASSIFIERS, ids=_model_id)
def classifier(request):
    return _processed(request)


def _centered(logits):
    return logits - logits.mean(dim=-1, keepdim=True)


def _assert_block_norms_folded(encoder):
    for layer in encoder.layers:
        for norm in (layer.layernorm_before, layer.layernorm_after):
            assert torch.equal(norm.weight, torch.ones(D_MODEL))
            assert torch.equal(norm.bias, torch.zeros(D_MODEL))


class TestViTTinyBareEncoderCompatibilityMode:
    def test_hidden_states_match_hf(self, bare, pixel_values):
        bridge, reference = bare
        with torch.no_grad():
            hidden = bridge(pixel_values)
            expected = reference(pixel_values).last_hidden_state
        assert (hidden - expected).abs().max().item() < 1e-5

    def test_block_norms_folded_and_ln_final_keeps_its_gain(self, bare):
        """The final norm's output is the model's output, so there is nothing to fold into."""
        bridge, reference = bare
        hf = bridge.original_model
        _assert_block_norms_folded(hf)
        assert torch.equal(hf.layernorm.weight, reference.layernorm.weight)
        assert torch.equal(hf.layernorm.bias, reference.layernorm.bias)


class TestViTTinyClassifierCompatibilityMode:
    def test_logits_match_hf_up_to_a_per_row_constant(self, classifier, pixel_values):
        """center_unembed shifts each image's logits by a constant; nothing else moves."""
        bridge, reference = classifier
        with torch.no_grad():
            logits = bridge(pixel_values)
            expected = reference(pixel_values).logits
        assert (_centered(logits) - _centered(expected)).abs().max().item() < 1e-5

    def test_norms_folded_into_their_readers(self, classifier):
        bridge, _ = classifier
        encoder = bridge.original_model.base_model
        _assert_block_norms_folded(encoder)
        assert torch.equal(encoder.layernorm.weight, torch.ones(D_MODEL))
        assert torch.equal(encoder.layernorm.bias, torch.zeros(D_MODEL))

    def test_value_biases_moved_and_writes_centered(self, classifier):
        bridge, _ = classifier
        for layer in bridge.original_model.base_model.layers:
            assert layer.attention.v_proj.bias.abs().max() == 0
            assert layer.attention.o_proj.weight.mean(dim=0).abs().max() < 1e-6
            assert layer.mlp.fc2.weight.mean(dim=0).abs().max() < 1e-6
        assert bridge.original_model.classifier.weight.mean(dim=0).abs().max() < 1e-6


class TestViTTinyNoProcessing:
    @pytest.mark.parametrize("models", BARE + CLASSIFIERS, ids=_model_id)
    def test_output_is_exact(self, models, pixel_values):
        bridge, reference = _compat_pair(*models)
        bridge.enable_compatibility_mode(no_processing=True, disable_warnings=True)
        with torch.no_grad():
            output = bridge(pixel_values)
            hf_output = reference(pixel_values)
        expected = hf_output.logits if hasattr(hf_output, "logits") else hf_output.last_hidden_state
        assert torch.equal(output, expected)
