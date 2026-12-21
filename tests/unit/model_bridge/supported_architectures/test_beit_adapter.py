"""Unit tests for BeitArchitectureAdapter: component mapping and the layer-scale fold."""

import pytest
import torch
from transformers import BeitConfig, BeitForImageClassification

from transformer_lens.config.transformer_bridge_config import TransformerBridgeConfig
from transformer_lens.model_bridge.supported_architectures.beit import (
    BeitArchitectureAdapter,
)


def _make_cfg() -> TransformerBridgeConfig:
    return TransformerBridgeConfig(
        d_model=32,
        d_head=8,
        n_layers=2,
        n_ctx=17,
        n_heads=4,
        d_vocab=3,
        d_mlp=48,
        architecture="BeitForImageClassification",
    )


def _hf_model(**overrides) -> BeitForImageClassification:
    kwargs = dict(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=48,
        image_size=32,
        patch_size=8,
        num_labels=3,
        layer_scale_init_value=0.1,
    )
    config = BeitConfig(**{**kwargs, **overrides})
    torch.manual_seed(0)
    model = BeitForImageClassification(config).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(("lambda_1", "lambda_2", "bias")):
                param.uniform_(-0.5, 0.5)
    return model


@pytest.fixture
def adapter() -> BeitArchitectureAdapter:
    return BeitArchitectureAdapter(_make_cfg())


class TestBeitComponentMapping:
    def test_maps_the_beit_prefix_and_classifier(self, adapter: BeitArchitectureAdapter) -> None:
        mapping = adapter.component_mapping
        assert mapping["embed"].name == "beit.embeddings"
        assert mapping["blocks"].name == "beit.layers"
        assert mapping["unembed"].name == "classifier"


class TestBeitMeanPooling:
    def test_ln_final_is_the_pooler_norm_with_mean_pooling(
        self, adapter: BeitArchitectureAdapter
    ) -> None:
        adapter.prepare_model(_hf_model(use_mean_pooling=True))
        assert adapter.component_mapping["ln_final"].name == "beit.pooler.layernorm"

    def test_ln_final_is_the_encoder_norm_without_mean_pooling(
        self, adapter: BeitArchitectureAdapter
    ) -> None:
        adapter.prepare_model(_hf_model(use_mean_pooling=False))
        assert adapter.component_mapping["ln_final"].name == "beit.layernorm"


class TestBeitRelativePositionBias:
    @pytest.mark.parametrize(
        "overrides, layer_bias, shared_bias",
        [
            (dict(use_relative_position_bias=True), True, False),
            (dict(use_shared_relative_position_bias=True), False, True),
            (dict(use_absolute_position_embeddings=True), False, False),
        ],
        ids=["relative_bias", "shared_relative_bias", "absolute_positions"],
    )
    def test_prepare_model_maps_the_bias_modules_the_model_has(
        self, adapter: BeitArchitectureAdapter, overrides: dict, layer_bias: bool, shared_bias: bool
    ) -> None:
        adapter.prepare_model(_hf_model(**overrides))
        mapping = adapter.component_mapping
        block_submodules = mapping["blocks"].submodules
        assert ("rel_pos_bias" in block_submodules) == layer_bias
        assert ("rel_pos_bias" in mapping) == shared_bias
        if layer_bias:
            assert block_submodules["rel_pos_bias"].name == "relative_position_bias"
        if shared_bias:
            assert mapping["rel_pos_bias"].name == "beit.shared_position_bias"


class TestBeitResidualLayout:
    @pytest.mark.parametrize("use_mean_pooling", [True, False], ids=["mean", "cls"])
    def test_ln_final_feeds_the_classifier_with_either_pooling(
        self, adapter: BeitArchitectureAdapter, use_mean_pooling: bool
    ) -> None:
        # The pooled norm's output goes straight into the classifier, so it folds there.
        adapter.prepare_model(_hf_model(use_mean_pooling=use_mean_pooling))
        layout = adapter.residual_layout()
        assert layout.norm_readers["ln_final"] == ["unembed"]
        assert len(layout.norm_readers) == 2 * 2 + 1
        assert layout.refactor_attention


class TestBeitLayerScaleFold:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_prepare_model_folds_layer_scale_into_output_rows(
        self, adapter: BeitArchitectureAdapter, dtype: torch.dtype
    ) -> None:
        model = _hf_model().to(dtype)
        layer = model.beit.layers[0]
        lambda_1, lambda_2 = layer.lambda_1.detach().clone(), layer.lambda_2.detach().clone()
        o_proj = layer.attention.o_proj
        fc2 = layer.mlp.fc2
        expected = [
            o_proj.weight.detach() * lambda_1[:, None],
            o_proj.bias.detach() * lambda_1,
            fc2.weight.detach() * lambda_2[:, None],
            fc2.bias.detach() * lambda_2,
        ]
        adapter.prepare_model(model)
        for actual, want in zip((o_proj.weight, o_proj.bias, fc2.weight, fc2.bias), expected):
            torch.testing.assert_close(actual.detach(), want, rtol=0, atol=0)
        torch.testing.assert_close(layer.lambda_1.detach(), torch.ones_like(lambda_1))
        torch.testing.assert_close(layer.lambda_2.detach(), torch.ones_like(lambda_2))

    def test_prepare_model_twice_folds_once(self, adapter: BeitArchitectureAdapter) -> None:
        model = _hf_model()
        adapter.prepare_model(model)
        folded = {name: param.detach().clone() for name, param in model.named_parameters()}
        adapter.prepare_model(model)
        for name, param in model.named_parameters():
            torch.testing.assert_close(param.detach(), folded[name], rtol=0, atol=0)

    def test_prepare_model_leaves_a_model_without_layer_scale_untouched(
        self, adapter: BeitArchitectureAdapter
    ) -> None:
        model = _hf_model(layer_scale_init_value=0.0)
        before = {name: param.detach().clone() for name, param in model.named_parameters()}
        adapter.prepare_model(model)
        for name, param in model.named_parameters():
            torch.testing.assert_close(param.detach(), before[name], rtol=0, atol=0)
