"""Real-weight SigLIP parity: a classifier, and Google's tower loaded as SiglipVisionModel."""

import pytest
import torch
from transformers import AutoModelForImageClassification, SiglipVisionModel

from transformer_lens.model_bridge import TransformerBridge

pytestmark = pytest.mark.slow

CLASSIFIER = "prithivMLmods/Gender-Classifier-Mini"
# Google ships the tower inside a two-tower SiglipModel checkpoint, so it comes in as hf_model.
TOWER = "google/siglip-base-patch16-224"
SIZES = {
    "native": ((224, 224), {}),
    "interpolated": ((256, 320), {"interpolate_pos_encoding": True}),
}


@pytest.fixture(scope="module")
def classifier():
    reference = AutoModelForImageClassification.from_pretrained(
        CLASSIFIER, attn_implementation="eager"
    )
    bridge = TransformerBridge.boot_transformers(CLASSIFIER, device="cpu", dtype=torch.float32)
    return reference.eval(), bridge


@pytest.fixture(scope="module")
def tower():
    reference = SiglipVisionModel.from_pretrained(TOWER, attn_implementation="eager")
    bridge = TransformerBridge.boot_transformers(
        TOWER, hf_model=SiglipVisionModel.from_pretrained(TOWER), device="cpu", dtype=torch.float32
    )
    return reference.eval(), bridge


def _pixels(size: str) -> tuple[torch.Tensor, dict]:
    (height, width), kwargs = SIZES[size]
    return torch.randn(2, 3, height, width, generator=torch.Generator().manual_seed(0)), kwargs


class TestSiglipBridgeCreation:
    def test_tower_routes_from_its_model_type(self, tower):
        reference, bridge = tower
        assert reference.config.architectures is None
        assert bridge.cfg.architecture == "SiglipVisionModel"

    @pytest.mark.parametrize("model", ["classifier", "tower"])
    def test_config_describes_the_vision_tower(self, model, request):
        _, bridge = request.getfixturevalue(model)
        cfg = bridge.cfg
        assert (cfg.d_model, cfg.n_heads, cfg.n_layers, cfg.d_mlp, cfg.n_ctx) == (
            768,
            12,
            12,
            3072,
            196,
        )


class TestSiglipForwardEquivalence:
    @pytest.mark.parametrize("size", SIZES)
    def test_classifier_matches_hf(self, classifier, size):
        reference, bridge = classifier
        pixel_values, kwargs = _pixels(size)
        with torch.no_grad():
            logits, cache = bridge.run_with_cache(pixel_values, **kwargs)
            expected = reference(pixel_values=pixel_values, **kwargs).logits
        torch.testing.assert_close(logits, expected)
        torch.testing.assert_close(cache["unembed.hook_in"], cache["ln_final.hook_out"].mean(dim=1))

    @pytest.mark.parametrize("size", SIZES)
    def test_tower_matches_hf(self, tower, size):
        reference, bridge = tower
        pixel_values, kwargs = _pixels(size)
        with torch.no_grad():
            out, cache = bridge.run_with_cache(pixel_values, **kwargs)
            expected = reference(pixel_values=pixel_values, **kwargs)
        torch.testing.assert_close(out, expected.last_hidden_state)
        torch.testing.assert_close(cache["pooler.hook_out"], expected.pooler_output)
