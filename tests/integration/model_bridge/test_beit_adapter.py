"""Real-weight BEiT tests: a BEiT classifier (relative position bias) and a DiT one (absolute positions).

Not in the CI cache allowlist, so marked slow; test_beit_tiny.py covers the same surfaces in CI.
"""

import pytest
import torch
from transformers import BeitForImageClassification

from transformer_lens.model_bridge.bridge import TransformerBridge

pytestmark = pytest.mark.slow

ATOL = 1e-4
# The fold changes float32 rounding in the 768- and 3072-term projection sums, whose
# outputs reach about 1.8e3 on DiT: 3.4e-4 at most measured, about 1e-12 in float64.
WRITE_ATOL = 1e-3
CHECKPOINTS = ["microsoft/beit-base-patch16-224", "microsoft/dit-base-finetuned-rvlcdip"]


@pytest.fixture(scope="module", params=CHECKPOINTS)
def models(request):
    hf_model = BeitForImageClassification.from_pretrained(
        request.param, attn_implementation="eager", dtype=torch.float32
    ).eval()
    bridge = TransformerBridge.boot_transformers(request.param, device="cpu", dtype=torch.float32)
    return hf_model, bridge


@pytest.fixture(scope="module")
def pixel_values():
    return torch.randn(2, 3, 224, 224, generator=torch.Generator().manual_seed(0))


class TestBeitForwardEquivalence:
    def test_logits_match_hf(self, models, pixel_values):
        hf_model, bridge = models
        with torch.no_grad():
            expected = hf_model(pixel_values=pixel_values).logits
            torch.testing.assert_close(bridge(pixel_values), expected, rtol=0, atol=ATOL)


class TestBeitLayerScale:
    def test_sublayer_writes_are_the_layer_scaled_outputs(self, models, pixel_values):
        # Same inputs as the bridge's own projections, so only the fold's rounding remains.
        hf_model, bridge = models
        with torch.no_grad():
            _, cache = bridge.run_with_cache(pixel_values)
            for i, layer in enumerate(hf_model.beit.layers):
                z = cache[f"blocks.{i}.attn.hook_z"].flatten(-2)
                attn_write = layer.lambda_1 * layer.attention.o_proj(z)
                torch.testing.assert_close(
                    cache[f"blocks.{i}.hook_attn_out"], attn_write, rtol=0, atol=WRITE_ATOL
                )
                mlp_write = layer.lambda_2 * layer.mlp.fc2(cache[f"blocks.{i}.mlp.out.hook_in"])
                torch.testing.assert_close(
                    cache[f"blocks.{i}.hook_mlp_out"], mlp_write, rtol=0, atol=WRITE_ATOL
                )

    def test_residual_stream_is_the_sum_of_hooked_writes(self, models, pixel_values):
        _, bridge = models
        with torch.no_grad():
            _, cache = bridge.run_with_cache(pixel_values)
        for i in range(bridge.cfg.n_layers):
            resid_mid = cache[f"blocks.{i}.hook_resid_pre"] + cache[f"blocks.{i}.hook_attn_out"]
            torch.testing.assert_close(cache[f"blocks.{i}.hook_resid_mid"], resid_mid)
            resid_post = resid_mid + cache[f"blocks.{i}.hook_mlp_out"]
            torch.testing.assert_close(cache[f"blocks.{i}.hook_resid_post"], resid_post)

    def test_layer_scale_is_folded_into_the_wrapped_weights(self, models):
        hf_model, bridge = models
        hf_layer = hf_model.beit.layers[0]
        expected = hf_layer.attention.o_proj.weight * hf_layer.lambda_1[:, None]
        torch.testing.assert_close(bridge.blocks[0].attn.o.original_component.weight, expected)
        expected = hf_layer.mlp.fc2.weight * hf_layer.lambda_2[:, None]
        torch.testing.assert_close(bridge.blocks[0].mlp.out.original_component.weight, expected)
        folded_scale = bridge.original_model.beit.layers[0].lambda_1.detach()
        torch.testing.assert_close(folded_scale, torch.ones_like(folded_scale))
