"""Real-weight BEiT tests: a BEiT classifier (relative position bias) and a DiT one (absolute positions).

Not in the CI cache allowlist, so marked slow; test_beit_tiny.py covers the same surfaces in CI.
"""

import pytest
import torch
import torch.nn.functional as F
from transformers import BeitForImageClassification

from transformer_lens.model_bridge.bridge import TransformerBridge

pytestmark = pytest.mark.slow

ATOL = 1e-4
CHECKPOINTS = ["microsoft/beit-base-patch16-224", "microsoft/dit-base-finetuned-rvlcdip"]


@pytest.fixture(scope="module", params=CHECKPOINTS)
def checkpoint(request):
    return request.param


@pytest.fixture(scope="module")
def models(checkpoint):
    hf_model = BeitForImageClassification.from_pretrained(
        checkpoint, attn_implementation="eager", dtype=torch.float32
    ).eval()
    bridge = TransformerBridge.boot_transformers(checkpoint, device="cpu", dtype=torch.float32)
    return hf_model, bridge


@pytest.fixture(scope="module")
def bridge64(checkpoint):
    return TransformerBridge.boot_transformers(checkpoint, device="cpu", dtype=torch.float64)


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
    def test_sublayer_writes_are_the_layer_scaled_outputs(self, models, bridge64, pixel_values):
        # In float32 the fold changes the rounding of the 768- and 3072-term projection sums,
        # whose outputs reach about 1.8e3 on DiT, so the writes are compared in float64, where
        # that rounding is far below the bound. The expected writes use the unfolded float32 HF
        # weights, upcast one layer at a time, on the bridge's own projection inputs, so only
        # the fold's rounding remains.
        hf_model, _ = models
        hooks = ("attn.hook_z", "hook_attn_out", "mlp.out.hook_in", "hook_mlp_out")
        with torch.no_grad():
            _, cache = bridge64.run_with_cache(
                pixel_values.double(), names_filter=lambda name: name.endswith(hooks)
            )
            assert cache["blocks.0.hook_attn_out"].dtype == torch.float64
            for i, layer in enumerate(hf_model.beit.layers):
                o_proj, fc2 = layer.attention.o_proj, layer.mlp.fc2
                z = cache[f"blocks.{i}.attn.hook_z"].flatten(-2)
                attn_write = layer.lambda_1.double() * F.linear(
                    z, o_proj.weight.double(), o_proj.bias.double()
                )
                torch.testing.assert_close(
                    cache[f"blocks.{i}.hook_attn_out"], attn_write, rtol=0, atol=1e-9
                )
                mlp_in = cache[f"blocks.{i}.mlp.out.hook_in"]
                mlp_write = layer.lambda_2.double() * F.linear(
                    mlp_in, fc2.weight.double(), fc2.bias.double()
                )
                torch.testing.assert_close(
                    cache[f"blocks.{i}.hook_mlp_out"], mlp_write, rtol=0, atol=1e-9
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


class TestBeitRelativePositionBias:
    def test_each_layer_caches_the_bias_it_adds(self, models, pixel_values):
        hf_model, bridge = models
        layers = hf_model.beit.layers
        # DiT has absolute positions: no bias, so no bias hook.
        has_bias = layers[0].relative_position_bias is not None
        names = {f"blocks.{i}.rel_pos_bias.hook_out" for i in range(len(layers)) if has_bias}
        with torch.no_grad():
            _, cache = bridge.run_with_cache(
                pixel_values, names_filter=lambda name: "rel_pos_bias" in name
            )
            assert set(cache.keys()) == names
            for i, layer in enumerate(layers if has_bias else []):
                bias = cache[f"blocks.{i}.rel_pos_bias.hook_out"]
                assert bias.shape == (1, 12, 197, 197)
                # 224 / 16 = 14 patches a side.
                expected = layer.relative_position_bias((14, 14), dim_size=197)
                torch.testing.assert_close(bias, expected)
