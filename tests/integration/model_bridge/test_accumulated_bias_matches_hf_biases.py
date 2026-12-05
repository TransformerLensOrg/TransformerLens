"""accumulated_bias against the output biases read straight from the Hugging Face modules.

The decomposition sum checks cannot see a missing variant bias: the ``bias`` row and the
mixer-bias subtraction share one lookup, so they cancel either way.
"""

import pytest
import torch

from tests.integration.model_bridge.test_ssm_hybrid_resid_decomposition import (
    _falcon_h1,
    _lfm2,
    _mamba2_bias,
)


def _hf_bias_terms(bridge) -> list[list[tuple[str, float]]]:
    """Per layer, the HF bias parameters that reach the residual stream and HF's multiplier."""
    c = bridge.original_model.config
    arch = type(bridge.original_model).__name__
    terms: list[list[tuple[str, float]]] = []
    for l in range(bridge.cfg.n_layers):
        if arch == "FalconH1ForCausalLM":
            # The parallel Mamba's out_proj bias is carried in its own {l}_mamba_out row.
            terms.append(
                [
                    (f"model.layers.{l}.self_attn.o_proj.bias", c.attention_out_multiplier),
                    (f"model.layers.{l}.feed_forward.down_proj.bias", c.mlp_multipliers[1]),
                ]
            )
        elif arch == "Lfm2ForCausalLM":
            mixer = "conv.out_proj" if c.layer_types[l] == "conv" else "self_attn.out_proj"
            terms.append(
                [
                    (f"model.layers.{l}.{mixer}.bias", 1.0),
                    (f"model.layers.{l}.feed_forward.w2.bias", 1.0),
                ]
            )
        elif arch == "Mamba2ForCausalLM":
            terms.append([(f"backbone.layers.{l}.mixer.out_proj.bias", 1.0)])
        else:
            raise AssertionError(f"no reference for {arch}")
    return terms


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(_falcon_h1, id="falcon_h1-attn-and-mlp"),
        pytest.param(_lfm2, id="lfm2-short-conv"),
        pytest.param(_mamba2_bias, id="mamba2-mixer"),
    ],
)
@torch.no_grad()
def test_accumulated_bias_sums_hf_output_biases(factory) -> None:
    bridge = factory()
    # Bridging wraps each HF module, so strip the wrapper segments to recover HF names.
    params = {
        name.replace("._original_component", ""): p
        for name, p in bridge.original_model.named_parameters()
    }
    reference = torch.zeros(bridge.cfg.d_model)
    for layer, layer_terms in enumerate(_hf_bias_terms(bridge), start=1):
        for name, multiplier in layer_terms:
            if name in params:
                reference = reference + params[name] * multiplier
        assert reference.abs().max() > 0.1, "fixture biases are zero, so nothing is checked"
        torch.testing.assert_close(bridge.accumulated_bias(layer), reference, atol=1e-5, rtol=1e-5)
