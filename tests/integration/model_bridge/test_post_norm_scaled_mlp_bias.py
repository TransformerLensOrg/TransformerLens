"""Neuron decomposition on a post-norm block whose MLP output carries a runtime multiplier.

A post-norm block adds ``s * ln2_post(post @ W_out + b_out)`` with the norm scale cached, so the
bias row needs the per-position post-norm fix scaled by ``s`` like the neuron rows. No shipped
post-norm architecture has such a multiplier, so a tiny Gemma 2 gets one (Falcon-H1's
``down_multiplier`` pattern) plus a non-zero down-projection bias.
"""

import copy

import pytest
import torch
from transformers import AutoModelForCausalLM, Gemma2Config
from transformers.models.gemma2.modeling_gemma2 import Gemma2MLP

from transformer_lens.model_bridge.sources import build_bridge_from_module

_SCALE = 0.4


class _ScaledGemma2MLP(Gemma2MLP):
    def forward(self, x):
        return super().forward(x) * _SCALE


@pytest.fixture(scope="module")
def bridge_and_cache():
    config = Gemma2Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        vocab_size=128,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        hf = AutoModelForCausalLM.from_config(config).eval()
        with torch.no_grad():
            for layer in hf.model.layers:
                mlp = layer.mlp
                mlp.__class__ = _ScaledGemma2MLP
                down = torch.nn.Linear(mlp.intermediate_size, config.hidden_size, bias=True)
                down.weight.copy_(mlp.down_proj.weight)
                down.bias.normal_(std=0.5)
                mlp.down_proj = down
        bridge = build_bridge_from_module(
            hf, "Gemma2ForCausalLM", hf_config=copy.deepcopy(config), tokenizer=None, device="cpu"
        ).eval()
        for block in bridge.blocks:
            block.mlp._neuron_contribution_scale = _SCALE
        torch.manual_seed(0)
        tokens = torch.randint(3, config.vocab_size, (2, 10))
        with torch.no_grad():
            _, cache = bridge.run_with_cache(tokens)
    return bridge, cache


@torch.no_grad()
def test_neuron_decomposition_sums_to_residual_stream(bridge_and_cache) -> None:
    bridge, cache = bridge_and_cache
    n_layers = bridge.cfg.n_layers
    for l, block in enumerate(bridge.blocks):
        assert block.mlp.b_out.abs().max() > 0.1
        unscaled = cache[f"blocks.{l}.mlp.hook_post"] @ block.mlp.W_out + block.mlp.b_out
        torch.testing.assert_close(
            cache[f"blocks.{l}.mlp.hook_out"], _SCALE * unscaled, atol=1e-5, rtol=1e-5
        )
    for layer in range(1, n_layers + 1):
        for mlp_input in (False, True) if layer < n_layers else (False,):
            if layer == n_layers:
                target = cache[f"blocks.{n_layers - 1}.hook_resid_post"]
            else:
                target = cache[f"blocks.{layer}.hook_resid_{'mid' if mlp_input else 'pre'}"]
            full = cache.get_full_resid_decomposition(
                layer=layer, mlp_input=mlp_input, expand_neurons=True
            )
            torch.testing.assert_close(full.sum(0), target, atol=2e-5, rtol=1e-5)
