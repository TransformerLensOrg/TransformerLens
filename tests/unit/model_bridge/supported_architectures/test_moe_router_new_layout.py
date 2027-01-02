"""GraniteMoe and Jamba router hooks on the transformers >= 5.21 router layout.

From 5.21 both routers return ``(router_logits, top_k_weights, top_k_index)``.
A stand-in router returns that tuple and the version check is patched to match,
so the adapters' 5.21 branch runs on any installed transformers; the older
layout is exercised by the real-model tests.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.model_bridge.generalized_components import MoERouterBridge
from transformer_lens.model_bridge.supported_architectures import granite, jamba
from transformer_lens.model_bridge.supported_architectures.granite_moe import (
    GraniteMoeArchitectureAdapter,
)
from transformer_lens.model_bridge.supported_architectures.jamba import (
    JambaArchitectureAdapter,
)

D_MODEL, NUM_EXPERTS, TOP_K, TOKENS = 16, 4, 2, 6


class _TopKRouter(nn.Module):
    """Top-k router returning ``(router_logits, top_k_weights, top_k_index)``."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(NUM_EXPERTS, D_MODEL))

    def forward(self, hidden_states: torch.Tensor):
        logits = nn.functional.linear(hidden_states, self.weight)
        weights, index = torch.topk(logits.softmax(dim=-1), TOP_K, dim=-1)
        return logits, weights, index


def _cfg(architecture: str, **extra) -> TransformerBridgeConfig:
    return TransformerBridgeConfig(
        d_model=D_MODEL,
        d_head=4,
        n_layers=2,
        n_ctx=32,
        n_heads=4,
        d_vocab=64,
        d_mlp=32,
        n_key_value_heads=2,
        architecture=architecture,
        **extra,
    )


def _granite_router() -> nn.Module:
    adapter = GraniteMoeArchitectureAdapter(
        _cfg("GraniteMoeForCausalLM", num_experts=NUM_EXPERTS, experts_per_token=TOP_K)
    )
    return adapter._build_moe_bridge().submodules["gate"]


def _jamba_router() -> nn.Module:
    cfg = _cfg("JambaForCausalLM")
    for name, value in {
        "layers_block_type": ["mamba", "attention"],
        "mamba_expand": 2,
        "mamba_d_state": 8,
        "mamba_d_conv": 4,
        "mamba_dt_rank": 4,
        "num_experts": NUM_EXPERTS,
    }.items():
        setattr(cfg, name, value)
    return JambaArchitectureAdapter(cfg)._build_router_bridge()


@pytest.mark.parametrize(
    "module,build",
    [
        pytest.param(granite, _granite_router, id="granite_moe"),
        pytest.param(jamba, _jamba_router, id="jamba"),
    ],
)
def test_router_hooks_on_the_new_layout(monkeypatch, module, build) -> None:
    monkeypatch.setattr(module, "hf_routers_return_logits_weights_indices", lambda: True)
    router = build()
    assert isinstance(router, MoERouterBridge)
    torch.manual_seed(0)
    component = _TopKRouter()
    router.set_original_component(component)
    seen: dict = {}
    for leaf in ("hook_out", "hook_expert_weights", "hook_expert_indices"):
        getattr(router, leaf).add_hook(lambda value, hook, leaf=leaf: seen.__setitem__(leaf, value))
    hidden = torch.randn(TOKENS, D_MODEL)
    with torch.no_grad():
        logits, weights, index = component(hidden)
        returned = router(hidden)

    torch.testing.assert_close(seen["hook_out"], logits, rtol=0, atol=0)
    assert torch.equal(seen["hook_expert_indices"], index)
    assert seen["hook_expert_weights"].shape == (TOKENS, NUM_EXPERTS)
    torch.testing.assert_close(
        seen["hook_expert_weights"].gather(-1, index), weights, rtol=0, atol=0
    )
    assert all(torch.equal(a, b) for a, b in zip(returned, (logits, weights, index)))
