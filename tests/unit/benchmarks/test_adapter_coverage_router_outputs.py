"""The router_outputs part of hook_consistency: a router's hook_out holds per-expert scores.

Fixtures are seeded tiny MoE models built from local HF configs, so no Hub access is needed.
"""

import copy
from typing import Any, Optional

import pytest
import torch
from transformers import (
    AutoModelForCausalLM,
    GraniteConfig,
    GraniteMoeConfig,
    JambaConfig,
    SwitchTransformersConfig,
    SwitchTransformersForConditionalGeneration,
)

from transformer_lens.benchmarks import adapter_coverage as coverage
from transformer_lens.model_bridge.generalized_components import MoERouterBridge
from transformer_lens.model_bridge.generalized_components.moe import (
    hf_routers_return_logits_weights_indices,
)
from transformer_lens.model_bridge.sources import build_bridge_from_module

_DIMS: dict[str, Any] = dict(
    vocab_size=128,
    hidden_size=32,
    intermediate_size=64,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=64,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
)
TOKENS = torch.tensor([[1, 17, 42, 99, 7, 63, 5, 80]])
NUM_EXPERTS = 4


def _granite_moe() -> GraniteMoeConfig:
    return GraniteMoeConfig(
        **_DIMS, num_hidden_layers=2, num_local_experts=NUM_EXPERTS, num_experts_per_tok=2
    )


def _jamba() -> JambaConfig:
    return JambaConfig(
        **_DIMS,
        num_hidden_layers=2,
        num_experts=NUM_EXPERTS,
        num_experts_per_tok=2,
        attn_layer_period=2,
        attn_layer_offset=1,
        expert_layer_period=2,
        expert_layer_offset=1,
        mamba_d_state=8,
        mamba_d_conv=4,
        mamba_expand=2,
        mamba_dt_rank=4,
        use_mamba_kernels=False,
    )


def _switch() -> SwitchTransformersConfig:
    return SwitchTransformersConfig(
        vocab_size=128,
        d_model=32,
        d_kv=8,
        d_ff=64,
        expert_capacity=64,
        num_layers=2,
        num_sparse_encoder_layers=2,
        num_decoder_layers=2,
        num_sparse_decoder_layers=2,
        num_heads=4,
        num_experts=NUM_EXPERTS,
    )


def _build(architecture: str, config: Any, fault: Optional[Any] = None) -> tuple[Any, Any]:
    """A seeded tiny bridge and the pristine HF twin it is checked against."""
    config = copy.deepcopy(config)
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        if isinstance(config, SwitchTransformersConfig):
            hf_model = SwitchTransformersForConditionalGeneration(config).eval()
        else:
            hf_model = AutoModelForCausalLM.from_config(config).eval()
    reference = copy.deepcopy(hf_model)
    bridge = build_bridge_from_module(
        hf_model,
        architecture,
        hf_config=copy.deepcopy(hf_model.config),
        device="cpu",
        post_adapter_hook=fault,
    ).eval()
    return bridge, reference


def _router_hooks_on_the_index_slot(adapter: Any) -> None:
    """Point the GraniteMoe router's hook_out at the int64 top-k index it returns."""
    index_slot = 2 if hf_routers_return_logits_weights_indices() else 0
    blocks = adapter.component_mapping["blocks"]
    blocks.submodules["mlp"].submodules["gate"] = MoERouterBridge(
        name="router", logits_index=index_slot, weights_index=None, indices_index=None
    )


def _switch_router_hooks_its_first_return(adapter: Any) -> None:
    """Hook the first tensor the Switch router returns: the routed expert's probability."""
    for stack in ("encoder_blocks", "decoder_blocks"):
        mlp = adapter.component_mapping[stack].submodules["mlp"]
        mlp.submodules["gate"] = MoERouterBridge(
            name="router", optional=True, weights_index=None, indices_index=None
        )


@pytest.mark.parametrize(
    "architecture, config",
    [
        ("GraniteMoeForCausalLM", _granite_moe()),
        ("JambaForCausalLM", _jamba()),
        ("SwitchTransformersForConditionalGeneration", _switch()),
    ],
)
def test_passes_on_routers_that_hook_their_scores(architecture: str, config: Any) -> None:
    bridge, reference = _build(architecture, config)
    result = coverage.benchmark_hook_consistency(bridge, reference, TOKENS)
    assert result.details is not None
    outcome = result.details["router_outputs"]
    assert outcome["status"] == "pass", outcome
    assert outcome["routers"] > 0
    parts = [entry["part"] for entry in result.details["blocking"]]
    assert "router_outputs" in parts


def test_fails_naming_a_router_hook_that_holds_expert_indices() -> None:
    bridge, reference = _build(
        "GraniteMoeForCausalLM", _granite_moe(), _router_hooks_on_the_index_slot
    )
    result = coverage.benchmark_hook_consistency(bridge, reference, TOKENS)
    assert not result.passed
    assert result.details is not None
    outcome = result.details["router_outputs"]
    assert outcome["status"] == "fail"
    assert "blocks.0.mlp.gate.hook_out holds torch.int64" in outcome["reason"]
    blocking = {entry["part"]: entry for entry in result.details["blocking"]}
    assert blocking["router_outputs"]["message"] == outcome["reason"]


def test_fails_on_a_router_hook_narrower_than_the_experts() -> None:
    bridge, reference = _build(
        "SwitchTransformersForConditionalGeneration",
        _switch(),
        _switch_router_hooks_its_first_return,
    )
    result = coverage.benchmark_hook_consistency(bridge, reference, TOKENS)
    assert result.details is not None
    outcome = result.details["router_outputs"]
    assert outcome["status"] == "fail"
    assert outcome["reason"].startswith("encoder_blocks.") or outcome["reason"].startswith(
        "decoder_blocks."
    )
    assert f"not floating-point scores over {NUM_EXPERTS} experts" in outcome["reason"]


def test_skips_a_model_without_routers() -> None:
    bridge, reference = _build("GraniteForCausalLM", GraniteConfig(**_DIMS, num_hidden_layers=2))
    result = coverage.benchmark_hook_consistency(bridge, reference, TOKENS)
    assert result.details is not None
    assert result.details["router_outputs"]["status"] == "skip"
    assert "router_outputs" not in [entry["part"] for entry in result.details["blocking"]]
