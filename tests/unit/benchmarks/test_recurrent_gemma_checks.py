"""RecurrentGemma under the verification checks.

Its temporal block (RG-LRU or local attention) takes ``position_ids`` and a mask
beside the residual, so the generic one-tensor isolation probe raised on all 26
blocks of recurrentgemma-2b. Its logits are soft-capped, so weight processing
leaves the unembed uncentered on purpose.
"""

import copy

import pytest
import torch
from transformers import AutoModelForCausalLM
from transformers.models.recurrent_gemma import RecurrentGemmaConfig

from transformer_lens.benchmarks.component_outputs import ComponentBenchmarker
from transformer_lens.benchmarks.utils import BenchmarkSeverity
from transformer_lens.benchmarks.weight_processing import benchmark_unembed_centering
from transformer_lens.factories.architecture_adapter_factory import (
    ArchitectureAdapterFactory,
)
from transformer_lens.model_bridge.bridge import TransformerBridge
from transformer_lens.model_bridge.sources._bridge_builder import (
    build_bridge_config_from_hf,
)

ARCH = "RecurrentGemmaForCausalLM"


def _tiny_hf():
    torch.manual_seed(0)
    config = RecurrentGemmaConfig(
        vocab_size=256,
        hidden_size=80,
        lru_width=80,
        intermediate_size=160,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=20,
        attention_window_size=8,
        block_types=["recurrent", "recurrent", "attention"],
    )
    config.architectures = [ARCH]
    return AutoModelForCausalLM.from_config(config).eval()


@pytest.fixture()
def pair():
    from unittest.mock import MagicMock

    hf = _tiny_hf()
    reference = copy.deepcopy(hf)
    cfg = build_bridge_config_from_hf(hf.config, ARCH, "tiny", torch.float32)
    adapter = ArchitectureAdapterFactory.select_architecture_adapter(cfg)
    return TransformerBridge(model=hf, adapter=adapter, tokenizer=MagicMock()), reference


def test_both_temporal_block_types_are_compared_in_isolation(pair) -> None:
    bridge, reference = pair
    bridge.adapter.setup_component_testing(reference, bridge_model=bridge)
    report = ComponentBenchmarker(
        bridge, reference, bridge.adapter, bridge.cfg
    ).benchmark_all_components()

    mixers = {
        r.component_path: r for r in report.component_results if r.component_path.endswith(".mixer")
    }
    assert set(mixers) == {f"blocks.{i}.mixer" for i in range(4)}
    assert "attention" in bridge.cfg.layers_block_type[2]
    for path, result in mixers.items():
        assert result.passed, (path, result.max_diff, result.error_message)


def test_unembed_centering_is_skipped_under_a_logit_soft_cap(pair) -> None:
    bridge, _ = pair
    bridge.process_weights()
    result = benchmark_unembed_centering(bridge, "unused")
    assert result.severity == BenchmarkSeverity.SKIPPED, result.message
