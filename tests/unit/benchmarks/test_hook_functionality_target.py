"""hook_functionality must ablate a hook the bridge actually has.

The check hardcoded ``blocks.0.attn.hook_v``, so it errored on LFM2 (layer 0 is
a conv layer), HRM (stacks are H_blocks/L_blocks) and JetMoE (fused KV, per-head
output only on hook_z), and on DeepSeek V4, which has no per-head attention hook.
"""

import pytest

from transformer_lens.benchmarks.hook_registration import select_ablation_target


@pytest.mark.parametrize(
    "names, expected",
    [
        (["blocks.0.attn.hook_z", "blocks.0.attn.hook_v"], "blocks.0.attn.hook_v"),
        (
            ["decoder_blocks.0.attn.hook_v", "encoder_blocks.0.attn.hook_v"],
            "encoder_blocks.0.attn.hook_v",
        ),
        (["blocks.0.conv.hook_out", "blocks.1.attn.hook_v"], "blocks.1.attn.hook_v"),
        (["H_blocks.0.attn.hook_v", "L_blocks.0.attn.hook_v"], "H_blocks.0.attn.hook_v"),
        (["blocks.0.attn.kv.hook_out", "blocks.0.attn.hook_z"], "blocks.0.attn.hook_z"),
        (["blocks.0.attn.hook_v_input", "blocks.0.attn.kv_proj.hook_out"], None),
    ],
)
def test_select_ablation_target(names, expected) -> None:
    assert select_ablation_target(names) == expected


def test_hybrid_ablation_runs_on_first_attention_layer() -> None:
    from transformer_lens.benchmarks.hook_registration import (
        benchmark_hook_functionality,
    )
    from transformer_lens.benchmarks.utils import BenchmarkSeverity
    from transformer_lens.model_bridge import TransformerBridge

    try:
        bridge = TransformerBridge.boot_transformers(
            "trl-internal-testing/tiny-Lfm2MoeForCausalLM-2.5", device="cpu"
        )
    except (OSError, ConnectionError, TimeoutError) as exc:
        pytest.skip(f"fixture unavailable offline: {exc}")
    assert "blocks.0.attn.hook_v" not in bridge.hook_dict

    result = benchmark_hook_functionality(bridge, "The quick brown fox jumps over the lazy dog.")
    assert result.passed and result.severity == BenchmarkSeverity.INFO, result.message
    assert result.details is not None and result.details["target"] == "blocks.1.attn.hook_v"


def test_ablation_is_measured_on_logits_without_a_causal_loss(monkeypatch) -> None:
    """LLaDA-style adapters refuse return_type="loss"; the check raised instead of measuring."""
    from transformer_lens.benchmarks.hook_registration import (
        benchmark_hook_functionality,
    )
    from transformer_lens.benchmarks.utils import BenchmarkSeverity
    from transformer_lens.model_bridge import TransformerBridge

    try:
        bridge = TransformerBridge.boot_transformers(
            "trl-internal-testing/tiny-Lfm2MoeForCausalLM-2.5", device="cpu"
        )
    except (OSError, ConnectionError, TimeoutError) as exc:
        pytest.skip(f"fixture unavailable offline: {exc}")
    monkeypatch.setattr(bridge.adapter, "supports_causal_loss", False)
    with pytest.raises(NotImplementedError):
        bridge("The quick brown fox", return_type="loss")

    result = benchmark_hook_functionality(bridge, "The quick brown fox jumps over the lazy dog.")
    assert result.passed and result.severity == BenchmarkSeverity.INFO, result.message
    assert result.details is not None and result.details["effect"] > 1e-6
