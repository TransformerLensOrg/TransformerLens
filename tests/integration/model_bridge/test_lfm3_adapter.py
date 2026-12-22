"""Integration tests for the Lfm3 architecture adapter against LiquidAI/LFM3-1.7B-Base.

Real-checkpoint parity (fp32, eager, CPU). Marked slow: ~1.7B parameters, not in
the CI cache allowlist. CI coverage comes from ``test_lfm3_tiny.py``.
"""

import gc

import pytest
import torch

pytest.importorskip("transformers.models.lfm3")

from transformer_lens.model_bridge.bridge import TransformerBridge  # noqa: E402
from transformer_lens.model_bridge.generalized_components import (  # noqa: E402
    BlockBridge,
    Lfm2ShortConvBridge,
    PositionEmbeddingsAttentionBridge,
    RMSNormalizationBridge,
)

pytestmark = pytest.mark.slow

MODEL = "LiquidAI/LFM3-1.7B-Base"
FORWARD_PROMPT = "The capital of France is Paris, and the capital of Spain is"
GENERATE_PROMPT = "Once upon a time"
MAX_NEW_TOKENS = 8


@pytest.fixture(scope="module")
def hf_reference() -> dict[str, torch.Tensor]:
    """Outputs of an eager HF copy the bridge never wraps.

    ``bridge.original_model`` runs the bridge's own attention, so parity against it would
    compare the reimplementation with itself. The reference is computed first and freed
    before the bridge loads, so only one copy of the weights is in memory at a time.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    hf = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    forward_tokens = tokenizer(FORWARD_PROMPT, return_tensors="pt").input_ids
    generate_tokens = tokenizer(GENERATE_PROMPT, return_tensors="pt").input_ids
    with torch.no_grad():
        ref = {
            "forward_tokens": forward_tokens,
            "logits": hf(forward_tokens).logits,
            "generate_tokens": generate_tokens,
            "generated": hf.generate(
                generate_tokens,
                max_new_tokens=MAX_NEW_TOKENS,
                min_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
            ),
        }
    del hf
    gc.collect()
    return ref


@pytest.fixture(scope="module")
def bridge(hf_reference: dict[str, torch.Tensor]) -> TransformerBridge:
    # Depends on hf_reference so the reference copy is freed before this one loads.
    # The adapter forces eager attention (cfg.attn_implementation = "eager").
    return TransformerBridge.boot_transformers(MODEL, device="cpu", dtype=torch.float32)


@pytest.fixture(scope="module")
def layer_types(bridge: TransformerBridge) -> list[str]:
    return list(bridge.cfg.layer_types)


class TestLfm3BridgeCreation:
    def test_block_count(self, bridge: TransformerBridge) -> None:
        assert len(bridge.blocks) == bridge.original_model.config.num_hidden_layers

    def test_blocks_are_block_bridge(self, bridge: TransformerBridge) -> None:
        assert isinstance(bridge.blocks[0], BlockBridge)

    def test_layer_types_cover_all_three_kinds(self, layer_types: list[str]) -> None:
        assert {"conv", "sliding_attention", "full_attention"} <= set(layer_types)

    def test_operator_per_layer_type(self, bridge: TransformerBridge, layer_types) -> None:
        for i, layer_type in enumerate(layer_types):
            if layer_type == "conv":
                assert isinstance(bridge.blocks[i].conv, Lfm2ShortConvBridge)
            else:
                assert isinstance(bridge.blocks[i].attn, PositionEmbeddingsAttentionBridge)

    def test_config_attrs_match_hf(self, bridge: TransformerBridge) -> None:
        hf_cfg = bridge.original_model.config
        assert bridge.cfg.use_sandwich_norm == hf_cfg.use_sandwich_norm is True
        assert bridge.cfg.use_attention_gate == hf_cfg.use_attention_gate is True
        assert bridge.cfg.layer_types == hf_cfg.layer_types
        assert bridge.cfg.sliding_window == hf_cfg.sliding_window
        assert bridge.cfg.n_key_value_heads == hf_cfg.num_key_value_heads
        assert bridge.cfg.d_mlp == hf_cfg.intermediate_size


class TestLfm3ForwardEquivalence:
    def test_forward_matches_hf(self, bridge: TransformerBridge, hf_reference) -> None:
        with torch.no_grad():
            bridge_out = bridge(hf_reference["forward_tokens"])
        max_diff = (bridge_out.float() - hf_reference["logits"].float()).abs().max().item()
        assert max_diff < 1e-4, f"Bridge vs HF max logit diff = {max_diff:.2e}"

    def test_greedy_generation_matches_hf(self, bridge: TransformerBridge, hf_reference) -> None:
        with torch.no_grad():
            # Match HF's generate, which runs the full budget without EOS here.
            bridge_out = bridge.generate(
                hf_reference["generate_tokens"],
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                stop_at_eos=False,
                verbose=False,
            )
        assert torch.equal(bridge_out, hf_reference["generated"])


class TestLfm3HFDelegation:
    """Bridge components are installed in the live HF tree in place of its modules."""

    def test_attention_submodules_are_installed_in_hf_tree(
        self, bridge: TransformerBridge, layer_types
    ) -> None:
        i = layer_types.index("full_attention")
        hf_attn = bridge.original_model.model.layers[i].self_attn
        attn = bridge.blocks[i].attn
        assert hf_attn.q_proj is attn.q
        assert hf_attn.o_proj is attn.o
        assert hf_attn.g_proj is attn.gate
        assert attn.gate.original_component.weight.shape == (
            bridge.cfg.n_heads,
            bridge.cfg.d_model,
        )

    def test_post_norms_are_installed_in_hf_tree(self, bridge: TransformerBridge) -> None:
        hf_layer = bridge.original_model.model.layers[0]
        assert isinstance(bridge.blocks[0].ln1_post, RMSNormalizationBridge)
        assert hf_layer.post_operator_norm is bridge.blocks[0].ln1_post
        assert hf_layer.post_ffn_norm is bridge.blocks[0].ln2_post


class TestLfm3HookShapes:
    @pytest.fixture(scope="class")
    def cache(self, bridge: TransformerBridge):
        with torch.no_grad():
            _, cache = bridge.run_with_cache(bridge.to_tokens("Hello world"))
        return cache

    def test_gate_hook_is_per_head(self, bridge: TransformerBridge, cache, layer_types) -> None:
        for kind in ("full_attention", "sliding_attention"):
            i = layer_types.index(kind)
            gate = cache[f"blocks.{i}.attn.hook_gate"]
            assert gate.shape[-1] == bridge.cfg.n_heads

    def test_hook_z_shape(self, bridge: TransformerBridge, cache, layer_types) -> None:
        i = layer_types.index("full_attention")
        z = cache[f"blocks.{i}.attn.hook_z"]
        assert z.shape[-2:] == (bridge.cfg.n_heads, bridge.cfg.d_head)

    def test_attn_and_mlp_out_read_post_norms(self, cache, layer_types) -> None:
        i = layer_types.index("full_attention")
        assert torch.equal(
            cache[f"blocks.{i}.hook_attn_out"], cache[f"blocks.{i}.ln1_post.hook_out"]
        )
        assert torch.equal(
            cache[f"blocks.{i}.hook_mlp_out"], cache[f"blocks.{i}.ln2_post.hook_out"]
        )

    def test_no_nan_in_cache(self, cache) -> None:
        for key, val in cache.items():
            if isinstance(val, torch.Tensor) and val.is_floating_point():
                assert not torch.isnan(val).any(), f"NaN in cache['{key}']"
