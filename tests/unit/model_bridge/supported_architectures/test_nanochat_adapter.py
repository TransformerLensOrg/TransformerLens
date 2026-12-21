"""Unit tests for NanoChatArchitectureAdapter.

NanoChat's three deliberate simplifications drive the mapping: weightless
RMSNorms (nothing to fold), ungated relu^2 MLP, and tanh logit soft-cap.
q/k norms run after rope, so attention stays delegated.
"""
from typing import Any

import pytest
import torch
from transformers import NanoChatConfig, NanoChatForCausalLM

from tests.unit.model_bridge.supported_architectures.helpers import make_bridge_cfg
from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.factories.architecture_adapter_factory import (
    SUPPORTED_ARCHITECTURES,
)
from transformer_lens.model_bridge.generalized_components import (
    AttentionBridge,
    BlockBridge,
    MLPBridge,
    RMSNormalizationBridge,
)
from transformer_lens.model_bridge.sources import build_bridge_from_module
from transformer_lens.model_bridge.supported_architectures.nanochat import (
    NanoChatArchitectureAdapter,
)


def _make_cfg(**overrides: Any) -> TransformerBridgeConfig:
    soft_cap = overrides.pop("final_logit_softcapping", 15.0)
    cfg = make_bridge_cfg("NanoChatForCausalLM", **overrides)
    # Not a TransformerBridgeConfig field; arrives via HF-config passthrough.
    cfg.final_logit_softcapping = soft_cap
    return cfg


@pytest.fixture
def adapter() -> NanoChatArchitectureAdapter:
    return NanoChatArchitectureAdapter(_make_cfg())


class TestNanoChatConfig:
    def test_weightless_norms_disable_fold_ln(self, adapter):
        assert adapter.supports_fold_ln is False

    def test_ungated_mlp_flag(self, adapter):
        assert adapter.cfg.gated_mlp is False

    def test_logit_softcap_propagates(self, adapter):
        assert adapter.cfg.output_logits_soft_cap == 15.0


class TestNanoChatComponentMapping:
    def test_attention_delegated_with_post_rope_norms(self, adapter):
        """q/k norms apply AFTER rope — the reverse of the bridge's
        reimplementation order, so attention must delegate."""
        blocks = adapter.component_mapping["blocks"]
        assert isinstance(blocks, BlockBridge)
        attn = blocks.submodules["attn"]
        assert type(attn) is AttentionBridge
        assert attn.maintain_native_attention is True
        assert isinstance(attn.submodules["q_norm"], RMSNormalizationBridge)
        assert isinstance(attn.submodules["k_norm"], RMSNormalizationBridge)

    def test_relu2_mlp_shape(self, adapter):
        mlp = adapter.component_mapping["blocks"].submodules["mlp"]
        assert isinstance(mlp, MLPBridge)
        assert mlp.submodules["in"].name == "fc1"
        assert mlp.submodules["out"].name == "fc2"

    def test_top_level_names(self, adapter):
        mapping = adapter.component_mapping
        assert mapping["embed"].name == "model.embed_tokens"
        assert mapping["embed_ln"].name == "model.embed_norm"
        assert mapping["rotary_emb"].name == "model.rotary_emb"
        assert mapping["ln_final"].name == "model.norm"
        assert mapping["unembed"].name == "lm_head"


def test_factory_registration():
    assert SUPPORTED_ARCHITECTURES["NanoChatForCausalLM"] is NanoChatArchitectureAdapter


class TestNanoChatEmbeddingNorm:
    """HF runs ``model.norm`` on the embeddings and again after the last block."""

    tokens = torch.tensor([[3, 9, 4, 21, 7], [11, 2, 30, 5, 8]])

    @pytest.fixture
    def models(self):
        config = NanoChatConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=16,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
        torch.manual_seed(0)
        hf_model = NanoChatForCausalLM._from_config(config, attn_implementation="eager").eval()
        with torch.no_grad():
            reference = hf_model(self.tokens).logits
        return (
            build_bridge_from_module(hf_model, "NanoChatForCausalLM", hf_config=config),
            reference,
        )

    def test_decompose_resid_sums_to_the_residual_stream(self, models):
        bridge, reference = models
        with torch.no_grad():
            logits, cache = bridge.run_with_cache(self.tokens)
        torch.testing.assert_close(logits, reference)
        torch.testing.assert_close(cache["hook_embed"], cache["blocks.0.hook_resid_pre"])
        torch.testing.assert_close(
            cache.decompose_resid(layer=2).sum(0), cache["blocks.1.hook_resid_post"]
        )

    def test_ln_final_hooks_see_only_the_final_norm(self, models):
        bridge, _ = models
        fired, resid_pre = [], []

        def zero(value, hook):
            fired.append(hook.name)
            return torch.zeros_like(value)

        with torch.no_grad():
            _, cache = bridge.run_with_cache(self.tokens)
            # Two passes: the embedding norm is routed afresh on every forward.
            for _ in range(2):
                bridge.run_with_hooks(
                    self.tokens,
                    fwd_hooks=[
                        ("ln_final.hook_out", zero),
                        ("blocks.0.hook_resid_pre", lambda v, hook: resid_pre.append(v.clone())),
                    ],
                )
        assert fired == ["ln_final.hook_out"] * 2
        for value in resid_pre:
            torch.testing.assert_close(value, cache["blocks.0.hook_resid_pre"])

    def test_cached_generation_matches_uncached(self, models):
        bridge, _ = models
        kwargs = dict(
            max_new_tokens=4,
            do_sample=False,
            stop_at_eos=False,
            verbose=False,
            return_type="tokens",
        )
        cached = bridge.generate(self.tokens, use_past_kv_cache=True, **kwargs)
        uncached = bridge.generate(self.tokens, use_past_kv_cache=False, **kwargs)
        assert torch.equal(cached, uncached)
