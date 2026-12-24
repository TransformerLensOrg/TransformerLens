"""Unit tests for Lfm3ArchitectureAdapter.

Synthetic config only (no HF model, no Hub access). Covers the component mapping,
the config-flag-dependent sandwich norms and attention gate, weight conversions,
and rotary wiring in setup_component_testing.
"""

from types import SimpleNamespace

import pytest

from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.model_bridge.generalized_components import (
    BlockBridge,
    DepthwiseConv1DBridge,
    EmbeddingBridge,
    GatedMLPBridge,
    Lfm2ShortConvBridge,
    LinearBridge,
    PositionEmbeddingsAttentionBridge,
    RMSNormalizationBridge,
    RotaryEmbeddingBridge,
    UnembeddingBridge,
)
from transformer_lens.model_bridge.supported_architectures.lfm3 import (
    Lfm3ArchitectureAdapter,
)

LAYER_TYPES = ["conv", "conv", "full_attention", "conv", "sliding_attention"]


def _make_cfg(
    use_sandwich_norm: bool | None = None,
    use_attention_gate: bool | None = None,
    layer_types: list[str] | None = None,
) -> TransformerBridgeConfig:
    """Minimal TransformerBridgeConfig; ``None`` flags are left unset (HF default applies)."""
    layer_types = LAYER_TYPES if layer_types is None else layer_types
    cfg = TransformerBridgeConfig(
        d_model=128,
        d_head=32,
        n_layers=len(layer_types),
        n_ctx=512,
        n_heads=4,
        n_key_value_heads=2,
        d_vocab=1000,
        d_mlp=256,
        architecture="Lfm3ForCausalLM",
    )
    cfg.layer_types = layer_types
    if use_sandwich_norm is not None:
        cfg.use_sandwich_norm = use_sandwich_norm
    if use_attention_gate is not None:
        cfg.use_attention_gate = use_attention_gate
    return cfg


@pytest.fixture
def adapter() -> Lfm3ArchitectureAdapter:
    return Lfm3ArchitectureAdapter(_make_cfg())


def _blocks(adapter: Lfm3ArchitectureAdapter) -> BlockBridge:
    blocks = adapter.component_mapping["blocks"]
    assert isinstance(blocks, BlockBridge)
    return blocks


def _attn(adapter: Lfm3ArchitectureAdapter) -> PositionEmbeddingsAttentionBridge:
    attn = _blocks(adapter).submodules["attn"]
    assert isinstance(attn, PositionEmbeddingsAttentionBridge)
    return attn


class TestLfm3AdapterConfig:
    def test_core_flags(self, adapter: Lfm3ArchitectureAdapter) -> None:
        assert adapter.cfg.normalization_type == "RMS"
        assert adapter.cfg.positional_embedding_type == "rotary"
        assert adapter.cfg.gated_mlp is True
        assert adapter.cfg.act_fn == "silu"
        assert adapter.cfg.attn_implementation == "eager"
        assert adapter.cfg.n_key_value_heads == 2

    def test_flags_default_to_hf_defaults_when_absent(
        self, adapter: Lfm3ArchitectureAdapter
    ) -> None:
        """Released checkpoints omit use_attention_gate; HF defaults both flags to True."""
        assert adapter.cfg.use_sandwich_norm is True
        assert adapter.cfg.use_attention_gate is True

    def test_fold_ln_disabled(self, adapter: Lfm3ArchitectureAdapter) -> None:
        """g_proj reads ln1's output but fold_ln would only rescale q/k/v."""
        assert adapter.supports_fold_ln is False


class TestLfm3AdapterComponentMapping:
    def test_top_level(self, adapter: Lfm3ArchitectureAdapter) -> None:
        mapping = adapter.component_mapping
        assert isinstance(mapping["embed"], EmbeddingBridge)
        assert mapping["embed"].name == "model.embed_tokens"
        assert isinstance(mapping["rotary_emb"], RotaryEmbeddingBridge)
        assert mapping["rotary_emb"].name == "model.rotary_emb"
        assert mapping["blocks"].name == "model.layers"
        assert isinstance(mapping["ln_final"], RMSNormalizationBridge)
        assert mapping["ln_final"].name == "model.embedding_norm"
        assert isinstance(mapping["unembed"], UnembeddingBridge)
        assert mapping["unembed"].name == "lm_head"
        assert "pos_embed" not in mapping

    @pytest.mark.parametrize(
        "slot, hf_name",
        [
            ("ln1", "operator_norm"),
            ("ln2", "ffn_norm"),
            ("ln1_post", "post_operator_norm"),
            ("ln2_post", "post_ffn_norm"),
        ],
    )
    def test_block_norms(self, adapter: Lfm3ArchitectureAdapter, slot: str, hf_name: str) -> None:
        norm = _blocks(adapter).submodules[slot]
        assert isinstance(norm, RMSNormalizationBridge)
        assert norm.name == hf_name

    def test_attn_and_conv_are_optional(self, adapter: Lfm3ArchitectureAdapter) -> None:
        """Each layer has exactly one operator: attention or short conv."""
        blocks = _blocks(adapter)
        assert blocks.submodules["attn"].optional is True
        assert blocks.submodules["conv"].optional is True

    def test_attn(self, adapter: Lfm3ArchitectureAdapter) -> None:
        attn = _attn(adapter)
        assert attn.name == "self_attn"
        assert attn.requires_attention_mask is True
        assert attn.requires_position_embeddings is True

    @pytest.mark.parametrize(
        "slot, hf_name, bridge_type",
        [
            ("q", "q_proj", LinearBridge),
            ("k", "k_proj", LinearBridge),
            ("v", "v_proj", LinearBridge),
            ("o", "o_proj", LinearBridge),
            ("gate", "g_proj", LinearBridge),
            ("q_norm", "q_norm", RMSNormalizationBridge),
            ("k_norm", "k_norm", RMSNormalizationBridge),
        ],
    )
    def test_attn_submodules(
        self, adapter: Lfm3ArchitectureAdapter, slot: str, hf_name: str, bridge_type: type
    ) -> None:
        sub = _attn(adapter).submodules[slot]
        assert isinstance(sub, bridge_type)
        assert sub.name == hf_name

    def test_gate_hook_point_declared(self, adapter: Lfm3ArchitectureAdapter) -> None:
        assert hasattr(_attn(adapter), "hook_gate")

    def test_conv(self, adapter: Lfm3ArchitectureAdapter) -> None:
        conv = _blocks(adapter).submodules["conv"]
        assert isinstance(conv, Lfm2ShortConvBridge)
        assert conv.name == "conv"
        assert isinstance(conv.submodules["in"], LinearBridge)
        assert conv.submodules["in"].name == "in_proj"
        assert isinstance(conv.submodules["conv"], DepthwiseConv1DBridge)
        assert conv.submodules["conv"].name == "conv"
        assert isinstance(conv.submodules["out"], LinearBridge)
        assert conv.submodules["out"].name == "out_proj"

    def test_mlp(self, adapter: Lfm3ArchitectureAdapter) -> None:
        mlp = _blocks(adapter).submodules["mlp"]
        assert isinstance(mlp, GatedMLPBridge)
        assert mlp.name == "feed_forward"
        assert mlp.submodules["gate"].name == "w1"
        assert mlp.submodules["in"].name == "w3"
        assert mlp.submodules["out"].name == "w2"


class TestLfm3AdapterOptionalFeatures:
    def test_sandwich_norm_off_drops_post_norms(self) -> None:
        """HF uses nn.Identity for the post norms when use_sandwich_norm=False."""
        adapter = Lfm3ArchitectureAdapter(_make_cfg(use_sandwich_norm=False))
        submodules = _blocks(adapter).submodules
        assert "ln1_post" not in submodules
        assert "ln2_post" not in submodules
        assert adapter.cfg.use_sandwich_norm is False

    def test_attention_gate_off_drops_gate(self) -> None:
        """HF sets g_proj to None when use_attention_gate=False."""
        adapter = Lfm3ArchitectureAdapter(_make_cfg(use_attention_gate=False))
        attn = _attn(adapter)
        assert "gate" not in attn.submodules
        assert not hasattr(attn, "hook_gate")
        assert adapter.cfg.use_attention_gate is False

    def test_hook_overrides_follow_sandwich_norm(self) -> None:
        on = _blocks(Lfm3ArchitectureAdapter(_make_cfg(use_sandwich_norm=True)))
        off = _blocks(Lfm3ArchitectureAdapter(_make_cfg(use_sandwich_norm=False)))
        assert on.hook_aliases["hook_attn_out"] == "ln1_post.hook_out"
        assert on.hook_aliases["hook_mlp_out"] == "ln2_post.hook_out"
        assert off.hook_aliases["hook_attn_out"] != "ln1_post.hook_out"
        assert off.hook_aliases["hook_mlp_out"] != "ln2_post.hook_out"


class TestLfm3AdapterWeightConversions:
    def test_conversion_keys(self, adapter: Lfm3ArchitectureAdapter) -> None:
        assert adapter.weight_processing_conversions.keys() == {
            "blocks.{i}.attn.q.weight",
            "blocks.{i}.attn.k.weight",
            "blocks.{i}.attn.v.weight",
            "blocks.{i}.attn.o.weight",
        }


class _DummyAttention:
    def __init__(self) -> None:
        self.rotary_emb: object = None

    def set_rotary_emb(self, rotary_emb: object) -> None:
        self.rotary_emb = rotary_emb


def _fake_hf_model(rotary_emb: object) -> SimpleNamespace:
    return SimpleNamespace(
        config=SimpleNamespace(_attn_implementation="sdpa"),
        model=SimpleNamespace(
            rotary_emb=rotary_emb,
            layers=[
                SimpleNamespace(
                    self_attn=SimpleNamespace(config=SimpleNamespace(_attn_implementation="sdpa"))
                )
            ],
        ),
    )


class TestLfm3SetupComponentTesting:
    def test_flips_attn_implementation_to_eager(self, adapter: Lfm3ArchitectureAdapter) -> None:
        hf = _fake_hf_model(object())
        adapter.setup_component_testing(hf)
        assert hf.config._attn_implementation == "eager"
        assert hf.model.layers[0].self_attn.config._attn_implementation == "eager"

    def test_wires_rotary_on_first_attention_template(
        self, adapter: Lfm3ArchitectureAdapter
    ) -> None:
        """Layers 0-1 are conv; the template must be the first attention layer (2)."""
        rotary_emb = object()
        template = adapter.get_generalized_component("blocks.2.attn")
        assert isinstance(template, PositionEmbeddingsAttentionBridge)
        adapter.setup_component_testing(_fake_hf_model(rotary_emb))
        assert template._rotary_emb is rotary_emb

    def test_sliding_only_layer_mix_still_wires_template(self) -> None:
        adapter = Lfm3ArchitectureAdapter(_make_cfg(layer_types=["conv", "sliding_attention"]))
        rotary_emb = object()
        adapter.setup_component_testing(_fake_hf_model(rotary_emb))
        template = adapter.get_generalized_component("blocks.1.attn")
        assert isinstance(template, PositionEmbeddingsAttentionBridge)
        assert template._rotary_emb is rotary_emb

    def test_wires_each_bridge_attention_and_skips_conv_blocks(
        self, adapter: Lfm3ArchitectureAdapter
    ) -> None:
        rotary_emb = object()
        attn_block = SimpleNamespace(attn=_DummyAttention())
        conv_block = SimpleNamespace()
        bridge_model = SimpleNamespace(blocks=[conv_block, attn_block])
        adapter.setup_component_testing(_fake_hf_model(rotary_emb), bridge_model=bridge_model)
        assert attn_block.attn.rotary_emb is rotary_emb
