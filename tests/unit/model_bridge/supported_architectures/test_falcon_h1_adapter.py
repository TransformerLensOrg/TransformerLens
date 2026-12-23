"""Unit tests for FalconH1ArchitectureAdapter.

Covers: config attribute propagation, component mapping bridge types and HF path
names, the parallel attn+mamba block shape, Mamba inner-norm optional flag,
applicable_phases, create_stateful_cache, factory + registry registration, and
guard tests against drift toward neighbouring (single-mixer) hybrid patterns.

Structural-only: no weight load, no HF Hub access.
"""

import copy

import pytest
import torch
from transformers import (
    FalconH1Config,
    FalconH1ForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
)

from tests.unit.model_bridge.supported_architectures.helpers import (
    identity_rope,
    make_additive_causal_mask,
    wire_attention_bridge,
)
from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.factories.architecture_adapter_factory import (
    ArchitectureAdapterFactory,
)
from transformer_lens.model_bridge.generalized_components import (
    BlockBridge,
    DepthwiseConv1DBridge,
    EmbeddingBridge,
    GatedMLPBridge,
    GatedRMSNormBridge,
    LinearBridge,
    PositionEmbeddingsAttentionBridge,
    RMSNormalizationBridge,
    RotaryEmbeddingBridge,
    SSM2MixerBridge,
    UnembeddingBridge,
)
from transformer_lens.model_bridge.sources import build_bridge_from_module
from transformer_lens.model_bridge.supported_architectures.falcon_h1 import (
    FalconH1ArchitectureAdapter,
)


def _make_cfg(
    n_layers: int = 2,
    d_model: int = 64,
    d_head: int = 16,
    n_heads: int = 4,
    n_key_value_heads: int = 2,
    d_vocab: int = 100,
    n_ctx: int = 128,
    mamba_d_ssm: int = 32,
    mamba_n_heads: int = 4,
    mamba_d_head: int = 8,
    mamba_d_state: int = 4,
    mamba_n_groups: int = 1,
) -> TransformerBridgeConfig:
    """Minimal TransformerBridgeConfig for Falcon-H1 adapter tests.

    Small Mamba-2 dimensions so tests run without loading any weights. The
    Falcon-H1-specific fields are injected via ``setattr`` (the adapter reads
    them with ``getattr``); they are not declared ``TransformerBridgeConfig``
    fields.
    """
    cfg = TransformerBridgeConfig(
        d_model=d_model,
        d_head=d_head,
        n_layers=n_layers,
        n_ctx=n_ctx,
        n_heads=n_heads,
        n_key_value_heads=n_key_value_heads,
        d_vocab=d_vocab,
        default_prepend_bos=False,
        architecture="FalconH1ForCausalLM",
    )
    setattr(cfg, "mamba_d_ssm", mamba_d_ssm)
    setattr(cfg, "mamba_n_heads", mamba_n_heads)
    setattr(cfg, "mamba_d_head", mamba_d_head)
    setattr(cfg, "mamba_d_state", mamba_d_state)
    setattr(cfg, "mamba_n_groups", mamba_n_groups)
    return cfg


@pytest.fixture(scope="class")
def cfg() -> TransformerBridgeConfig:
    return _make_cfg()


@pytest.fixture(scope="class")
def adapter(cfg: TransformerBridgeConfig) -> FalconH1ArchitectureAdapter:
    return FalconH1ArchitectureAdapter(cfg)


# ---------------------------------------------------------------------------
# Config attributes
# ---------------------------------------------------------------------------


class TestFalconH1AdapterConfig:
    """Adapter propagates all required config attributes."""

    def test_normalization_type_rms(self, adapter: FalconH1ArchitectureAdapter) -> None:
        assert adapter.cfg.normalization_type == "RMS"

    def test_uses_rms_norm(self, adapter: FalconH1ArchitectureAdapter) -> None:
        assert adapter.cfg.uses_rms_norm is True

    def test_positional_embedding_type_rotary(self, adapter: FalconH1ArchitectureAdapter) -> None:
        # Falcon-H1 has a model-level rotary module (unlike NemotronH).
        assert adapter.cfg.positional_embedding_type == "rotary"

    def test_gated_mlp_true(self, adapter: FalconH1ArchitectureAdapter) -> None:
        # SwiGLU feed-forward.
        assert adapter.cfg.gated_mlp is True

    def test_attn_only_false(self, adapter: FalconH1ArchitectureAdapter) -> None:
        assert adapter.cfg.attn_only is False

    def test_final_rms_true(self, adapter: FalconH1ArchitectureAdapter) -> None:
        assert adapter.cfg.final_rms is True

    def test_not_stateful(self, adapter: FalconH1ArchitectureAdapter) -> None:
        # Falcon-H1 generates through the standard unified KV-cache path; the
        # pure-Mamba stateful loop would diverge from HF after the first decode.
        assert getattr(adapter.cfg, "is_stateful", False) is False

    def test_eps_attr_variance_epsilon(self, adapter: FalconH1ArchitectureAdapter) -> None:
        assert adapter.cfg.eps_attr == "variance_epsilon"

    def test_mamba_intermediate_size_propagated(self, adapter: FalconH1ArchitectureAdapter) -> None:
        # mamba_d_ssm is the inner SSM width directly.
        assert getattr(adapter.cfg, "mamba_intermediate_size", None) == 32

    def test_conv_dim_propagated(self, adapter: FalconH1ArchitectureAdapter) -> None:
        # d_ssm=32, n_groups=1, d_state=4 → 32 + 2*1*4 = 40
        assert getattr(adapter.cfg, "conv_dim", None) == 40

    def test_expected_in_proj_out_features(self, adapter: FalconH1ArchitectureAdapter) -> None:
        # 2*d_ssm + conv_dim + mamba_n_heads = 64 + 40 + 4 = 108
        assert getattr(adapter.cfg, "expected_in_proj_out_features", None) == 108

    def test_applicable_phases_full(self) -> None:
        assert FalconH1ArchitectureAdapter.applicable_phases == [1, 2, 3, 4]


class TestFalconH1ConvDimFormula:
    """conv_dim and in_proj derivations track the Mamba-2 layout."""

    def test_conv_dim_formula(self) -> None:
        a = FalconH1ArchitectureAdapter(
            _make_cfg(mamba_d_ssm=48, mamba_n_groups=2, mamba_d_state=8)
        )
        assert getattr(a.cfg, "conv_dim") == 48 + 2 * 2 * 8

    def test_mamba_intermediate_equals_d_ssm(self) -> None:
        a = FalconH1ArchitectureAdapter(_make_cfg(mamba_d_ssm=96))
        assert getattr(a.cfg, "mamba_intermediate_size") == 96


# ---------------------------------------------------------------------------
# Top-level component mapping
# ---------------------------------------------------------------------------


class TestFalconH1TopLevelComponents:
    """component_mapping has exactly the expected top-level keys."""

    def test_required_keys(self, adapter: FalconH1ArchitectureAdapter) -> None:
        assert set(adapter.component_mapping.keys()) == {
            "embed",
            "rotary_emb",
            "blocks",
            "ln_final",
            "unembed",
        }

    def test_rotary_emb_present(self, adapter: FalconH1ArchitectureAdapter) -> None:
        # Falcon-H1 exposes a model-level rotary module.
        assert isinstance(adapter.component_mapping["rotary_emb"], RotaryEmbeddingBridge)
        assert adapter.component_mapping["rotary_emb"].name == "model.rotary_emb"

    def test_embed(self, adapter: FalconH1ArchitectureAdapter) -> None:
        embed = adapter.component_mapping["embed"]
        assert isinstance(embed, EmbeddingBridge)
        assert embed.name == "model.embed_tokens"

    def test_blocks_is_block_bridge(self, adapter: FalconH1ArchitectureAdapter) -> None:
        assert isinstance(adapter.component_mapping["blocks"], BlockBridge)
        assert adapter.component_mapping["blocks"].name == "model.layers"

    def test_ln_final(self, adapter: FalconH1ArchitectureAdapter) -> None:
        ln_final = adapter.component_mapping["ln_final"]
        assert isinstance(ln_final, RMSNormalizationBridge)
        assert ln_final.name == "model.final_layernorm"

    def test_unembed(self, adapter: FalconH1ArchitectureAdapter) -> None:
        unembed = adapter.component_mapping["unembed"]
        assert isinstance(unembed, UnembeddingBridge)
        assert unembed.name == "lm_head"


# ---------------------------------------------------------------------------
# Block-level submodules (the parallel hybrid shape)
# ---------------------------------------------------------------------------


class TestFalconH1BlockSubmodules:
    """The block carries two norms plus parallel attn + mamba and a SwiGLU MLP."""

    @pytest.fixture(scope="class")
    def blocks(self, adapter: FalconH1ArchitectureAdapter) -> BlockBridge:
        return adapter.component_mapping["blocks"]

    def test_ln1_is_input_layernorm(self, blocks: BlockBridge) -> None:
        ln1 = blocks.submodules["ln1"]
        assert isinstance(ln1, RMSNormalizationBridge)
        assert ln1.name == "input_layernorm"

    def test_ln2_is_pre_ff_layernorm(self, blocks: BlockBridge) -> None:
        # Two-norm block: pre_ff_layernorm gives a real hook_resid_mid.
        ln2 = blocks.submodules["ln2"]
        assert isinstance(ln2, RMSNormalizationBridge)
        assert ln2.name == "pre_ff_layernorm"

    def test_attn_branch_present(self, blocks: BlockBridge) -> None:
        attn = blocks.submodules["attn"]
        assert isinstance(attn, PositionEmbeddingsAttentionBridge)
        assert attn.name == "self_attn"

    def test_mamba_branch_present(self, blocks: BlockBridge) -> None:
        mamba = blocks.submodules["mamba"]
        assert isinstance(mamba, SSM2MixerBridge)
        assert mamba.name == "mamba"

    def test_both_branches_present_in_every_block(self, blocks: BlockBridge) -> None:
        # The defining feature of Falcon-H1: attn AND mamba in parallel, not a
        # single per-layer mixer slot.
        assert "attn" in blocks.submodules
        assert "mamba" in blocks.submodules

    def test_mlp_is_swiglu(self, blocks: BlockBridge) -> None:
        mlp = blocks.submodules["mlp"]
        assert isinstance(mlp, GatedMLPBridge)
        assert mlp.name == "feed_forward"

    def test_block_submodule_keys(self, blocks: BlockBridge) -> None:
        assert set(blocks.submodules.keys()) == {"ln1", "ln2", "attn", "mamba", "mlp"}


# ---------------------------------------------------------------------------
# Attention submodules
# ---------------------------------------------------------------------------


class TestFalconH1AttentionSubmodules:
    """Split q/k/v/o projections (GQA)."""

    @pytest.fixture(scope="class")
    def attn(self, adapter: FalconH1ArchitectureAdapter) -> PositionEmbeddingsAttentionBridge:
        return adapter.component_mapping["blocks"].submodules["attn"]

    @pytest.mark.parametrize(
        "key,hf_name",
        [("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj"), ("o", "o_proj")],
    )
    def test_projection(
        self, attn: PositionEmbeddingsAttentionBridge, key: str, hf_name: str
    ) -> None:
        proj = attn.submodules[key]
        assert isinstance(proj, LinearBridge)
        assert proj.name == hf_name


# ---------------------------------------------------------------------------
# Mamba mixer submodules
# ---------------------------------------------------------------------------


class TestFalconH1MambaSubmodules:
    """SSM2MixerBridge submodules; inner_norm is optional (mamba_rms_norm=false)."""

    @pytest.fixture(scope="class")
    def mamba(self, adapter: FalconH1ArchitectureAdapter) -> SSM2MixerBridge:
        return adapter.component_mapping["blocks"].submodules["mamba"]

    def test_in_proj(self, mamba: SSM2MixerBridge) -> None:
        assert isinstance(mamba.submodules["in_proj"], LinearBridge)
        assert mamba.submodules["in_proj"].name == "in_proj"

    def test_conv1d(self, mamba: SSM2MixerBridge) -> None:
        assert isinstance(mamba.submodules["conv1d"], DepthwiseConv1DBridge)
        assert mamba.submodules["conv1d"].name == "conv1d"

    def test_out_proj(self, mamba: SSM2MixerBridge) -> None:
        assert isinstance(mamba.submodules["out_proj"], LinearBridge)
        assert mamba.submodules["out_proj"].name == "out_proj"

    def test_inner_norm_is_gated_and_optional(self, mamba: SSM2MixerBridge) -> None:
        inner_norm = mamba.submodules["inner_norm"]
        assert isinstance(inner_norm, GatedRMSNormBridge)
        # HF calls it "norm" inside the mixer; absent when mamba_rms_norm=false.
        assert inner_norm.name == "norm"
        assert inner_norm.optional is True

    def test_mamba_submodule_keys(self, mamba: SSM2MixerBridge) -> None:
        assert set(mamba.submodules.keys()) == {"in_proj", "conv1d", "inner_norm", "out_proj"}


# ---------------------------------------------------------------------------
# MLP submodules
# ---------------------------------------------------------------------------


class TestFalconH1MLPSubmodules:
    """SwiGLU feed-forward: gate_proj / up_proj / down_proj."""

    @pytest.fixture(scope="class")
    def mlp(self, adapter: FalconH1ArchitectureAdapter) -> GatedMLPBridge:
        return adapter.component_mapping["blocks"].submodules["mlp"]

    @pytest.mark.parametrize(
        "key,hf_name",
        [("gate", "gate_proj"), ("in", "up_proj"), ("out", "down_proj")],
    )
    def test_projection(self, mlp: GatedMLPBridge, key: str, hf_name: str) -> None:
        proj = mlp.submodules[key]
        assert isinstance(proj, LinearBridge)
        assert proj.name == hf_name


# ---------------------------------------------------------------------------
# Factory + registry registration
# ---------------------------------------------------------------------------


class TestFalconH1FactoryRegistration:
    def test_factory_returns_falcon_h1_adapter(self) -> None:
        adapter = ArchitectureAdapterFactory.select_architecture_adapter(_make_cfg())
        assert isinstance(adapter, FalconH1ArchitectureAdapter)

    def test_architecture_key_present(self) -> None:
        from transformer_lens.factories.architecture_adapter_factory import (
            SUPPORTED_ARCHITECTURES,
        )

        assert SUPPORTED_ARCHITECTURES["FalconH1ForCausalLM"] is FalconH1ArchitectureAdapter


class TestFalconH1ModelRegistry:
    def test_in_hf_supported_architectures(self) -> None:
        from transformer_lens.tools.model_registry import HF_SUPPORTED_ARCHITECTURES

        assert "FalconH1ForCausalLM" in HF_SUPPORTED_ARCHITECTURES

    def test_canonical_author_is_tiiuae(self) -> None:
        from transformer_lens.tools.model_registry import CANONICAL_AUTHORS_BY_ARCH

        assert CANONICAL_AUTHORS_BY_ARCH.get("FalconH1ForCausalLM") == ["tiiuae"]


# ---------------------------------------------------------------------------
# Guard tests
# ---------------------------------------------------------------------------


class TestFalconH1Guards:
    """Guards against drift toward neighbouring adapter patterns."""

    def test_uses_block_bridge_not_ssm_block_bridge(
        self, adapter: FalconH1ArchitectureAdapter
    ) -> None:
        # Two-norm parallel hybrid → BlockBridge (real resid_mid), unlike the
        # single-norm SSMBlockBridge used by NemotronH / Mamba2.
        from transformer_lens.model_bridge.generalized_components import SSMBlockBridge

        blocks = adapter.component_mapping["blocks"]
        assert isinstance(blocks, BlockBridge)
        assert not isinstance(blocks, SSMBlockBridge)

    def test_block_has_ln2(self, adapter: FalconH1ArchitectureAdapter) -> None:
        # ln2 (pre_ff_layernorm) must exist or BlockBridge raises at construction.
        assert "ln2" in adapter.component_mapping["blocks"].submodules

    def test_no_weight_conversions_defined(self, adapter: FalconH1ArchitectureAdapter) -> None:
        # Passthrough mode → HF applies the ~12 multipliers; no folding/rearrange.
        assert len(adapter.weight_processing_conversions) == 0


# ---------------------------------------------------------------------------
# Reconstructed-attention parity (key_multiplier)
# ---------------------------------------------------------------------------


class TestFalconH1AttentionParity:
    """The reconstructed forward must carry FalconH1's learned key_multiplier."""

    def test_bridge_matches_hf_with_key_multiplier(
        self, adapter: FalconH1ArchitectureAdapter, cfg: TransformerBridgeConfig
    ) -> None:
        import torch
        from transformers import FalconH1Config
        from transformers.models.falcon_h1.modeling_falcon_h1 import FalconH1Attention

        # fork_rng: deterministic setup without mutating the global RNG stream.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            hf_config = FalconH1Config(
                hidden_size=cfg.d_model,
                num_attention_heads=cfg.n_heads,
                num_key_value_heads=cfg.n_key_value_heads,
                key_multiplier=1.5,
            )
            hf_config._attn_implementation = "eager"
            hf_attn = FalconH1Attention(hf_config, layer_idx=0)
            batch, seq = 2, 5
            hidden_states = torch.randn(batch, seq, cfg.d_model)

        attn_bridge = wire_attention_bridge(
            adapter, hf_attn, expected_type=PositionEmbeddingsAttentionBridge
        )

        # Identity RoPE keeps the comparison focused on the K scaling.
        position_embeddings = identity_rope(seq, cfg.d_head)
        # 4D additive causal mask — authoritative for both HF eager and the bridge.
        attention_mask = make_additive_causal_mask(batch, seq)

        with torch.no_grad():
            hf_out = hf_attn(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
            )[0]
            bridge_out = attn_bridge(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
            )[0]

        torch.testing.assert_close(bridge_out, hf_out, atol=1e-5, rtol=1e-4)

        # The multiplier must actually matter, or the parity above is vacuous.
        hf_attn.key_multiplier = 1.0
        with torch.no_grad():
            unscaled_out = attn_bridge(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
            )[0]
        assert not torch.allclose(unscaled_out, hf_out, atol=1e-5)


KEY_MULTIPLIER = 1.5


class TestFalconH1ScaledHookK:
    """hook_k must carry the tensor that reaches attention. As an alias of
    k.hook_out it reported the pre-key_multiplier value and silently rescaled
    writes; Granite's split applies: semantic name scaled, k.hook_out raw.
    """

    @staticmethod
    def _wire(adapter, cfg):
        import torch
        from transformers import FalconH1Config
        from transformers.models.falcon_h1.modeling_falcon_h1 import FalconH1Attention

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            hf_config = FalconH1Config(
                hidden_size=cfg.d_model,
                num_attention_heads=cfg.n_heads,
                num_key_value_heads=cfg.n_key_value_heads,
                key_multiplier=KEY_MULTIPLIER,
            )
            hf_config._attn_implementation = "eager"
            hf_attn = FalconH1Attention(hf_config, layer_idx=0)
            batch, seq = 2, 5
            hidden_states = torch.randn(batch, seq, cfg.d_model)

        bridge = wire_attention_bridge(
            adapter, hf_attn, expected_type=PositionEmbeddingsAttentionBridge
        )
        return bridge, hf_attn, hidden_states, batch, seq

    @staticmethod
    def _run(bridge, hidden_states, seq, d_head):
        import torch

        batch = hidden_states.shape[0]
        with torch.no_grad():
            bridge(
                hidden_states=hidden_states,
                position_embeddings=identity_rope(seq, d_head),
                attention_mask=make_additive_causal_mask(batch, seq),
            )

    def test_hook_k_is_scaled_and_k_hook_out_stays_raw(self, adapter, cfg) -> None:
        """Both legs are asserted: checking only the ratio would still pass if
        `k.hook_out` had been scaled too, which is the wrong fix."""
        import torch

        bridge, hf_attn, hidden_states, batch, seq = self._wire(adapter, cfg)

        captured: dict = {}
        bridge.hook_k.add_hook(lambda t, hook: captured.__setitem__("scaled", t.clone()))
        bridge.k.hook_out.add_hook(lambda t, hook: captured.__setitem__("raw", t.clone()))
        self._run(bridge, hidden_states, seq, cfg.d_head)

        with torch.no_grad():
            expected_raw = hf_attn.k_proj(hidden_states).view(
                batch, seq, cfg.n_key_value_heads, cfg.d_head
            )
        torch.testing.assert_close(captured["raw"], expected_raw)
        torch.testing.assert_close(captured["scaled"], expected_raw * KEY_MULTIPLIER)

    def test_hook_k_matches_the_tensor_entering_rope(self, adapter, cfg) -> None:
        """Under identity RoPE, hook_rot_k is what attention consumes; hook_k
        must already agree with it."""
        import torch

        bridge, _, hidden_states, _, seq = self._wire(adapter, cfg)

        captured: dict = {}
        bridge.hook_k.add_hook(lambda t, hook: captured.__setitem__("k", t.clone()))
        bridge.hook_rot_k.add_hook(lambda t, hook: captured.__setitem__("rot_k", t.clone()))
        self._run(bridge, hidden_states, seq, cfg.d_head)

        torch.testing.assert_close(captured["k"], captured["rot_k"])

    def test_a_value_written_at_hook_k_is_not_rescaled(self, adapter, cfg) -> None:
        """The write path is the half users hit when patching. Previously a
        write landed as value * key_multiplier."""
        import torch

        bridge, _, hidden_states, batch, seq = self._wire(adapter, cfg)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            written = torch.randn(batch, seq, cfg.n_key_value_heads, cfg.d_head)

        captured: dict = {}
        bridge.hook_k.add_hook(lambda t, hook: written)
        bridge.hook_rot_k.add_hook(lambda t, hook: captured.__setitem__("rot_k", t.clone()))
        self._run(bridge, hidden_states, seq, cfg.d_head)

        torch.testing.assert_close(captured["rot_k"], written)

    def test_hook_k_keeps_the_per_head_cache_shape(self, adapter, cfg) -> None:
        """A real HookPoint has to inherit k's ReshapeForAttentionHeads, or the
        de-aliasing silently changes hook_k's shape from 4D to flat 3D."""
        bridge, _, hidden_states, batch, seq = self._wire(adapter, cfg)

        captured: dict = {}
        bridge.hook_k.add_hook(lambda t, hook: captured.__setitem__("k", t))
        self._run(bridge, hidden_states, seq, cfg.d_head)

        assert captured["k"].shape == (batch, seq, cfg.n_key_value_heads, cfg.d_head)

    def test_unscaled_architectures_keep_the_alias(self, adapter, cfg) -> None:
        """The de-aliasing is opt-in on the HF module carrying key_multiplier;
        every other architecture must still resolve hook_k to k.hook_out."""
        import torch
        from transformers import LlamaConfig
        from transformers.models.llama.modeling_llama import LlamaAttention

        from transformer_lens.factories.architecture_adapter_factory import (
            ArchitectureAdapterFactory,
        )

        llama_cfg = TransformerBridgeConfig(
            d_model=cfg.d_model,
            d_head=cfg.d_head,
            n_heads=cfg.n_heads,
            n_key_value_heads=cfg.n_key_value_heads,
            n_layers=1,
            n_ctx=16,
            d_vocab=16,
            architecture="LlamaForCausalLM",
            original_architecture="LlamaForCausalLM",
        )
        llama_adapter = ArchitectureAdapterFactory.select_architecture_adapter(llama_cfg)
        hf_attn = LlamaAttention(
            LlamaConfig(
                hidden_size=cfg.d_model,
                num_attention_heads=cfg.n_heads,
                num_key_value_heads=cfg.n_key_value_heads,
                head_dim=cfg.d_head,
            ),
            layer_idx=0,
        )
        assert getattr(hf_attn, "key_multiplier", None) is None

        bridge = wire_attention_bridge(
            llama_adapter, hf_attn, expected_type=PositionEmbeddingsAttentionBridge
        )
        assert bridge.hook_aliases.get("hook_k") == "k.hook_out"
        assert not isinstance(bridge.__dict__.get("_modules", {}).get("hook_k"), torch.nn.Module)


HOOK_K = "blocks.1.attn.hook_k"
K_HOOK_OUT = "blocks.1.attn.k.hook_out"
TOKENS = torch.tensor([[3, 4, 5, 6], [9, 8, 7, 6]])


def _tiny_model(config_class, model_class, **kwargs):
    config = config_class(
        vocab_size=16,
        hidden_size=32,
        intermediate_size=40,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=16,
        attn_implementation="eager",
        **kwargs,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        return model_class(config).eval()


class TestFalconH1HookKByName:
    """The same split through the name users pass to a whole bridge, where the
    template's ``hook_k -> k.hook_out`` alias must not replace the scaled hook."""

    @pytest.fixture(scope="class")
    def hf_model(self):
        return _tiny_model(
            FalconH1Config,
            FalconH1ForCausalLM,
            key_multiplier=KEY_MULTIPLIER,
            mamba_d_ssm=32,
            mamba_n_heads=4,
            mamba_d_head=8,
            mamba_d_state=4,
        )

    @pytest.fixture(scope="class", params=["default", "compatibility_mode"])
    def bridge(self, request, hf_model):
        bridge = build_bridge_from_module(
            copy.deepcopy(hf_model), "FalconH1ForCausalLM", hf_config=hf_model.config
        )
        if request.param == "compatibility_mode":
            bridge.enable_compatibility_mode(disable_warnings=True, no_processing=True)
        return bridge

    @pytest.fixture(scope="class")
    def raw_k(self, hf_model):
        """k_proj's output in the second layer of the unbridged model, split per head."""
        captured = []
        k_proj = hf_model.model.layers[1].self_attn.k_proj
        handle = k_proj.register_forward_hook(lambda module, args, out: captured.append(out))
        with torch.no_grad():
            hf_model(TOKENS)
        handle.remove()
        return captured[0].unflatten(-1, (2, 8))

    def test_cache_holds_scaled_and_raw_k_under_their_own_names(self, bridge, raw_k) -> None:
        with torch.no_grad():
            _, cache = bridge.run_with_cache(TOKENS)
            _, filtered = bridge.run_with_cache(TOKENS, names_filter=HOOK_K)

        torch.testing.assert_close(cache[HOOK_K], raw_k * KEY_MULTIPLIER)
        torch.testing.assert_close(cache[K_HOOK_OUT], raw_k)
        torch.testing.assert_close(filtered[HOOK_K], raw_k * KEY_MULTIPLIER)

    def test_run_with_hooks_reads_scaled_k(self, bridge, raw_k) -> None:
        captured: dict = {}
        with torch.no_grad():
            bridge.run_with_hooks(
                TOKENS, fwd_hooks=[(HOOK_K, lambda t, hook: captured.update(k=t.clone()))]
            )

        torch.testing.assert_close(captured["k"], raw_k * KEY_MULTIPLIER)

    def test_value_written_by_name_reaches_the_rotation_unscaled(self, bridge, raw_k) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            written = torch.randn_like(raw_k)
        captured: dict = {}
        with torch.no_grad():
            bridge.run_with_hooks(
                TOKENS,
                fwd_hooks=[
                    (HOOK_K, lambda t, hook: written),
                    (
                        "blocks.1.attn.hook_rot_k",
                        lambda t, hook: captured.update(rot_k=t.clone()),
                    ),
                ],
            )

        # RoPE rotates, so it keeps the length of every head's key and leaves position 0 as it is.
        torch.testing.assert_close(captured["rot_k"].norm(dim=-1), written.norm(dim=-1))
        torch.testing.assert_close(captured["rot_k"][:, 0], written[:, 0])

    def test_unscaled_architectures_keep_the_alias_by_name(self) -> None:
        llama = _tiny_model(LlamaConfig, LlamaForCausalLM)
        bridge = build_bridge_from_module(llama, "LlamaForCausalLM", hf_config=llama.config)

        assert bridge.hook_dict[HOOK_K] is bridge.blocks[1].attn.k.hook_out
