"""Integration tests for the GLM-MoE-DSA architecture adapter."""

import copy
import importlib

import pytest
import torch
from transformers import GlmMoeDsaConfig, GlmMoeDsaForCausalLM, StaticCache

from transformer_lens import ActivationCache
from transformer_lens.model_bridge.bridge import TransformerBridge
from transformer_lens.model_bridge.generalized_components import (
    RMSNormalizationBridge,
    RotaryEmbeddingBridge,
)
from transformer_lens.model_bridge.generalized_components.glm_moe_dsa_attention import (
    _TOPK_ONLY_MASKING,
)
from transformer_lens.model_bridge.sources._bridge_builder import (
    build_bridge_from_module,
)


def tiny_glm_moe_dsa_config() -> GlmMoeDsaConfig:
    return GlmMoeDsaConfig(
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_shared_experts=1,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=16,
        vocab_size=128,
        max_position_embeddings=32,
        index_topk=4,
        index_head_dim=16,
        index_n_heads=2,
        mlp_layer_types=["dense", "sparse", "sparse"],
        indexer_types=["full", "shared", "full"],
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    )


def tiny_glm_moe_dsa_bridge() -> tuple[TransformerBridge, GlmMoeDsaForCausalLM]:
    torch.manual_seed(0)
    cfg = tiny_glm_moe_dsa_config()
    hf_reference = GlmMoeDsaForCausalLM(cfg).eval()
    hf_reference.config._attn_implementation = "eager"
    for layer in hf_reference.model.layers:
        layer.self_attn.config._attn_implementation = "eager"
    hf_model = GlmMoeDsaForCausalLM(copy.deepcopy(cfg)).eval()
    hf_model.load_state_dict(hf_reference.state_dict())
    bridge = build_bridge_from_module(
        hf_model,
        "GlmMoeDsaForCausalLM",
        hf_config=copy.deepcopy(cfg),
        tokenizer=None,
        device="cpu",
    ).eval()
    bridge.adapter.setup_component_testing(hf_model, bridge_model=bridge)
    return bridge, hf_reference


class TestGlmMoeDsaBridge:
    def test_bridge_structure(self) -> None:
        bridge, _ = tiny_glm_moe_dsa_bridge()

        assert len(bridge.blocks) == 3
        assert hasattr(bridge, "embed")
        assert hasattr(bridge, "unembed")
        assert hasattr(bridge, "ln_final")
        # final_rms -> the final norm is selected as an RMSNorm bridge
        assert isinstance(bridge.ln_final, RMSNormalizationBridge)
        # positional_embedding_type == "rotary" -> a rotary embedding bridge is
        # installed and exposes cos/sin hooks the attention consumes
        assert isinstance(bridge.rotary_emb, RotaryEmbeddingBridge)
        assert hasattr(bridge.rotary_emb, "hook_cos")
        assert hasattr(bridge.rotary_emb, "hook_sin")

    def test_forward_matches_hf(self) -> None:
        bridge, hf_reference = tiny_glm_moe_dsa_bridge()
        tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])

        with torch.no_grad():
            bridge_out = bridge(tokens)
            hf_out = hf_reference(tokens).logits

        assert bridge_out.shape == (1, 8, 128)
        assert not torch.isnan(bridge_out).any()
        assert not torch.isinf(bridge_out).any()
        max_diff = (bridge_out - hf_out).abs().max().item()
        # GlmMoeDsaAttentionBridge reimplements the full forward pass
        # (white-box attention), so small numerical differences are expected.
        # The DSA top-k routing can amplify these.  2e-3 catches real
        # regressions while accepting the white-box inaccuracy.
        assert max_diff < 2e-3, f"Bridge vs HF max diff = {max_diff}"

    def test_cached_greedy_generation_matches_hf(self) -> None:
        bridge, hf_reference = tiny_glm_moe_dsa_bridge()
        prompt = torch.tensor([[5, 6, 7, 8, 9, 10, 11, 12]])

        with torch.no_grad():
            hf_tokens = hf_reference.generate(
                prompt, max_new_tokens=8, min_new_tokens=8, do_sample=False, pad_token_id=0
            )
        bridge_tokens = bridge.generate(
            prompt,
            max_new_tokens=8,
            do_sample=False,
            stop_at_eos=False,
            use_past_kv_cache=True,
            verbose=False,
            return_type="tokens",
        )

        assert torch.equal(bridge_tokens, hf_tokens)

    def test_run_with_cache_captures_mla_and_dsa_hooks(self) -> None:
        bridge, _ = tiny_glm_moe_dsa_bridge()
        tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])

        _, cache = bridge.run_with_cache(tokens)

        assert "blocks.0.attn.hook_q_latent" in cache
        assert "blocks.0.attn.hook_kv_latent" in cache
        assert "blocks.0.attn.hook_topk_indices" in cache
        assert "blocks.0.attn.hook_dsa_mask" in cache
        assert "blocks.0.mlp.hook_in" in cache
        assert "blocks.1.mlp.shared_experts.hook_out" in cache
        assert cache["blocks.0.attn.hook_topk_indices"].shape[-1] == 4
        dsa_mask = cache["blocks.0.attn.hook_dsa_mask"]
        assert torch.isneginf(dsa_mask).any()
        assert (dsa_mask == 0).any()


LEFT_PADDED_TOKENS = torch.tensor([[1, 2, 3, 4, 5, 6], [0, 0, 0, 7, 8, 9]])
LEFT_PADDED_MASK = torch.tensor([[1, 1, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1]])
SCORES = "blocks.0.attn.hook_attn_scores"
PATTERN = "blocks.0.attn.hook_pattern"
DSA_MASK = "blocks.0.attn.hook_dsa_mask"


@pytest.fixture(scope="module")
def tiny_glm_moe_dsa_bridge_compat() -> TransformerBridge:
    """Compatibility-mode bridge, built separately so it shares no state with the native one."""
    bridge, _ = tiny_glm_moe_dsa_bridge()
    bridge.enable_compatibility_mode(no_processing=True, disable_warnings=True)
    return bridge


def _run_left_padded(bridge: TransformerBridge) -> ActivationCache:
    with torch.no_grad():
        _, cache = bridge.run_with_cache(
            LEFT_PADDED_TOKENS,
            attention_mask=LEFT_PADDED_MASK,
            names_filter=[SCORES, PATTERN, DSA_MASK],
        )
    return cache


class TestGlmMoeDsaLeftPaddingSentinel:
    def test_compat_mode_reports_padded_keys_as_negative_infinity(
        self, tiny_glm_moe_dsa_bridge_compat: TransformerBridge
    ) -> None:
        """HF pads with finfo.min; compatibility mode must hand the hooks -inf instead."""
        cache = _run_left_padded(tiny_glm_moe_dsa_bridge_compat)
        scores, pattern = cache[SCORES], cache[PATTERN]

        pad_keys = ~LEFT_PADDED_MASK.bool()[:, None, None, :].expand_as(scores)
        assert pad_keys.any()
        assert torch.isneginf(scores[pad_keys]).all()

        pad_queries = ~LEFT_PADDED_MASK.bool()[:, None, :, None].expand_as(pattern)
        assert torch.isfinite(pattern).all()
        # Fully masked rows: HookedTransformer zeroes them, so no head statistic
        # computed over a left-padded batch picks up phantom uniform mass.
        assert (pattern[pad_queries] == 0).all()
        real_rows = pattern[1, :, 3:, :].sum(-1)
        torch.testing.assert_close(real_rows, torch.ones_like(real_rows))

    def test_compat_mode_keeps_the_dsa_routing_mask(
        self, tiny_glm_moe_dsa_bridge_compat: TransformerBridge
    ) -> None:
        """The architecture's own top-k mask is unrelated to the padding sentinel."""
        dsa_mask = _run_left_padded(tiny_glm_moe_dsa_bridge_compat)[DSA_MASK]

        assert torch.isneginf(dsa_mask).any()
        assert (dsa_mask == 0).any()

    def test_left_padded_batch_matches_hf_on_real_tokens(self) -> None:
        bridge, hf_reference = tiny_glm_moe_dsa_bridge()

        with torch.no_grad():
            bridge_out = bridge(LEFT_PADDED_TOKENS, attention_mask=LEFT_PADDED_MASK)
            hf_out = hf_reference(LEFT_PADDED_TOKENS, attention_mask=LEFT_PADDED_MASK).logits

        assert not torch.isnan(bridge_out).any()
        real = LEFT_PADDED_MASK.bool()
        max_diff = (bridge_out[real] - hf_out[real]).abs().max().item()
        assert max_diff < 2e-3, f"Bridge vs HF max diff = {max_diff}"

    def test_native_mode_keeps_the_huggingface_sentinel(self) -> None:
        """Only compatibility mode rewrites the sentinel; native mode stays HF-shaped."""
        bridge, _ = tiny_glm_moe_dsa_bridge()
        scores = _run_left_padded(bridge)[SCORES]

        pad_keys = ~LEFT_PADDED_MASK.bool()[:, None, None, :].expand_as(scores)
        routed_out = torch.isneginf(scores)
        padded_only = pad_keys & ~routed_out
        assert padded_only.any()
        assert (scores[padded_only] == torch.finfo(scores.dtype).min).all()


def _select_every_key(indices: torch.Tensor, hook) -> torch.Tensor:
    return torch.arange(6).expand(*indices.shape[:-1], 6)


def _select_no_key(indices: torch.Tensor, hook) -> torch.Tensor:
    return torch.full_like(indices, -1)


def _select_last_key(indices: torch.Tensor, hook) -> torch.Tensor:
    return torch.full_like(indices, 5)


def _open_mask(mask: torch.Tensor, hook) -> torch.Tensor:
    return torch.zeros_like(mask)


def _close_mask(mask: torch.Tensor, hook) -> torch.Tensor:
    return torch.full_like(mask, -torch.inf)


@pytest.fixture(scope="module")
def bridge() -> TransformerBridge:
    return tiny_glm_moe_dsa_bridge()[0]


needs_topk_only_masking = pytest.mark.skipif(
    not _TOPK_ONLY_MASKING, reason="needs the GLM-MoE-DSA indexer of transformers >= 5.26"
)


class TestGlmMoeDsaEditedSelection:
    """An edited selection stays inside the keys that the indexer could offer each query."""

    CAUSAL = torch.ones(6, 6, dtype=torch.bool).tril()
    REAL = LEFT_PADDED_MASK.bool()
    # Real queries see earlier real tokens; padding queries see nothing.
    PADDED_VISIBLE = CAUSAL & REAL[:, None, :] & REAL[:, :, None]

    @staticmethod
    def _run(bridge: TransformerBridge, hook_name: str, tokens, edits=(), **kwargs) -> dict:
        """The values at one attention hook of every layer."""
        values = {}

        def keep(value, hook):
            values[hook.name] = value.detach().clone()

        hooks = [*edits, *((f"blocks.{layer}.attn.{hook_name}", keep) for layer in range(3))]
        with torch.no_grad(), bridge.hooks(fwd_hooks=hooks):
            bridge.original_model(tokens, **kwargs)
        assert len(values) == 3
        return values

    @classmethod
    def _patterns(cls, bridge: TransformerBridge, edit, tokens, layers=(0, 1, 2), **kwargs) -> dict:
        edited = "hook_topk_indices" if "key" in edit.__name__ else "hook_dsa_mask"
        edits = [(f"blocks.{layer}.attn.{edited}", edit) for layer in layers]
        return cls._run(bridge, "hook_pattern", tokens, edits, **kwargs)

    @staticmethod
    def _assert_inside(patterns: dict, visible: torch.Tensor) -> None:
        for name, pattern in patterns.items():
            rows = visible.any(-1)[:, None].expand(pattern.shape[:-1])
            outside = ~visible[:, None].expand_as(pattern) & rows[..., None]
            assert outside.any()
            assert (pattern[outside] == 0).all(), name
            total = pattern.sum(-1)[rows]
            torch.testing.assert_close(total, torch.ones_like(total))

    @pytest.mark.parametrize(
        "edit",
        [
            _select_every_key,
            _open_mask,
            pytest.param(_select_no_key, marks=needs_topk_only_masking),
            pytest.param(_select_last_key, marks=needs_topk_only_masking),
            pytest.param(_close_mask, marks=needs_topk_only_masking),
        ],
    )
    def test_left_padded_batch(self, bridge: TransformerBridge, edit) -> None:
        patterns = self._patterns(bridge, edit, LEFT_PADDED_TOKENS, attention_mask=LEFT_PADDED_MASK)
        self._assert_inside(patterns, self.PADDED_VISIBLE)

    def test_a_shared_layer_limits_the_selection_it_inherits(
        self, bridge: TransformerBridge
    ) -> None:
        patterns = self._patterns(
            bridge,
            _select_every_key,
            LEFT_PADDED_TOKENS,
            layers=(0,),
            attention_mask=LEFT_PADDED_MASK,
        )
        self._assert_inside(patterns, self.PADDED_VISIBLE)

    @needs_topk_only_masking
    @pytest.mark.parametrize("edit", [_open_mask, _close_mask])
    def test_static_cache(self, bridge: TransformerBridge, edit) -> None:
        """The slots that a static cache has not filled yet stay closed too."""
        cache = StaticCache(config=bridge.original_model.config, max_cache_len=10)
        kwargs = dict(cache=cache, use_cache=True)
        patterns = self._patterns(
            bridge, edit, LEFT_PADDED_TOKENS, attention_mask=LEFT_PADDED_MASK, **kwargs
        )
        visible = torch.zeros(2, 6, 10, dtype=torch.bool)
        visible[:, :, :6] = self.PADDED_VISIBLE
        self._assert_inside(patterns, visible)

        mask = torch.cat([LEFT_PADDED_MASK, torch.ones(2, 1, dtype=LEFT_PADDED_MASK.dtype)], dim=1)
        patterns = self._patterns(
            bridge, edit, torch.tensor([[20], [21]]), attention_mask=mask, **kwargs
        )
        visible = torch.zeros(2, 1, 10, dtype=torch.bool)
        visible[:, 0, :7] = mask.bool()
        self._assert_inside(patterns, visible)

    @needs_topk_only_masking
    @pytest.mark.parametrize(
        "edit", [_select_every_key, _select_no_key, _select_last_key, _open_mask, _close_mask]
    )
    def test_packed_sequences(self, bridge: TransformerBridge, edit) -> None:
        patterns = self._patterns(
            bridge,
            edit,
            torch.arange(1, 7)[None],
            position_ids=torch.tensor([[0, 1, 0, 1, 2, 3]]),
            cu_seq_lens_q=torch.tensor([0, 2, 6], dtype=torch.int32),
            use_cache=False,
        )
        segment = torch.tensor([0, 0, 1, 1, 1, 1])
        self._assert_inside(patterns, (self.CAUSAL & (segment[:, None] == segment))[None])

    @needs_topk_only_masking
    @pytest.mark.parametrize("case", ["one_prompt", "left_padded", "static_cache", "packed"])
    def test_an_unedited_forward_keeps_hfs_masked_scores(self, monkeypatch, case) -> None:
        """Every key that HF masks holds HF's finfo.min, and no key holds -inf."""
        bridge, hf_reference = tiny_glm_moe_dsa_bridge()
        tokens, kwargs = torch.arange(1, 9)[None], {}
        if case in ("left_padded", "static_cache"):
            tokens, kwargs = LEFT_PADDED_TOKENS, dict(attention_mask=LEFT_PADDED_MASK)
        elif case == "packed":
            kwargs = dict(
                position_ids=torch.tensor([[0, 1, 0, 1, 2, 3, 4, 5]]),
                cu_seq_lens_q=torch.tensor([0, 2, 8], dtype=torch.int32),
                use_cache=False,
            )

        def cache() -> dict:
            if case != "static_cache":
                return {}
            return dict(cache=StaticCache(config=hf_reference.config, max_cache_len=10))

        modeling = importlib.import_module(type(hf_reference).__module__)
        build_mask, hf_masks = modeling.build_attention_mask_from_topk, []

        def keep_mask(*args, **kwargs):
            hf_masks.append(build_mask(*args, **kwargs))
            return hf_masks[-1]

        with monkeypatch.context() as patch, torch.no_grad():
            patch.setattr(modeling, "build_attention_mask_from_topk", keep_mask)
            hf_reference(tokens, **kwargs, **cache())
        scores = self._run(bridge, "hook_attn_scores", tokens, **kwargs, **cache())

        assert len(hf_masks) == len(scores)
        for hf_mask, values in zip(hf_masks, scores.values()):
            masked = torch.finfo(values.dtype).min
            closed = (hf_mask == masked).expand_as(values)
            assert closed.any()
            assert (values[closed] == masked).all()
            assert (values[~closed] > masked).all()

    @needs_topk_only_masking
    def test_only_an_emptied_query_gets_negative_infinity(self, bridge: TransformerBridge) -> None:
        def close_query_4(mask: torch.Tensor, hook) -> torch.Tensor:
            mask = mask.clone()
            mask[:, 4] = -torch.inf
            return mask

        edits = [("blocks.0.attn.hook_dsa_mask", close_query_4)]
        scores = self._run(
            bridge,
            "hook_attn_scores",
            LEFT_PADDED_TOKENS,
            edits,
            attention_mask=LEFT_PADDED_MASK,
        )
        expected = torch.zeros(2, 6, 6, dtype=torch.bool)
        expected[:, 4] = ~self.PADDED_VISIBLE[:, 4]
        assert torch.equal(torch.isneginf(scores[SCORES]), expected[:, None].expand(2, 4, 6, 6))
        assert not any(torch.isneginf(values).any() for values in list(scores.values())[1:])

    def test_an_emptied_selection_attends_to_nothing_in_compat_mode(
        self, tiny_glm_moe_dsa_bridge_compat: TransformerBridge
    ) -> None:
        patterns = self._patterns(
            tiny_glm_moe_dsa_bridge_compat,
            _close_mask,
            LEFT_PADDED_TOKENS,
            attention_mask=LEFT_PADDED_MASK,
        )
        assert all((pattern == 0).all() for pattern in patterns.values())
