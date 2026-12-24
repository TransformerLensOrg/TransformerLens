"""Tiny from_config Lfm3 integration tests — CI coverage without a real checkpoint.

Builds tiny synthetic Lfm3 models (random CPU weights, no Hub download) with a
conv / full / conv / sliding layer mix and a sliding window shorter than the
test sequence, over every combination of ``use_sandwich_norm`` and
``use_attention_gate``. Asserts wiring, bridge-vs-HF forward parity and hook
coverage for the LFM3-specific paths (sandwich norms, per-head output gate).
"""

import copy

import pytest
import torch

pytest.importorskip("transformers.models.lfm3")

from transformers import AutoModelForCausalLM  # noqa: E402
from transformers.models.lfm3 import Lfm3Config  # noqa: E402

from transformer_lens.model_bridge.bridge import TransformerBridge  # noqa: E402
from transformer_lens.model_bridge.generalized_components import (  # noqa: E402
    Lfm2ShortConvBridge,
    PositionEmbeddingsAttentionBridge,
    RMSNormalizationBridge,
)
from transformer_lens.model_bridge.sources._bridge_builder import (  # noqa: E402
    build_bridge_config_from_hf,
)
from transformer_lens.model_bridge.supported_architectures.lfm3 import (  # noqa: E402
    Lfm3ArchitectureAdapter,
)

LAYERS = ["conv", "full_attention", "conv", "sliding_attention"]
CONV_LAYERS = [0, 2]
ATTN_LAYERS = [1, 3]
SLIDING_LAYER = 3
SLIDING_WINDOW = 3
N_HEADS = 4
SEQ_LEN = 8  # > SLIDING_WINDOW so the sliding mask is exercised

# Released checkpoints use "default" rope on both attention types; the HF
# config default is "proportional" with partial_rotary_factor on full attention.
CHECKPOINT_ROPE = {
    "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1e6, "rope_type": "default"},
    "sliding_attention": {"rope_theta": 1e4, "rope_type": "default"},
}


class _Tok:
    pass


def _make_pair(
    use_sandwich_norm: bool, use_attention_gate: bool, rope_parameters: dict | None = None
) -> tuple[TransformerBridge, torch.nn.Module]:
    """A bridge and an eager HF copy taken before the bridge installs itself in the HF tree.

    ``bridge.original_model`` runs the bridge's own attention, so parity against it would
    compare the reimplementation with itself.
    """
    torch.manual_seed(0)
    cfg = Lfm3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=len(LAYERS),
        layer_types=LAYERS,
        num_attention_heads=N_HEADS,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=SLIDING_WINDOW,
        rope_parameters=rope_parameters,
        use_sandwich_norm=use_sandwich_norm,
        use_attention_gate=use_attention_gate,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    cfg.architectures = ["Lfm3ForCausalLM"]
    hf = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager").to(torch.float32).eval()
    reference = copy.deepcopy(hf)
    bridge_cfg = build_bridge_config_from_hf(
        hf.config, "Lfm3ForCausalLM", "lfm3-tiny", torch.float32
    )
    bridge = TransformerBridge(hf, Lfm3ArchitectureAdapter(bridge_cfg), tokenizer=_Tok())
    return bridge, reference


def _make_bridge(
    use_sandwich_norm: bool, use_attention_gate: bool, rope_parameters: dict | None = None
) -> TransformerBridge:
    return _make_pair(use_sandwich_norm, use_attention_gate, rope_parameters)[0]


FLAG_COMBOS = [(True, True), (True, False), (False, True), (False, False)]


@pytest.fixture(
    scope="module",
    params=FLAG_COMBOS,
    ids=lambda p: f"sandwich={p[0]}-gate={p[1]}",
)
def bridge_and_reference(request):
    return _make_pair(*request.param)


@pytest.fixture(scope="module")
def bridge(bridge_and_reference):
    return bridge_and_reference[0]


@pytest.fixture(scope="module")
def hf_reference(bridge_and_reference):
    """Unwrapped eager HF model with the bridge's weights."""
    return bridge_and_reference[1]


@pytest.fixture(scope="module")
def full_bridge():
    """Both LFM3 features on — the released-checkpoint configuration."""
    return _make_bridge(True, True)


@pytest.fixture(scope="module")
def tokens():
    return torch.arange(1, SEQ_LEN + 1).unsqueeze(0)


class TestLfm3TinyStructure:
    def test_block_count(self, bridge):
        assert len(bridge.blocks) == len(LAYERS)

    def test_conv_blocks(self, bridge):
        for i in CONV_LAYERS:
            assert isinstance(bridge.blocks[i].conv, Lfm2ShortConvBridge)

    def test_attention_blocks(self, bridge):
        for i in ATTN_LAYERS:
            assert isinstance(bridge.blocks[i].attn, PositionEmbeddingsAttentionBridge)

    def test_flags_and_layer_types_propagated(self, bridge):
        hf_cfg = bridge.original_model.config
        assert bridge.cfg.use_sandwich_norm == hf_cfg.use_sandwich_norm
        assert bridge.cfg.use_attention_gate == hf_cfg.use_attention_gate
        assert bridge.cfg.layer_types == LAYERS
        assert bridge.cfg.sliding_window == hf_cfg.sliding_window == SLIDING_WINDOW

    def test_sandwich_norms_mapped_only_when_enabled(self, bridge):
        for block in bridge.blocks:
            for key in ("ln1_post", "ln2_post"):
                if bridge.cfg.use_sandwich_norm:
                    assert isinstance(getattr(block, key), RMSNormalizationBridge)
                else:
                    assert key not in block._modules

    def test_gate_mapped_only_when_enabled(self, bridge):
        for i in ATTN_LAYERS:
            attn = bridge.blocks[i].attn
            if bridge.cfg.use_attention_gate:
                # The bridge installs itself in the HF tree in place of g_proj.
                assert bridge.original_model.model.layers[i].self_attn.g_proj is attn.gate
                assert attn.gate.original_component.weight.shape == (N_HEADS, 64)
            else:
                assert "gate" not in attn._modules

    def test_d_mlp_matches_hf_mlp_width(self, bridge):
        assert bridge.cfg.d_mlp == bridge.original_model.model.layers[0].feed_forward.w2.in_features


class TestLfm3TinyForwardPass:
    def test_reference_is_unwrapped(self, bridge, hf_reference):
        """The parity reference must run HF's own modules, not the bridge's."""
        assert hf_reference is not bridge.original_model
        for i in ATTN_LAYERS:
            assert type(hf_reference.model.layers[i].self_attn).__module__.startswith(
                "transformers."
            )

    def test_forward_matches_hf(self, bridge, hf_reference, tokens):
        with torch.no_grad():
            bridge_out = bridge(tokens)
            hf_out = hf_reference(tokens).logits
        torch.testing.assert_close(bridge_out.float(), hf_out.float(), rtol=1e-5, atol=1e-5)

    def test_forward_matches_hf_with_checkpoint_rope(self, tokens):
        bridge, hf_reference = _make_pair(True, True, rope_parameters=CHECKPOINT_ROPE)
        with torch.no_grad():
            bridge_out = bridge(tokens)
            hf_out = hf_reference(tokens).logits
        torch.testing.assert_close(bridge_out.float(), hf_out.float(), rtol=1e-5, atol=1e-5)

    def test_greedy_generation_matches_hf(self, bridge, hf_reference):
        """Exercises the shared cache across conv states, sliding and full KV."""
        prompt = torch.tensor([[3, 4, 5, 6]])
        with torch.no_grad():
            # No real tokenizer: disable EOS stopping on both sides.
            bridge_out = bridge.generate(
                prompt, max_new_tokens=6, do_sample=False, stop_at_eos=False, verbose=False
            )
            hf_out = hf_reference.generate(
                prompt, max_new_tokens=6, min_new_tokens=6, do_sample=False
            )
        assert torch.equal(bridge_out, hf_out)

    def test_no_nan_longer_sequence(self, bridge):
        with torch.no_grad():
            out = bridge(torch.arange(1, 33).unsqueeze(0))
        assert not torch.isnan(out).any()


class TestLfm3TinyHooks:
    def test_block_and_submodule_hooks_fire(self, full_bridge, tokens):
        with torch.no_grad():
            _, cache = full_bridge.run_with_cache(tokens)
        for i in range(len(LAYERS)):
            assert f"blocks.{i}.hook_out" in cache
            assert f"blocks.{i}.ln1_post.hook_out" in cache
            assert f"blocks.{i}.ln2_post.hook_out" in cache
        for i in CONV_LAYERS:
            for submod in ("in", "conv", "out"):
                assert f"blocks.{i}.conv.{submod}.hook_out" in cache
        for i in ATTN_LAYERS:
            for submod in ("q", "k", "v", "o", "q_norm", "k_norm", "gate"):
                assert f"blocks.{i}.attn.{submod}.hook_out" in cache
            assert cache[f"blocks.{i}.attn.hook_gate"].shape == (1, SEQ_LEN, N_HEADS)

    def test_attn_and_mlp_out_read_post_norms(self, full_bridge, tokens):
        with torch.no_grad():
            _, cache = full_bridge.run_with_cache(tokens)
        for i in ATTN_LAYERS:
            assert torch.equal(
                cache[f"blocks.{i}.hook_attn_out"], cache[f"blocks.{i}.ln1_post.hook_out"]
            )
        for i in range(len(LAYERS)):
            assert torch.equal(
                cache[f"blocks.{i}.hook_mlp_out"], cache[f"blocks.{i}.ln2_post.hook_out"]
            )

    def test_hook_z_is_gated_head_output(self, full_bridge, tokens):
        """hook_z must be what o_proj reads: the per-head output after the gate."""
        with torch.no_grad():
            _, cache = full_bridge.run_with_cache(tokens)
        i = ATTN_LAYERS[0]
        z = cache[f"blocks.{i}.attn.hook_z"].reshape(1, SEQ_LEN, N_HEADS, -1)
        pattern = cache[f"blocks.{i}.attn.hook_pattern"]
        v = cache[f"blocks.{i}.attn.v.hook_out"].reshape(1, SEQ_LEN, 2, -1)
        v = v.repeat_interleave(N_HEADS // 2, dim=2)  # GQA expand
        ungated = torch.einsum("bhqk,bkhd->bqhd", pattern, v)
        gate = torch.sigmoid(cache[f"blocks.{i}.attn.hook_gate"]).unsqueeze(-1)
        torch.testing.assert_close(z, ungated * gate)

    def test_gate_hook_intervention_changes_output(self, full_bridge, tokens):
        """Saturating every gate open must change logits, proving the gate is live."""
        name = f"blocks.{ATTN_LAYERS[0]}.attn.hook_gate"
        with torch.no_grad():
            clean = full_bridge(tokens)
            patched = full_bridge.run_with_hooks(
                tokens, fwd_hooks=[(name, lambda t, hook: torch.full_like(t, 50.0))]
            )
        assert not torch.allclose(clean, patched)

    def test_sliding_layer_pattern_respects_window(self, full_bridge, tokens):
        with torch.no_grad():
            _, cache = full_bridge.run_with_cache(tokens)
        pattern = cache[f"blocks.{SLIDING_LAYER}.attn.hook_pattern"][0]
        q = torch.arange(SEQ_LEN).unsqueeze(1)
        k = torch.arange(SEQ_LEN).unsqueeze(0)
        outside = (k > q) | (q - k >= SLIDING_WINDOW)
        assert pattern[:, outside].abs().max().item() == 0.0
        full_pattern = cache[f"blocks.{ATTN_LAYERS[0]}.attn.hook_pattern"][0]
        assert full_pattern[:, (q - k >= SLIDING_WINDOW)].abs().max().item() > 0.0


class TestLfm3TinyResidDecomposition:
    """Conv blocks write ``post_operator_norm(conv_out)`` when sandwich norms are on."""

    def test_decompose_resid_sums_to_resid(self, bridge, tokens):
        with torch.no_grad():
            _, cache = bridge.run_with_cache(tokens)
        n_layers = len(LAYERS)
        stack, labels = cache.decompose_resid(n_layers, return_labels=True)
        for i in CONV_LAYERS:
            assert f"{i}_conv_out" in labels
        torch.testing.assert_close(stack.sum(0), cache["ln_final.hook_in"])

    def test_conv_row_is_post_norm_output(self, bridge, tokens):
        with torch.no_grad():
            _, cache = bridge.run_with_cache(tokens)
        stack, labels = cache.decompose_resid(len(LAYERS), return_labels=True)
        for i in CONV_LAYERS:
            source = (
                f"blocks.{i}.ln1_post.hook_out"
                if bridge.cfg.use_sandwich_norm
                else f"blocks.{i}.conv.hook_out"
            )
            assert torch.equal(stack[labels.index(f"{i}_conv_out")], cache[source])

    def test_full_resid_decomposition_sums_to_resid(self, bridge, tokens):
        with torch.no_grad():
            _, cache = bridge.run_with_cache(tokens)
        n_layers = len(LAYERS)
        for expand_neurons in (True, False):
            stack = cache.get_full_resid_decomposition(n_layers, expand_neurons=expand_neurons)
            torch.testing.assert_close(
                stack.sum(0), cache["ln_final.hook_in"], rtol=1e-4, atol=1e-4
            )


class TestLfm3TinySplitInputGate:
    """With use_attn_in / use_split_qkv_input, the gate reads the forked per-head input."""

    @pytest.mark.parametrize(
        "flag, hook", [("use_attn_in", "hook_attn_in"), ("use_split_qkv_input", "hook_q_input")]
    )
    def test_split_input_matches_default_forward(self, flag, hook, tokens):
        bridge = _make_bridge(True, True)
        with torch.no_grad():
            clean = bridge(tokens)
            setattr(bridge.cfg, flag, True)
            split = bridge(tokens)
        torch.testing.assert_close(split, clean, rtol=1e-5, atol=1e-5)

    @pytest.mark.parametrize(
        "flag, hook", [("use_attn_in", "hook_attn_in"), ("use_split_qkv_input", "hook_q_input")]
    )
    def test_patching_one_head_input_reaches_its_gate(self, flag, hook, tokens):
        bridge = _make_bridge(True, True)
        setattr(bridge.cfg, flag, True)
        layer, head = ATTN_LAYERS[0], 1
        name = f"blocks.{layer}.attn.{hook}"

        def zero_head(t, hook):
            t = t.clone()
            t[:, :, head, :] = 0.0
            return t

        with torch.no_grad():
            _, clean = bridge.run_with_cache(tokens, names_filter=f"blocks.{layer}.attn.hook_gate")
            with bridge.hooks(fwd_hooks=[(name, zero_head)]):
                _, patched = bridge.run_with_cache(
                    tokens, names_filter=f"blocks.{layer}.attn.hook_gate"
                )
        gate_clean = clean[f"blocks.{layer}.attn.hook_gate"]
        gate_patched = patched[f"blocks.{layer}.attn.hook_gate"]
        others = [h for h in range(N_HEADS) if h != head]
        # Zeroed input with no gate bias gives a zero logit for that head only.
        torch.testing.assert_close(
            gate_patched[..., head], torch.zeros_like(gate_patched[..., head])
        )
        assert not torch.allclose(gate_clean[..., head], gate_patched[..., head])
        torch.testing.assert_close(gate_patched[..., others], gate_clean[..., others])

    @pytest.mark.parametrize("flag", ["use_attn_in", "use_split_qkv_input"])
    def test_gate_projection_hook_keeps_its_shape(self, flag, tokens):
        bridge = _make_bridge(True, True)
        name = f"blocks.{ATTN_LAYERS[0]}.attn.gate.hook_out"
        with torch.no_grad():
            _, default = bridge.run_with_cache(tokens, names_filter=name)
            setattr(bridge.cfg, flag, True)
            _, split = bridge.run_with_cache(tokens, names_filter=name)
        torch.testing.assert_close(split[name], default[name], rtol=1e-5, atol=1e-5)
