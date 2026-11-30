"""Integration tests for the Direct Logit Attribution tool.

DLA decomposes the part of a logit that comes from the residual stream via the
unembedding *direction* ``W_U[:, token]``. The unembedding *bias* ``b_U`` is a
per-token constant that no component produces, so the exact correctness
invariant is::

    sum(component DLA for token) + b_U[token] == logit[token]

and, for a difference of two tokens, the two bias terms do **not** generally
cancel (gpt2's folded ``ln_final`` bias makes them differ), so::

    sum(component DLA, correct vs incorrect) == logit_diff - (b_U[c] - b_U[i])

We assert these for ``TransformerBridge``
(compatibility mode) — the latter is the reason issue #1263 exists.

These tests use cached GPT-2 and a randomly initialized Gemma 2 to cover both
ordinary logits and the pre-soft-cap attribution convention.
"""

import pytest

PROMPT = "The Eiffel Tower is in the city of"
CORRECT = " Paris"
INCORRECT = " London"


def _refs(model):
    """Reference values: (logit_correct, logit_incorrect, b_U[c], b_U[i])."""
    logits = model(PROMPT)
    if logits.ndim == 2:  # some Bridge configs may drop the batch dim
        logits = logits[None]
    c = model.to_single_token(CORRECT)
    i = model.to_single_token(INCORRECT)
    return (
        logits[0, -1, c].item(),
        logits[0, -1, i].item(),
        model.b_U[c].item(),
        model.b_U[i].item(),
    )


def _assert_complete_decomposition(model, unit):
    """sum(DLA) reconstructs the logit / logit-diff up to the b_U constant."""
    from transformer_lens.tools.analysis import direct_logit_attribution

    logit_c, logit_i, bu_c, bu_i = _refs(model)

    diff = direct_logit_attribution(
        model, PROMPT, answer_tokens=CORRECT, incorrect_tokens=INCORRECT, unit=unit
    )
    single = direct_logit_attribution(model, PROMPT, answer_tokens=CORRECT, unit=unit)

    # accumulated_resid ("layer") is cumulative: the last entry is the full
    # residual stream, so it (not the column sum) is the reconstruction.
    diff_total = diff.attribution[-1].sum() if unit == "layer" else diff.attribution.sum()
    single_total = single.attribution[-1].sum() if unit == "layer" else single.attribution.sum()

    assert diff_total.item() == pytest.approx((logit_c - logit_i) - (bu_c - bu_i), abs=1e-2)
    assert single_total.item() == pytest.approx(logit_c - bu_c, abs=1e-2)


class TestDirectLogitAttributionCore:
    """Core DLA behavior (labels, decomposition, cache reuse) on the bridge."""

    @pytest.mark.parametrize("unit", ["component", "layer", "head"])
    def test_decomposition_reconstructs_logit(self, gpt2_bridge_compat, unit):
        _assert_complete_decomposition(gpt2_bridge_compat, unit)

    def test_component_labels_and_shape(self, gpt2_bridge_compat):
        from transformer_lens.tools.analysis import direct_logit_attribution

        res = direct_logit_attribution(
            gpt2_bridge_compat,
            PROMPT,
            answer_tokens=CORRECT,
            incorrect_tokens=INCORRECT,
            unit="component",
        )
        assert res.unit == "component"
        assert res.attribution.shape[0] == len(res.labels)
        # Embedding term(s) plus each layer's attn_out and mlp_out.
        assert "embed" in res.labels
        assert (
            sum(label.endswith("_attn_out") for label in res.labels)
            == gpt2_bridge_compat.cfg.n_layers
        )
        assert (
            sum(label.endswith("_mlp_out") for label in res.labels)
            == gpt2_bridge_compat.cfg.n_layers
        )

    def test_head_labels_include_remainder(self, gpt2_bridge_compat):
        from transformer_lens.tools.analysis import direct_logit_attribution

        res = direct_logit_attribution(
            gpt2_bridge_compat, PROMPT, answer_tokens=CORRECT, unit="head"
        )
        assert (
            len(res.labels) == gpt2_bridge_compat.cfg.n_layers * gpt2_bridge_compat.cfg.n_heads + 1
        )
        assert res.labels[-1] == "remainder"

    def test_reuses_precomputed_cache(self, gpt2_bridge_compat):
        from transformer_lens.tools.analysis import direct_logit_attribution

        logit_c, _, bu_c, _ = _refs(gpt2_bridge_compat)
        _, cache = gpt2_bridge_compat.run_with_cache(PROMPT)
        res = direct_logit_attribution(gpt2_bridge_compat, answer_tokens=CORRECT, cache=cache)
        assert res.attribution.sum().item() == pytest.approx(logit_c - bu_c, abs=1e-2)

    def test_pos_none_keeps_position_axis(self, gpt2_bridge_compat):
        from transformer_lens.tools.analysis import direct_logit_attribution

        n_tokens = gpt2_bridge_compat.to_tokens(PROMPT).shape[1]
        res = direct_logit_attribution(
            gpt2_bridge_compat, PROMPT, answer_tokens=CORRECT, unit="component", pos=None
        )
        assert res.attribution.ndim == 3  # [component, batch, pos]
        assert res.attribution.shape[-1] == n_tokens

    def test_top_returns_sorted_pairs(self, gpt2_bridge_compat):
        from transformer_lens.tools.analysis import direct_logit_attribution

        res = direct_logit_attribution(
            gpt2_bridge_compat,
            PROMPT,
            answer_tokens=CORRECT,
            incorrect_tokens=INCORRECT,
            unit="head",
        )
        top = res.top(3)
        assert len(top) == 3
        values = [v for _, v in top]
        assert values == sorted(values, reverse=True)


class TestDirectLogitAttributionBridge:
    """The point of #1263: DLA must work on TransformerBridge."""

    @pytest.mark.parametrize("unit", ["component", "head"])
    def test_decomposition_reconstructs_logit(self, gpt2_bridge_compat, unit):
        _assert_complete_decomposition(gpt2_bridge_compat, unit)


def test_dla_attributes_pre_softcap_logits():
    import torch
    from transformers import Gemma2Config, Gemma2ForCausalLM

    from transformer_lens.model_bridge.sources import build_bridge_from_module
    from transformer_lens.tools.analysis import direct_logit_attribution

    cap = 0.1
    config = Gemma2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        query_pre_attn_scalar=8,
        max_position_embeddings=32,
        sliding_window=8,
        final_logit_softcapping=cap,
    )
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        hf = Gemma2ForCausalLM(config).eval()
    bridge = build_bridge_from_module(
        hf, "Gemma2ForCausalLM", hf_config=config, device="cpu", dtype=torch.float32
    ).eval()
    bridge.enable_compatibility_mode(center_unembed=False)
    tokens = torch.tensor([[2, 3, 4, 5]])

    with torch.no_grad():
        logits, cache = bridge.run_with_cache(tokens)
        pre_cap = cache["unembed.hook_out"][0, -1]
        post_cap = logits[0, -1]
        torch.testing.assert_close(post_cap, cap * torch.tanh(pre_cap / cap))
        answer, incorrect = int(pre_cap.argmax()), int(pre_cap.argmin())
        bias_diff = bridge.b_U[answer] - bridge.b_U[incorrect]
        expected = pre_cap[answer] - pre_cap[incorrect] - bias_diff
        capped_diff = post_cap[answer] - post_cap[incorrect] - bias_diff
        assert (expected - capped_diff).abs().item() > 1e-2

        by_prompt = direct_logit_attribution(
            bridge, tokens, answer_tokens=answer, incorrect_tokens=incorrect
        )
        by_cache = direct_logit_attribution(
            bridge, cache=cache, answer_tokens=answer, incorrect_tokens=incorrect
        )
        torch.testing.assert_close(by_prompt.attribution.sum(), expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(by_cache.attribution, by_prompt.attribution)


class TestDirectLogitAttributionBridgeGuards:
    """Guards required for correctness on TransformerBridge (from PR #1316).

    Without compatibility mode the projection direction is wrong on a Bridge and
    DLA would silently return incorrect numbers — verify the explicit refusal.
    """

    def test_non_compat_bridge_raises(self, gpt2_bridge):
        from transformer_lens.tools.analysis import direct_logit_attribution

        with pytest.raises(ValueError, match="compatibility mode"):
            direct_logit_attribution(gpt2_bridge, PROMPT, answer_tokens=CORRECT)


class TestDirectLogitAttributionValidation:
    def test_invalid_unit_raises(self, gpt2_bridge_compat):
        from transformer_lens.tools.analysis import direct_logit_attribution

        with pytest.raises(ValueError, match="unit must be one of"):
            direct_logit_attribution(
                gpt2_bridge_compat, PROMPT, answer_tokens=CORRECT, unit="neuron"
            )

    def test_missing_answer_tokens_raises(self, gpt2_bridge_compat):
        from transformer_lens.tools.analysis import direct_logit_attribution

        with pytest.raises(ValueError, match="answer_tokens is required"):
            direct_logit_attribution(gpt2_bridge_compat, PROMPT)

    def test_missing_input_and_cache_raises(self, gpt2_bridge_compat):
        from transformer_lens.tools.analysis import direct_logit_attribution

        with pytest.raises(ValueError, match="either `input`"):
            direct_logit_attribution(gpt2_bridge_compat, answer_tokens=CORRECT)


@pytest.mark.slow
@pytest.mark.parametrize(
    "model_name, reason",
    [
        ("hf-internal-testing/tiny-random-BertForMaskedLM", r"mounts \['mlm_head'\]"),
        (
            "onnx-internal-testing/tiny-random-Gemma3nForConditionalGeneration",
            r"blocks.0 \(AltUpBlockBridge\) carries a stack",
        ),
    ],
)
def test_bridges_with_another_readout_are_refused_before_any_forward(
    model_name, reason, monkeypatch
):
    import torch

    from transformer_lens.model_bridge import TransformerBridge
    from transformer_lens.tools.analysis import direct_logit_attribution

    model = TransformerBridge.boot_transformers(model_name, device="cpu", dtype=torch.float32)
    model.enable_compatibility_mode()

    def forward_ran(*args, **kwargs):
        raise AssertionError("the model was run before the readout-path check")

    monkeypatch.setattr(model, "run_with_cache", forward_ran)
    with pytest.raises(ValueError, match=reason):
        direct_logit_attribution(model, PROMPT, answer_tokens=5, incorrect_tokens=6)
