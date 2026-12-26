"""Attention hooks on tiny from_config OPT, XGLM and GPT-Neo models, checked against HF."""

import copy
import warnings
from typing import Any, Callable

import pytest
import torch
from transformers import (
    GPTNeoConfig,
    GPTNeoForCausalLM,
    OPTConfig,
    OPTForCausalLM,
    XGLMConfig,
    XGLMForCausalLM,
)
from transformers.models.gpt_neo.modeling_gpt_neo import GPTNeoFlashAttention2
from transformers.utils.output_capturing import maybe_install_capturing_hooks

from tests.integration.model_bridge.helpers import patched_hf_softmax
from transformer_lens import ActivationCache, patching
from transformer_lens.model_bridge.sources import build_bridge_from_module

N_LAYERS = 2
N_HEADS = 4
SITES = [f"blocks.{i}.attn" for i in range(N_LAYERS)]
SHAPE: dict[str, Any] = dict(
    vocab_size=40, max_position_embeddings=16, attention_dropout=0.3, attn_implementation="eager"
)
# Initializer ranges are widened so the attention is far from uniform.
MODELS: dict[str, Callable[[], Any]] = {
    "opt": lambda: OPTForCausalLM(
        OPTConfig(
            hidden_size=32,
            word_embed_proj_dim=32,
            ffn_dim=48,
            num_hidden_layers=N_LAYERS,
            num_attention_heads=N_HEADS,
            dropout=0.0,
            init_std=0.3,
            **SHAPE,
        )
    ),
    "xglm": lambda: XGLMForCausalLM(
        XGLMConfig(
            d_model=32,
            ffn_dim=48,
            num_layers=N_LAYERS,
            attention_heads=N_HEADS,
            dropout=0.0,
            init_std=0.3,
            **SHAPE,
        )
    ),
    # Layer 1 is local attention: its window masks tokens that the causal mask allows.
    "gpt-neo": lambda: GPTNeoForCausalLM(
        GPTNeoConfig(
            hidden_size=32,
            num_layers=N_LAYERS,
            num_heads=N_HEADS,
            attention_types=[[["global", "local"], 1]],
            window_size=3,
            initializer_range=0.3,
            **SHAPE,
        )
    ),
}
TOKENS = torch.tensor([[7, 11, 12, 13, 14, 8], [1, 1, 21, 22, 23, 9]])
# The bridge derives position ids from a padding mask and HF does not, so pass them to both.
INPUTS: dict[str, dict[str, torch.Tensor]] = {
    "unpadded": {},
    "left-padded": {
        "attention_mask": torch.tensor([[1] * 6, [0, 0, 1, 1, 1, 1]]),
        "position_ids": torch.tensor([[0, 1, 2, 3, 4, 5], [0, 0, 0, 1, 2, 3]]),
    },
}
# The bridge's LayerNorm rounds differently from HF's.
TOLERANCE = {torch.float16: 5e-2, torch.float32: 1e-4, torch.float64: 1e-10}


def _bridge(reference: Any) -> Any:
    model = copy.deepcopy(reference)
    # As boot_transformers does, so that HF can record output_attentions.
    maybe_install_capturing_hooks(model)
    return build_bridge_from_module(
        model,
        type(reference).__name__,
        hf_config=copy.deepcopy(reference.config),
        tokenizer=None,
        dtype=reference.dtype,
        device="cpu",
    )


@pytest.fixture(scope="module", params=list(MODELS))
def reference(request):
    torch.manual_seed(0)
    model = MODELS[request.param]()
    model.config.architectures = [type(model).__name__]
    return model.eval()


@pytest.fixture(scope="module")
def bridge(reference):
    return _bridge(reference)


@pytest.fixture(params=list(INPUTS))
def inputs(request):
    return INPUTS[request.param]


def _logits(model: Any, inputs: Any = {}) -> torch.Tensor:
    """HF's logits, from a plain HF model or the one a bridge wraps."""
    with torch.no_grad():
        return model(TOKENS, **inputs).logits


def _assert_matches(actual: torch.Tensor, expected: torch.Tensor) -> None:
    torch.testing.assert_close(actual, expected, rtol=0, atol=TOLERANCE[expected.dtype])


def _attend_to_itself(pattern: torch.Tensor, hook: Any = None) -> torch.Tensor:
    """Every query reads only itself, which the causal mask and GPT-Neo's window allow."""
    return torch.eye(pattern.shape[-1], dtype=pattern.dtype).expand_as(pattern).clone()


def _double(scores: torch.Tensor, hook: Any = None) -> torch.Tensor:
    # Doubling HF's finite mask value would overflow.
    return scores.clamp(min=-1e4) * 2


class TestForwardEquivalence:
    # HF softmaxes OPT and GPT-Neo in float32 whatever the model's dtype, and XGLM in
    # float32 only for float16.
    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64], ids=str)
    def test_logits_are_hfs_eager_logits(self, reference, inputs, dtype):
        if isinstance(reference, OPTForCausalLM) and inputs and dtype == torch.float64:
            pytest.skip("HF's own logits are NaN: the mask overflows its float32 softmax")
        reference = copy.deepcopy(reference).to(dtype)
        logits = _logits(_bridge(reference).original_model, inputs)
        assert logits.isfinite().all()
        _assert_matches(logits, _logits(reference, inputs))

    @pytest.mark.parametrize("backend", ["sdpa", "flash_attention_2"])
    def test_other_backends_get_eager_attention(self, reference, inputs, backend):
        """Their masks are boolean, 2D under FlashAttention, or missing."""
        if not isinstance(reference, OPTForCausalLM):
            pytest.skip("HF picks no backend at run time for XGLM and GPT-Neo")
        model = copy.deepcopy(reference)
        # HF's own setter refuses FlashAttention without its package.
        model.config._attn_implementation = backend
        logits = _logits(_bridge(model).original_model, inputs)
        _assert_matches(logits, _logits(reference, inputs))

    def test_training_mode_applies_hfs_attention_dropout(self, reference):
        reference = copy.deepcopy(reference)
        for module in reference.modules():
            if hasattr(module, "resid_dropout"):
                module.resid_dropout.p = 0.0
        wrapped = _bridge(reference).original_model
        without_dropout = _logits(reference)
        torch.manual_seed(5)
        logits = _logits(wrapped.train())
        torch.manual_seed(5)
        expected = _logits(reference.train())
        assert not torch.allclose(expected, without_dropout)
        _assert_matches(logits, expected)

    def test_cached_steps_match_the_full_forward(self, reference, bridge, inputs):
        wrapped = bridge.original_model
        with torch.no_grad():
            first = wrapped(
                TOKENS[:, :4], use_cache=True, **{k: v[:, :4] for k, v in inputs.items()}
            )
            # The mask covers the cached tokens too; the position ids only the new ones.
            rest = {k: v[:, 4:] if k == "position_ids" else v for k, v in inputs.items()}
            second = wrapped(TOKENS[:, 4:], past_key_values=first.past_key_values, **rest)
        _assert_matches(second.logits, _logits(reference, inputs)[:, 4:])

    def test_hf_still_collects_the_attentions(self, reference, inputs):
        bridge = _bridge(reference)
        with torch.no_grad():
            # HF leaves its recording hooks on the model, so run it on a copy.
            expected = copy.deepcopy(reference)(TOKENS, output_attentions=True, **inputs)
            actual = bridge.original_model(TOKENS, output_attentions=True, **inputs)
        assert len(expected.attentions) == len(actual.attentions) == N_LAYERS
        for got, want in zip(actual.attentions, expected.attentions):
            _assert_matches(got, want)


class TestHooks:
    def test_hooks_hold_hfs_scores_and_pattern(self, reference, bridge, inputs):
        with torch.no_grad():
            _, cache = bridge.run_with_cache(TOKENS, **inputs)
        with patched_hf_softmax() as hf_scores:
            _logits(reference, inputs)
        assert len(hf_scores) == N_LAYERS
        for site, expected in zip(SITES, hf_scores):
            scores = cache[f"{site}.hook_attn_scores"]
            assert scores.shape == (2, N_HEADS, 6, 6)
            _assert_matches(scores, expected.view_as(scores))
            assert torch.equal(cache[f"{site}.hook_pattern"], scores.softmax(-1))

    @pytest.mark.parametrize("site", SITES)
    @pytest.mark.parametrize(
        "hook, edit, hf_edit",
        [
            ("hook_pattern", _attend_to_itself, "edit_pattern"),
            ("hook_attn_scores", _double, "edit_scores"),
        ],
        ids=["pattern", "scores"],
    )
    def test_edit_matches_the_same_edit_on_hf(
        self, reference, bridge, inputs, site, hook, edit, hf_edit
    ):
        with torch.no_grad(), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            edited = bridge.run_with_hooks(TOKENS, fwd_hooks=[(f"{site}.{hook}", edit)], **inputs)
        assert not [w for w in caught if "edit is discarded" in str(w.message)]
        assert (edited - _logits(reference, inputs)).abs().max() > 1e-2
        with patched_hf_softmax(call=SITES.index(site), **{hf_edit: edit}):
            expected = _logits(reference, inputs)
        _assert_matches(edited, expected)

    @pytest.mark.parametrize("site", SITES)
    def test_backward_hooks_see_the_gradient(self, bridge, site):
        grads = {}

        def record(grad: torch.Tensor, hook: Any) -> None:
            grads[hook.name] = grad

        names = [f"{site}.hook_attn_scores", f"{site}.hook_pattern"]
        output = bridge.run_with_hooks(TOKENS, bwd_hooks=[(name, record) for name in names])
        output.square().sum().backward()
        bridge.zero_grad()
        assert sorted(grads) == names
        assert all(grad.abs().max() > 0 for grad in grads.values())

    @torch.no_grad()
    def test_pattern_patching_is_no_longer_refused(self, bridge):
        clean, corrupted = TOKENS[:1], TOKENS[:1].flip(-1)
        _, cache = bridge.run_with_cache(clean)

        def metric(logits: torch.Tensor) -> torch.Tensor:
            return logits[0, -1, 0] - logits[0, -1, 1]

        result = patching.get_act_patch_attn_head_pattern_all_pos(bridge, corrupted, cache, metric)
        assert result.shape == (N_LAYERS, N_HEADS)
        assert (result - metric(bridge(corrupted))).abs().max() > 1e-3

    def test_pattern_patching_is_refused_for_gpt_neo_flash_attention(self):
        """HF's FlashAttention class computes the attention itself, so the hooks never fire."""
        model = MODELS["gpt-neo"]().eval()
        for block in model.transformer.h:
            # Building the class needs the flash-attn package; the refusal comes before it runs.
            block.attn.attention.__class__ = GPTNeoFlashAttention2
        bridge = _bridge(model)
        cache = ActivationCache({}, bridge)
        with pytest.raises(ValueError, match="cannot be patched"):
            patching.get_act_patch_attn_head_pattern_all_pos(bridge, TOKENS, cache, torch.sum)
