"""Edits to hook_attn_scores and hook_pattern reach the output of attentions that HF computes.

The expected values come from plain HF models: their softmax is patched to make the same edit by
hand, or to record what it was given and what it returned.
"""

import copy
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    AutoModelForSeq2SeqLM,
    BertConfig,
    GPTJConfig,
    GPTNeoConfig,
    LEDConfig,
    OPTConfig,
    SwitchTransformersConfig,
    T5Config,
    XGLMConfig,
)

from transformer_lens.model_bridge.sources import build_bridge_from_module

TOKENS = torch.tensor([[2, 17, 42, 9, 7, 33, 5, 20], [3, 3, 11, 8, 25, 40, 2, 6]])
LEFT_PADDED = torch.tensor([[1] * 8, [0, 0, 1, 1, 1, 1, 1, 1]])
DECODER = {"input_ids": TOKENS}
SEQ2SEQ = {"input_ids": TOKENS, "decoder_input_ids": TOKENS[:, :5]}

DECODER_ATTENTIONS = ["blocks.0.attn", "blocks.1.attn"]
SEQ2SEQ_ATTENTIONS = ["encoder_blocks.0.attn", "encoder_blocks.1.attn"] + [
    f"decoder_blocks.{layer}.{kind}" for layer in range(2) for kind in ("self_attn", "cross_attn")
]

_T5 = dict(
    vocab_size=64, d_model=32, d_kv=8, d_ff=64, num_layers=2, num_heads=4, decoder_start_token_id=0
)
# architecture: (auto class, config, inputs, its attentions in the order HF runs them). The
# initializer ranges are widened so the attention is far from uniform.
MODELS: Dict[str, Tuple[Any, Any, Dict[str, torch.Tensor], List[str]]] = {
    "GPTNeoForCausalLM": (
        AutoModelForCausalLM,
        GPTNeoConfig(
            vocab_size=64,
            hidden_size=32,
            num_layers=2,
            num_heads=4,
            max_position_embeddings=32,
            attention_types=[[["global", "local"], 1]],
            window_size=3,
            initializer_range=0.5,
        ),
        DECODER,
        DECODER_ATTENTIONS,
    ),
    "GPTJForCausalLM": (
        AutoModelForCausalLM,
        GPTJConfig(
            vocab_size=64,
            n_positions=32,
            n_embd=32,
            n_layer=2,
            n_head=4,
            rotary_dim=4,
            initializer_range=0.5,
        ),
        DECODER,
        DECODER_ATTENTIONS,
    ),
    "OPTForCausalLM": (
        AutoModelForCausalLM,
        OPTConfig(
            vocab_size=64,
            hidden_size=32,
            ffn_dim=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            max_position_embeddings=32,
            word_embed_proj_dim=32,
            init_std=0.5,
        ),
        DECODER,
        DECODER_ATTENTIONS,
    ),
    # Softmaxes [batch * heads, q, k].
    "XGLMForCausalLM": (
        AutoModelForCausalLM,
        XGLMConfig(
            vocab_size=64,
            d_model=32,
            ffn_dim=64,
            num_layers=2,
            attention_heads=4,
            max_position_embeddings=32,
            init_std=0.5,
        ),
        DECODER,
        DECODER_ATTENTIONS,
    ),
    "BertForMaskedLM": (
        AutoModelForMaskedLM,
        BertConfig(
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=64,
            max_position_embeddings=32,
            initializer_range=0.5,
        ),
        DECODER,
        DECODER_ATTENTIONS,
    ),
    "T5ForConditionalGeneration": (
        AutoModelForSeq2SeqLM,
        T5Config(**_T5),
        SEQ2SEQ,
        SEQ2SEQ_ATTENTIONS,
    ),
    # Returns the position bias, not the weights, unless asked for them.
    "SwitchTransformersForConditionalGeneration": (
        AutoModelForSeq2SeqLM,
        SwitchTransformersConfig(**_T5, num_decoder_layers=2, num_experts=2),
        SEQ2SEQ,
        SEQ2SEQ_ATTENTIONS,
    ),
    # The encoder softmaxes a sliding window, [batch, pos, heads, window].
    "LEDForConditionalGeneration": (
        AutoModelForSeq2SeqLM,
        LEDConfig(
            vocab_size=64,
            d_model=32,
            encoder_layers=2,
            decoder_layers=2,
            encoder_attention_heads=4,
            decoder_attention_heads=4,
            encoder_ffn_dim=64,
            decoder_ffn_dim=64,
            max_encoder_position_embeddings=32,
            max_decoder_position_embeddings=32,
            attention_window=4,
            init_std=0.5,
        ),
        SEQ2SEQ,
        SEQ2SEQ_ATTENTIONS,
    ),
}


def _hf(architecture: str, dtype: torch.dtype = torch.float32) -> torch.nn.Module:
    auto_class, config, _, _ = MODELS[architecture]
    config = copy.deepcopy(config)
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        return auto_class.from_config(config).eval().to(dtype)


def _bridge(architecture: str, dtype: torch.dtype = torch.float32) -> Any:
    hf: Any = _hf(architecture, dtype)
    config = copy.deepcopy(hf.config)
    return build_bridge_from_module(hf, architecture, hf_config=config, device="cpu").eval()


@pytest.fixture(scope="module", params=list(MODELS))
def pair(request: Any) -> Tuple[str, Any, Any]:
    return request.param, _bridge(request.param), _hf(request.param)


Edit = Callable[[torch.Tensor], torch.Tensor]


def _run_hf(
    hf: Any,
    inputs: Dict[str, torch.Tensor],
    call: Optional[int] = None,
    edit_scores: Edit = lambda scores: scores,
    edit_pattern: Edit = lambda pattern: pattern,
) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
    """HF's logits with its ``call``-th attention softmax edited, and what each took and returned."""
    scores_seen: List[torch.Tensor] = []
    patterns_seen: List[torch.Tensor] = []
    softmax = torch.Tensor.softmax

    def edited(scores: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if scores.dim() == 3 and scores.shape[0] == len(TOKENS):  # the Switch router
            return softmax(scores, *args, **kwargs)
        shape = scores.shape
        by_head = scores.reshape(len(TOKENS), -1, *shape[-2:])
        this_call = len(scores_seen) == call
        scores_seen.append(by_head)
        by_head = edit_scores(by_head) if this_call else by_head
        pattern = softmax(by_head, *args, **kwargs)
        pattern = edit_pattern(pattern) if this_call else pattern
        patterns_seen.append(pattern)
        return pattern.reshape(shape)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.Tensor, "softmax", edited)
        logits = hf(**inputs).logits
    return logits, scores_seen, patterns_seen


def _halve(scores: torch.Tensor) -> torch.Tensor:
    return scores / 2


def _drop_head(pattern: torch.Tensor) -> torch.Tensor:
    pattern = pattern.clone()
    pattern[:, 1] = 0
    return pattern


@torch.no_grad()
def test_an_edit_does_what_the_same_edit_inside_hf_does(pair: Tuple[str, Any, Any]) -> None:
    architecture, bridge, hf = pair
    _, _, inputs, attentions = MODELS[architecture]
    unedited, scores_seen, _ = _run_hf(hf, inputs)
    assert len(scores_seen) == len(attentions)
    for call, attention in enumerate(attentions):
        for hook_name, edit, hf_edit in (
            ("hook_attn_scores", _halve, {"edit_scores": _halve}),
            ("hook_pattern", _drop_head, {"edit_pattern": _drop_head}),
        ):
            expected, _, _ = _run_hf(hf, inputs, call, **hf_edit)
            with bridge.hooks([(f"{attention}.{hook_name}", lambda t, hook: edit(t))]):
                logits = bridge.original_model(**inputs).logits
            where = f"{attention}.{hook_name}"
            torch.testing.assert_close(logits, expected, rtol=0, atol=1e-4, msg=where)
            assert (logits - unedited).abs().max() > 1e-2, where


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("architecture", list(MODELS))
@torch.no_grad()
def test_reading_the_hooks_changes_nothing(architecture: str, dtype: torch.dtype) -> None:
    _, _, inputs, attentions = MODELS[architecture]
    bridge = _bridge(architecture, dtype)
    expected = bridge.original_model(**inputs).logits
    _, scores_seen, patterns_seen = _run_hf(_hf(architecture, dtype), inputs)
    cache: Dict[str, torch.Tensor] = {}

    def read(tensor: torch.Tensor, hook: Any) -> None:
        cache[hook.name] = tensor.clone()

    is_attention_hook = lambda name: name.endswith(("hook_attn_scores", "hook_pattern"))
    with bridge.hooks([(is_attention_hook, read)]):
        logits = bridge.original_model(**inputs).logits
    assert torch.equal(logits, expected)
    tolerance = dict(rtol=1e-4, atol=1e-4) if dtype == torch.float32 else dict(rtol=0.1, atol=0.1)
    for attention, scores, pattern in zip(attentions, scores_seen, patterns_seen):
        torch.testing.assert_close(cache[f"{attention}.hook_attn_scores"], scores, **tolerance)
        # HF may softmax in float32; the hook shows the weights in the dtype of the scores.
        torch.testing.assert_close(
            cache[f"{attention}.hook_pattern"], pattern.to(scores.dtype), **tolerance
        )


def test_backward_hooks_get_the_gradient(pair: Tuple[str, Any, Any]) -> None:
    architecture, bridge, hf = pair
    _, _, inputs, attentions = MODELS[architecture]

    def keep_grad(tensor: torch.Tensor) -> torch.Tensor:
        tensor.retain_grad()
        return tensor

    for call, attention in enumerate(attentions):
        logits, scores, patterns = _run_hf(hf, inputs, call, keep_grad, keep_grad)
        weights = torch.linspace(-1, 1, logits.numel()).view_as(logits)
        (logits * weights).sum().backward()
        grads: Dict[str, torch.Tensor] = {}

        def record(grad: torch.Tensor, hook: Any) -> None:
            grads[hook.name] = grad.clone()

        names = [f"{attention}.hook_attn_scores", f"{attention}.hook_pattern"]
        with bridge.hooks(bwd_hooks=[(name, record) for name in names]):
            (bridge.original_model(**inputs).logits * weights).sum().backward()
        for name, expected in zip(names, (scores[call].grad, patterns[call].grad)):
            tolerance = 1e-3 * float(expected.abs().max())
            assert tolerance > 0
            torch.testing.assert_close(grads[name], expected, rtol=0, atol=tolerance, msg=name)


@pytest.mark.parametrize("architecture", ["GPTNeoForCausalLM", "GPTJForCausalLM"])
@torch.no_grad()
def test_an_edit_acts_the_same_with_and_without_a_kv_cache(architecture: str) -> None:
    bridge = _bridge(architecture)
    model, past, cached = bridge.original_model, None, []
    with bridge.hooks(
        [(lambda name: name.endswith("hook_pattern"), lambda p, hook: _drop_head(p))]
    ):
        full = model(TOKENS).logits
        for pos in range(TOKENS.shape[1]):
            step = model(TOKENS[:, pos : pos + 1], past_key_values=past, use_cache=True)
            past = step.past_key_values
            cached.append(step.logits)
    torch.testing.assert_close(torch.cat(cached, dim=1), full, rtol=1e-4, atol=1e-4)
    assert not torch.allclose(full, model(TOKENS).logits)


@torch.no_grad()
def test_a_softmax_in_a_users_hook_is_not_taken_for_the_attention() -> None:
    bridge = _bridge("GPTJForCausalLM")
    name = "blocks.0.attn.hook_pattern"
    _, expected = bridge.run_with_cache(TOKENS, names_filter=name)

    def own_attention(q: torch.Tensor, hook: Any) -> None:
        q = q.transpose(1, 2)
        torch.nn.functional.softmax(q @ q.transpose(2, 3), dim=-1)

    with bridge.hooks([("blocks.0.attn.hook_q", own_attention)]):
        _, cache = bridge.run_with_cache(TOKENS, names_filter=name)
    assert torch.equal(cache[name], expected[name])


@pytest.mark.parametrize("architecture", ["GPTNeoForCausalLM", "OPTForCausalLM"])
def test_compatibility_mode_shows_masked_scores_as_negative_infinity(architecture: str) -> None:
    bridge = _bridge(architecture)
    bridge.enable_compatibility_mode(no_processing=True)
    with torch.no_grad():
        expected = bridge(TOKENS, attention_mask=LEFT_PADDED)
        logits, cache = bridge.run_with_cache(TOKENS, attention_mask=LEFT_PADDED)
    # A left pad sees no key at all, which must neither turn NaN nor change what HF computes.
    assert torch.equal(logits, expected)
    scores = cache["blocks.0.attn.hook_attn_scores"]
    assert torch.isneginf(scores[1, :, :2]).all()
    assert torch.isfinite(scores[0][:, torch.ones(8, 8).tril().bool()]).all()

    # Position 0 sees only itself and position 7 every key; without them they attend to nothing.
    def hide(scores: torch.Tensor, hook: Any) -> torch.Tensor:
        scores = scores.clone()
        scores[..., 0] = -torch.inf
        scores[:, :, 7] = -torch.inf
        return scores

    with bridge.hooks([("blocks.0.attn.hook_attn_scores", hide)]):
        logits, cache = bridge.run_with_cache(TOKENS)
        logits.sum().backward()
    row_sums = cache["blocks.0.attn.hook_pattern"].sum(-1)
    torch.testing.assert_close(row_sums, torch.tensor([0.0] + [1.0] * 6 + [0.0]).expand(2, 4, 8))
    assert all(p.grad is None or p.grad.isfinite().all() for p in bridge.parameters())


@torch.no_grad()
def test_the_softmax_is_intercepted_only_for_a_hook() -> None:
    bridge = _bridge("GPTJForCausalLM")
    modes: List[int] = []

    def count_modes(module: Any, args: Any, output: Any) -> None:
        modes.append(len(torch.overrides._get_current_function_mode_stack()))

    # hook_z fires inside HF's forward.
    handle = bridge.original_model.transformer.h[0].attn.o.register_forward_hook(count_modes)
    try:
        bridge(TOKENS)
        bridge.run_with_cache(TOKENS, names_filter="blocks.0.attn.hook_z")
        bridge.run_with_cache(TOKENS, names_filter="blocks.0.attn.hook_pattern")
        bridge(TOKENS)
    finally:
        handle.remove()
    assert modes == [0, 0, 1, 0]
