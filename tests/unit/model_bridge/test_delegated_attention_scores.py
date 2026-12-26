"""hook_attn_scores carries what HF softmaxes on bridges that run OPT, XGLM and GPT-Neo attention.

HF returns only the post-softmax weights, so the bridge reconstructs the scores from the Q and K it
already sees. Expected values are the tensors HF hands to softmax during the same forward.
"""

import copy
from typing import Any, Callable, List, Optional, Tuple

import pytest
import torch
from transformers import (
    AutoModelForCausalLM,
    GPTNeoConfig,
    NanoChatConfig,
    OPTConfig,
    StaticCache,
    XGLMConfig,
)
from transformers.cache_utils import Cache, QuantizedLayer

from transformer_lens.model_bridge.sources import build_bridge_from_module

N_LAYERS, N_HEADS = 2, 4
SCORES = "blocks.{}.attn.hook_attn_scores"
TOKENS = torch.tensor([[1, 17, 42, 9, 7, 33, 5, 20], [3, 3, 11, 8, 25, 40, 2, 6]])
LEFT_PADDED = torch.tensor([[1] * 8, [0, 0, 1, 1, 1, 1, 1, 1]])

# initializer ranges are widened so the attention is far from uniform.
CONFIGS = {
    "OPTForCausalLM": OPTConfig(
        vocab_size=64,
        hidden_size=32,
        ffn_dim=64,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=N_HEADS,
        max_position_embeddings=32,
        word_embed_proj_dim=32,
        init_std=0.5,
    ),
    "XGLMForCausalLM": XGLMConfig(
        vocab_size=64,
        d_model=32,
        ffn_dim=64,
        num_layers=N_LAYERS,
        attention_heads=N_HEADS,
        max_position_embeddings=32,
        init_std=0.5,
    ),
    # Layer 1 is local attention: its window masks tokens that the causal mask allows.
    "GPTNeoForCausalLM": GPTNeoConfig(
        vocab_size=64,
        hidden_size=32,
        num_layers=N_LAYERS,
        num_heads=N_HEADS,
        max_position_embeddings=32,
        attention_types=[[["global", "local"], 1]],
        window_size=3,
        initializer_range=0.5,
    ),
}


def _bridge(architecture: str, dtype: torch.dtype = torch.float32) -> Any:
    config = copy.deepcopy(CONFIGS[architecture])
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        hf = AutoModelForCausalLM.from_config(config).eval().to(dtype)
    return build_bridge_from_module(
        hf, architecture, hf_config=copy.deepcopy(config), device="cpu"
    ).eval()


@pytest.fixture(scope="module", params=list(CONFIGS))
def bridge(request: Any) -> Any:
    return _bridge(request.param)


def _run_recording_softmax(run: Callable[[], Any]) -> Tuple[Any, List[torch.Tensor]]:
    """``run()`` and the tensor each layer's HF attention passed to softmax, [batch, heads, q, k]."""
    seen: List[torch.Tensor] = []
    softmax = torch.nn.functional.softmax

    def spy(scores: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        seen.append(scores.detach().clone().view(len(TOKENS), N_HEADS, *scores.shape[-2:]))
        return softmax(scores, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch, torch.no_grad():
        patch.setattr(torch.nn.functional, "softmax", spy)
        result = run()
    assert len(seen) == N_LAYERS
    return result, seen


def _assert_same_scores(scores: torch.Tensor, expected: torch.Tensor) -> None:
    assert torch.equal(_visible(scores), _visible(expected))
    torch.testing.assert_close(scores[_visible(scores)], expected[_visible(expected)])


def _visible(scores: torch.Tensor) -> torch.Tensor:
    return scores > torch.finfo(scores.dtype).min / 2


@pytest.mark.parametrize("attention_mask", [None, LEFT_PADDED], ids=["unpadded", "left_padded"])
def test_scores_are_the_tensor_hf_softmaxes(
    bridge: Any, attention_mask: Optional[torch.Tensor]
) -> None:
    kwargs = {} if attention_mask is None else {"attention_mask": attention_mask}
    (_, cache), expected = _run_recording_softmax(lambda: bridge.run_with_cache(TOKENS, **kwargs))
    for layer, hf_scores in enumerate(expected):
        scores = cache[f"blocks.{layer}.attn.hook_attn_scores"]
        _assert_same_scores(scores, hf_scores)
        torch.testing.assert_close(
            torch.softmax(scores, dim=-1), cache[f"blocks.{layer}.attn.hook_pattern"]
        )


@pytest.mark.parametrize("static", [False, True], ids=["dynamic", "static"])
def test_scores_on_a_cached_decode_step_cover_the_cached_keys(bridge: Any, static: bool) -> None:
    step: List[torch.Tensor] = []
    hf = bridge.original_model
    past = StaticCache(config=hf.config, max_cache_len=16) if static else None
    with torch.no_grad():
        past = hf(TOKENS[:, :-1], past_key_values=past, use_cache=True).past_key_values
    hooks = [(SCORES.format(i), lambda t, hook: step.append(t.clone())) for i in range(N_LAYERS)]
    with bridge.hooks(fwd_hooks=hooks):
        _, expected = _run_recording_softmax(
            lambda: hf(TOKENS[:, -1:], past_key_values=past, use_cache=True)
        )
    assert len(step) == N_LAYERS
    for scores, hf_scores in zip(step, expected):
        assert scores.shape == hf_scores.shape and scores.shape[-1] >= TOKENS.shape[1]
        _assert_same_scores(scores, hf_scores)


class _IdentityQuantizedLayer(QuantizedLayer):
    """Empties ``keys`` at the prefill and on every second step, as HF's quantized caches do."""

    def __init__(self) -> None:
        super().__init__(residual_length=2)

    def _quantize(self, tensor: torch.Tensor, axis: int) -> torch.Tensor:
        return tensor.clone()

    def _dequantize(self, q_tensor: torch.Tensor) -> torch.Tensor:
        return q_tensor


def test_hook_stays_silent_when_the_cache_hides_its_keys(bridge: Any) -> None:
    """Firing nothing beats firing a tensor that is not the scores, and must not raise."""
    hf, fired = bridge.original_model, []

    def decode_logits() -> torch.Tensor:
        cache = Cache(layers=[_IdentityQuantizedLayer() for _ in range(N_LAYERS)])
        with torch.no_grad():
            hf(TOKENS[:, :-2], past_key_values=cache, use_cache=True)
            fired.append("prefill done")
            hf(TOKENS[:, -2:-1], past_key_values=cache, use_cache=True)
            return hf(TOKENS[:, -1:], past_key_values=cache, use_cache=True).logits

    expected = decode_logits()
    fired.clear()
    with bridge.hooks(fwd_hooks=[(SCORES.format(0), lambda t, hook: fired.append("hook"))]):
        torch.testing.assert_close(decode_logits(), expected)
    assert fired == ["hook", "prefill done"]


def test_scores_follow_an_edit_to_the_queries(bridge: Any) -> None:
    with torch.no_grad():
        _, before = bridge.run_with_cache(TOKENS)
    with bridge.hooks(fwd_hooks=[("blocks.0.attn.hook_q", lambda q, hook: q * 2)]):
        (_, after), expected = _run_recording_softmax(lambda: bridge.run_with_cache(TOKENS))
    _assert_same_scores(after[SCORES.format(0)], expected[0])
    assert not torch.allclose(after[SCORES.format(0)], before[SCORES.format(0)])


@pytest.mark.parametrize("architecture", list(CONFIGS))
def test_compatibility_mode_masks_scores_with_negative_infinity(architecture: str) -> None:
    bridge = _bridge(architecture)
    bridge.enable_compatibility_mode(no_processing=True)
    (_, cache), expected = _run_recording_softmax(lambda: bridge.run_with_cache(TOKENS))
    for layer, hf_scores in enumerate(expected):
        scores = cache[SCORES.format(layer)]
        assert torch.equal(torch.isneginf(scores), ~_visible(hf_scores))


@pytest.mark.parametrize("architecture", list(CONFIGS))
def test_hook_added_after_compiling_fires(architecture: str) -> None:
    bridge = _bridge(architecture)
    with torch.no_grad():
        _, eager = bridge.run_with_cache(TOKENS, names_filter=SCORES.format(0))
        bridge.original_model.compile(backend="eager")
        bridge(TOKENS)  # compile with no hooks attached
        seen: List[torch.Tensor] = []
        bridge.blocks[0].attn.hook_attn_scores.add_hook(lambda t, hook: seen.append(t.clone()))
        bridge(TOKENS)
    assert len(seen) == 1
    torch.testing.assert_close(seen[0], eager[SCORES.format(0)])


def test_global_hook_sees_the_scores(bridge: Any) -> None:
    hook_point, seen = bridge.blocks[0].attn.hook_attn_scores, []

    def record(module: torch.nn.Module, args: Any, output: Any) -> None:
        if module is hook_point:
            seen.append(output.clone())

    handle = torch.nn.modules.module.register_module_forward_hook(record)
    try:
        _, expected = _run_recording_softmax(lambda: bridge(TOKENS))
    finally:
        handle.remove()
    assert len(seen) == 1
    _assert_same_scores(seen[0], expected[0])


def test_gpt_neo_scores_keep_hf_float32_precision() -> None:
    """GPT-Neo upcasts Q and K before the matmul; lower-precision scores would differ."""
    bridge = _bridge("GPTNeoForCausalLM", torch.bfloat16)
    (_, cache), expected = _run_recording_softmax(lambda: bridge.run_with_cache(TOKENS))
    assert cache[SCORES.format(0)].dtype == torch.float32
    _assert_same_scores(cache[SCORES.format(0)], expected[0])


def test_nothing_is_reconstructed_unless_the_hook_is_used(bridge: Any) -> None:
    attention = type(bridge.blocks[0].attn)
    reconstruct = attention._reconstruct_attn_scores
    calls: List[int] = []

    def counted(self: Any, *args: Any) -> Any:
        calls.append(1)
        return reconstruct(self, *args)

    with pytest.MonkeyPatch.context() as patch, torch.no_grad():
        patch.setattr(attention, "_reconstruct_attn_scores", counted)
        bridge(TOKENS)
        bridge.run_with_cache(TOKENS, names_filter="blocks.0.attn.hook_pattern")
        assert calls == []
        bridge.run_with_cache(TOKENS, names_filter=SCORES.format(0))
    assert calls == [1]


def test_other_bridges_that_run_hf_attention_are_unchanged() -> None:
    """NanoChat rotates Q and K inside HF, so the hook still carries the returned weights."""
    config = NanoChatConfig(
        vocab_size=64,
        max_position_embeddings=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=1,
    )
    config._attn_implementation = "eager"
    hf = AutoModelForCausalLM.from_config(config).eval()
    bridge = build_bridge_from_module(
        hf, "NanoChatForCausalLM", hf_config=copy.deepcopy(config), device="cpu"
    ).eval()
    with torch.no_grad():
        _, cache = bridge.run_with_cache(TOKENS)
    torch.testing.assert_close(cache[SCORES.format(0)], cache["blocks.0.attn.hook_pattern"])
