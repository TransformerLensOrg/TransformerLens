"""Steered and captured generation on a real vLLM engine against ``boot_transformers``.

Runs wherever vLLM can boot (a CUDA GPU, or vLLM's CPU build as in
``.github/workflows/vllm-cpu.yml``); one engine per process:

    uv run pytest tests/acceptance/model_bridge/test_vllm_generate.py -v

Greedy generation with an intervention at every step must reproduce the transformers
backend's tokens, and ``return_cache`` must match its run on the same full sequence.
"""
from __future__ import annotations

import pytest
import torch

pytest.importorskip("vllm")

from ._vllm_multigpu_common import ON_VLLM_CPU, close

# SmolLM2-135M is outside checks.yml's model cache (vllm-cpu.yml caches it).
pytestmark = pytest.mark.slow

MODEL = "HuggingFaceTB/SmolLM2-135M"
PROMPT = "The quick brown fox"
N_NEW = 32
# Of the model's 30 layers: the residual stream a quarter deep, an MLP output half way.
ADD_HOOK = "blocks.7.hook_out"
SUPPRESS_HOOK = "blocks.15.mlp.hook_out"
FINAL_HOOK = "ln_final.hook_normalized"


@pytest.fixture(scope="module")
def bridges():
    from transformer_lens.model_bridge import RemoteBridge, TransformerBridge

    hf = TransformerBridge.boot_transformers(MODEL, device="cpu", dtype=torch.float32)
    # vLLM's CPU build sizes the KV cache from host RAM unless given a budget (256 MiB holds
    # 2.8 sequences of 2048 tokens here); the capture buffers are (max_num_batched_tokens,
    # width) per hook, and 256 covers these sequences.
    cpu_kwargs = (
        {"kv_cache_memory_bytes": 1 << 28, "max_num_batched_tokens": 256} if ON_VLLM_CPU else {}
    )
    vllm_bridge = RemoteBridge.boot_vllm(
        MODEL, dtype=torch.float32, max_model_len=2048, **cpu_kwargs
    )
    yield hf, vllm_bridge
    vllm_bridge.close()


@pytest.fixture(scope="module")
def runs(bridges):
    """Per run: (vLLM spec, the equivalent transformers hook list)."""
    hf, _ = bridges
    _, love = hf.run_with_cache(hf.to_tokens("Love"))
    _, hate = hf.run_with_cache(hf.to_tokens("Hate"))
    steer = (love[ADD_HOOK][0, -1] - hate[ADD_HOOK][0, -1]).detach()
    # Doubled, so that adding it after the final norm's weight instead gives other tokens.
    steer_final = 2 * (love[FINAL_HOOK][0, -1] - hate[FINAL_HOOK][0, -1]).detach()
    return {
        "clean": ({}, []),
        "add": (
            {ADD_HOOK: {"op": "add", "value": steer}},
            [(ADD_HOOK, lambda t, hook: t + steer)],
        ),
        "suppress": (
            {SUPPRESS_HOOK: {"op": "suppress"}},
            [(SUPPRESS_HOOK, lambda t, hook: torch.zeros_like(t))],
        ),
        "ln_final": (
            {FINAL_HOOK: {"op": "add", "value": steer_final}},
            [(FINAL_HOOK, lambda t, hook: t + steer_final)],
        ),
    }


def _hf_generate(hf, tokens, fwd_hooks, **kwargs):
    with hf.hooks(fwd_hooks=fwd_hooks):
        return hf.generate(
            tokens,
            max_new_tokens=N_NEW,
            do_sample=False,
            return_type="tokens",
            verbose=False,
            **kwargs,
        )


@pytest.mark.parametrize("run", ["clean", "add", "suppress", "ln_final"])
def test_steered_tokens_match_transformers(bridges, runs, run):
    hf, vllm_bridge = bridges
    spec, fwd_hooks = runs[run]
    tokens = hf.to_tokens(PROMPT)
    expected = _hf_generate(hf, tokens, fwd_hooks, stop_at_eos=False)
    out = vllm_bridge.generate(
        tokens, max_new_tokens=N_NEW, do_sample=False, stop_at_eos=False, intervene=spec
    )
    assert torch.equal(out, expected)
    if run != "clean":
        clean = _hf_generate(hf, tokens, [], stop_at_eos=False)
        assert not torch.equal(expected, clean), "the intervention must change the output"


def test_steered_generate_matches_the_single_token_loop(bridges, runs):
    """One generate call against the loop of forwards it replaces, each a full prefill."""
    hf, vllm_bridge = bridges
    spec, _ = runs["add"]
    tokens = hf.to_tokens(PROMPT)
    out = vllm_bridge.generate(
        tokens, max_new_tokens=N_NEW, do_sample=False, stop_at_eos=False, intervene=spec
    )
    loop = tokens
    for _ in range(N_NEW):
        logits = vllm_bridge.forward(loop, intervene=spec)
        loop = torch.cat([loop, logits[:, -1].argmax(-1, keepdim=True)], dim=1)
    assert torch.equal(out, loop)


@pytest.mark.parametrize("run", ["add", "suppress"])
def test_return_cache_matches_transformers_run(bridges, runs, run):
    hf, vllm_bridge = bridges
    spec, fwd_hooks = runs[run]
    tokens = hf.to_tokens(PROMPT)
    out, cache = vllm_bridge.generate(
        tokens,
        max_new_tokens=N_NEW,
        do_sample=False,
        stop_at_eos=False,
        intervene=spec,
        return_cache=True,
    )
    with hf.hooks(fwd_hooks=fwd_hooks):
        _, expected = hf.run_with_cache(out)
    served = sorted(vllm_bridge._driver.supported_hook_points)
    assert set(served) <= set(cache.keys())
    for name in served:
        value = cache[name]
        assert value.shape == expected[name].shape, name
        for pos in range(tokens.shape[1], out.shape[1]):
            got, ref = value[:, pos].float(), expected[name][:, pos].float()
            assert close(
                got, ref
            ), f"{name} pos {pos}: max abs diff {(got - ref).abs().max().item():.3e}"


def test_stop_at_eos_matches_transformers(bridges, runs):
    hf, vllm_bridge = bridges
    tokens = hf.to_tokens(PROMPT)
    clean = _hf_generate(hf, tokens, [], stop_at_eos=False)
    stop = int(clean[0, tokens.shape[1] + 4])  # a token the clean run emits
    expected = _hf_generate(hf, tokens, [], eos_token_id=stop)
    out = vllm_bridge.generate(tokens, max_new_tokens=N_NEW, do_sample=False, eos_token_id=stop)
    assert torch.equal(out, expected)
    assert out.shape[1] < clean.shape[1]


def test_generate_str_round_trip(bridges):
    hf, vllm_bridge = bridges
    expected = hf.generate(PROMPT, max_new_tokens=8, do_sample=False, verbose=False)
    assert vllm_bridge.generate(PROMPT, max_new_tokens=8, do_sample=False) == expected
