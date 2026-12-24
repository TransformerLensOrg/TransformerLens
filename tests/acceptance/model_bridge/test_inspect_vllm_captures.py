"""Activations through the ``tl_bridge_vllm`` Inspect provider against ``boot_transformers``.

Runs wherever vLLM can boot (a CUDA GPU, or vLLM's CPU build), with the ``inspect`` extra;
one engine per process:

    uv run pytest tests/acceptance/model_bridge/test_inspect_vllm_captures.py -v
"""
from __future__ import annotations

import asyncio

import pytest
import torch

pytest.importorskip("vllm")
pytest.importorskip("inspect_ai")

from ._vllm_multigpu_common import ON_VLLM_CPU, close

# SmolLM2-135M is outside checks.yml's model cache.
pytestmark = pytest.mark.slow

MODEL = "HuggingFaceTB/SmolLM2-135M"
PROMPT = "The quick brown fox"
HOOK = "blocks.7.hook_out"


@pytest.fixture(scope="module")
def bridges():
    from transformer_lens.model_bridge import RemoteBridge, TransformerBridge

    hf = TransformerBridge.boot_transformers(MODEL, device="cpu", dtype=torch.float32)
    # vLLM's CPU build sizes the KV cache from host RAM unless given a budget.
    cpu_kwargs = (
        {"device": "cpu", "vllm_kwargs": {"kv_cache_memory_bytes": 1 << 28}} if ON_VLLM_CPU else {}
    )
    vllm_bridge = RemoteBridge.boot_inspect(
        MODEL,
        provider="tl_bridge_vllm",
        dtype=torch.float32,
        max_model_len=1024,
        max_num_batched_tokens=256,
        capture=[HOOK],
        **cpu_kwargs,
    )
    yield hf, vllm_bridge
    vllm_bridge.close()


@pytest.mark.parametrize(
    "spec,edit",
    [
        pytest.param(None, None, id="clean"),
        pytest.param({"op": "suppress"}, lambda t, hook: 0 * t, id="suppress"),
        pytest.param({"op": "add", "value": 2.0}, lambda t, hook: t + 2.0, id="add"),
    ],
)
def test_run_with_cache_matches_transformers(bridges, spec, edit):
    hf, vllm_bridge = bridges
    tokens = hf.to_tokens(PROMPT)
    _, cache = vllm_bridge.run_with_cache(tokens, intervene={HOOK: spec} if spec else None)
    with hf.hooks(fwd_hooks=[(HOOK, edit)] if edit else []):
        _, expected = hf.run_with_cache(tokens)
    served = sorted(vllm_bridge._driver.supported_hook_points)
    assert HOOK in served and set(served) <= set(cache.keys())
    for name in served:
        got, ref = cache[name].float(), expected[name].float()
        assert got.shape == ref.shape, name
        for pos in range(got.shape[1]):
            assert close(got[:, pos], ref[:, pos]), f"{name} pos {pos}"


def test_eval_generation_returns_the_prompt_activations(bridges):
    """An eval's generate with ``capture`` set: the turn's activations are the prompt's."""
    from inspect_ai.model import ChatMessageUser, GenerateConfig

    from transformer_lens.model_bridge.sources.inspect import wire

    hf, vllm_bridge = bridges
    api = vllm_bridge._driver._model.api
    messages = [ChatMessageUser(content=PROMPT)]
    out = asyncio.run(api.generate(messages, [], "none", GenerateConfig(max_tokens=4)))
    got = torch.tensor(wire.decode_activations(out.metadata, ["7:resid_post"])["7:resid_post"])
    _, expected = hf.run_with_cache(api._messages_to_ids(messages, []).cpu())
    assert got.shape == expected[HOOK][0].shape
    for pos in range(got.shape[0]):
        assert close(got[pos], expected[HOOK][0, pos].float()), f"pos {pos}"
