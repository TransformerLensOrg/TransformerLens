"""Batched capture on parallel layouts — real engine, real model, >= 2 GPUs or CPU ranks.

Run on a multi-GPU box with the ``vllm`` extra installed (own process — the sibling
suites boot their own engines; the TP=2 x PP=2 layout needs 4 GPUs):

    uv run pytest tests/acceptance/model_bridge/test_vllm_multigpu_batched.py -m multigpu -v

Every layout runs one batch of mixed-length prompts, larger than one forward takes and
with prompts longer than one chunk, against the compiled single-rank path given the same
prompts one at a time. A dropped stage, a request joined to another's rows or chunks out
of token order all fail the comparison.
"""
from __future__ import annotations

import pytest
import torch

pytest.importorskip("vllm")

from ._vllm_multigpu_common import (
    BATCH_BUDGET,
    BATCH_EDIT,
    BATCH_PROMPTS,
    MULTIGPU_MARKS,
    ON_VLLM_CPU,
    assert_caches_match,
    boot_multigpu,
    close,
    record_batch_reference,
    recorded,
)

pytestmark = MULTIGPU_MARKS

LAYOUTS = [
    pytest.param((2, 1), id="tp2"),
    pytest.param((1, 2), id="pp2"),
    pytest.param(
        (2, 2),
        id="tp2-pp2",
        marks=pytest.mark.skipif(
            not ON_VLLM_CPU and torch.cuda.device_count() < 4, reason="needs 4 CUDA devices"
        ),
    ),
]


@pytest.fixture(scope="module")
def reference():
    return recorded(record_batch_reference)


@pytest.fixture(scope="module", params=LAYOUTS)
def layout(request, reference):
    tp, pp = request.param
    bridge = boot_multigpu(
        tensor_parallel_size=tp,
        pipeline_parallel_size=pp,
        enable_batching=True,
        max_num_batched_tokens=BATCH_BUDGET,
        max_num_seqs=4,
        kv_cache_memory_bytes=1 << 26,  # one max_model_len sequence; keeps four CPU ranks small
    )
    yield tp, pp, bridge
    bridge.close()


def _batch():
    """BATCH_PROMPTS right-padded, with its attention mask."""
    longest = max(map(len, BATCH_PROMPTS))
    tokens = torch.zeros(len(BATCH_PROMPTS), longest, dtype=torch.long)
    mask = torch.zeros_like(tokens)
    for row, ids in enumerate(BATCH_PROMPTS):
        tokens[row, : len(ids)] = torch.tensor(ids)
        mask[row, : len(ids)] = 1
    return tokens, mask


# "clean" is the engine's first forward, which compares the TP replicas; in the later ones
# only the first TP rank of each stage captures.
@pytest.mark.parametrize("key, intervene", [("clean", None), ("edited", BATCH_EDIT)])
def test_batch_matches_one_prompt_at_a_time(layout, reference, key, intervene):
    _, _, bridge = layout
    tokens, mask = _batch()
    logits, cache = bridge.run_with_cache(tokens, attention_mask=mask, intervene=intervene)
    assert bridge._driver._layout_verified is True
    for row, (ref_logits, ref_cache) in enumerate(reference[key]):
        n = len(BATCH_PROMPTS[row])
        assert_caches_match({name: rows[row, :n] for name, rows in cache.items()}, ref_cache)
        assert not any(rows[row, n:].any() for rows in cache.values()), "padding holds rows"
        assert close(logits[row, :n].float(), ref_logits.float())
        assert torch.equal(logits[row, :n].argmax(dim=-1), ref_logits.argmax(dim=-1))
        assert torch.isneginf(logits[row, n:]).all()


def test_edit_reaches_the_last_stage(reference):
    """Guard: the edited comparison above would pass if both sides ignored the edit."""
    for (clean, _), (edited, _) in zip(reference["clean"], reference["edited"]):
        assert not close(clean.float(), edited.float())


def test_only_the_first_tp_rank_of_a_stage_keeps_capturing(layout):
    tp, pp, bridge = layout
    tokens, mask = _batch()
    for _ in range(2):  # the first forward may be the one that compares the replicas
        bridge.forward(tokens, attention_mask=mask)
    ends = ["embed.hook_out", "ln_final.hook_normalized"]
    per_rank = bridge._driver._llm.collective_rpc("tl_read_batched_captures", args=(ends,))
    # First and last stage each serve one of the two hooks, on their first TP rank.
    assert [len(captures) > 0 for captures in per_rank] == [r % tp == 0 for r in range(tp * pp)]
    assert all(len(captures) in (0, len(BATCH_PROMPTS)) for captures in per_rank)
