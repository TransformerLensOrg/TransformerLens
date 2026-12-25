"""Shared constants/helpers for the vLLM multi-GPU acceptance suites.

The suites stay in separate files — each boots its own engine(s) and in-process
vLLM engines under-release GPU memory, so every file gets a fresh pytest process
(see each file's docstring for its run command). Everything they must agree on
lives here so the tolerance band and boot profile can't drift between them.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from typing import Callable

import pytest
import torch


def _on_vllm_cpu_build() -> bool:
    try:
        from vllm.platforms import current_platform
    except ImportError:  # no vllm: --doctest-modules still imports this module
        return False
    return current_platform.is_cpu()


# Without CUDA, vLLM's CPU build still runs every rank as its own worker process,
# so the TP/PP layout is exercised (CI: .github/workflows/vllm-cpu.yml).
ON_VLLM_CPU = not torch.cuda.is_available() and _on_vllm_cpu_build()

MULTIGPU_MARKS = [
    pytest.mark.multigpu,
    pytest.mark.skipif(
        not ON_VLLM_CPU and (not torch.cuda.is_available() or torch.cuda.device_count() < 2),
        reason="needs >= 2 CUDA devices or vLLM's CPU build",
    ),
]

# Qwen2.5-0.5B: 14 attention heads / 2 KV heads — both divisible by TP=2.
# (SmolLM2-135M has 9 heads and cannot tensor-parallelize; keep any
# replacement model even-headed.) 24 layers -> 12 per PP=2 stage.
MODEL = "Qwen/Qwen2.5-0.5B"
N_LAYERS = 24
PROMPT_IDS = [504, 4674, 1442, 29892, 322]  # fixed ids: no tokenizer variance in scope

# vLLM kernel scheduling differs across parallel layouts (all-reduce / send-recv
# order), so exact equality is not expected; band matches scripts/vllm_parity_report.py,
# including its scale-aware atol (final-layer streams reach O(1e3) and noise grows
# with scale).
ATOL = RTOL = 2e-2
REL_BAND = 2e-3


def close(t1: torch.Tensor, t2: torch.Tensor) -> bool:
    """Scale-aware allclose: atol widens with the reference tensor's magnitude."""
    atol_eff = max(ATOL, REL_BAND * t2.abs().max().item())
    return torch.allclose(t1, t2, atol=atol_eff, rtol=RTOL)


def _cpu_boot_kwargs(parallel_kwargs: dict) -> dict:
    """Explicit KV budget and per-rank core split for vLLM's CPU build."""
    ranks = parallel_kwargs.get("tensor_parallel_size", 1) * parallel_kwargs.get(
        "pipeline_parallel_size", 1
    )
    # vLLM's automatic binding wants one NUMA node per rank; split this host's cores instead.
    if hasattr(os, "sched_getaffinity"):
        cpus = sorted(os.sched_getaffinity(0))
    else:  # macOS: no CPU affinity, so vLLM numbers all cores too and only the share counts
        cpus = list(range(os.cpu_count() or ranks))
    share = len(cpus) // ranks
    os.environ["VLLM_CPU_OMP_THREADS_BIND"] = "|".join(
        ",".join(map(str, cpus[r * share : (r + 1) * share])) for r in range(ranks)
    )
    # 256 MiB holds 5x a 2048-token sequence of MODEL in fp32; 256 batched tokens
    # cover the 5-token prompts (at 2048 the per-position buffers exhaust a 16 GB host).
    return {"kv_cache_memory_bytes": 1 << 28, "max_num_batched_tokens": 256}


def boot_multigpu(**parallel_kwargs):
    """Boot MODEL with the suites' shared fp32 profile; parallel sizes per test."""
    from transformer_lens.model_bridge.sources.vllm.source import boot_vllm

    cpu_kwargs = _cpu_boot_kwargs(parallel_kwargs) if ON_VLLM_CPU else {}
    return boot_vllm(
        MODEL,
        dtype=torch.float32,
        max_model_len=2048,
        gpu_memory_utilization=0.35,
        **{**cpu_kwargs, **parallel_kwargs},
    )


# Hooks the pair suites suppress on the single-rank reference.
REFERENCE_SUPPRESS_HOOKS = ("blocks.0.mlp.hook_out", f"blocks.{N_LAYERS - 1}.mlp.hook_out")


class _RecordedReference:
    """Single-rank results recorded in a child process (two resident engines exceed 16 GB)."""

    def __init__(self, record: dict):
        self._record = record

    def run_with_cache(self, toks):
        assert toks.tolist() == [PROMPT_IDS], "not recorded: extend _record_reference"
        return self._record["cache_logits"], self._record["cache"]

    def forward(self, toks, return_type="logits", intervene=None):
        assert toks.tolist() == [PROMPT_IDS] and return_type == "logits", "not recorded"
        if intervene is None:
            return self._record["logits"]
        ((hook, spec),) = intervene.items()
        assert spec == {"op": "suppress"}, "not recorded: extend _record_reference"
        return self._record["suppressed"][hook]


def _record_reference(path: str) -> None:
    bridge = boot_multigpu()
    toks = torch.tensor([PROMPT_IDS])
    cache_logits, cache = bridge.run_with_cache(toks)
    record = {
        "cache_logits": cache_logits,
        "cache": dict(cache.items()),
        "logits": bridge.forward(toks, return_type="logits"),
        "suppressed": {
            hook: bridge.forward(toks, return_type="logits", intervene={hook: {"op": "suppress"}})
            for hook in REFERENCE_SUPPRESS_HOOKS
        },
    }
    torch.save(record, path)
    bridge.close()


# The batched suite's prompts: one longer than two BATCH_BUDGET forwards, one of a single
# token, and more tokens and prompts than one forward takes.
BATCH_BUDGET = 32
BATCH_PROMPTS = [
    [100 + (7 * i + 131 * k) % 20000 for i in range(n)]
    for k, n in enumerate((5, 70, 26, 3, 48, 32, 1, 12))
]
# On the first PP stage, so every later stage and the logits must see it.
BATCH_EDIT = {
    "blocks.3.hook_out": {"op": "scale", "factor": 0.5},
    "blocks.4.hook_out": {"op": "add", "value": torch.linspace(-1, 1, 896)},
}


def record_batch_reference(path: str) -> None:
    """Each batched-suite prompt alone, clean and edited, on the compiled single-rank path."""
    bridge = boot_multigpu()
    record: dict = {"clean": [], "edited": []}
    for ids in BATCH_PROMPTS:
        for key, intervene in (("clean", None), ("edited", BATCH_EDIT)):
            logits, cache = bridge.run_with_cache(torch.tensor([ids]), intervene=intervene)
            record[key].append((logits[0], {name: rows[0] for name, rows in cache.items()}))
    torch.save(record, path)
    bridge.close()


def recorded(recorder: Callable[[str], None]) -> dict:
    """Run one of this module's recorders in a child process; return what it saved."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "reference.pt")
        command = [sys.executable, __file__, recorder.__name__, path]
        subprocess.run(command, check=True, timeout=1800)
        return torch.load(path)


def bridge_pair_fixture(**test_boot_kwargs):
    """Module fixture: single-rank reference then the parallel bridge under test;
    serial boots (never two engines booting at once), closed in reverse."""

    @pytest.fixture(scope="module")
    def bridges():
        if ON_VLLM_CPU:
            ref = _RecordedReference(recorded(_record_reference))
            b2 = boot_multigpu(**test_boot_kwargs)
            yield ref, b2
            b2.close()
            return
        b1 = boot_multigpu()
        b2 = boot_multigpu(**test_boot_kwargs)
        yield b1, b2
        b2.close()
        b1.close()

    return bridges


def assert_caches_match(cache1, cache2) -> None:
    """Full key-set equality plus scale-aware per-hook comparison — a missing key
    means a rank/stage was dropped, a band miss means numerical drift."""
    assert set(cache1.keys()) == set(cache2.keys())
    for name in cache1:
        t1, t2 = cache1[name].float(), cache2[name].float()
        assert t1.shape == t2.shape, name
        assert close(t1, t2), (
            f"{name}: max abs diff {(t1 - t2).abs().max().item():.3e} "
            f"(scale {t2.abs().max().item():.1f})"
        )


if __name__ == "__main__":
    globals()[sys.argv[1]](sys.argv[2])
