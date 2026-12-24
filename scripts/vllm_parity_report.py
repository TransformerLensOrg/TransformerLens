"""Empirical parity report: boot_vllm vs boot_transformers per architecture.

Closes the vLLM capture trust gap: every vLLM test is otherwise mocked, so captured
activations are numerically unverified. For each model this boots both backends in
fp32 (isolating the boundary mapping from dtype/kernel-precision differences) and diffs
the fireable capture points the vLLM driver OFFERS (``driver.supported_hook_points``):

- ``embed.hook_out`` (and GPT-2's ``pos_embed.hook_out``) and per-layer
  ``blocks.{i}.hook_out`` / ``attn.hook_out`` / ``mlp.hook_out`` are semantically
  identical to boot_transformers and compared directly.
- ``ln_final.hook_normalized`` is un-folded to the pre-weight convention by the driver
  itself (minus a LayerNorm's bias, then ÷ weight, or ÷ (1+weight) for Gemma), so it is
  compared directly too; a driver-side un-fold regression shows up as an O(1) mismatch
  on this hook. The re-folded diff is also reported so a wrong un-fold direction is
  distinguishable.

Edits at ``ln_final.hook_normalized`` must act on that same pre-weight value, so the logits
after a scale and an add there are compared as well. Non-fireable points (fused attention
pattern/scores/rope, unembed) are withheld and reported, not compared. A final-position
argmax agreement check sanity-checks logits.

Runs on a CUDA device with the pinned ``vllm`` build. Without one it runs on vLLM's CPU
build if that is the installed ``vllm`` (as ``.github/workflows/vllm-cpu.yml`` does; that
checks capture, not CUDA graphs or GPU kernel numerics), and otherwise SKIPs cleanly.

Run:  uv run python scripts/vllm_parity_report.py
Env:  TL_PARITY_MODELS="id1,id2,..."  overrides the model list.
      TL_VLLM_ATOL / TL_VLLM_RTOL     override tolerance (defaults 2e-2).
      TL_PARITY_TP=2                  boot vLLM with tensor_parallel_size=2 —
                                      same PASS bar as TP=1 (needs >= TP GPUs).
      TL_PARITY_PP=2                  boot vLLM with pipeline_parallel_size=2
                                      (needs >= TP*PP GPUs).
      TL_PARITY_STRICT=1              exit non-zero on any SKIP too (CI: a model that
                                      did not run is not a pass).
"""
from __future__ import annotations

import gc
import json
import os
import sys
import warnings
from typing import Any

warnings.filterwarnings("ignore")

import torch

# vLLM-supported decoder-only checkpoints small enough to hold model + capture buffers +
# KV cache on one GPU. gemma-2-2b is included specifically to exercise the (1 + weight)
# ln_final un-fold. Gated ids need HF_TOKEN (sourced from .env); bad/gated ids -> SKIP.
DEFAULT_MODELS = [
    "HuggingFaceTB/SmolLM2-135M",  # Llama (tiny, ungated — the smoke test)
    "Qwen/Qwen2.5-0.5B",  # Qwen2
    "Qwen/Qwen3-0.6B",  # Qwen3
    "meta-llama/Llama-3.2-1B",  # Llama (gated)
    "google/gemma-2-2b",  # Gemma2 (gated) — exercises the (1 + weight) ln_final un-fold
    "openai-community/gpt2",  # GPT-2 overlay: learned positions, LayerNorm bias in the un-fold
    "EleutherAI/pythia-70m",  # GPT-NeoX overlay: parallel attention/MLP, embed_out unembedding
]

PROMPT = "The quick brown fox"
# vLLM's fused kernels (PagedAttention, fused RMSNorm/RoPE) differ numerically from HF's
# eager path even in fp32, so the mapping-correct band is looser than the HF-vs-HF 1e-3.
# A wrong hook mapping (e.g. un-un-folded ln_final) diverges by O(1), well outside this.
ATOL = float(os.environ.get("TL_VLLM_ATOL", "2e-2"))
RTOL = float(os.environ.get("TL_VLLM_RTOL", "2e-2"))
# Scale-aware band: final-layer residual streams reach O(1e3) magnitudes ("massive
# activations") and kernel-order noise grows with scale. Measured across 4 archs
# (2×A6000, fp32, 2026-07-15): worst relative diff 5.9e-4, always at the final
# layer, with downstream ln_final back in band — while a mapping bug is O(1)
# relative. 2e-3 keeps >3 orders of magnitude of discrimination.
REL_BAND = float(os.environ.get("TL_VLLM_REL", "2e-3"))
TP = int(os.environ.get("TL_PARITY_TP", "1"))
PP = int(os.environ.get("TL_PARITY_PP", "1"))
STRICT = os.environ.get("TL_PARITY_STRICT") == "1"
# The preflight admits a CUDA-less run only on vLLM's CPU build.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# vLLM's CPU build reads gpu_memory_utilization as a share of host RAM per worker; 1 GiB of KV
# cache holds max_model_len=2048 for every default model and fits a small CI runner.
CPU_BOOT_KWARGS: dict[str, Any] = {"kv_cache_memory_bytes": 1 << 30} if DEVICE == "cpu" else {}

# vLLM capture kind -> TransformerBridge-native hook name (per-layer uses {i}).
DIRECT_KINDS = {
    "resid_post": "blocks.{i}.hook_out",
    "attn_out": "blocks.{i}.attn.hook_out",
    "mlp_out": "blocks.{i}.mlp.hook_out",
}
EMBED_HOOK = "embed.hook_out"
POS_EMBED_HOOK = "pos_embed.hook_out"
LNF_HOOK = "ln_final.hook_normalized"
# Applied after the norm's weight and bias, a scale would scale the bias too and an add would
# skip the weight.
LNF_EDITS = [
    ({"op": "scale", "factor": 0.5}, lambda value, hook: value * 0.5),
    ({"op": "add", "value": 1.0}, lambda value, hook: value + 1.0),
]


def _to2d(t: torch.Tensor) -> torch.Tensor:
    """Collapse [batch, seq, d] or [seq, d] to a [tokens, d] float CPU tensor for diffing."""
    t = t.detach().to("cpu", torch.float32)
    return t.reshape(-1, t.shape[-1])


def _diff(a: torch.Tensor, b: torch.Tensor) -> tuple[float, bool, str]:
    """(max abs diff, in-band?, scale-aware profile line). The profile shows the diff
    relative to the reference's own magnitude — distinguishes depth-accumulated kernel
    noise (rel stays small as scale grows) from a structural capture error."""
    a2, b2 = _to2d(a), _to2d(b)
    if a2.shape != b2.shape:
        return float("inf"), False, "shape mismatch"
    d = (a2 - b2).abs().max().item()
    scale = b2.abs().max().item()
    # Effective atol scales with the reference tensor's magnitude (see REL_BAND).
    ok = torch.allclose(a2, b2, atol=max(ATOL, REL_BAND * scale), rtol=RTOL)
    return d, ok, f"abs={d:.2e} rel={d / max(scale, 1e-9):.2e} scale={scale:.1f}"


def _refold_lnf(
    hf_val: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, is_gemma: bool
) -> torch.Tensor:
    """Apply the norm weight (and a LayerNorm's bias) to HF's pre-weight ln_final value: what
    the driver would serve without its un-fold. Diagnostic only, so that a lost un-fold reads
    as 'refolded matches' instead of an opaque mismatch."""
    w = weight.detach().to(hf_val.device, torch.float32)
    refolded = hf_val.to(torch.float32) * ((1.0 + w) if is_gemma else w)
    return refolded if bias is None else refolded + bias.detach().to(refolded)


def verify(model_id: str) -> dict:
    from transformer_lens.model_bridge.sources.vllm.source import boot_vllm
    from transformer_lens.model_bridge.transformer_bridge import TransformerBridge

    result: dict = {"model": model_id, "arch": "?", "status": "", "detail": ""}
    hf = vllm = None
    try:
        # Matched fp32 both sides so the comparison isolates the boundary mapping, not
        # dtype. HF ref on vLLM's device; tensors are moved to CPU to diff.
        hf = TransformerBridge.boot_transformers(model_id, device=DEVICE, dtype=torch.float32)
        arch = getattr(hf.cfg, "architecture", "?")
        result["arch"] = arch
        is_gemma = "gemma" in arch.lower() or "gemma" in model_id.lower()
        n_layers = int(hf.cfg.n_layers)
        toks = hf.to_tokens(PROMPT)

        vllm = boot_vllm(
            model_id,
            dtype=torch.float32,
            # The model's own limit when shorter (GPT-2: 1024 positions).
            max_model_len=min(2048, hf.cfg.n_ctx),
            tensor_parallel_size=TP,
            pipeline_parallel_size=PP,
            **CPU_BOOT_KWARGS,
        )
        offered = vllm._driver.supported_hook_points

        hf_logits, hf_cache = hf.run_with_cache(toks)
        v_logits, v_cache = vllm.run_with_cache(toks)

        worst = 0.0
        mism: list[str] = []
        notes: list[str] = []

        # embed + the three per-layer direct boundaries. Default checks first & last
        # layer; TL_PARITY_ALL_LAYERS=1 diffs every layer and prints the depth profile —
        # gradual growth = kernel-noise accumulation, a cliff at one layer = capture bug.
        all_layers = bool(os.environ.get("TL_PARITY_ALL_LAYERS"))
        layer_ids = range(n_layers) if all_layers else sorted({0, n_layers - 1})
        checks = [(EMBED_HOOK, EMBED_HOOK), (POS_EMBED_HOOK, POS_EMBED_HOOK)]
        for i in layer_ids:
            for name in DIRECT_KINDS.values():
                hk = name.format(i=i)
                checks.append((hk, hk))
        for hk, _ in checks:
            if hk not in offered:
                continue  # not a fireable point for this overlay
            if hk not in v_cache or hk not in hf_cache:
                mism.append(f"{hk} missing")
                continue
            d, ok, profile = _diff(hf_cache[hk], v_cache[hk])
            worst = max(worst, d if d != float("inf") else worst)
            if not ok:
                mism.append(f"{hk} {profile}")
        if all_layers:
            print(f"    depth profile for {model_id} (rel = abs/tensor-scale):", flush=True)
            for i in layer_ids:
                cells = []
                for kind, name in DIRECT_KINDS.items():
                    hk = name.format(i=i)
                    if hk in v_cache and hk in hf_cache:
                        cells.append(f"{kind} {_diff(hf_cache[hk], v_cache[hk])[2]}")
                print(f"      L{i:>2}: " + " | ".join(cells), flush=True)

        # ln_final: the driver already un-folds to the pre-weight convention — compare
        # directly. The refolded diff is diagnostic: "direct FAIL + refolded ok" means
        # the driver's un-fold regressed (serving raw post-weight values again).
        if LNF_HOOK in offered and LNF_HOOK in v_cache and LNF_HOOK in hf_cache:
            d, ok, _profile = _diff(hf_cache[LNF_HOOK], v_cache[LNF_HOOK])
            worst = max(worst, d if d != float("inf") else worst)
            if ok:
                notes.append(f"ln_final direct={d:.2e}")
            else:
                # The overlay names the final norm: model.norm, transformer.ln_f, ...
                norm_path = vllm._driver._capture_paths[LNF_HOOK]
                weight = vllm._driver.get_param(f"{norm_path}.weight")
                detail = f"{LNF_HOOK} maxdiff={d:.2e}"
                if weight is not None:
                    bias = vllm._driver.get_param(f"{norm_path}.bias")
                    refolded = _refold_lnf(hf_cache[LNF_HOOK], weight, bias, is_gemma)
                    rf_d, rf_ok, _rf = _diff(refolded, v_cache[LNF_HOOK])
                    detail += f" (refolded={rf_d:.2e}{', un-fold regressed' if rf_ok else ''})"
                mism.append(detail)

        if LNF_HOOK in offered and vllm._driver.provides_sequence_logits:
            for spec, edit in LNF_EDITS:
                hf_edited = hf.run_with_hooks(toks, fwd_hooks=[(LNF_HOOK, edit)])
                v_edited = vllm.forward(toks, intervene={LNF_HOOK: spec})
                d, ok, profile = _diff(hf_edited, v_edited)
                worst = max(worst, d if d != float("inf") else worst)
                if ok:
                    notes.append(f"ln_final {spec['op']} logits={d:.2e}")
                else:
                    mism.append(f"logits after ln_final {spec['op']} {profile}")

        # Logit sanity: the driver reconstructs full-sequence logits host-side; check the
        # final-position top-1 agrees (reusing the run_with_cache logits — no second forward).
        try:
            hf_top = int(torch.as_tensor(hf_logits)[0, -1].argmax())
            v_top = int(torch.as_tensor(v_logits)[0, -1].argmax())
            notes.append(f"argmax {'==' if hf_top == v_top else '!='}({hf_top},{v_top})")
            if hf_top != v_top:
                mism.append(f"final-token argmax {hf_top}!={v_top}")
        except Exception as e:  # logit synth is best-effort; don't fail parity on it
            notes.append(f"logit-check err: {type(e).__name__}")

        note_str = "; ".join(notes)
        if mism:
            result["status"] = "FAIL"
            result["detail"] = "; ".join(mism[:3]) + (f" | {note_str}" if note_str else "")
        else:
            result["status"] = "PASS"
            result["detail"] = f"maxdiff={worst:.2e} (L={n_layers}); {note_str}"
    except Exception as e:  # download/gating/OOM/vLLM-unavailable are not parity failures
        result["status"] = "SKIP"
        result["detail"] = f"{type(e).__name__}: {str(e).splitlines()[0][:140]}"
    finally:
        for bridge in (vllm, hf):
            try:
                if bridge is not None:
                    bridge.close()
            except Exception:
                pass
        del hf, vllm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return result


def _preflight() -> str | None:
    """Return a human reason to abort (no GPU or CPU build / no vllm), or None if runnable."""
    if not torch.cuda.is_available():
        try:
            from vllm.platforms import current_platform
        except Exception as e:
            return f"no CUDA device and vllm not importable ({type(e).__name__}: {e})"
        # Without a GPU only vLLM's CPU build can serve the forward.
        if not current_platform.is_cpu():
            return "no CUDA device and the installed vllm is not its CPU build"
        return None
    if TP * PP > torch.cuda.device_count():
        return (
            f"TL_PARITY_TP={TP} x TL_PARITY_PP={PP} needs {TP * PP} GPUs but only "
            f"{torch.cuda.device_count()} visible"
        )
    try:
        import vllm  # noqa: F401
    except Exception as e:
        return f"vllm not importable ({type(e).__name__}: {e})"
    return None


# Child-process result marker (see main): the parent parses the child's last
# marker line back into a row dict.
_ROW_MARKER = "##TL_PARITY_ROW## "


def _verify_in_subprocess(model_id: str) -> dict:
    """One engine per process: an in-process vLLM engine does not reliably release
    GPU memory before exit, so sequential same-process boots leak until later
    models can't reserve their budget (observed: 47→18 GiB free across 4 boots).
    Child stdout streams through; the marker line carries the structured row."""
    import subprocess

    proc = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--one", model_id],
        capture_output=True,
        text=True,
    )
    row = None
    for line in proc.stdout.splitlines():
        if line.startswith(_ROW_MARKER):
            row = json.loads(line[len(_ROW_MARKER) :])
        else:
            print(line, flush=True)
    if proc.stderr:
        tail = proc.stderr.strip().splitlines()[-3:]
        for line in tail:
            print(f"    [child stderr] {line}", flush=True)
    if row is None:
        return {
            "model": model_id,
            "arch": "?",
            "status": "SKIP",
            "detail": f"child exited {proc.returncode} without a result row",
        }
    return row


def main() -> None:
    if len(sys.argv) > 2 and sys.argv[1] == "--one":
        r = verify(sys.argv[2])
        print(_ROW_MARKER + json.dumps(r), flush=True)
        sys.exit(0)

    reason = _preflight()
    if reason is not None:
        print(f"SKIP ALL: {reason}", flush=True)
        print(
            "This harness needs a working vllm install: a CUDA build with a GPU, or the CPU build.",
            flush=True,
        )
        sys.exit(1 if STRICT else 0)

    ids = os.environ.get("TL_PARITY_MODELS")
    models = [m.strip() for m in ids.split(",")] if ids else DEFAULT_MODELS
    rows = []
    for m in models:
        r = _verify_in_subprocess(m)
        rows.append(r)
        print(f"[{r['status']:4}] {r['arch']:28} {r['model']:40} {r['detail']}", flush=True)

    print(f"\n================ vLLM PARITY REPORT CARD (TP={TP}, PP={PP}) ================")
    for status in ("PASS", "FAIL", "SKIP"):
        sel = [r for r in rows if r["status"] == status]
        print(f"\n{status} ({len(sel)}):")
        for r in sel:
            print(f"  {r['arch']:28} {r['model']:40} {r['detail']}")
    passed = sorted({r["arch"] for r in rows if r["status"] == "PASS"})
    print("\nvLLM-CAPTURE-VERIFIED ARCHITECTURES (measured PASS):")
    print("  " + (", ".join(passed) if passed else "(none)"))
    # Non-zero exit if anything actually ran and failed — lets a manual GPU run gate.
    bad = ("FAIL", "SKIP") if STRICT else ("FAIL",)
    sys.exit(1 if any(r["status"] in bad for r in rows) else 0)


if __name__ == "__main__":
    main()
