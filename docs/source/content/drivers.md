# Execution Backends (the Driver System)

TransformerLens v4 separates *what you study* (the bridge's hook names, cache, and intervention surface) from *what runs the forward pass* (a **Driver**). Every backend — local HuggingFace `transformers`, vLLM, or an `inspect_ai` provider — satisfies the same protocol, so the same hook names work everywhere; what changes is which hooks each backend can fire and whether gradients exist at all.

This page covers the user-facing surface. The contract lives in [`transformer_lens/model_bridge/driver_protocol.py`](../../../transformer_lens/model_bridge/driver_protocol.py).

---

## The Driver protocol

A driver is anything that implements:

```python
def forward(input_ids, *, capture=(), intervene=None,
            max_new_tokens=1, return_logits=True, **kwargs) -> ForwardResult
def close() -> None
def supports(feature: str) -> bool
```

plus two declared hook-name sets:

- `supported_hook_points` — canonical bridge hook names this backend can fire (e.g. `blocks.0.hook_out`).
- `non_fireable_hook_points` — names the backend structurally cannot serve (fused kernels, sampler shortcuts).

`ForwardResult` carries `logits`, a `captured` mapping of hook name → activation, the `new_tokens` the engine sampled, and the engine's `raw_output`. Tensors are native to the driver's framework and converted at the bridge boundary. `validate_driver` checks the contract when a bridge is constructed.

Interventions come in two dialects:

- **Callables** (`InterventionFn`) — arbitrary Python hook functions, for drivers that can dispatch Python at the engine boundary (the transformers backend).
- **Declarative specs** (`InterventionSpec`) — plain mappings like `{"op": "suppress"}`, for drivers that can't run Python mid-forward (vLLM under `torch.compile`, remote providers).

Capability tiers follow from this: **circuit-finding and anything gradient-based runs on the transformers backend; capture and steering scale out on vLLM; both use the same hook names**, so analyses transfer between them.

---

## The three backends

### transformers — full hooks + gradients

The reference backend. Wraps a local HF `nn.Module`; the full HookPoint tree fires, backward hooks and gradients work, and `parameters()` / `state_dict()` / weight access are all available.

```python
from transformer_lens.model_bridge import TransformerBridge

bridge = TransformerBridge.boot_transformers("gpt2", device="cpu")
logits, cache = bridge.run_with_cache("Hello, world")
```

There is also `TransformerBridge.boot_native(config)`, which builds a small randomly-initialized TL-native model on the same driver — no HuggingFace Hub call — useful for tests and toy-model experiments.

### vLLM — high-throughput capture + declarative interventions

`RemoteBridge.boot_vllm` constructs a vLLM engine (PagedAttention, `torch.compile`, CUDA graphs) and installs capture hooks inside the worker *before* compilation. Activations come back over `collective_rpc` and replay through the bridge's HookPoint tree. This is the throughput path for SAE/probe data collection; unlike observation-only tools (vllm-lens), each hook also applies an affine transform `output = output * scale + bias`, so declarative interventions (`suppress` / `scale` / `add` / `set`) propagate to downstream layers.

```python
import torch
from transformer_lens.model_bridge import RemoteBridge

bridge = RemoteBridge.boot_vllm(
    "meta-llama/Llama-3.2-1B",
    dtype=torch.float16,
    max_model_len=2048,          # cap the KV-cache reservation
)
logits, cache = bridge.run_with_cache("Hello, world")

# Declarative intervention: zero the embedding output for this forward only.
logits2, cache2 = bridge.run_with_cache(
    "Hello, world",
    intervene={"embed.hook_out": {"op": "suppress"}},
)

# Steered generation: the spec applies at every step of one vLLM generate call.
text = bridge.generate(
    "Hello, world",
    max_new_tokens=32,
    do_sample=False,
    intervene={"blocks.4.hook_out": {"op": "add", "value": steering_vector}},
)
```

Notes grounded in the source docstrings ([`sources/vllm/source.py`](../../../transformer_lens/model_bridge/sources/vllm/source.py)):

- **Fireable hooks** (decoder-only overlay): `embed.hook_out`, `blocks.{i}.hook_out` / `attn.hook_out` / `mlp.hook_out`, `ln_final.hook_normalized`. GPT-2 (`GPT2LMHeadModel`) and GPT-NeoX (`GPTNeoXForCausalLM`, the Pythia suite) name their modules differently and have their own overlays with the same hooks, plus `pos_embed.hook_out` on GPT-2.
- **Returned logits are reconstructed full-sequence logits**: vLLM's sampler bypasses `lm_head`, so the driver rebuilds them host-side as `ln_final @ lm_head.weight.T` (+ bias, + Gemma soft-cap) — valid at every position, so loss works. If the unembedding weight is unreachable it falls back to final-position log-probs and the bridge rejects `return_type="loss"`.
- **Convention alignment**: vLLM materializes `ln_final` *post-weight*, but the driver un-folds the exposed capture (minus a LayerNorm's bias, then ÷ weight, or ÷ (1 + weight) for Gemma) so `ln_final.hook_normalized` matches the pre-weight value `boot_transformers` serves; interventions on that hook act on the same pre-weight value. If the norm weight is unreachable it warns, and captures and interventions use the raw post-weight value. See [`sources/vllm/overlays/decoder_only.py`](../../../transformer_lens/model_bridge/sources/vllm/overlays/decoder_only.py) for which hooks diverge from HF conventions.
- **Generation**: `bridge.generate(...)` delegates to `driver.forward(max_new_tokens=n)`, which runs one vLLM `generate` call and returns the sampled ids in `ForwardResult.new_tokens`; the `intervene` specs act on the prompt and on every decode step. Greedy with `do_sample=False`, otherwise vLLM's sampler with `temperature` / `top_k` / `top_p`; the stop set is the one `TransformerBridge.generate` would use. `return_cache=True` adds one forward over the output with the same specs, as `TransformerBridge.generate(return_cache=True)` adds one forward over its output. vLLM ends a sequence at `max_model_len`, so fewer than `n` tokens can come back; `return_cache=True` raises if the output does not fit one forward (shorter than `max_model_len` and, without `enable_batching`, at most `max_num_batched_tokens`). Single sequence only; `pos`-scoped specs are rejected when `max_new_tokens > 1`, because a decode step's forward holds only the new token.
- `enable_batching=True` switches to the eager batched path (`batch_size > 1`, chunked prefill) for data collection; `enable_position_interventions=True` lets a spec carry a `pos` field (int or list) to scope an edit to specific sequence positions.
- `tensor_parallel_size=2` enables single-node tensor parallelism (GPU-validated: capture/intervention/logit parity vs TP=1 within the standard band): every served hook point is post-all-reduce and replicated across a stage's TP ranks, with a first-forward cross-rank check that fails loud if that ever stops holding; vocab-sharded unembeddings are gathered for logit reconstruction. Incompatible with `enable_batching`; multi-node (Ray) remains unsupported.
- `pipeline_parallel_size=2` enables single-node pipeline parallelism (GPU-validated: capture/intervention/logit parity vs single-rank within the standard band): each stage owns a disjoint layer slice, so the driver merges per-rank capture reads (fail-loud if a requested hook is served by no rank) and each rank applies only the intervention specs whose hooks it owns. Ownership is determined by whether a hook actually fired, not by module presence — tied-embedding models alias `embed_tokens` onto the last stage and some builds instantiate the final norm everywhere. The first-forward layout check also verifies TP replicas of each stage fired identically under vLLM's PP microbatching. Composes with `tensor_parallel_size`; same `enable_batching` restriction.
- Targets CUDA GPUs. Install with `pip install "transformer-lens[vllm]"` (or `uv sync --extra vllm`). The extra is Linux-only (vLLM ships no macOS/Windows wheels), pins the validated `vllm 0.20.x` band — which in turn pins its matching `torch` — and cannot co-install with the `[lit]` extra (numpy version conflict). See [`sources/vllm/internals.py`](../../../transformer_lens/model_bridge/sources/vllm/internals.py) before bumping the band. CI also boots the backend on vLLM's CPU build (see [Verifying parity](#verifying-parity)); that is a test target, not a supported way to run research workloads.

### Inspect — interp inside `inspect_ai` evals

`RemoteBridge.boot_inspect` wraps an `inspect_ai` model provider in a bridge, so activation capture and interventions run inside the same harness as behavioral evals. Install with the `inspect` extra (`uv sync --extra inspect`, or `pip install "transformer-lens[inspect]"`).

```python
from transformer_lens.model_bridge import RemoteBridge

bridge = RemoteBridge.boot_inspect("HuggingFaceTB/SmolLM2-135M")  # provider="tl_bridge"
logits, cache = bridge.run_with_cache("Hello, world")
```

From the [`boot_inspect` docstring](../../../transformer_lens/model_bridge/sources/inspect/source.py):

- The default `tl_bridge` provider is HF-backed: residual/attn/mlp capture, full affine interventions, and full-sequence logits. `tl_bridge_vllm` is the vLLM-backed sibling; `provider="vllm-lens"` targets a running vllm-lens provider (residual-only, additive-steering-only).
- **Fireable hooks** (`tl_bridge`): `blocks.{i}.hook_in` (resid_pre), `ln2.hook_in` (resid_mid), `hook_out` (resid_post), `attn.hook_out`, `mlp.hook_out`, plus head-split `attn.hook_q/k/v` / `attn.hook_z` / `attn.hook_pattern` where a per-model structural self-check finds them. `embed`, `ln_final`, and `attn.hook_attn_scores` are always non-fireable — use `boot_transformers()` for those.
- For parity with `boot_transformers`, the provider loads with the same dtype (fp32 by default) and eager attention.
- For capture *during an eval*, add the `capture_activations([...])` solver from [`sources/inspect/eval.py`](../../../transformer_lens/model_bridge/sources/inspect/eval.py) to a Task's solver chain: full activations go to per-sample `.npz` artifacts, and a compact summary lands in the sample store for `samples_df` analysis.

---

(drivers-fundamental-limits)=
## Fundamental limits

Serving engines are not autograd engines. On the vLLM backend (and any future serving backend):

- **No gradients.** PagedAttention and the compiled graph have no autograd surface; backward hooks, attribution patching, and anything gradient-based need `boot_transformers`.
- **No attention patterns or scores.** The QKᵀ → softmax path is fused into the attention kernel (`attn.hook_pattern` / `attn.hook_attn_scores` are declared non-fireable, along with pre/post-RoPE Q/K).
- **Interventions are declarative only.** Arbitrary Python hook functions cannot run inside the compiled worker; the spec vocabulary (`suppress` / `scale` / `add` / `set`, optional `pos`) is the intervention surface.

The Inspect `tl_bridge` provider is HF-backed, so its captures are numerically faithful to `boot_transformers` — but the driver surface is capture/intervene over a wire format, not a local module: no gradients or weight mutation through the bridge.

---

## Verifying parity

Two scripts diff each remote backend against `boot_transformers` on real models, comparing every hook the driver claims to serve:

- `uv run python scripts/vllm_parity_report.py` — runs on a CUDA GPU, or on vLLM's CPU build when that is the installed `vllm`; boots both backends in fp32 and diffs all fireable capture points (with a refold diagnostic that distinguishes an `ln_final` un-fold regression from a mapping error), plus an argmax agreement check.
- `uv run python scripts/inspect_parity_report.py` — validates the provider's structural self-check: every boundary it offers must match `boot_transformers`.

`demos/vLLM_Bridge_Integration_Test.ipynb` is the end-to-end GPU validation of the vLLM capture *and mutation* path, including a steered `generate` call against the single-token loop (a manual Colab run, not CI).

The `vLLM CPU` workflow ([`.github/workflows/vllm-cpu.yml`](../../../.github/workflows/vllm-cpu.yml)) installs vLLM's CPU wheel of the pinned band and runs the parity report (SmolLM2-135M and Qwen2.5-0.5B, every layer), the vLLM driver unit tests, the generation acceptance test (steered `generate` against `boot_transformers` and the single-token loop, SmolLM2-135M) and the `tensor_parallel_size=2` / `pipeline_parallel_size=2` acceptance suites on two CPU ranks — on pull requests that touch the backend, nightly, and on demand. It checks capture, interventions, the TP/PP rank layout and logit reconstruction on small llama-shaped models under `torch.compile`; it does not cover CUDA-graph capture, GPU kernels' numerics or gated models, which still need a GPU run.
