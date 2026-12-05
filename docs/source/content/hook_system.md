# The Hook System

Hooks are the primary value proposition of TransformerLens. They let you intercept, cache, edit, or ablate intermediate activations as a model runs — without modifying the model code. This page covers the user-facing API; for the implementation, see [`transformer_lens/hook_points.py`](https://github.com/TransformerLensOrg/TransformerLens/blob/main/transformer_lens/hook_points.py).

---

## What a hook is

A `HookPoint` is an `nn.Identity` module placed at a named position inside a model (e.g., `blocks.0.attn.hook_q`). At runtime it passes its input through unchanged — but a registered hook function can read the tensor (caching), modify it (intervention), or replace it (ablation, patching).

The hook system is purely PyTorch's `register_forward_hook` / `register_full_backward_hook` underneath, but with two additions that matter:

1. **Named positions.** Every hook point has a string name like `blocks.{i}.hook_resid_post`, so you can address it without traversing the module tree.
2. **Context-scoped lifecycle.** Hooks added inside a `with model.hooks(...)` context auto-remove when the block exits — no manual cleanup required.

---

## Three ways to use hooks

### 1. `run_with_cache` — read everything

The simplest workflow: run a forward pass and get back both the logits and a dict of every cached activation, keyed by hook name.

```python
logits, cache = model.run_with_cache("Hello, world")
cache["blocks.0.attn.hook_q"]           # Q tensor at layer 0
cache["blocks.5.hook_resid_post"]       # residual stream after block 5
cache["ln_final.hook_normalized"]       # final norm output before its learned gain
```

`cache` is an `ActivationCache` — a dict-like with conveniences (`cache.decompose_resid()`, `cache.apply_ln_to_stack(...)`, etc.). See [`transformer_lens/ActivationCache.py`](https://github.com/TransformerLensOrg/TransformerLens/blob/main/transformer_lens/ActivationCache.py).

For TransformerBridge:

```python
from transformer_lens.model_bridge import TransformerBridge
bridge = TransformerBridge.boot_transformers("gpt2", device="cpu")
logits, cache = bridge.run_with_cache("Hello, world")
```

Pass `names_filter=` to cache only a subset (saves memory):

```python
logits, cache = model.run_with_cache(
    "Hello, world",
    names_filter=lambda name: name.endswith("hook_resid_post"),
)
```

Pass `incl_bwd=True` to also cache gradients. This runs `backward()` on the output, so the
run must return a scalar (`return_type="loss"`); gradients land under a `_grad` suffix:

```python
loss, cache = model.run_with_cache(
    "Hello, world",
    return_type="loss",
    names_filter="blocks.0.attn.hook_pattern",
    incl_bwd=True,
)
cache["blocks.0.attn.hook_pattern"]        # attention probabilities
cache["blocks.0.attn.hook_pattern_grad"]   # d(loss) / d(attention probabilities)
```

Pass `pos_slice=` to keep only some positions, which cuts cache memory on long prompts. It
takes an index, a `(start, stop)` or `(start, stop, step)` tuple, or a list of indices, and
applies to gradients as well:

```python
logits, cache = model.run_with_cache("Hello, world", pos_slice=-1)   # final position only
```

### 2. `run_with_hooks` — intervene during the forward pass

Attach temporary hooks for one forward pass, then auto-remove them.

```python
def zero_out_head_3(activation, hook):
    activation[:, :, 3, :] = 0   # ablate attention head 3
    return activation

logits = model.run_with_hooks(
    "Hello, world",
    fwd_hooks=[("blocks.5.attn.hook_z", zero_out_head_3)],
)
```

Each hook is a `(hook_name, hook_fn)` tuple. The hook function signature is **always**:

```python
def hook_fn(tensor: torch.Tensor, *, hook: HookPoint) -> Optional[torch.Tensor]:
    # Read or modify `tensor`. Return None to leave the activation unchanged,
    # or return a tensor of the same shape to replace it.
    ...
```

`hook` (the `HookPoint` instance) exposes `hook.name` so a single function can dispatch on which hook called it.

For backward hooks (gradient interventions), use `bwd_hooks=[...]` with the same tuple shape.

### 3. `add_hook` + `remove_all_hook_fns` — manual lifecycle

When you need hooks that persist across multiple forward passes (e.g., during training), drop down to the underlying API:

```python
hook_point = model.blocks[5].attn.hook_z
hook_point.add_hook(my_hook_fn, dir="fwd")           # temporary
hook_point.add_hook(my_hook_fn, dir="fwd", is_permanent=True)  # survives reset

# later
model.remove_all_hook_fns()                          # removes temporary hooks
model.remove_all_hook_fns(including_permanent=True)  # also removes permanent
```

`add_hook` returns nothing useful; lifecycle is owned by the `HookPoint`. The `is_permanent` flag is the only way to survive a `remove_all_hook_fns()` call.

---

## Hook naming

Stable strings; differ between HookedTransformer and TransformerBridge:

| System | Style | Example |
|---|---|---|
| `HookedTransformer` (legacy) | Uniform across architectures | `blocks.5.attn.hook_q`, `blocks.5.hook_resid_post`, `hook_embed` |
| `TransformerBridge` | Architecture-native canonical names, plus the HT-style names as aliases of the same hook points | `blocks.5.attn.q.hook_out` / `blocks.5.attn.hook_q`, `blocks.5.hook_out` / `blocks.5.hook_resid_post`, `embed.hook_out` / `hook_embed` |

Full catalogue: [Main Demo](../generated/demos/Main_Demo), [Exploratory Analysis Demo](../generated/demos/Exploratory_Analysis_Demo). Architecture diagram: [TransformerLens_Diagram.svg](../_static/TransformerLens_Diagram.svg).

Porting HT code to Bridge: the HT-style names already resolve on every bridge (see [Model Structure](model_structure.md) for the alias table and the hooks that are *not* aliases). Enable `bridge.enable_compatibility_mode()` (see [Compatibility Mode](compatibility_mode.md)) when the analysis needs HookedTransformer's processed-weight numerics, not for the names.

---

## Common patterns

### Cache one activation, run a single forward pass

```python
logits, cache = model.run_with_cache("text", names_filter="blocks.5.hook_resid_post")
resid_5 = cache["blocks.5.hook_resid_post"]
```

### Zero-ablate a head

```python
def ablate(z, hook):
    z[:, :, head_idx, :] = 0
    return z

model.run_with_hooks("text", fwd_hooks=[(f"blocks.{layer}.attn.hook_z", ablate)])
```

### Ablate each neuron's central quantile band, keeping its tails

Thresholds come from each neuron's own activation distribution. `ActivationQuantiles` estimates
per-unit quantiles over a corpus in bounded memory (exact up to `max_samples` rows, a uniform
sample beyond), and `band_ablation_hook` replaces every activation inside `[low, high]` with
`value`, so only firings below `low` or above `high` pass:

```python
from transformer_lens.utilities import ActivationQuantiles, band_ablation_hook

hook_name = f"blocks.{layer}.mlp.hook_post"
stats = ActivationQuantiles(max_samples=50_000)
for tokens in batches:
    _, cache = model.run_with_cache(tokens, names_filter=hook_name)
    stats.update(cache[hook_name])            # pass mask= to skip padding positions
low, high = stats.quantiles([0.03, 0.97])

logits = model.run_with_hooks(
    "text",
    fwd_hooks=[(hook_name, band_ablation_hook(low, high))],  # or value=stats.mean
)
```

### Activation patching (swap an activation from one prompt into another)

```python
_, clean_cache = model.run_with_cache(clean_prompt)
target = clean_cache["blocks.5.hook_resid_post"]

def patch(resid, hook):
    return target   # replace corrupted's activation with clean's

logits = model.run_with_hooks(
    corrupted_prompt,
    fwd_hooks=[("blocks.5.hook_resid_post", patch)],
)
```

[`transformer_lens/patching.py`](https://github.com/TransformerLensOrg/TransformerLens/blob/main/transformer_lens/patching.py) wraps this pattern for systematic sweeps across layers / positions.

### Gradient intervention via backward hook

```python
def scale_grad(grad, hook):
    return grad * 0.1

model.run_with_hooks(
    "text",
    bwd_hooks=[("blocks.5.hook_resid_post", scale_grad)],
)
```

---

## Compiling a bridge

Compile the wrapped Hugging Face model, not the bridge:

```python
bridge = TransformerBridge.boot_transformers("gpt2", device="cpu")
bridge.original_model.compile()

logits = bridge(tokens)                                    # compiled
logits, cache = bridge.run_with_cache(tokens)              # compiled, hooks included
```

The bridge's own `forward`, `run_with_hooks` and `run_with_cache` then go through the compiled model. `torch.compile(bridge)` instead returns a wrapper that compiles only direct calls to it: `run_with_hooks` and `run_with_cache` called on that wrapper run on the uncompiled bridge.

- **Add hooks through the hook API** (`add_hook`, `run_with_hooks`, `run_with_cache`, `model.hooks(...)`). A raw `register_forward_hook` on a `HookPoint` added after the model has been compiled is ignored by the compiled code.
- **Each new arrangement of hooked hook points triggers a recompile.** Repeating an arrangement generally reuses its compiled version, though a hook whose captured values change (a `functools.partial` with a new argument, say) can cost one more. torch keeps at most `torch._dynamo.config.recompile_limit` compiled versions of the model (8 by default, the unhooked one included); past that it logs `torch._dynamo hit config.recompile_limit (8)` and runs any further hook arrangements uncompiled. Outputs stay correct either way. Raise the limit if a sweep cycles through more hook arrangements.
- **Known gap: norm hooks break the graph.** On RMSNorm models (Llama, Qwen2, …) and on LayerNorm models whose bridge runs Hugging Face's own norm (OPT, BERT, …), a hook on a norm's `hook_scale` or `hook_normalized` splits the compiled graph. `run_with_cache` without a `names_filter` hooks every norm, so it hits this too. GPT-2's LayerNorm is not affected.

---

## Lifecycle gotchas

- **Temporary hooks added outside `run_with_hooks` / `model.hooks(...)` do NOT auto-clean.** Call `model.remove_all_hook_fns()` or you'll leak hooks across runs.
- **Permanent hooks (`is_permanent=True`) survive `remove_all_hook_fns()`** — use `including_permanent=True` to clear them.
- **Hook functions that return a tensor replace the activation in-flight.** Returning `None` leaves it unchanged. In-place modification (`tensor[…] = …`) + `return tensor` is the common pattern.
- **Backward hooks see `(grad,)` tuples** at the PyTorch level — the wrapper in `hook_points.py` unwraps to a bare tensor for you. Your hook function still receives a bare tensor.
- **Hooks fire in registration order**, with `prepend=True` to register at the front.
- **`attn.hook_in` edits are bypassed while `use_split_qkv_input` or `use_attn_in` is on.** With either flag on, Q/K/V are built from per-head copies of the block's residual taken *before* `ln1` (see [Model Structure](model_structure.md)), not from `blocks.N.attn.hook_in`. A hook there still fires and still caches, but what it returns does not reach the output, and the bridge warns. Hook `blocks.N.attn.hook_q_input` / `hook_k_input` / `hook_v_input` (or `blocks.N.attn.hook_attn_in`) to edit what the projections read.

---

## See also

- [Compatibility Mode](compatibility_mode.md) — when a Bridge model needs HookedTransformer-equivalent numerics.
- [Migrating to TransformerLens 3](migrating_to_v3.md) — porting HookedTransformer hook patterns to TransformerBridge.
- [Main Demo](../generated/demos/Main_Demo) — end-to-end walkthrough using the hook system.
- [SwiGLU Gate-Sign Demo](../generated/demos/SwiGLU_Gate_Sign_Demo) — reading a gated MLP's gate, value and product hooks (`mlp.hook_pre`, `mlp.hook_pre_linear`, `mlp.hook_post`) together to tag sign regimes and remove one with a hook.
- [Weight-Edit Audit Demo](../generated/demos/Weight_Edit_Audit_Demo) — pairing a read on `mlp.hook_post` with a write on `mlp.hook_out` in the same forward to replay a weight edit as a hook intervention.
- [`transformer_lens/hook_points.py`](https://github.com/TransformerLensOrg/TransformerLens/blob/main/transformer_lens/hook_points.py), [`transformer_lens/ActivationCache.py`](https://github.com/TransformerLensOrg/TransformerLens/blob/main/transformer_lens/ActivationCache.py), [`transformer_lens/patching.py`](https://github.com/TransformerLensOrg/TransformerLens/blob/main/transformer_lens/patching.py) — source.
