"""Batched activation patching (``patch_batch_size``) must match the one-forward-per-patch loop.

``patch_batch_size=1`` is the original loop. Every other setting stacks several patches into one
forward (one copy of the corrupted batch per patch), so the values may only differ by the floating
point noise of a different batch size.
"""

import pandas as pd
import pytest
import torch

import transformer_lens.patching as patching
from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.model_bridge import TransformerBridge

ATOL = 1e-5


def _native(n_key_value_heads=None):
    cfg = TransformerBridgeConfig(
        n_layers=2,
        d_model=64,
        d_head=16,
        n_heads=4,
        d_mlp=128,
        d_vocab=100,
        n_ctx=16,
        act_fn="gelu",
        seed=0,
        n_key_value_heads=n_key_value_heads,
    )
    bridge = TransformerBridge.boot_native(cfg)
    bridge.eval()
    return bridge


@pytest.fixture(scope="module")
def model():
    return _native()


@pytest.fixture(scope="module")
def gqa_model():
    return _native(n_key_value_heads=2)


def _inputs(model, batch=3, seq=6):
    torch.manual_seed(0)
    clean = torch.randint(0, model.cfg.d_vocab, (batch, seq))
    corrupted = torch.randint(0, model.cfg.d_vocab, (batch, seq))
    with torch.no_grad():
        _, cache = model.run_with_cache(clean)
    return corrupted, cache


def scalar_metric(logits):
    return logits[:, -1, :5].sum()


def per_example_metric(logits):
    return logits[:, -1, 0] - logits[:, -1, 1]


SWEEPS = [
    patching.get_act_patch_resid_pre,
    patching.get_act_patch_resid_mid,
    patching.get_act_patch_attn_out,
    patching.get_act_patch_mlp_out,
    patching.get_act_patch_attn_head_out_by_pos,
    patching.get_act_patch_attn_head_q_by_pos,
    patching.get_act_patch_attn_head_out_all_pos,
    patching.get_act_patch_attn_head_v_all_pos,
    patching.get_act_patch_attn_head_pattern_all_pos,
    patching.get_act_patch_attn_head_pattern_by_pos,
    patching.get_act_patch_attn_head_pattern_dest_src_pos,
]


def _assert_same(a, b):
    if isinstance(a, patching.PatchingResult):
        _assert_same(a.values, b.values)
        if a.baseline is not None:
            _assert_same(a.baseline, b.baseline)
        return
    assert a.shape == b.shape
    torch.testing.assert_close(a, b, atol=ATOL, rtol=1e-5)


@pytest.mark.parametrize(
    "sweep",
    SWEEPS,
    ids=lambda f: f.keywords["activation_name"] + "/" + "-".join(f.keywords["index_axis_names"]),
)
@pytest.mark.parametrize("patch_batch_size", [None, 5])
def test_sweeps_match_loop(model, sweep, patch_batch_size):
    corrupted, cache = _inputs(model)
    with torch.no_grad():
        loop = sweep(model, corrupted, cache, scalar_metric, patch_batch_size=1)
        batched = sweep(model, corrupted, cache, scalar_metric, patch_batch_size=patch_batch_size)
    _assert_same(loop, batched)
    assert not torch.all(
        loop == loop.flatten()[0]
    ), "degenerate sweep: every patch gave the same value"


@pytest.mark.parametrize(
    "helper",
    [
        patching.get_act_patch_block_every,
        patching.get_act_patch_attn_head_all_pos_every,
        patching.get_act_patch_attn_head_by_pos_every,
    ],
)
def test_every_helpers_match_loop(model, helper):
    corrupted, cache = _inputs(model)
    with torch.no_grad():
        loop = helper(model, corrupted, cache, scalar_metric, patch_batch_size=1)
        batched = helper(model, corrupted, cache, scalar_metric)
    _assert_same(loop, batched)


@pytest.mark.parametrize(
    "sweep",
    [
        patching.get_act_patch_attn_head_k_by_pos,
        patching.get_act_patch_attn_head_v_all_pos,
        patching.get_act_patch_attn_head_all_pos_every,
    ],
)
def test_gqa_kv_sweeps_match_loop(gqa_model, sweep):
    corrupted, cache = _inputs(gqa_model)
    with torch.no_grad():
        loop = sweep(gqa_model, corrupted, cache, scalar_metric, patch_batch_size=1)
        batched = sweep(gqa_model, corrupted, cache, scalar_metric, patch_batch_size=3)
    _assert_same(loop, batched)


def test_per_example_baseline_and_metric_mapping_match_loop(model):
    corrupted, cache = _inputs(model)
    metrics = {"diff": per_example_metric, "sum": lambda logits: logits[:, -1].sum(-1)}
    with torch.no_grad():
        loop = patching.get_act_patch_block_every(
            model, corrupted, cache, metrics, reduce="none", baseline=True, patch_batch_size=1
        )
        batched = patching.get_act_patch_block_every(
            model, corrupted, cache, metrics, reduce="none", baseline=True
        )
        loop_mean = patching.get_act_patch_resid_pre(
            model, corrupted, cache, per_example_metric, reduce="mean", patch_batch_size=1
        )
        batched_mean = patching.get_act_patch_resid_pre(
            model, corrupted, cache, per_example_metric, reduce="mean", patch_batch_size=4
        )
    _assert_same(loop, batched)
    assert isinstance(loop, patching.PatchingResult)
    assert loop.values.shape[-1] == corrupted.shape[0]
    _assert_same(loop_mean, batched_mean)


def test_index_df_mixing_layers_matches_loop(model):
    """A flat index_df whose rows hit different layers: one forward then carries hooks on several layers."""
    corrupted, cache = _inputs(model)
    index_df = pd.DataFrame({"layer": [1, 0, 1, 0, 0], "pos": [5, 2, 0, 5, 3]})
    with torch.no_grad():
        loop, batched = (
            patching.generic_activation_patch(
                model,
                corrupted,
                cache,
                scalar_metric,
                patching.layer_pos_patch_setter,
                "resid_pre",
                index_df=index_df,
                patch_batch_size=size,
            )
            for size in (1, 4)
        )
    assert loop.shape == (5,)
    _assert_same(loop, batched)


def test_setter_returning_a_new_tensor(model):
    """Setters may build a new tensor instead of editing in place; the batched path must copy it back."""
    corrupted, cache = _inputs(model)

    def out_of_place_setter(corrupted_activation, index, clean_activation):
        _, pos = index
        mask = torch.zeros_like(corrupted_activation, dtype=torch.bool)
        mask[:, pos] = True
        return torch.where(mask, clean_activation, corrupted_activation)

    with torch.no_grad():
        reference = patching.get_act_patch_resid_pre(
            model, corrupted, cache, scalar_metric, patch_batch_size=1
        )
        loop, batched = (
            patching.generic_activation_patch(
                model,
                corrupted,
                cache,
                scalar_metric,
                out_of_place_setter,
                "resid_pre",
                index_axis_names=["layer", "pos"],
                patch_batch_size=size,
            )
            for size in (1, 5)
        )
    _assert_same(reference, loop)
    _assert_same(loop, batched)


def test_forward_count(model, monkeypatch):
    corrupted, cache = _inputs(model)
    calls = []
    original = model.run_with_hooks

    def spy(tokens, *args, **kwargs):
        calls.append(tokens.shape[0])
        return original(tokens, *args, **kwargs)

    monkeypatch.setattr(model, "run_with_hooks", spy)
    n_cells = model.cfg.n_layers * corrupted.shape[1]  # 12
    with torch.no_grad():
        patching.get_act_patch_resid_pre(model, corrupted, cache, scalar_metric, patch_batch_size=5)
    batch = corrupted.shape[0]
    assert calls == [5 * batch, 5 * batch, 2 * batch]
    calls.clear()
    with torch.no_grad():
        patching.get_act_patch_resid_pre(model, corrupted, cache, scalar_metric, patch_batch_size=1)
    assert calls == [batch] * n_cells


def test_auto_size_halves_on_out_of_memory(model, monkeypatch):
    corrupted, cache = _inputs(model)
    with torch.no_grad():
        reference = patching.get_act_patch_resid_pre(
            model, corrupted, cache, scalar_metric, patch_batch_size=1
        )
    monkeypatch.setattr(
        patching, "_AUTO_PATCH_TOKENS", 10_000
    )  # auto would put all 12 patches in one forward
    calls = []
    original = model.run_with_hooks

    def tight_memory(tokens, *args, **kwargs):
        calls.append(tokens.shape[0])
        if tokens.shape[0] > 3 * corrupted.shape[0]:
            raise torch.cuda.OutOfMemoryError("simulated")
        return original(tokens, *args, **kwargs)

    monkeypatch.setattr(model, "run_with_hooks", tight_memory)
    with torch.no_grad():
        batched = patching.get_act_patch_resid_pre(model, corrupted, cache, scalar_metric)
    _assert_same(reference, batched)
    batch = corrupted.shape[0]
    assert calls[:3] == [12 * batch, 6 * batch, 3 * batch]
    # An explicit size is a promise: out-of-memory is raised, not retried smaller.
    with pytest.raises(torch.cuda.OutOfMemoryError), torch.no_grad():
        patching.get_act_patch_resid_pre(
            model, corrupted, cache, scalar_metric, patch_batch_size=12
        )


def test_invalid_patch_batch_size(model):
    corrupted, cache = _inputs(model)
    with pytest.raises(ValueError, match="patch_batch_size"):
        patching.get_act_patch_resid_pre(model, corrupted, cache, scalar_metric, patch_batch_size=0)


def test_hf_bridge_matches_loop():
    """Same check on a Hugging Face-backed bridge (attention runs inside the HF module)."""
    model = TransformerBridge.boot_transformers("EleutherAI/pythia-14m", device="cpu")
    model.eval()
    corrupted, cache = _inputs(model, batch=2, seq=5)
    with torch.no_grad():
        for sweep in (
            patching.get_act_patch_block_every,
            patching.get_act_patch_attn_head_out_all_pos,
            patching.get_act_patch_attn_head_v_by_pos,
        ):
            loop = sweep(model, corrupted, cache, scalar_metric, patch_batch_size=1)
            batched = sweep(model, corrupted, cache, scalar_metric)
            torch.testing.assert_close(loop, batched, atol=1e-4, rtol=1e-4)
