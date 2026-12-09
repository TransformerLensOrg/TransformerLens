"""run_with_cache / run_with_hooks pause Python's cyclic GC for the run and always restore it."""

import gc

import pytest
import torch

from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.model_bridge import TransformerBridge


@pytest.fixture(scope="module")
def model():
    cfg = TransformerBridgeConfig(
        d_model=8,
        d_head=4,
        n_heads=2,
        n_layers=2,
        n_ctx=8,
        d_vocab=16,
        d_mlp=16,
        act_fn="gelu",
        normalization_type="LN",
        seed=0,
    )
    return TransformerBridge.boot_native(cfg)


TOKENS = torch.tensor([[1, 2, 3, 4]])
HOOK = "blocks.0.hook_resid_post"


def _probe(seen):
    def hook(t, hook):
        seen.append(gc.isenabled())

    return hook


def test_gc_paused_during_run_with_hooks_and_restored(model):
    assert gc.isenabled()
    seen: list = []
    model.run_with_hooks(TOKENS, fwd_hooks=[(HOOK, _probe(seen))])
    assert seen == [False]
    assert gc.isenabled()


def test_gc_paused_during_run_with_cache_and_restored(model):
    seen: list = []
    with model.hooks(fwd_hooks=[(HOOK, _probe(seen))]):
        _, cache = model.run_with_cache(TOKENS)
    assert seen == [False]
    assert gc.isenabled()
    assert HOOK in cache


def test_caller_disabled_gc_stays_disabled(model):
    gc.disable()
    try:
        model.run_with_cache(TOKENS)
        assert not gc.isenabled()
    finally:
        gc.enable()


def test_gc_restored_after_exception(model):
    def boom(t, hook):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        model.run_with_hooks(TOKENS, fwd_hooks=[(HOOK, boom)])
    assert gc.isenabled()


def test_cache_matches_plain_forward(model):
    """Pausing gc doesn't change what is computed."""
    logits, cache = model.run_with_cache(TOKENS)
    torch.testing.assert_close(logits, model(TOKENS), rtol=0, atol=0)
