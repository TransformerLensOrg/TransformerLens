"""JetMoE's routed attention refuses caches and analyses it cannot serve, with a named reason."""
import pytest
import torch

pytest.importorskip("transformers")

from tests.integration.model_bridge.test_jetmoe_head_results import TOKENS, _pair
from transformer_lens.ActivationCache import ActivationCache
from transformer_lens.patching import (
    get_act_patch_direct_path,
    get_act_patch_direct_path_all_sources,
)

ROUTER_REFUSAL = r"blocks\.0\.attn\.experts\.router\.hook_out.*without a position slice"
NO_STATIC_W_O = r"blocks\.0\.attn routes each token.*no static W_O"


@pytest.fixture(scope="module")
def bridge():
    model, _ = _pair()
    return model


@pytest.fixture(scope="module")
def full_cache(bridge):
    with torch.no_grad():
        _, cache = bridge.run_with_cache(TOKENS)
    return cache


def test_hook_z_only_cache_names_the_router_hook(bridge):
    with torch.no_grad():
        _, cache = bridge.run_with_cache(TOKENS, names_filter=lambda name: name.endswith("hook_z"))
    with pytest.raises(KeyError, match=ROUTER_REFUSAL):
        cache.stack_head_results()


@pytest.mark.parametrize("pos_slice", [-1, (2, 5), [0, 3]])
def test_pos_sliced_cache_names_the_router_hook(bridge, pos_slice):
    with torch.no_grad():
        _, cache = bridge.run_with_cache(TOKENS, pos_slice=pos_slice)
    with pytest.raises(KeyError, match=ROUTER_REFUSAL):
        cache.stack_head_results()


def test_unsliced_router_with_sliced_z_is_refused(bridge, full_cache):
    cache_dict = dict(full_cache.cache_dict)
    for layer in range(bridge.cfg.n_layers):
        key = f"blocks.{layer}.attn.hook_z"
        cache_dict[key] = cache_dict[key][:, 2:5]
    cache = ActivationCache(cache_dict, bridge)
    with pytest.raises(KeyError, match=ROUTER_REFUSAL):
        cache.stack_head_results()


def test_full_cache_head_results_sum_to_attn_out(bridge, full_cache):
    for layer in range(bridge.cfg.n_layers):
        heads = bridge.blocks[layer].attn.head_results_from_cache(full_cache, layer)
        torch.testing.assert_close(
            heads.sum(-2) + bridge.blocks[layer].attn.b_O,
            full_cache[f"blocks.{layer}.hook_attn_out"],
            atol=1e-5,
            rtol=0,
        )


def _metric(logits):
    return logits[:, -1, 0].mean()


@pytest.mark.parametrize("component", ["q", "k", "v"])
def test_direct_path_refuses_routed_attention(bridge, full_cache, component):
    with torch.no_grad():
        _, corrupted_cache = bridge.run_with_cache(TOKENS.flip(1))
    args = (bridge, TOKENS.flip(1), full_cache, corrupted_cache, _metric)
    with pytest.raises(ValueError, match=NO_STATIC_W_O):
        get_act_patch_direct_path(*args, src_layer=0, src_head=0, component=component)
    with pytest.raises(ValueError, match=NO_STATIC_W_O):
        get_act_patch_direct_path_all_sources(*args, component=component, verbose=False)
