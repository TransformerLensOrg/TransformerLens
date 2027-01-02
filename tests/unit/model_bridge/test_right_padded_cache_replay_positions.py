"""Cache replay of a right-padded prompt continues explicit positions from the last real token."""

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from transformer_lens.model_bridge.sources import build_bridge_from_module


@pytest.fixture(scope="module")
def bridge():
    cfg = GPT2Config(vocab_size=32, n_positions=32, n_embd=16, n_layer=2, n_head=2)
    cfg._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = GPT2LMHeadModel(cfg).eval()
    return build_bridge_from_module(
        model, "GPT2LMHeadModel", hf_config=cfg, dtype=torch.float32, device="cpu"
    ).eval()


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("pad_positions", [[10, 11], [20, 0]])
def test_return_cache_matches_unpadded_row(bridge, cached, pad_positions):
    tokens = torch.tensor([[2, 3, 4, 0, 0]])
    mask = torch.tensor([[1, 1, 1, 0, 0]])
    positions = torch.tensor([[7, 8, 9, *pad_positions]])
    opts = dict(
        max_new_tokens=3,
        do_sample=False,
        stop_at_eos=False,
        verbose=False,
        use_past_kv_cache=cached,
        names_filter=["hook_pos_embed", "blocks.1.hook_resid_post"],
    )
    output, cache = bridge.generate(
        tokens, attention_mask=mask, position_ids=positions, return_cache=True, **opts
    )
    reference, expected = bridge.generate(
        tokens[:, :3], position_ids=positions[:, :3], return_cache=True, **opts
    )
    assert torch.equal(output[:, -3:], reference[:, -3:])
    attended = [0, 1, 2, 5, 6, 7]
    for name in expected.keys():
        torch.testing.assert_close(cache[name][:, attended], expected[name], rtol=1e-5, atol=1e-6)
