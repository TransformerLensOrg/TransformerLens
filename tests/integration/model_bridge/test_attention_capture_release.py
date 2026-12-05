"""The pre-LN residual a block captures for the attention input forks is released after the forward."""

import copy
from typing import Any

import pytest
import torch
from transformers import AutoModelForCausalLM, BloomConfig, GPT2Config

from transformer_lens.model_bridge.generalized_components.block import BlockBridge
from transformer_lens.model_bridge.generalized_components.bloom_block import (
    BloomBlockBridge,
)
from transformer_lens.model_bridge.sources import build_bridge_from_module

_SHARED: dict[str, Any] = dict(vocab_size=128, pad_token_id=0, bos_token_id=1, eos_token_id=2)
CASES = {
    "gpt2": (
        "GPT2LMHeadModel",
        GPT2Config(n_embd=64, n_layer=2, n_head=4, n_positions=64, **_SHARED),
        BlockBridge,
    ),
    "bloom": (
        "BloomForCausalLM",
        BloomConfig(hidden_size=64, n_layer=2, n_head=4, **_SHARED),
        BloomBlockBridge,
    ),
}
FLAGS = ["set_use_split_qkv_input", "set_use_attn_in"]
TOKENS = torch.tensor([[3, 4, 5, 6, 7]])


class _HookRaised(Exception):
    pass


def _bridge(case: str, flag: str):
    architecture, config, block_cls = CASES[case]
    config = copy.deepcopy(config)
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    hf = AutoModelForCausalLM.from_config(config).eval()
    bridge = build_bridge_from_module(
        hf, architecture, hf_config=copy.deepcopy(config), tokenizer=None, device="cpu"
    ).eval()
    assert all(type(block) is block_cls for block in bridge.blocks)
    getattr(bridge, flag)(True)
    return bridge


def _held_captures(bridge) -> list[int]:
    return [i for i, b in enumerate(bridge.blocks) if b.attn._captured_pre_ln_residual is not None]


@pytest.mark.parametrize("flag", FLAGS)
@pytest.mark.parametrize("case", sorted(CASES))
@torch.no_grad()
def test_capture_released_after_forward(case: str, flag: str) -> None:
    bridge = _bridge(case, flag)
    seen: list = []

    def record(tensor, hook):
        seen.append(bridge.blocks[0].attn._captured_pre_ln_residual)
        return tensor

    bridge.run_with_hooks(TOKENS, fwd_hooks=[("blocks.0.attn.hook_pattern", record)])
    # Guards against a vacuous pass: the capture must exist during the forward.
    assert seen and isinstance(seen[0], torch.Tensor)
    assert _held_captures(bridge) == []


@pytest.mark.parametrize("flag", FLAGS)
@pytest.mark.parametrize("case", sorted(CASES))
@torch.no_grad()
def test_capture_released_when_a_hook_raises(case: str, flag: str) -> None:
    bridge = _bridge(case, flag)

    def boom(tensor, hook):
        assert isinstance(bridge.blocks[0].attn._captured_pre_ln_residual, torch.Tensor)
        raise _HookRaised

    with pytest.raises(_HookRaised):
        bridge.run_with_hooks(TOKENS, fwd_hooks=[("blocks.0.attn.hook_pattern", boom)])
    assert _held_captures(bridge) == []
