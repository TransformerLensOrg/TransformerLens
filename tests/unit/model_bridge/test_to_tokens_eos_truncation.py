"""Truncation fills the context window even when the tokenizer appends an EOS that is stripped."""

from __future__ import annotations

import re

import pytest
import torch

from transformer_lens.head_detector import SEQ_LEN_ERR, detect_head

LLAMA = "hf-internal-testing/tiny-random-LlamaForCausalLM"
GPT2 = "hf-internal-testing/tiny-random-gpt2"


@pytest.fixture(scope="module")
def eos_bridge():
    """An OLMo-style tokenizer: prepends BOS and appends EOS."""
    from transformers import AutoTokenizer

    from transformer_lens.model_bridge import TransformerBridge

    tokenizer = AutoTokenizer.from_pretrained(LLAMA, add_eos_token=True)
    bridge = TransformerBridge.boot_transformers(
        LLAMA, device="cpu", dtype=torch.float32, tokenizer=tokenizer
    )
    assert bridge.cfg.tokenizer_prepends_bos and bridge.cfg.tokenizer_appends_eos
    return bridge.eval()


@pytest.fixture(scope="module")
def gpt2_bridge():
    from transformer_lens.model_bridge import TransformerBridge

    bridge = TransformerBridge.boot_transformers(GPT2, device="cpu", dtype=torch.float32)
    assert not bridge.cfg.tokenizer_appends_eos
    return bridge.eval()


def _prompt(bridge, n_tokens: int) -> str:
    """A prompt of exactly ``n_tokens`` content tokens."""
    prompt = " a" * n_tokens
    assert len(bridge.tokenizer(prompt, add_special_tokens=False)["input_ids"]) == n_tokens
    return prompt


@pytest.mark.parametrize("bridge_name", ["eos_bridge", "gpt2_bridge"])
@pytest.mark.parametrize("extra", [0, 1, 50])
def test_truncation_keeps_n_ctx_leading_tokens(request, bridge_name, extra) -> None:
    """With BOS, ``n_ctx - 1 + extra`` content tokens truncate to the first ``n_ctx`` tokens."""
    bridge = request.getfixturevalue(bridge_name)
    n_ctx = bridge.cfg.n_ctx
    prompt = _prompt(bridge, n_ctx - 1 + extra)
    full = bridge.to_tokens(prompt, truncate=False)
    assert full.shape[-1] == n_ctx + extra
    tokens = bridge.to_tokens(prompt)
    assert torch.equal(tokens, full[:, :n_ctx])
    assert tokens[0, 0].item() == bridge.tokenizer.bos_token_id
    if bridge.cfg.tokenizer_appends_eos:
        assert tokens[0, -1].item() != bridge.tokenizer.eos_token_id


def test_short_prompt_unchanged(eos_bridge) -> None:
    prompt = _prompt(eos_bridge, 5)
    tokens = eos_bridge.to_tokens(prompt)
    assert torch.equal(tokens, eos_bridge.to_tokens(prompt, truncate=False))
    assert tokens.shape[-1] == 6


@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_mixed_batch_fills_window_and_keeps_mask(eos_bridge, padding_side) -> None:
    """The long row fills the window; every row's unmasked tokens start with the row alone."""
    n_ctx = eos_bridge.cfg.n_ctx
    prompts = [_prompt(eos_bridge, 3), _prompt(eos_bridge, n_ctx + 20), _prompt(eos_bridge, 10)]
    tokens, mask = eos_bridge._to_tokens_and_mask(prompts, padding_side=padding_side)
    assert tokens.shape == mask.shape == (3, n_ctx)
    for row, prompt in enumerate(prompts):
        alone = eos_bridge.to_tokens(prompt)[0]
        kept = tokens[row][mask[row].bool()]
        # Right padding leaves short rows' EOS in place: the strip only drops whole columns.
        if padding_side == "left" or row == 1:
            assert torch.equal(kept, alone)
        else:
            assert torch.equal(kept[: len(alone)], alone)
    assert mask[1].all()
    assert not (tokens[1] == eos_bridge.tokenizer.eos_token_id).any()


def test_detect_head_rejects_over_long_prompt(eos_bridge) -> None:
    """``detect_head`` measures the untruncated length after the EOS strip."""
    n_ctx = eos_bridge.cfg.n_ctx
    with pytest.raises(AssertionError, match=re.escape(SEQ_LEN_ERR)):
        detect_head(eos_bridge, _prompt(eos_bridge, n_ctx), "previous_token_head")
    scores = detect_head(eos_bridge, _prompt(eos_bridge, n_ctx - 1), "previous_token_head")
    assert scores.shape == (eos_bridge.cfg.n_layers, eos_bridge.cfg.n_heads)
