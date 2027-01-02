"""MPT generation refuses prompt masks that shift its column-index ALiBi distances."""

import copy

import pytest
import torch
from transformers import BloomConfig, BloomForCausalLM, MptConfig, MptForCausalLM

from transformer_lens.model_bridge.sources import build_bridge_from_module

ROW = torch.tensor([5, 9, 13, 21, 30])
OTHER = torch.tensor([7, 3, 11, 2, 40, 17, 8, 33])
PAD = 3
N_NEW = 4


def _build(model_cls, config, architecture):
    config._attn_implementation = "eager"
    with torch.random.fork_rng():
        torch.manual_seed(0)
        model = model_cls(config).eval()
    reference = copy.deepcopy(model)
    bridge = build_bridge_from_module(
        model, architecture, hf_config=config, dtype=torch.float32, device="cpu"
    ).eval()
    return bridge, reference


@pytest.fixture(scope="module")
def mpt():
    config = MptConfig(
        d_model=32,
        n_heads=4,
        n_layers=2,
        expansion_ratio=2,
        max_seq_len=64,
        vocab_size=64,
        no_bias=True,
    )
    return _build(MptForCausalLM, config, "MPTForCausalLM")


@pytest.fixture(scope="module")
def bloom():
    config = BloomConfig(vocab_size=64, hidden_size=32, n_layer=2, n_head=4)
    return _build(BloomForCausalLM, config, "BloomForCausalLM")


def _batch(layout):
    pads = torch.zeros(PAD, dtype=torch.long)
    ones, zeros = torch.ones(len(ROW)), torch.zeros(PAD)
    if layout == "right":
        tokens = torch.stack([torch.cat([ROW, pads]), OTHER])
        row_mask = torch.cat([ones, zeros])
    elif layout == "gap":
        tokens = torch.stack([torch.cat([ROW[:2], pads, ROW[2:]]), OTHER])
        row_mask = torch.cat([ones[:2], zeros, ones[2:]])
    else:
        tokens = torch.stack([torch.cat([pads, ROW]), OTHER])
        row_mask = torch.cat([zeros, ones])
    return tokens, torch.stack([row_mask, torch.ones(len(OTHER))]).long()


def _hf_greedy(reference, tokens):
    sequence, logits = tokens.clone(), []
    with torch.no_grad():
        for _ in range(N_NEW):
            step = reference(sequence).logits[:, -1]
            logits.append(step)
            sequence = torch.cat([sequence, step.argmax(-1, keepdim=True)], dim=-1)
    return sequence[:, tokens.shape[1] :], torch.stack(logits, dim=1)


def _generate(bridge, tokens, mask, cached):
    return bridge.generate(
        tokens,
        attention_mask=mask,
        max_new_tokens=N_NEW,
        do_sample=False,
        stop_at_eos=False,
        verbose=False,
        use_past_kv_cache=cached,
        output_logits=True,
    )


def _stream(bridge, tokens, mask, cached):
    chunks = list(
        bridge.generate_stream(
            tokens,
            attention_mask=mask,
            max_new_tokens=N_NEW,
            max_tokens_per_yield=1,
            do_sample=False,
            stop_at_eos=False,
            verbose=False,
            use_past_kv_cache=cached,
            return_type="tokens",
        )
    )
    return torch.cat(chunks, dim=-1)[:, -N_NEW:]


@pytest.mark.parametrize("entry", ["generate", "generate_stream"])
@pytest.mark.parametrize("layout", ["right", "gap"])
@pytest.mark.parametrize("cached", [False, True])
def test_mpt_refuses_right_padded_and_gapped_prompts(mpt, entry, layout, cached):
    bridge, _ = mpt
    tokens, mask = _batch(layout)
    with pytest.raises(ValueError, match="Right-padded or gapped prompts"):
        if entry == "generate":
            _generate(bridge, tokens, mask, cached)
        else:
            _stream(bridge, tokens, mask, cached)


@pytest.mark.parametrize("layout", ["left", "none"])
@pytest.mark.parametrize("cached", [False, True])
def test_mpt_left_padded_and_unpadded_match_hf(mpt, layout, cached):
    bridge, reference = mpt
    expected_tokens, expected_logits = _hf_greedy(reference, ROW[None])
    if layout == "left":
        tokens, mask = _batch("left")
    else:
        tokens, mask = ROW[None], None
    result = _generate(bridge, tokens, mask, cached)
    assert torch.equal(result.sequences[:1, tokens.shape[1] :], expected_tokens)
    torch.testing.assert_close(
        torch.stack(result.logits, dim=1)[:1], expected_logits, rtol=1e-5, atol=1e-5
    )
    streamed = _stream(bridge, tokens, mask, cached)
    assert torch.equal(streamed[:1], expected_tokens)


@pytest.mark.parametrize("layout", ["right", "gap"])
def test_bloom_mask_derived_alibi_still_generates(bloom, layout):
    bridge, reference = bloom
    expected_tokens, expected_logits = _hf_greedy(reference, ROW[None])
    tokens, mask = _batch(layout)
    result = _generate(bridge, tokens, mask, cached=True)
    assert torch.equal(result.sequences[:1, tokens.shape[1] :], expected_tokens)
    torch.testing.assert_close(
        torch.stack(result.logits, dim=1)[:1], expected_logits, rtol=1e-5, atol=1e-5
    )
