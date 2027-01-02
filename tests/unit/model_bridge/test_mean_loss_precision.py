"""Mean losses are reduced and returned in at least float32 on every loss path."""

import copy

import pytest
import torch
from transformers import (
    BartConfig,
    BartForConditionalGeneration,
    GPT2Config,
    GPT2LMHeadModel,
    T5Config,
    T5ForConditionalGeneration,
)

from transformer_lens.model_bridge.sources._bridge_builder import (
    build_bridge_from_module,
)

_VOCAB = 512


def _t5():
    config = T5Config(
        vocab_size=_VOCAB,
        d_model=32,
        d_kv=8,
        d_ff=64,
        num_layers=1,
        num_decoder_layers=1,
        num_heads=4,
        pad_token_id=0,
        eos_token_id=1,
        decoder_start_token_id=0,
    )
    return config, T5ForConditionalGeneration, "T5ForConditionalGeneration"


def _bart():
    config = BartConfig(
        vocab_size=_VOCAB,
        d_model=32,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        encoder_ffn_dim=64,
        decoder_ffn_dim=64,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        decoder_start_token_id=2,
    )
    return config, BartForConditionalGeneration, "BartForConditionalGeneration"


def _gpt2():
    config = GPT2Config(vocab_size=_VOCAB, n_embd=32, n_layer=1, n_head=4, n_positions=64)
    return config, GPT2LMHeadModel, "GPT2LMHeadModel"


def _pair(spec, dtype=torch.float32, logit_scale=1.0):
    """A bridge and an independent HF copy with the same weights, in ``dtype``."""
    config, model_class, arch = spec()
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = model_class(config).eval()
    with torch.no_grad():
        model.lm_head.weight.mul_(logit_scale)
    model = model.to(dtype)
    reference = copy.deepcopy(model)
    bridge = build_bridge_from_module(model, arch, hf_config=copy.deepcopy(config), device="cpu")
    return bridge, reference


@torch.inference_mode()
def test_float16_seq2seq_mean_loss_does_not_overflow():
    # Scaled logits give per-token losses near 200 over 16k targets: the sum is far past
    # float16's 65504 while every per-token loss fits.
    bridge16, _ = _pair(_t5, torch.float16, logit_scale=40.0)
    bridge32, _ = _pair(_t5, torch.float32, logit_scale=40.0)
    generator = torch.Generator().manual_seed(1)
    source = torch.randint(3, _VOCAB, (64, 16), generator=generator)
    labels = torch.randint(3, _VOCAB, (64, 256), generator=generator)
    labels[:, -20:] = -100

    loss = bridge16(source, labels=labels, return_type="loss")
    per_token = bridge16(source, labels=labels, return_type="loss", loss_per_token=True)
    reference = bridge32(source, labels=labels, return_type="loss")

    assert per_token.double().sum() > 10 * torch.finfo(torch.float16).max
    assert torch.isfinite(loss)
    # The reduction itself adds only float32 rounding to the float16 per-token losses.
    torch.testing.assert_close(
        loss.double(), per_token.double().sum() / (labels != -100).sum(), rtol=1e-6, atol=0
    )
    # Against the float32 model the gap is the float16 logits' rounding: float16 spacing is
    # 0.25 on logits of ~300, which moves a per-token loss of ~200 by up to ~0.3, and the
    # mean by no more than that.
    torch.testing.assert_close(loss, reference, rtol=2e-3, atol=0)


@pytest.mark.parametrize("spec", [_t5, _bart], ids=["t5", "bart"])
@torch.inference_mode()
def test_hand_computed_seq2seq_loss_matches_hf_in_float32(spec):
    bridge, reference = _pair(spec)
    source = torch.tensor([[4, 5, 6, 7, 8, 2], [9, 10, 11, 2, 0, 0]])
    attention_mask = (source != 0).long()
    labels = torch.tensor([[12, 13, 14, 15, 2], [16, 17, 2, -100, -100]])

    expected = reference(input_ids=source, attention_mask=attention_mask, labels=labels)
    logits = bridge(source, attention_mask=attention_mask, labels=labels, return_type="logits")
    torch.testing.assert_close(logits, expected.logits)

    loss = bridge._seq2seq_loss(logits, labels, None, per_token=False)

    assert loss.dtype is torch.float32
    torch.testing.assert_close(loss, expected.loss, rtol=1e-6, atol=1e-6)


def _decoder_only_loss(bridge, tokens):
    return bridge(tokens, return_type="loss"), bridge(
        tokens, return_type="loss", loss_per_token=True
    )


def _causal_labels_loss(bridge, tokens):
    labels = tokens.clone()
    labels[:, :3] = -100
    return (
        bridge(tokens, labels=labels, return_type="loss"),
        bridge(tokens, labels=labels, return_type="loss", loss_per_token=True)[:, 2:],
    )


def _seq2seq_loss(bridge, tokens):
    labels = tokens.flip(-1)
    return bridge(tokens, labels=labels, return_type="loss"), bridge(
        tokens, labels=labels, return_type="loss", loss_per_token=True
    )


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64], ids=str
)
@pytest.mark.parametrize(
    "spec,loss_of",
    [(_gpt2, _decoder_only_loss), (_gpt2, _causal_labels_loss), (_t5, _seq2seq_loss)],
    ids=["implicit-labels", "explicit-labels", "seq2seq"],
)
@torch.inference_mode()
def test_mean_loss_dtype_is_promoted_to_float32(spec, loss_of, dtype):
    bridge, _ = _pair(spec, dtype)
    tokens = torch.randint(3, _VOCAB, (4, 24), generator=torch.Generator().manual_seed(2))

    loss, per_token = loss_of(bridge, tokens)

    assert per_token.dtype is dtype
    assert loss.dtype is torch.promote_types(dtype, torch.float32)
    torch.testing.assert_close(loss.double(), per_token.double().mean(), rtol=1e-6, atol=0)
