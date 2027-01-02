"""LIT token salience refuses encoder-decoder models before running them."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    BartConfig,
    BartForConditionalGeneration,
    GPT2Config,
    GPT2LMHeadModel,
    M2M100Config,
    M2M100ForConditionalGeneration,
    PreTrainedTokenizerFast,
    T5Config,
    T5ForConditionalGeneration,
)

from transformer_lens.lit.constants import OUTPUT_FIELDS
from transformer_lens.lit.model import TransformerLensLIT, TransformerLensLITConfig
from transformer_lens.lit.utils import compute_token_gradients, get_model_info
from transformer_lens.model_bridge.sources import build_bridge_from_module

_VOCAB = {"PAD": 0, "BOS": 1, "EOS": 2, "UNK": 3, "a": 4, "b": 5, "c": 6}
_IDS = dict(vocab_size=len(_VOCAB), pad_token_id=0, bos_token_id=1, eos_token_id=2)
_BART_STYLE = dict(
    d_model=16,
    encoder_layers=1,
    decoder_layers=1,
    encoder_attention_heads=2,
    decoder_attention_heads=2,
    encoder_ffn_dim=32,
    decoder_ffn_dim=32,
    max_position_embeddings=32,
    decoder_start_token_id=2,
)


def _build(name):
    raw = Tokenizer(WordLevel(_VOCAB, unk_token="UNK"))
    raw.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, bos_token="BOS", eos_token="EOS", unk_token="UNK", pad_token="PAD"
    )
    model_cls, config = {
        "bart": (BartForConditionalGeneration, BartConfig(**_BART_STYLE, **_IDS)),
        "m2m100": (M2M100ForConditionalGeneration, M2M100Config(**_BART_STYLE, **_IDS)),
        "t5": (
            T5ForConditionalGeneration,
            T5Config(
                d_model=16,
                d_kv=8,
                d_ff=32,
                num_layers=1,
                num_decoder_layers=1,
                num_heads=2,
                decoder_start_token_id=0,
                **_IDS,
            ),
        ),
        "gpt2": (
            GPT2LMHeadModel,
            GPT2Config(n_positions=8, n_embd=16, n_layer=1, n_head=2, **_IDS),
        ),
    }[name]
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    hf_model = model_cls(config).eval()
    return build_bridge_from_module(
        hf_model, model_cls.__name__, hf_config=config, tokenizer=tokenizer, device="cpu"
    ).eval()


def _forbid_forward(bridge, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("salience ran a forward before refusing")

    monkeypatch.setattr(bridge, "run_with_hooks", fail)
    monkeypatch.setattr(bridge, "run_with_cache", fail)


@pytest.mark.parametrize("name", ["bart", "m2m100", "t5"])
def test_compute_token_gradients_refuses_encoder_decoder(name, monkeypatch):
    bridge = _build(name)
    _forbid_forward(bridge, monkeypatch)
    with pytest.raises(ValueError, match="decoder-only"):
        compute_token_gradients(bridge, "a b c")


@pytest.mark.parametrize("name", ["bart", "m2m100", "t5"])
def test_lit_wrapper_gradients_refuse_encoder_decoder(name, monkeypatch):
    bridge = _build(name)
    _forbid_forward(bridge, monkeypatch)
    # Only model and config are read, so LIT itself is not needed here.
    wrapper = SimpleNamespace(model=bridge, config=TransformerLensLITConfig(device="cpu"))
    with pytest.raises(ValueError, match="decoder-only"):
        TransformerLensLIT._compute_gradients(wrapper, "a b c", {})


def _wrapper(bridge, **config):
    """Bypass __init__, which needs lit-nlp; predict() reads only these attributes."""
    wrapper = object.__new__(TransformerLensLIT)
    wrapper.model = bridge
    wrapper.config = TransformerLensLITConfig(device="cpu", top_k=5, **config)
    wrapper._model_info = get_model_info(bridge)
    return wrapper


@pytest.mark.parametrize("name", ["bart", "t5"])
def test_lit_predict_refuses_encoder_decoder_with_default_config(name, monkeypatch):
    bridge = _build(name)
    _forbid_forward(bridge, monkeypatch)
    with pytest.raises(ValueError, match="decoder-only"):
        list(_wrapper(bridge).predict([{"text": "a b c"}]))


def test_decoder_only_salience_still_runs():
    bridge = _build("gpt2")
    grad_l2, _, tokens = compute_token_gradients(bridge, "a b c")
    assert grad_l2 is not None and grad_l2.shape == (len(tokens),)
    assert np.all(grad_l2[:-1] > 0)

    wrapper = SimpleNamespace(model=bridge, config=TransformerLensLITConfig(device="cpu"))
    output = TransformerLensLIT._compute_gradients(wrapper, "a b c", {})
    assert output[OUTPUT_FIELDS.GRAD_L2].shape == (len(tokens), 16)
    assert np.abs(output[OUTPUT_FIELDS.GRAD_L2]).sum() > 0

    (prediction,) = _wrapper(bridge).predict([{"text": "a b c"}])
    assert prediction[OUTPUT_FIELDS.GRAD_L2].shape == (len(tokens), 16)
