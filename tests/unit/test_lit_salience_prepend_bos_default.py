"""LIT tokenization and salience follow the model's own BOS default unless told otherwise."""

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    AutoModelForCausalLM,
    BloomConfig,
    GPT2Config,
    PreTrainedTokenizerFast,
)

from transformer_lens.lit.utils import compute_token_gradients, get_tokens_from_model
from transformer_lens.model_bridge.sources import build_bridge_from_module

TEXT = "a b c a"


def _build(name):
    vocab = {"UNK": 0, "BOS": 1, "EOS": 2, "a": 3, "b": 4, "c": 5}
    raw = Tokenizer(WordLevel(vocab, unk_token="UNK"))
    raw.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, bos_token="BOS", eos_token="EOS", unk_token="UNK"
    )
    config = (
        GPT2Config(vocab_size=len(vocab), n_positions=8, n_embd=16, n_layer=1, n_head=2)
        if name == "gpt2"
        else BloomConfig(vocab_size=len(vocab), hidden_size=16, n_layer=1, n_head=2)
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    hf_model = AutoModelForCausalLM.from_config(config).eval()
    return build_bridge_from_module(
        hf_model, type(hf_model).__name__, hf_config=config, tokenizer=tokenizer, device="cpu"
    ).eval()


@pytest.fixture(scope="module")
def bloom():
    bridge = _build("bloom")
    assert bridge.cfg.default_prepend_bos is False
    return bridge


@pytest.fixture(scope="module")
def gpt2():
    bridge = _build("gpt2")
    assert bridge.cfg.default_prepend_bos is True
    return bridge


def _reference_grad(model, token_ids):
    """Embedding-output gradient of the last token's logit, on the given tokens."""
    captured = {}

    def capture(out, hook):
        captured["leaf"] = out.detach().clone().requires_grad_(True)
        return captured["leaf"]

    logits = model.run_with_hooks(token_ids, fwd_hooks=[("embed.hook_out", capture)])
    (grad,) = torch.autograd.grad(logits[0, -2, token_ids[0, -1]], captured["leaf"])
    return grad[0], captured["leaf"][0].detach()


def test_tokens_follow_model_default_without_bos(bloom):
    expected = bloom.to_tokens(TEXT)[0]
    assert expected[0].item() != bloom.tokenizer.bos_token_id

    tokens, token_ids = get_tokens_from_model(bloom, TEXT)

    assert token_ids.tolist() == expected.tolist()
    assert tokens == bloom.tokenizer.convert_ids_to_tokens(expected.tolist())


def test_salience_follows_model_default_without_bos(bloom):
    token_ids = bloom.to_tokens(TEXT)
    expected, inputs = _reference_grad(bloom, token_ids)

    grad_l2, grad_dot_input, tokens = compute_token_gradients(bloom, TEXT)

    assert tokens == ["a", "b", "c", "a"]
    assert grad_l2 is not None and grad_dot_input is not None
    assert grad_l2.shape == (token_ids.shape[1],)
    np.testing.assert_allclose(grad_l2, expected.norm(dim=-1).numpy(), rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(
        grad_dot_input, (expected * inputs).sum(dim=-1).numpy(), rtol=1e-5, atol=1e-7
    )


@pytest.mark.parametrize("prepend_bos", [True, False])
@pytest.mark.parametrize("name", ["bloom", "gpt2"])
def test_explicit_prepend_bos_wins(name, prepend_bos, request):
    model = request.getfixturevalue(name)
    expected = model.to_tokens(TEXT, prepend_bos=prepend_bos)[0].tolist()
    assert (expected[0] == model.tokenizer.bos_token_id) is prepend_bos

    _, token_ids = get_tokens_from_model(model, TEXT, prepend_bos=prepend_bos)
    grad_l2, _, tokens = compute_token_gradients(model, TEXT, prepend_bos=prepend_bos)

    assert token_ids.tolist() == expected
    assert len(tokens) == len(expected)
    assert grad_l2 is not None and grad_l2.shape == (len(expected),)


def test_default_bos_model_matches_explicit_true(gpt2):
    """For a model that prepends by default, the None default is the old True behaviour."""
    tokens_default, ids_default = get_tokens_from_model(gpt2, TEXT)
    tokens_true, ids_true = get_tokens_from_model(gpt2, TEXT, prepend_bos=True)
    assert tokens_default == tokens_true == ["BOS", "a", "b", "c", "a"]
    assert torch.equal(ids_default, ids_true)

    default = compute_token_gradients(gpt2, TEXT)
    explicit = compute_token_gradients(gpt2, TEXT, prepend_bos=True)
    assert default[2] == explicit[2]
    assert default[0] is not None and explicit[0] is not None
    np.testing.assert_array_equal(default[0], explicit[0])
    np.testing.assert_array_equal(default[1], explicit[1])


def _wrapper(model, **config):
    """Bypass __init__, which needs lit-nlp; predict() reads only these attributes."""
    from transformer_lens.lit.model import TransformerLensLIT, TransformerLensLITConfig
    from transformer_lens.lit.utils import get_model_info

    wrapper = object.__new__(TransformerLensLIT)
    wrapper.model = model
    wrapper.config = TransformerLensLITConfig(device="cpu", top_k=5, **config)
    wrapper._model_info = get_model_info(model)
    return wrapper


def test_lit_wrapper_follows_model_default_without_bos(bloom):
    from transformer_lens.lit.constants import OUTPUT_FIELDS

    expected = bloom.tokenizer.convert_ids_to_tokens(bloom.to_tokens(TEXT)[0].tolist())
    _, _, salience_tokens = compute_token_gradients(bloom, TEXT)

    (output,) = _wrapper(bloom).predict([{"text": TEXT}])

    assert output[OUTPUT_FIELDS.TOKENS] == expected == salience_tokens
    n_tokens = len(expected)
    assert len(output[OUTPUT_FIELDS.TOP_K_TOKENS]) == n_tokens
    assert output[OUTPUT_FIELDS.INPUT_EMBEDDINGS].shape[0] == n_tokens
    assert output[OUTPUT_FIELDS.GRAD_L2].shape[0] == n_tokens


@pytest.mark.parametrize("prepend_bos", [True, False])
@pytest.mark.parametrize("name", ["bloom", "gpt2"])
def test_lit_wrapper_explicit_prepend_bos_wins(name, prepend_bos, request):
    from transformer_lens.lit.constants import OUTPUT_FIELDS

    model = request.getfixturevalue(name)
    ids = model.to_tokens(TEXT, prepend_bos=prepend_bos)[0].tolist()
    expected = model.tokenizer.convert_ids_to_tokens(ids)

    (output,) = _wrapper(model, prepend_bos=prepend_bos).predict([{"text": TEXT}])

    assert (expected[0] == "BOS") is prepend_bos
    assert output[OUTPUT_FIELDS.TOKENS] == expected
    assert output[OUTPUT_FIELDS.GRAD_L2].shape[0] == len(expected)


def test_lit_wrapper_default_bos_model_matches_explicit_true(gpt2):
    from transformer_lens.lit.constants import OUTPUT_FIELDS

    (default,) = _wrapper(gpt2).predict([{"text": TEXT}])
    (explicit,) = _wrapper(gpt2, prepend_bos=True).predict([{"text": TEXT}])

    assert default[OUTPUT_FIELDS.TOKENS] == explicit[OUTPUT_FIELDS.TOKENS]
    assert default[OUTPUT_FIELDS.TOKENS][0] == "BOS"
    assert default.keys() == explicit.keys()
    for key in (OUTPUT_FIELDS.GRAD_L2, OUTPUT_FIELDS.INPUT_EMBEDDINGS):
        np.testing.assert_array_equal(default[key], explicit[key])
