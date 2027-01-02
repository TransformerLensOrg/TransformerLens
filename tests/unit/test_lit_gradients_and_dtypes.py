"""LIT salience gradients leave the model untouched, and LIT outputs convert from any dtype."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from transformer_lens.lit.utils import compute_token_gradients, tensor_to_numpy


@pytest.mark.parametrize(
    "dtype,expected_np_dtype",
    [
        (torch.bfloat16, np.float32),
        (torch.float16, np.float16),
        (torch.float32, np.float32),
        (torch.int64, np.int64),
        (torch.bool, np.bool_),
    ],
)
def test_tensor_to_numpy_preserves_values(dtype, expected_np_dtype):
    """Dtypes NumPy lacks upcast to float32; the rest keep their dtype."""
    source = torch.tensor([[0.0, 1.5, -2.25], [3.0, 0.0, 7.0]], requires_grad=True)
    tensor = source.to(dtype) if dtype.is_floating_point else source.detach().to(dtype)

    result = tensor_to_numpy(tensor)

    assert result is not None
    assert result.dtype == expected_np_dtype
    reference = tensor.detach().to(torch.float64).numpy()
    np.testing.assert_array_equal(result.astype(np.float64), reference)


@pytest.fixture
def tiny_bridge():
    """Tiny random GPT-2 bridge with an in-memory tokenizer keeps the test offline."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import AutoModelForCausalLM, GPT2Config, PreTrainedTokenizerFast

    from transformer_lens.model_bridge.sources import build_bridge_from_module

    torch.manual_seed(0)
    vocab = {"UNK": 0, "BOS": 1, "EOS": 2, "a": 3, "b": 4, "c": 5}
    raw_tokenizer = Tokenizer(WordLevel(vocab, unk_token="UNK"))
    raw_tokenizer.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw_tokenizer, bos_token="BOS", eos_token="EOS", unk_token="UNK"
    )
    config = GPT2Config(vocab_size=len(vocab), n_positions=8, n_embd=16, n_layer=1, n_head=2)
    config._attn_implementation = "eager"
    hf_model = AutoModelForCausalLM.from_config(config).eval()
    return build_bridge_from_module(
        hf_model, type(hf_model).__name__, hf_config=config, tokenizer=tokenizer, device="cpu"
    ).eval()


def _backward_embedding_grad(model, token_ids, target_pos, target_id):
    """Leaf-swap the embedding output and read its .grad after backward()."""
    captured = {}

    def capture(out, hook):
        captured["leaf"] = out.detach().clone().requires_grad_(True)
        return captured["leaf"]

    logits = model.run_with_hooks(token_ids, fwd_hooks=[("embed.hook_out", capture)])
    logits[0, target_pos, target_id].backward()
    grad = captured["leaf"].grad[0].detach().clone()
    model.zero_grad(set_to_none=True)
    return grad, captured["leaf"][0].detach()


def _assert_no_param_grads(model):
    with_grad = [name for name, p in model.named_parameters() if p.grad is not None]
    assert with_grad == []


def test_compute_token_gradients_leaves_no_param_grads(tiny_bridge):
    """Salience matches the backward() leaf gradient without accumulating parameter grads."""
    model = tiny_bridge
    token_ids = model.to_tokens("a b c", prepend_bos=True)
    expected, inputs = _backward_embedding_grad(model, token_ids, 2, token_ids[0, 3])
    _assert_no_param_grads(model)

    grad_l2, grad_dot_input, _ = compute_token_gradients(model, "a b c")

    _assert_no_param_grads(model)
    assert grad_l2 is not None and grad_dot_input is not None
    np.testing.assert_allclose(grad_l2, expected.norm(dim=-1).numpy(), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(
        grad_dot_input, (expected * inputs).sum(dim=-1).numpy(), rtol=1e-6, atol=1e-8
    )
    assert np.all(grad_l2[:3] > 0)


def test_lit_wrapper_gradients_leave_no_param_grads(tiny_bridge):
    """The LIT wrapper's salience matches backward() without accumulating parameter grads."""
    from transformer_lens.lit.constants import OUTPUT_FIELDS
    from transformer_lens.lit.model import TransformerLensLIT, TransformerLensLITConfig

    model = tiny_bridge
    token_ids = model.to_tokens("a b c", prepend_bos=True)
    expected, _ = _backward_embedding_grad(model, token_ids, -2, token_ids[0, -1])
    _assert_no_param_grads(model)

    # Only model and config are read, so LIT itself is not needed here.
    wrapper = SimpleNamespace(model=model, config=TransformerLensLITConfig(device="cpu"))
    output = TransformerLensLIT._compute_gradients(wrapper, "a b c", {})

    _assert_no_param_grads(model)
    np.testing.assert_allclose(
        output[OUTPUT_FIELDS.GRAD_L2], expected.numpy(), rtol=1e-6, atol=1e-8
    )
    assert np.abs(output[OUTPUT_FIELDS.GRAD_L2]).sum() > 0
