"""A single-row attention mask is shared across the batch; any other shape mismatch is rejected."""

import pytest
import torch
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    LlamaConfig,
    LlamaForCausalLM,
    PretrainedConfig,
    PreTrainedModel,
)

from transformer_lens.model_bridge.sources import build_bridge_from_module

TOKENS = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15]])


@pytest.fixture(scope="module", params=["llama", "gpt2"])
def bridge(request):
    config: PretrainedConfig
    model_class: type[PreTrainedModel]
    if request.param == "llama":
        config = LlamaConfig(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        model_class = LlamaForCausalLM
    else:
        config = GPT2Config(vocab_size=32, n_positions=32, n_embd=32, n_layer=3, n_head=4)
        model_class = GPT2LMHeadModel
    config._attn_implementation = "eager"
    with torch.random.fork_rng():
        torch.manual_seed(0)
        model = model_class(config).eval()
    return build_bridge_from_module(
        model, model_class.__name__, hf_config=config, dtype=torch.float32, device="cpu"
    ).eval()


@pytest.fixture(scope="module")
def residual(bridge):
    with torch.no_grad():
        _, cache = bridge.run_with_cache(TOKENS)
    return cache["blocks.1.hook_resid_pre"]


def _run(bridge, residual, entry, mask):
    if entry == "resume":
        return bridge(residual, start_at_layer=1, attention_mask=mask)
    return bridge(TOKENS, attention_mask=mask)


@pytest.mark.parametrize("entry", ["tokens", "resume"])
@pytest.mark.parametrize("row", [[1, 1, 0, 1, 1], [0, 0, 1, 1, 1]])
def test_single_row_mask_matches_repeated_mask(bridge, residual, entry, row):
    mask = torch.tensor([row])
    with torch.no_grad():
        shared = _run(bridge, residual, entry, mask)
        repeated = _run(bridge, residual, entry, mask.repeat(TOKENS.shape[0], 1))
    torch.testing.assert_close(shared, repeated, rtol=0, atol=1e-6)


@pytest.mark.parametrize("entry", ["tokens", "resume"])
@pytest.mark.parametrize("shape", [(2, 5), (4, 5), (3, 4), (1, 4)])
def test_mismatched_mask_raises(bridge, residual, entry, shape):
    mask = torch.ones(shape, dtype=torch.long)
    expected = rf"attention_mask of shape \({shape[0]}, {shape[1]}\) .* input of shape \(3, 5"
    with pytest.raises(ValueError, match=expected):
        with torch.no_grad():
            _run(bridge, residual, entry, mask)
