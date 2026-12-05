"""HF-collected attentions and hidden states on a bridged model match the unbridged model."""

import copy

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForMaskedLM

from transformer_lens.model_bridge import TransformerBridge

TOKENS = torch.tensor([[1, 5, 9, 2, 7, 3]])
N_LAYERS = 3

# (model_type, HF class, extra config, name boot uses for its tokenizer)
ARCHS = {
    "opt": (
        AutoModelForCausalLM,
        {"ffn_dim": 64, "word_embed_proj_dim": 32},
        "facebook/opt-125m",
    ),
    "bert": (
        AutoModelForMaskedLM,
        {"intermediate_size": 64},
        "google-bert/bert-base-cased",
    ),
}


@pytest.mark.parametrize("model_type", list(ARCHS))
def test_output_attentions_and_hidden_states_match_unbridged(model_type):
    model_cls, extra, tokenizer_name = ARCHS[model_type]
    cfg = AutoConfig.for_model(
        model_type,
        hidden_size=32,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=4,
        vocab_size=100,
        max_position_embeddings=64,
        **extra,
    )
    torch.manual_seed(0)
    hf_model = model_cls.from_config(cfg, attn_implementation="eager").eval()
    reference = copy.deepcopy(hf_model)
    bridge = TransformerBridge.boot_transformers(tokenizer_name, hf_model=hf_model, device="cpu")

    with torch.no_grad():
        expected = reference(TOKENS, output_attentions=True, output_hidden_states=True)
        actual = bridge.original_model(TOKENS, output_attentions=True, output_hidden_states=True)

    # Output-capture hooks installed after bridging would record each layer more than once.
    assert len(expected.attentions) == N_LAYERS
    assert len(actual.attentions) == len(expected.attentions)
    assert len(actual.hidden_states) == len(expected.hidden_states)
    for got, want in zip(actual.attentions, expected.attentions):
        torch.testing.assert_close(got, want)
    for got, want in zip(actual.hidden_states, expected.hidden_states):
        torch.testing.assert_close(got, want)
