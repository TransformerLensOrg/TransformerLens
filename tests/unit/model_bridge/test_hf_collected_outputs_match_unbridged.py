"""HF-collected attentions and hidden states on a bridged model match the unbridged model."""

import copy

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    PreTrainedTokenizerFast,
)

from transformer_lens.model_bridge import TransformerBridge

TOKENS = torch.tensor([[1, 5, 9, 2, 7, 3]])
N_LAYERS = 3

# model_type: (HF class, extra config)
ARCHS = {
    # The bridge calls HF's attention module.
    "opt": (AutoModelForCausalLM, {"ffn_dim": 64, "word_embed_proj_dim": 32}),
    "bert": (AutoModelForMaskedLM, {"intermediate_size": 64}),
    # The bridge computes attention itself: rotary, joint QKV, joint QKV with rotary, MLA.
    "llama": (AutoModelForCausalLM, {"intermediate_size": 64, "num_key_value_heads": 2}),
    "gpt2": (AutoModelForCausalLM, {}),
    "gpt_neox": (AutoModelForCausalLM, {"intermediate_size": 64}),
    "deepseek_v3": (
        AutoModelForCausalLM,
        {
            "intermediate_size": 64,
            "num_key_value_heads": 4,
            "q_lora_rank": 16,
            "kv_lora_rank": 8,
            "qk_rope_head_dim": 4,
            "qk_nope_head_dim": 4,
            "v_head_dim": 8,
            "first_k_dense_replace": N_LAYERS,
            "architectures": ["DeepseekV3ForCausalLM"],
        },
    ),
}


def _tokenizer():
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<unk>": 0}, unk_token="<unk>")),
        unk_token="<unk>",
        eos_token="<unk>",
        pad_token="<unk>",
    )


@pytest.mark.parametrize("model_type", list(ARCHS))
def test_output_attentions_and_hidden_states_match_unbridged(model_type):
    model_cls, extra = ARCHS[model_type]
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
    bridge = TransformerBridge.boot_transformers(
        "tiny-random", hf_model=hf_model, tokenizer=_tokenizer(), device="cpu"
    )

    with torch.no_grad():
        expected = reference(TOKENS, output_attentions=True, output_hidden_states=True)
        actual = bridge.original_model(TOKENS, output_attentions=True, output_hidden_states=True)

    # Each layer is recorded once: not skipped where the bridge computes attention itself,
    # nor repeated by output-capture hooks installed after bridging.
    assert len(expected.attentions) == N_LAYERS
    assert len(actual.attentions) == len(expected.attentions)
    assert len(actual.hidden_states) == len(expected.hidden_states)
    for got, want in zip(actual.attentions, expected.attentions):
        torch.testing.assert_close(got, want)
    for got, want in zip(actual.hidden_states, expected.hidden_states):
        torch.testing.assert_close(got, want)
