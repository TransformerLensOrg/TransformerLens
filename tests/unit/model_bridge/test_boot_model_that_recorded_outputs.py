"""Booting a HF model that has already recorded outputs doesn't make HF record each layer twice."""

import copy

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import (
    BartConfig,
    BartForConditionalGeneration,
    BertConfig,
    BertForMaskedLM,
    OPTConfig,
    OPTForCausalLM,
    PreTrainedTokenizerFast,
)

from transformer_lens.model_bridge import TransformerBridge

TOKENS = torch.tensor([[1, 5, 9, 2, 7, 3]])
N_LAYERS = 2


def _bert():
    config = BertConfig(
        vocab_size=100,
        hidden_size=32,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=4,
        intermediate_size=64,
        architectures=["BertForMaskedLM"],
        attn_implementation="eager",
    )
    return BertForMaskedLM(config)


def _opt():
    config = OPTConfig(
        vocab_size=100,
        hidden_size=32,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=4,
        ffn_dim=64,
        word_embed_proj_dim=32,
        architectures=["OPTForCausalLM"],
        attn_implementation="eager",
    )
    return OPTForCausalLM(config)


def _bart():
    config = BartConfig(
        vocab_size=100,
        d_model=32,
        encoder_layers=N_LAYERS,
        decoder_layers=N_LAYERS,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        encoder_ffn_dim=64,
        decoder_ffn_dim=64,
        architectures=["BartForConditionalGeneration"],
        attn_implementation="eager",
    )
    return BartForConditionalGeneration(config)


def _tokenizer():
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<unk>": 0}, unk_token="<unk>")),
        unk_token="<unk>",
        eos_token="<unk>",
        pad_token="<unk>",
    )


@pytest.mark.parametrize(
    "build, run_before_boot, recorded",
    [
        (_bert, lambda model: model, ["attentions", "hidden_states"]),
        (_opt, lambda model: model, ["attentions", "hidden_states"]),
        # Leaves the decoder without hooks, which boot still has to install.
        (
            _bart,
            lambda model: model.get_encoder(),
            [
                "encoder_attentions",
                "encoder_hidden_states",
                "decoder_attentions",
                "decoder_hidden_states",
                "cross_attentions",
            ],
        ),
    ],
    ids=["bert", "opt", "bart_encoder_only"],
)
def test_hf_outputs_match_unbridged(build, run_before_boot, recorded):
    torch.manual_seed(0)
    hf_model = build().eval()
    reference = copy.deepcopy(hf_model)

    with torch.no_grad():
        run_before_boot(hf_model)(TOKENS, output_attentions=True)
        bridge = TransformerBridge.boot_transformers(
            "tiny-random", hf_model=hf_model, tokenizer=_tokenizer(), device="cpu"
        )
        expected = reference(TOKENS, output_attentions=True, output_hidden_states=True)
        actual = bridge.original_model(TOKENS, output_attentions=True, output_hidden_states=True)

    for key in recorded:
        assert len(expected[key]) == N_LAYERS + ("hidden_states" in key), key
        assert len(actual[key]) == len(expected[key]), key
        for got, want in zip(actual[key], expected[key]):
            torch.testing.assert_close(got, want)
