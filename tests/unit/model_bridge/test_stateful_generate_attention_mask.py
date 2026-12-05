"""Cached generate() on pure-SSM models matches HF when an attention mask is in play."""

import copy

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    FalconMambaConfig,
    FalconMambaForCausalLM,
    Mamba2Config,
    Mamba2ForCausalLM,
    MambaConfig,
    MambaForCausalLM,
    PreTrainedTokenizerFast,
)

from transformer_lens.model_bridge.sources import build_bridge_from_module

VOCAB = 64
PAD = 0
NEW_TOKENS = 6


def _tokenizer():
    vocab = {"<pad>": PAD, "<bos>": 1, "<eos>": 2, **{f"w{i}": i for i in range(3, VOCAB)}}
    backend = Tokenizer(WordLevel(vocab, unk_token="<pad>"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, bos_token="<bos>", eos_token="<eos>", pad_token="<pad>"
    )


def _mamba_kwargs():
    return dict(
        vocab_size=VOCAB,
        hidden_size=32,
        state_size=8,
        num_hidden_layers=2,
        expand=2,
        time_step_rank=4,
        conv_kernel=4,
        pad_token_id=PAD,
        bos_token_id=1,
        eos_token_id=2,
    )


def _mamba():
    return MambaForCausalLM, MambaConfig(**_mamba_kwargs())


def _falcon_mamba():
    return FalconMambaForCausalLM, FalconMambaConfig(**_mamba_kwargs())


def _mamba2():
    return Mamba2ForCausalLM, Mamba2Config(
        vocab_size=VOCAB,
        hidden_size=32,
        num_hidden_layers=2,
        state_size=16,
        expand=2,
        head_dim=16,
        num_heads=4,
        n_groups=2,
        conv_kernel=4,
        chunk_size=8,
        pad_token_id=PAD,
        bos_token_id=1,
        eos_token_id=2,
    )


@pytest.fixture(
    scope="module",
    params=[_mamba, _falcon_mamba, _mamba2],
    ids=["mamba", "falcon_mamba", "mamba2"],
)
def models(request):
    model_cls, config = request.param()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = model_cls(config).float().eval()
        # Default init decodes one repeated token, which would hide divergence.
        with torch.no_grad():
            for param in model.parameters():
                param.add_(0.2 * torch.randn_like(param))
    reference = copy.deepcopy(model)
    bridge = build_bridge_from_module(
        model, model_cls.__name__, hf_config=config, device="cpu", tokenizer=_tokenizer()
    ).eval()
    return bridge, reference


PROMPT = torch.tensor([[25, 13, 41, 7, 56, 30, 9, 47, 18]])

CASES = {
    "no_mask": (PROMPT, {}),
    "all_ones_mask": (PROMPT, {"attention_mask": torch.ones_like(PROMPT)}),
    "batched_list": (["w5 w9 w11 w20 w33 w40 w7", "w8 w12 w30"], {}),
}


@pytest.mark.parametrize("case", list(CASES))
def test_cached_generate_matches_hf(models, case):
    bridge, reference = models
    prompt, kwargs = CASES[case]
    with torch.no_grad():
        result, input_tokens = bridge.generate(
            prompt,
            max_new_tokens=NEW_TOKENS,
            do_sample=False,
            stop_at_eos=False,
            verbose=False,
            use_past_kv_cache=True,
            return_type="tokens",
            output_logits=True,
            return_input_tokens=True,
            **kwargs,
        )
        hf_kwargs = dict(kwargs)
        if case == "batched_list":
            assert (input_tokens[:, 0] == PAD).any(), "prompts must need padding"
            hf_kwargs["attention_mask"] = (input_tokens != PAD).long()
        expected = reference.generate(
            input_tokens,
            max_new_tokens=NEW_TOKENS,
            do_sample=False,
            eos_token_id=[],
            pad_token_id=PAD,
            return_dict_in_generate=True,
            output_logits=True,
            **hf_kwargs,
        )
    assert expected.sequences[:, -NEW_TOKENS:].unique().numel() > 2, "degenerate model"
    assert torch.equal(result.sequences, expected.sequences)
    assert len(result.logits) == len(expected.logits) == NEW_TOKENS
    for actual, reference_logits in zip(result.logits, expected.logits):
        torch.testing.assert_close(actual, reference_logits, rtol=1e-5, atol=1e-5)
