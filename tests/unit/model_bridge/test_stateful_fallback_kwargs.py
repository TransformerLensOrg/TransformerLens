"""Stateful hf_generate fallback: extra kwargs reach HF, the structured result matches the
hooked loop's keys, and the bridge's own prompt preparation is what HF receives."""

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import MambaConfig, MambaForCausalLM, PreTrainedTokenizerFast

from transformer_lens.model_bridge.sources._bridge_builder import (
    build_bridge_from_module,
)

GREEDY = dict(max_new_tokens=3, do_sample=False, stop_at_eos=False, verbose=False)


@pytest.fixture(scope="module")
def mamba_bridge():
    config = MambaConfig(
        vocab_size=16,
        hidden_size=16,
        state_size=4,
        num_hidden_layers=1,
        expand=2,
        time_step_rank=2,
        conv_kernel=4,
        bos_token_id=1,
        eos_token_id=2,
    )
    vocab = {"<unk>": 0, "<bos>": 1, "<eos>": 2, "hello": 3, "world": 4, "again": 5}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token="<eos>",
    )
    torch.manual_seed(0)
    return build_bridge_from_module(
        MambaForCausalLM(config).eval(),
        "MambaForCausalLM",
        hf_config=config,
        tokenizer=tokenizer,
        device="cpu",
    ).eval()


@pytest.fixture
def hf_spy(mamba_bridge, monkeypatch):
    seen: dict = {}
    generate = mamba_bridge.original_model.generate

    def record(tokens, **kwargs):
        seen["tokens"] = tokens.clone()
        seen["mask"] = kwargs.get("attention_mask")
        return generate(tokens, **kwargs)

    monkeypatch.setattr(mamba_bridge.original_model, "generate", record)
    return seen


@pytest.mark.parametrize("use_past_kv_cache", [True, False])
def test_fallback_rejects_unknown_kwarg(mamba_bridge, use_past_kv_cache):
    with pytest.raises(ValueError, match="stray"):
        mamba_bridge.generate(
            torch.tensor([[1, 3, 4]]), use_past_kv_cache=use_past_kv_cache, stray=1, **GREEDY
        )


def test_fallback_honours_extra_generation_kwarg(mamba_bridge):
    tokens = torch.tensor([[1, 3, 4]])
    hf_kwargs = dict(max_new_tokens=3, do_sample=False, stop_at_eos=False, return_type="tokens")
    expected = mamba_bridge.hf_generate(tokens, no_repeat_ngram_size=1, **hf_kwargs)
    unconstrained = mamba_bridge.hf_generate(tokens, **hf_kwargs)
    actual = mamba_bridge.generate(tokens, no_repeat_ngram_size=1, **GREEDY)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not torch.equal(actual, unconstrained)


def test_fallback_logits_result_has_hooked_keys(mamba_bridge):
    hooked = mamba_bridge.generate("hello world", output_logits=True, **GREEDY)
    fallback = mamba_bridge.generate(
        "hello world", use_past_kv_cache=False, output_logits=True, **GREEDY
    )
    assert list(fallback.keys()) == list(hooked.keys())
    assert getattr(fallback, "past_key_values", None) is None
    torch.testing.assert_close(fallback.sequences, hooked.sequences, rtol=0, atol=0)
    for f, h in zip(fallback.logits, hooked.logits):
        torch.testing.assert_close(f, h, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("prepend_bos, expected_tokens", [(False, [[3, 4]]), (True, [[1, 3, 4]])])
def test_fallback_feeds_hf_the_bridge_bos_choice(
    mamba_bridge, hf_spy, prepend_bos, expected_tokens
):
    """The tokenizer prepends BOS itself, so prepend_bos=False must reach HF without one."""
    mamba_bridge.generate("hello world", use_past_kv_cache=False, prepend_bos=prepend_bos, **GREEDY)
    assert hf_spy["tokens"].tolist() == expected_tokens
    assert hf_spy["mask"] is None


@pytest.mark.parametrize(
    "prepend_bos, expected_tokens",
    [(False, [[3, 4, 5], [2, 2, 3]]), (True, [[1, 3, 4, 5], [2, 2, 1, 3]])],
)
def test_fallback_keeps_explicit_mask_on_list_prompt(
    mamba_bridge, hf_spy, prepend_bos, expected_tokens
):
    """An explicit mask unlike the padding mask must reach HF in place of it."""
    explicit = torch.ones(2, len(expected_tokens[0]), dtype=torch.long)
    explicit[1, 1] = 0
    mamba_bridge.generate(
        ["hello world again", "hello"],
        use_past_kv_cache=False,
        prepend_bos=prepend_bos,
        attention_mask=explicit,
        **GREEDY,
    )
    assert hf_spy["tokens"].tolist() == expected_tokens
    assert hf_spy["mask"].tolist() == explicit.tolist()
