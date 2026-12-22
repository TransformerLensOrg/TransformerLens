"""Offline seq2seq streaming regressions using tiny random models."""

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    BartConfig,
    BartForConditionalGeneration,
    PreTrainedTokenizerFast,
    StoppingCriteria,
    StoppingCriteriaList,
    T5Config,
    T5ForConditionalGeneration,
)

from tests.integration.model_bridge.helpers import make_tiny_pair
from transformer_lens.model_bridge import TransformerBridge


@pytest.fixture(scope="module", params=("bart", "t5"))
def seq2seq_bridge(request) -> TransformerBridge:
    if request.param == "bart":
        config = BartConfig(
            vocab_size=32,
            d_model=16,
            encoder_layers=1,
            decoder_layers=1,
            encoder_attention_heads=2,
            decoder_attention_heads=2,
            encoder_ffn_dim=32,
            decoder_ffn_dim=32,
            max_position_embeddings=32,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            decoder_start_token_id=2,
        )
        bridge, _ = make_tiny_pair(
            config, "BartForConditionalGeneration", loader=BartForConditionalGeneration
        )
    else:
        config = T5Config(
            vocab_size=32,
            d_model=16,
            d_kv=8,
            d_ff=32,
            num_layers=1,
            num_decoder_layers=1,
            num_heads=2,
            pad_token_id=0,
            eos_token_id=1,
            decoder_start_token_id=0,
        )
        bridge, _ = make_tiny_pair(
            config, "T5ForConditionalGeneration", loader=T5ForConditionalGeneration
        )
    return bridge


def _tiny_bart_pair(**config_overrides):
    config = BartConfig(
        vocab_size=32,
        d_model=16,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        max_position_embeddings=32,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        decoder_start_token_id=2,
        **config_overrides,
    )
    return make_tiny_pair(
        config, "BartForConditionalGeneration", loader=BartForConditionalGeneration
    )


def test_forced_eos_config_default_matches_hf_generate():
    """BART-family configs pin forced_eos_token_id; HF forces it as the final
    token once max length is reached. Greedy decoding must match HF token for
    token, including that forced final step, on both generation paths."""
    bridge, ref = _tiny_bart_pair(forced_eos_token_id=3)
    source = torch.tensor([[4, 5, 6, 2]])
    options = dict(max_new_tokens=4, do_sample=False)
    hf_out = ref.generate(source, **options)
    # Max length must actually be reached, or the forced step never fires and
    # the comparison is vacuous.
    assert hf_out.shape == (1, 5), hf_out
    assert hf_out[0, -1].item() == 3
    out = bridge.generate(source, eos_token_id=2, return_type="tokens", verbose=False, **options)
    assert out.tolist() == hf_out.tolist()
    chunks = list(
        bridge.generate_stream(
            source, eos_token_id=2, return_type="tokens", verbose=False, **options
        )
    )
    assert torch.cat(chunks, dim=1).tolist() == hf_out.tolist()
    # Vacuity guard: without the config value the final greedy token differs.
    bridge.original_model.generation_config.forced_eos_token_id = None
    unforced = bridge.generate(
        source, eos_token_id=2, return_type="tokens", verbose=False, **options
    )
    assert unforced[0, -1].item() != 3, unforced


def test_stream_explicit_forced_bos_overrides_config(seq2seq_bridge, monkeypatch):
    config = seq2seq_bridge.original_model.generation_config
    monkeypatch.setattr(config, "forced_bos_token_id", 8)
    source = torch.tensor([[4, 5, 6, 2]])
    options = dict(
        max_new_tokens=3,
        do_sample=False,
        stop_at_eos=False,
        verbose=False,
        return_type="tokens",
        forced_bos_token_id=9,
    )
    expected = seq2seq_bridge.generate(source, **options)
    chunks = list(seq2seq_bridge.generate_stream(source, max_tokens_per_yield=2, **options))
    assert chunks[0][0, 1].item() == 9
    torch.testing.assert_close(torch.cat(chunks, dim=1), expected, rtol=0, atol=0)


def test_stream_tensor_attention_mask_matches_generate(seq2seq_bridge):
    source = torch.tensor([[4, 5, 6, 2], [0, 0, 9, 2]])
    mask = torch.tensor([[1, 1, 1, 1], [0, 0, 1, 1]])
    options = dict(
        max_new_tokens=3,
        do_sample=False,
        stop_at_eos=False,
        verbose=False,
        return_type="tokens",
    )
    expected = seq2seq_bridge.generate(source, attention_mask=mask, **options)
    masks = []

    def record(module, args, kwargs):
        masks.append(kwargs["attention_mask"].clone())

    handle = seq2seq_bridge.register_forward_pre_hook(record, with_kwargs=True)
    try:
        chunks = list(seq2seq_bridge.generate_stream(source, attention_mask=mask, **options))
    finally:
        handle.remove()
    assert len(masks) == 3
    for seen in masks:
        torch.testing.assert_close(seen, mask, rtol=0, atol=0)
    torch.testing.assert_close(torch.cat(chunks, dim=1), expected, rtol=0, atol=0)


def _drain_stream(bridge, *args, **kwargs):
    return list(bridge.generate_stream(*args, **kwargs))


@pytest.mark.parametrize(
    "run", (TransformerBridge.generate, _drain_stream), ids=("generate", "generate_stream")
)
def test_padding_side_masks_a_padded_encoder_tensor(seq2seq_bridge, run, monkeypatch):
    # The pad is read off the tokenizer; both configs pad with id 0.
    pad_only = Tokenizer(WordLevel({"<pad>": 0}, unk_token="<pad>"))
    monkeypatch.setattr(
        seq2seq_bridge,
        "tokenizer",
        PreTrainedTokenizerFast(tokenizer_object=pad_only, pad_token="<pad>"),
    )
    source = torch.tensor([[4, 5, 6, 2], [9, 2, 0, 0]])
    masks = []

    def record(module, args, kwargs):
        if "attention_mask" in kwargs:
            masks.append(kwargs["attention_mask"].clone())

    handle = seq2seq_bridge.register_forward_pre_hook(record, with_kwargs=True)
    try:
        run(
            seq2seq_bridge,
            source,
            padding_side="right",
            max_new_tokens=3,
            do_sample=False,
            stop_at_eos=False,
            verbose=False,
        )
    finally:
        handle.remove()
    # The encoder gets the mask the side implies on every step, as it does an explicit one.
    assert len(masks) == 3
    for seen in masks:
        torch.testing.assert_close(seen, torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]]), rtol=0, atol=0)


@pytest.mark.parametrize("batch_size", (1, 2))
@pytest.mark.parametrize("use_cache", (False, True))
def test_stream_matches_generate(seq2seq_bridge, batch_size, use_cache):
    source = torch.tensor([[4, 5, 6, 2], [7, 8, 9, 2]])[:batch_size]
    options = dict(
        max_new_tokens=3,
        do_sample=False,
        stop_at_eos=False,
        use_past_kv_cache=use_cache,
        return_type="tokens",
        verbose=False,
    )
    expected = seq2seq_bridge.generate(source, **options)
    chunks = list(seq2seq_bridge.generate_stream(source, max_tokens_per_yield=2, **options))
    torch.testing.assert_close(torch.cat(chunks, dim=1), expected, rtol=0, atol=0)


def test_encoder_stays_fixed_while_decoder_grows(seq2seq_bridge):
    source = torch.tensor([[4, 5, 6, 2], [7, 8, 9, 2]])
    calls = []

    def record(module, args, kwargs):
        calls.append((args[0].clone(), kwargs["decoder_input"].clone()))

    handle = seq2seq_bridge.register_forward_pre_hook(record, with_kwargs=True)
    try:
        list(
            seq2seq_bridge.generate_stream(
                source, max_new_tokens=3, do_sample=False, stop_at_eos=False, verbose=False
            )
        )
    finally:
        handle.remove()
    assert len(calls) == 3
    for step, (encoder, decoder) in enumerate(calls):
        torch.testing.assert_close(encoder, source, rtol=0, atol=0)
        assert decoder.shape == (2, step + 1)
        assert (decoder[:, 0] == seq2seq_bridge.original_model.config.decoder_start_token_id).all()


@pytest.mark.parametrize("prompts", ("a b c", ["a b c", "d"]))
def test_text_stream_preserves_encoder_mask_and_decoder_text(seq2seq_bridge, prompts, monkeypatch):
    tokenizer = Tokenizer(
        WordLevel(
            {"<pad>": 0, "<eos>": 1, "<unk>": 3, "a": 4, "b": 5, "c": 6, "d": 7}, unk_token="<unk>"
        )
    )
    tokenizer.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
    )
    monkeypatch.setattr(seq2seq_bridge, "tokenizer", fast)
    encoded = fast(prompts, return_tensors="pt", padding=True)
    expected = seq2seq_bridge.generate(
        encoded["input_ids"],
        attention_mask=encoded["attention_mask"],
        max_new_tokens=3,
        do_sample=False,
        stop_at_eos=False,
        verbose=False,
        return_type="tokens",
    )
    masks = []

    def record(module, args, kwargs):
        masks.append(kwargs["attention_mask"].clone())

    handle = seq2seq_bridge.register_forward_pre_hook(record, with_kwargs=True)
    try:
        chunks = list(
            seq2seq_bridge.generate_stream(
                prompts,
                max_new_tokens=3,
                max_tokens_per_yield=2,
                do_sample=False,
                stop_at_eos=False,
                verbose=False,
            )
        )
    finally:
        handle.remove()
    assert len(masks) == 3
    for mask in masks:
        torch.testing.assert_close(mask, encoded["attention_mask"], rtol=0, atol=0)
    if isinstance(prompts, str):
        assert "".join(chunks) == fast.decode(expected[0], skip_special_tokens=True)
    else:
        assert ["".join(chunk[row] for chunk in chunks) for row in range(2)] == fast.batch_decode(
            expected, skip_special_tokens=True
        )


def test_stream_honors_seq2seq_generation_defaults(seq2seq_bridge, monkeypatch):
    config = seq2seq_bridge.original_model.generation_config
    monkeypatch.setattr(config, "forced_bos_token_id", 8)
    monkeypatch.setattr(config, "min_length", 4)
    monkeypatch.setattr(config, "no_repeat_ngram_size", 1)
    # Forced EOS (BartConfig defaults it to 2) would overwrite the final token,
    # breaking the all-distinct assertion this test uses to see the ngram rule.
    monkeypatch.setattr(config, "forced_eos_token_id", None)
    source = torch.tensor([[4, 5, 6, 2]])
    options = dict(
        max_new_tokens=4, do_sample=False, eos_token_id=2, verbose=False, return_type="tokens"
    )
    expected = seq2seq_bridge.generate(source, **options)
    chunks = list(seq2seq_bridge.generate_stream(source, max_tokens_per_yield=2, **options))
    torch.testing.assert_close(torch.cat(chunks, dim=1), expected, rtol=0, atol=0)
    assert chunks[0][0, 1] == 8
    assert (expected[:, 2:4] != 2).all()
    assert len(set(expected[0].tolist())) == expected.shape[1]


def test_stream_min_length_suppresses_an_early_eos(seq2seq_bridge, monkeypatch):
    config = seq2seq_bridge.original_model.generation_config
    # Forced EOS (BartConfig defaults it to 2) would overwrite the one-token
    # probe below, so would_be_eos would no longer be the natural first token.
    monkeypatch.setattr(config, "forced_eos_token_id", None)
    monkeypatch.setattr(config, "min_length", None)
    source = torch.tensor([[4, 5, 6, 2]])
    first = seq2seq_bridge.generate(
        source,
        max_new_tokens=1,
        do_sample=False,
        stop_at_eos=False,
        return_type="tokens",
        verbose=False,
    )
    would_be_eos = int(first[0, -1])
    monkeypatch.setattr(config, "min_length", 4)
    options = dict(
        max_new_tokens=4,
        do_sample=False,
        eos_token_id=would_be_eos,
        return_type="tokens",
        verbose=False,
    )
    expected = seq2seq_bridge.generate(source, **options)
    chunks = list(seq2seq_bridge.generate_stream(source, max_tokens_per_yield=2, **options))
    actual = torch.cat(chunks, dim=1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert expected.shape[1] >= 4
    assert int(actual[0, 1]) != would_be_eos


def test_stream_stops_at_eos(seq2seq_bridge, monkeypatch):
    # Forced EOS (BartConfig defaults it to 2) would overwrite the probe step's
    # natural token, so the derived "first token" would no longer stop step one.
    monkeypatch.setattr(
        seq2seq_bridge.original_model.generation_config, "forced_eos_token_id", None
    )
    source = torch.tensor([[4, 5, 6, 2]])
    first = seq2seq_bridge.generate(
        source,
        max_new_tokens=1,
        do_sample=False,
        stop_at_eos=False,
        return_type="tokens",
        verbose=False,
    )
    options = dict(
        max_new_tokens=3,
        do_sample=False,
        eos_token_id=int(first[0, -1]),
        verbose=False,
        return_type="tokens",
    )
    expected = seq2seq_bridge.generate(source, **options)
    chunks = list(seq2seq_bridge.generate_stream(source, **options))
    torch.testing.assert_close(torch.cat(chunks, dim=1), expected, rtol=0, atol=0)
    assert expected.shape == (1, 2)


@pytest.mark.parametrize(
    "bos,eos,expected", ((9, 2, 9), (None, 2, 2), (None, [2, 3], 2), (None, None, 0))
)
def test_shared_decoder_start_fallback(seq2seq_bridge, monkeypatch, bos, eos, expected):
    hf_model = seq2seq_bridge.original_model
    config = hf_model.config
    monkeypatch.setattr(config, "decoder_start_token_id", None)
    monkeypatch.setattr(hf_model.generation_config, "decoder_start_token_id", None)
    monkeypatch.setattr(config, "bos_token_id", bos, raising=False)
    monkeypatch.setattr(config, "eos_token_id", eos)
    source = torch.tensor([[4, 5], [6, 7]])
    seed, _ = seq2seq_bridge._encoder_decoder_setup(source, 8)
    torch.testing.assert_close(seed, torch.tensor([[expected, 8], [expected, 8]]), rtol=0, atol=0)


def test_stream_rejects_unsupported_seq2seq_stopping(seq2seq_bridge):
    class StopAfterOne(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return True

    with pytest.raises(NotImplementedError, match="encoder-decoder"):
        list(
            seq2seq_bridge.generate_stream(
                torch.tensor([[4, 5, 2]]), stopping_criteria=StoppingCriteriaList([StopAfterOne()])
            )
        )


def test_stream_nonempty_stop_strings_requires_tokenizer(seq2seq_bridge):
    with pytest.raises(ValueError, match="requires a tokenizer"):
        list(seq2seq_bridge.generate_stream(torch.tensor([[4, 5, 2]]), stop_strings="a"))


@pytest.mark.parametrize(
    "kwargs", ({"stop_strings": []}, {"stopping_criteria": StoppingCriteriaList()})
)
def test_stream_accepts_empty_seq2seq_stopping(seq2seq_bridge, kwargs):
    source = torch.tensor([[4, 5, 2]])
    options = dict(
        max_new_tokens=2, do_sample=False, stop_at_eos=False, verbose=False, return_type="tokens"
    )
    expected = seq2seq_bridge.generate(source, **options, **kwargs)
    chunks = list(seq2seq_bridge.generate_stream(source, **options, **kwargs))
    torch.testing.assert_close(torch.cat(chunks, dim=1), expected, rtol=0, atol=0)
