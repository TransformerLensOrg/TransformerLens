"""Unit tests for transformer_lens.utilities.logits_utils."""

import pytest
import torch

from tests.typecheck_errors import TYPECHECK_ERRORS
from transformer_lens.utilities.logits_utils import (
    _apply_repetition_penalty,
    logits_to_df,
    sample_logits,
)


class _StubTokenizer:
    """Minimal tokenizer surface used by logits_to_df (decode of single ids)."""

    def __init__(self, vocab: list[str]):
        self._vocab = vocab

    def decode(self, ids: list[int]) -> str:
        return "".join(self._vocab[i] for i in ids)


@pytest.fixture(scope="module")
def logits() -> torch.Tensor:
    return torch.tensor([1.0, 3.0, 2.0, 0.5])


class TestLogitsToDf:
    def test_columns_no_tokenizer(self, logits: torch.Tensor):
        df = logits_to_df(logits)
        assert list(df.columns) == ["token_index", "logit", "log_prob", "probability"]

    def test_columns_with_tokenizer(self, logits: torch.Tensor):
        tok = _StubTokenizer(["a", "b", "c", "d"])
        df = logits_to_df(logits, tokenizer=tok)
        assert list(df.columns) == [
            "token_index",
            "token_string",
            "logit",
            "log_prob",
            "probability",
        ]

    def test_sorted_by_descending_probability(self, logits: torch.Tensor):
        df = logits_to_df(logits)
        probs = df["probability"].tolist()
        assert probs == sorted(probs, reverse=True)

    def test_token_indices_match_logit_argsort(self, logits: torch.Tensor):
        df = logits_to_df(logits)
        # logits = [1.0, 3.0, 2.0, 0.5] -> argsort desc = [1, 2, 0, 3]
        assert df["token_index"].tolist() == [1, 2, 0, 3]

    def test_top_k_truncates(self, logits: torch.Tensor):
        df = logits_to_df(logits, top_k=2)
        assert len(df) == 2
        assert df["token_index"].tolist() == [1, 2]

    def test_token_string_decoded(self, logits: torch.Tensor):
        tok = _StubTokenizer(["a", "b", "c", "d"])
        df = logits_to_df(logits, tokenizer=tok, top_k=2)
        assert df["token_string"].tolist() == ["b", "c"]

    @pytest.mark.parametrize("top_k", [0, -1, -5])
    def test_top_k_rejects_non_positive(self, logits: torch.Tensor, top_k: int):
        # A negative cap would slice off the lowest rows instead of truncating.
        with pytest.raises(ValueError, match="top_k must be greater than 0"):
            logits_to_df(logits, top_k=top_k)

    def test_log_prob_and_probability_consistent(self, logits: torch.Tensor):
        df = logits_to_df(logits)
        assert torch.allclose(
            torch.tensor(df["log_prob"].tolist()).exp(),
            torch.tensor(df["probability"].tolist()),
            atol=1e-6,
        )

    def test_probabilities_sum_to_one(self, logits: torch.Tensor):
        df = logits_to_df(logits)
        assert df["probability"].sum() == pytest.approx(1.0, abs=1e-6)

    def test_logit_column_preserves_input_values(self, logits: torch.Tensor):
        df = logits_to_df(logits)
        # Order is argsort-desc; just check membership and float-equality.
        assert sorted(df["logit"].tolist()) == sorted(logits.tolist())

    def test_rejects_non_1d_input(self):
        # Shape constraint enforced by jaxtyping/beartype on Float[Tensor, "d_vocab"].
        # jaxtyping <0.3 let beartype's violation propagate; >=0.3 re-raises its own
        # TypeCheckError around it. The rejection is what matters, not which wrapper.

        with pytest.raises(TYPECHECK_ERRORS):
            logits_to_df(torch.zeros(3, 4))


class TestSampleLogitsTopK:
    def test_top_k_larger_than_vocab_does_not_crash(self):
        # Regression test: before clamping top_k, final_logits.topk(top_k)
        # raised "selected index k out of range" when top_k > vocab size.
        out = sample_logits(torch.randn(1, 3), top_k=10)
        assert out.shape == (1,)
        assert 0 <= out.item() < 3

    def test_top_k_larger_than_vocab_batched(self):
        out = sample_logits(torch.randn(4, 5), top_k=8)
        assert out.shape == (4,)
        assert torch.all((out >= 0) & (out < 5))

    def test_top_k_equal_to_vocab(self):
        out = sample_logits(torch.randn(1, 4), top_k=4)
        assert out.shape == (1,)
        assert 0 <= out.item() < 4

    def test_top_k_restricts_to_dominant_token(self):
        # With top_k=1 only the argmax token is ever sampled.
        logits = torch.tensor([[0.0, 100.0, 0.0, 0.0]])
        outs = [sample_logits(logits, top_k=1).item() for _ in range(20)]
        assert set(outs) == {1}

    @pytest.mark.parametrize("temperature", [1.0, 0.0])
    @pytest.mark.parametrize("top_k", [0, -5])
    def test_top_k_rejects_non_positive(self, temperature, top_k):
        # Greedy sampling skips the filtering branch, so the check has to come before it.
        with pytest.raises(AssertionError, match="top_k has to be greater than 0"):
            sample_logits(torch.randn(1, 4), top_k=top_k, temperature=temperature)


class TestSampleLogitsTemperature:
    def test_temperature_zero_is_greedy_argmax(self):
        logits = torch.tensor([[1.0, 3.0, 2.0, 0.5]])
        out = sample_logits(logits, temperature=0.0)
        assert out.tolist() == [1]

    def test_temperature_zero_batched_argmax(self):
        logits = torch.tensor([[1.0, 3.0, 2.0], [5.0, 0.0, 1.0]])
        out = sample_logits(logits, temperature=0.0)
        assert out.tolist() == [1, 0]

    def test_temperature_zero_applies_repetition_penalty(self):
        # Token 1 is the argmax but has appeared, so the penalty should push
        # the greedy choice onto the next-best unseen token (token 2).
        logits = torch.tensor([[0.0, 10.0, 9.0, 0.0]])
        tokens = torch.tensor([[1]])
        out = sample_logits(logits, temperature=0.0, repetition_penalty=100.0, tokens=tokens)
        assert out.tolist() == [2]

    @pytest.mark.parametrize("temperature", [-1.0, -0.001])
    def test_negative_temperature_raises(self, temperature):
        # A negative temperature used to flip the logits and sample the least likely token.
        with pytest.raises(ValueError, match="temperature must be non-negative"):
            sample_logits(torch.tensor([[10.0, 0.0, -10.0]]), temperature=temperature)


class TestSampleLogitsRepetitionPenalty:
    @pytest.mark.parametrize("temperature", [1.0, 0.0])
    @pytest.mark.parametrize("penalty", [0.0, -2.0])
    def test_non_positive_penalty_raises(self, temperature, penalty):
        tokens = torch.zeros((1, 3), dtype=torch.long)
        with pytest.raises(ValueError, match="repetition_penalty must be positive"):
            sample_logits(
                torch.randn(1, 4),
                temperature=temperature,
                repetition_penalty=penalty,
                tokens=tokens,
            )

    def test_penalty_below_one_is_allowed(self):
        # Values in (0, 1) encourage repetition (as in HuggingFace) and stay valid.
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        tokens = torch.tensor([[1]])
        out = sample_logits(logits, temperature=0.0, repetition_penalty=0.5, tokens=tokens)
        assert out.tolist() == [1]  # seen token 1 goes 2.0 -> 4.0 and beats token 2


class TestSampleLogitsTopP:
    def test_top_p_keeps_dominant_token(self):
        # One token holds essentially all the probability mass, so even a small
        # top_p must keep it and it is the only token ever sampled.
        logits = torch.tensor([[0.0, 50.0, 0.0, 0.0]])
        outs = [sample_logits(logits, top_p=0.5).item() for _ in range(20)]
        assert set(outs) == {1}

    @pytest.mark.parametrize("temperature", [1.0, 0.0])
    @pytest.mark.parametrize("top_p", [0.0, -0.5, 1.5])
    def test_top_p_rejects_out_of_range(self, temperature, top_p):
        # Same as top_k: a greedy call must not accept an arbitrary top_p.
        with pytest.raises(AssertionError, match=r"top_p has to be in \(0, 1\]"):
            sample_logits(torch.randn(1, 4), top_p=top_p, temperature=temperature)


class TestSampleLogitsFreqPenalty:
    def test_freq_penalty_suppresses_repeated_token(self):
        # Token 0 starts as the clear favourite, but appears many times in the
        # context; a large frequency penalty should make it never get sampled.
        logits = torch.tensor([[5.0, 4.0, 4.0, 4.0]])
        tokens = torch.zeros((1, 50), dtype=torch.long)  # token 0 repeated 50x
        outs = [sample_logits(logits, freq_penalty=10.0, tokens=tokens).item() for _ in range(50)]
        assert 0 not in outs

    def test_freq_penalty_requires_tokens(self):
        with pytest.raises(AssertionError):
            sample_logits(torch.randn(1, 4), freq_penalty=1.0)

    @pytest.mark.parametrize("temperature", [1.0, 0.0])
    def test_negative_freq_penalty_raises(self, temperature):
        # Only positive penalties are applied, so a negative one must not pass silently.
        tokens = torch.zeros((1, 5), dtype=torch.long)
        with pytest.raises(ValueError, match="freq_penalty must be non-negative"):
            sample_logits(
                torch.randn(1, 4), temperature=temperature, freq_penalty=-0.5, tokens=tokens
            )


class TestApplyRepetitionPenalty:
    def test_positive_logits_divided_negative_multiplied(self):
        logits = torch.tensor([[2.0, -2.0, 0.0]])
        tokens = torch.tensor([[0, 1]])
        out = _apply_repetition_penalty(logits, tokens, penalty=2.0)
        # token 0 positive -> divided; token 1 negative -> multiplied; token 2 untouched
        assert out.tolist() == [[1.0, -4.0, 0.0]]

    def test_does_not_mutate_input(self):
        logits = torch.tensor([[2.0, -2.0, 0.0]])
        original = logits.clone()
        _apply_repetition_penalty(logits, torch.tensor([[0, 1]]), penalty=2.0)
        assert torch.equal(logits, original)


class TestTopKAndTopPTogether:
    """top_k and top_p set together filter by both, in HuggingFace's order (top_k, then top_p).

    The kept set is read off the logits passed to the sampler and compared with the one
    HuggingFace's TopKLogitsWarper and TopPLogitsWarper leave, including at an exact top_p cutoff.
    """

    @staticmethod
    def _kept_tokens(monkeypatch, logits: torch.Tensor, **kwargs) -> set[int]:
        seen = {}
        real = torch.distributions.categorical.Categorical

        def recording(logits=None, **kw):
            seen["logits"] = logits
            return real(logits=logits, **kw)

        monkeypatch.setattr(torch.distributions.categorical, "Categorical", recording)
        sample_logits(logits.clone(), **kwargs)
        return set(torch.isfinite(seen["logits"][0]).nonzero().flatten().tolist())

    def test_matches_hf_top_k_then_top_p(self, monkeypatch):
        from transformers.generation.logits_process import (
            TopKLogitsWarper,
            TopPLogitsWarper,
        )

        # Probabilities fall off steeply, so top_p keeps fewer tokens than top_k does.
        logits = torch.tensor([[4.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0]])
        hf = TopPLogitsWarper(top_p=0.8)(None, TopKLogitsWarper(top_k=5)(None, logits.clone()))
        expected = set(torch.isfinite(hf[0]).nonzero().flatten().tolist())

        kept = self._kept_tokens(monkeypatch, logits, top_k=5, top_p=0.8)

        assert kept == expected
        assert len(kept) < 5, "top_p must narrow the top_k set here"

    def test_top_k_still_binds_when_top_p_keeps_more(self, monkeypatch):
        logits = torch.tensor([[4.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0]])
        assert self._kept_tokens(monkeypatch, logits, top_k=2, top_p=0.99) == {0, 1}

    @pytest.mark.parametrize(
        "logits, kwargs",
        [
            # top_k keeps two tied tokens that each hold exactly top_p of the mass: HF keeps one.
            ([[0.0, 0.0, -10.0]], {"top_k": 2, "top_p": 0.5}),
            # The same exact cutoff with top_p alone, on two and on four tied tokens.
            ([[1.0, 1.0]], {"top_p": 0.5}),
            ([[0.0, 0.0, 0.0, 0.0]], {"top_p": 0.5}),
        ],
    )
    def test_exact_top_p_cutoff_keeps_as_many_tokens_as_hf(self, monkeypatch, logits, kwargs):
        from transformers.generation.logits_process import (
            TopKLogitsWarper,
            TopPLogitsWarper,
        )

        logits = torch.tensor(logits)
        hf = logits.clone()
        if "top_k" in kwargs:
            hf = TopKLogitsWarper(top_k=kwargs["top_k"])(None, hf)
        hf = TopPLogitsWarper(top_p=kwargs["top_p"])(None, hf)

        kept = self._kept_tokens(monkeypatch, logits, **kwargs)

        # Count, not identity: which of the tied tokens survives depends on sort order.
        assert len(kept) == int(torch.isfinite(hf[0]).sum())

    def test_tiny_top_p_still_keeps_the_top_token(self, monkeypatch):
        # 1 - 1e-8 rounds to 1.0 against float32 probabilities, so every cumulative
        # mass is "at most 1 - top_p"; the most likely token must survive anyway.
        logits = torch.tensor([[2.0, 1.0, 0.0]])
        assert self._kept_tokens(monkeypatch, logits, top_p=1e-8) == {0}


class TestHalfPrecisionTopP:
    """On float16 and bfloat16 logits, the kept set matches HuggingFace's.

    HuggingFace casts the scores to float32 before the temperature, top_k and top_p warpers.
    A softmax in half precision underflows the tail probabilities to zero, so a cumulative
    mass cut in half precision drops tail tokens even at top_p=1.0.
    """

    VOCAB = 50_000

    @staticmethod
    def _hf_kept(logits, temperature=1.0, top_k=None, top_p=None) -> set[int]:
        from transformers.generation.logits_process import (
            TemperatureLogitsWarper,
            TopKLogitsWarper,
            TopPLogitsWarper,
        )

        scores = logits.to(torch.float32)
        if temperature != 1.0:
            scores = TemperatureLogitsWarper(temperature)(None, scores)
        if top_k is not None:
            scores = TopKLogitsWarper(top_k=top_k)(None, scores)
        if top_p is not None:
            scores = TopPLogitsWarper(top_p=top_p)(None, scores)
        return set(torch.isfinite(scores[0]).nonzero().flatten().tolist())

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("temperature", [1.0, 0.7, 1.5])
    @pytest.mark.parametrize(
        "top_k, top_p", [(None, 1.0), (None, 0.9), (None, 0.5), (50, 0.95), (1000, 1.0)]
    )
    def test_kept_set_matches_hf(self, monkeypatch, dtype, temperature, top_k, top_p):
        torch.manual_seed(0)
        logits = (torch.randn(1, self.VOCAB) * 3).to(dtype)
        kwargs = {"temperature": temperature, "top_k": top_k, "top_p": top_p}

        kept = TestTopKAndTopPTogether._kept_tokens(monkeypatch, logits, **kwargs)

        assert kept == self._hf_kept(logits, **kwargs)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    def test_top_p_one_keeps_every_token(self, monkeypatch, dtype):
        torch.manual_seed(0)
        logits = (torch.randn(1, self.VOCAB) * 3).to(dtype)

        kept = TestTopKAndTopPTogether._kept_tokens(monkeypatch, logits, top_p=1.0)

        assert len(kept) == self.VOCAB
