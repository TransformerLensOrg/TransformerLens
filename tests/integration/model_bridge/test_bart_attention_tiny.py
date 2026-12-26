"""Attention hooks on tiny from_config BART-family models, checked against HF.

mBART, Marian, Pegasus and Blenderbot copy BART's attention, so BART and M2M100 stand for them.
Whisper and LED scale the queries instead of the scores.
"""

import copy
import warnings
from typing import Any, Callable

import pytest
import torch
from transformers import (
    BartConfig,
    BartForConditionalGeneration,
    LEDConfig,
    LEDForConditionalGeneration,
    M2M100Config,
    M2M100ForConditionalGeneration,
    WhisperConfig,
    WhisperForConditionalGeneration,
)
from transformers.utils.output_capturing import maybe_install_capturing_hooks

from tests.integration.model_bridge.helpers import patched_hf_softmax
from transformer_lens.model_bridge.sources import build_bridge_from_module

N_LAYERS = 2
N_HEADS = 4
SHAPE: dict[str, Any] = dict(
    vocab_size=40,
    d_model=32,
    encoder_layers=N_LAYERS,
    decoder_layers=N_LAYERS,
    encoder_attention_heads=N_HEADS,
    decoder_attention_heads=N_HEADS,
    encoder_ffn_dim=48,
    decoder_ffn_dim=48,
    encoder_layerdrop=0.0,
    decoder_layerdrop=0.0,
    dropout=0.0,
    attention_dropout=0.3,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
    decoder_start_token_id=3,
    attn_implementation="eager",
)
MODELS: dict[str, Callable[[], Any]] = {
    "bart": lambda: BartForConditionalGeneration(BartConfig(max_position_embeddings=16, **SHAPE)),
    "m2m100": lambda: M2M100ForConditionalGeneration(
        M2M100Config(max_position_embeddings=16, **SHAPE)
    ),
    "whisper": lambda: WhisperForConditionalGeneration(
        WhisperConfig(num_mel_bins=8, max_source_positions=6, max_target_positions=16, **SHAPE)
    ),
    "led": lambda: LEDForConditionalGeneration(
        LEDConfig(
            attention_window=4,
            max_encoder_position_embeddings=16,
            max_decoder_position_embeddings=16,
            **SHAPE,
        )
    ),
}
TOKENS = torch.tensor([[7, 11, 12, 13, 14, 8], [7, 21, 22, 23, 0, 0]])
MEL = torch.randn(2, 8, 12, generator=torch.Generator().manual_seed(1))
DECODER_TOKENS = torch.tensor([[3, 9, 10, 4, 5], [3, 20, 6, 0, 0]])
# Each attention, with the number of the softmax call HF makes for it.
SITES = {
    "encoder_blocks.0.attn": 0,
    "encoder_blocks.1.attn": 1,
    "decoder_blocks.0.self_attn": 2,
    "decoder_blocks.0.cross_attn": 3,
    "decoder_blocks.1.self_attn": 4,
    "decoder_blocks.1.cross_attn": 5,
}


def _bridge(reference: Any) -> Any:
    model = copy.deepcopy(reference)
    # As boot_transformers does, so that HF can record output_attentions.
    maybe_install_capturing_hooks(model)
    return build_bridge_from_module(
        model,
        type(reference).__name__,
        hf_config=copy.deepcopy(reference.config),
        tokenizer=None,
        dtype=reference.dtype,
        device="cpu",
    )


@pytest.fixture(scope="module", params=list(MODELS))
def reference(request):
    torch.manual_seed(0)
    model = MODELS[request.param]()
    model.config.architectures = [type(model).__name__]
    # HF's initial Q and K are too small to tell the pattern from a uniform one.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight")):
                param.normal_(std=0.3)
    return model.eval()


@pytest.fixture(scope="module")
def bridge(reference):
    return _bridge(reference)


@pytest.fixture(params=["unpadded", "right-padded"])
def masks(request, reference):
    if request.param == "unpadded":
        return {}
    masks = {"decoder_attention_mask": (DECODER_TOKENS != 0).long()}
    if not isinstance(reference, WhisperForConditionalGeneration):
        masks["attention_mask"] = (TOKENS != 0).long()
    return masks


def _encoder_input(model: Any) -> dict[str, torch.Tensor]:
    if model.config.model_type == "whisper":
        return {"input_features": MEL.to(next(model.parameters()).dtype)}
    return {"input_ids": TOKENS}


def _logits(model: Any, masks: dict[str, Any] = {}) -> torch.Tensor:
    """HF's logits, from a plain HF model or the one a bridge wraps."""
    with torch.no_grad():
        return model(**_encoder_input(model), decoder_input_ids=DECODER_TOKENS, **masks).logits


def _attends_itself(reference: Any, site: str) -> bool:
    """LED's encoder is Longformer's windowed attention, which HF still runs."""
    return not (isinstance(reference, LEDForConditionalGeneration) and "encoder_blocks" in site)


def _attend_to_first_token(pattern: torch.Tensor, hook: Any = None) -> torch.Tensor:
    edited = torch.zeros_like(pattern)
    edited[..., 0] = 1.0
    return edited


def _double(scores: torch.Tensor, hook: Any = None) -> torch.Tensor:
    # Doubling HF's finite mask value would overflow.
    return scores.clamp(min=-1e4) * 2


class TestBartAttentionForwardEquivalence:
    # HF softmaxes in the model's own dtype, which float64 shows.
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
    def test_output_is_exactly_hfs_eager_output(self, reference, masks, dtype):
        reference = copy.deepcopy(reference).to(dtype)
        with torch.no_grad():
            output = _bridge(reference)(
                next(iter(_encoder_input(reference).values())),
                decoder_input=DECODER_TOKENS,
                **masks,
            )
        torch.testing.assert_close(output, _logits(reference, masks), rtol=0, atol=0)

    def test_sdpa_masks_are_understood(self, reference, masks):
        """A module wrapped with sdpa passes boolean masks, or none for a causal decoder."""
        if isinstance(reference, LEDForConditionalGeneration):
            pytest.skip("HF has no sdpa attention for LED")
        reference = copy.deepcopy(reference)
        reference.set_attn_implementation("sdpa")
        output = _logits(_bridge(reference).original_model, masks)
        torch.testing.assert_close(output, _logits(reference, masks))

    @pytest.mark.parametrize("attn_implementation", ["eager", "sdpa"])
    @pytest.mark.parametrize(
        "site, masks, n_blind",
        [
            (
                "self_attn",
                {"decoder_attention_mask": torch.tensor([[1, 1, 1, 1, 1], [0, 0, 1, 1, 1]])},
                2,
            ),
            ("cross_attn", {"attention_mask": torch.tensor([[1] * 6, [0] * 6])}, 5),
        ],
        ids=["left-padded-decoder", "whole-source-hidden"],
    )
    def test_fully_masked_queries_match_hf(
        self, reference, attn_implementation, site, masks, n_blind
    ):
        """For a query that may see no key, HF's eager attention averages the values; sdpa gives 0."""
        if attn_implementation == "sdpa" and isinstance(reference, LEDForConditionalGeneration):
            pytest.skip("HF has no sdpa attention for LED")
        if site == "cross_attn" and isinstance(reference, WhisperForConditionalGeneration):
            pytest.skip("Whisper does not mask the audio in cross-attention")
        reference = copy.deepcopy(reference)
        reference.set_attn_implementation(attn_implementation)
        bridge = _bridge(reference)
        patterns = []
        hook = (f"decoder_blocks.0.{site}.hook_pattern", lambda p, hook: patterns.append(p))
        with bridge.hooks(fwd_hooks=[hook]):
            output = _logits(bridge.original_model, masks)
        torch.testing.assert_close(output, _logits(reference, masks))
        blind = patterns[0][1, :, :n_blind].sum(dim=-1)
        torch.testing.assert_close(blind, torch.full_like(blind, attn_implementation == "eager"))

    def test_training_mode_applies_hfs_attention_dropout(self, reference):
        reference = copy.deepcopy(reference)
        bridge = _bridge(reference)
        without_dropout = _logits(reference)
        torch.manual_seed(5)
        output = _logits(bridge.original_model.train())
        torch.manual_seed(5)
        expected = _logits(reference.train())
        assert not torch.allclose(expected, without_dropout)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)

    def test_the_decoder_fills_and_reads_its_caches(self, reference, bridge):
        """After the first step, cross-attention takes the encoder's K and V from the cache."""
        projected, patterns = [], []
        hooks = [
            ("decoder_blocks.0.cross_attn.k.hook_out", lambda k, hook: projected.append(k)),
            ("decoder_blocks.0.self_attn.hook_pattern", lambda p, hook: patterns.append(p)),
        ]
        wrapped = bridge.original_model
        with torch.no_grad(), bridge.hooks(fwd_hooks=hooks):
            first = wrapped(
                **_encoder_input(wrapped), decoder_input_ids=DECODER_TOKENS[:, :3], use_cache=True
            )
            second = wrapped(
                encoder_outputs=(first.encoder_last_hidden_state,),
                decoder_input_ids=DECODER_TOKENS[:, 3:],
                past_key_values=first.past_key_values,
            )
        assert len(projected) == 1
        assert [tuple(p.shape[-2:]) for p in patterns] == [(3, 3), (2, 5)]
        logits = torch.cat([first.logits, second.logits], dim=1)
        torch.testing.assert_close(logits, _logits(reference))


class TestBartAttentionHFDelegation:
    def test_hf_still_collects_the_attentions(self, reference, masks):
        """HF records output_attentions with forward hooks on the attention modules."""
        # HF leaves its recording hooks on the model, so run it on copies.
        wrapped = _bridge(reference).original_model
        reference = copy.deepcopy(reference)
        inputs = dict(decoder_input_ids=DECODER_TOKENS, output_attentions=True, **masks)
        with torch.no_grad():
            expected = reference(**_encoder_input(reference), **inputs)
            actual = wrapped(**_encoder_input(reference), **inputs)
        for kind in ("encoder_attentions", "decoder_attentions", "cross_attentions"):
            assert len(expected[kind]) == len(actual[kind]) == N_LAYERS
            for got, want in zip(actual[kind], expected[kind]):
                torch.testing.assert_close(got, want, rtol=0, atol=0)


class TestBartAttentionHooks:
    def test_hooks_hold_hfs_scores_and_pattern(self, reference, bridge, masks):
        seen = {}

        def record(value: torch.Tensor, hook: Any) -> None:
            seen[hook.name] = value

        sites = [site for site in SITES if _attends_itself(reference, site)]
        names = [
            f"{site}.{kind}" for site in sites for kind in ("hook_attn_scores", "hook_pattern")
        ]
        with bridge.hooks(fwd_hooks=[(name, record) for name in names]):
            _logits(bridge.original_model, masks)
        with patched_hf_softmax() as hf_scores:
            _logits(reference, masks)
        assert len(hf_scores) == len(SITES)
        for site in sites:
            scores = seen[f"{site}.hook_attn_scores"]
            assert scores.shape[:2] == (2, N_HEADS)
            assert torch.equal(scores, hf_scores[SITES[site]].view_as(scores))
            assert torch.equal(seen[f"{site}.hook_pattern"], scores.softmax(-1))

    @pytest.mark.parametrize("site", list(SITES))
    @pytest.mark.parametrize(
        "hook, edit, hf_edit",
        [
            ("hook_pattern", _attend_to_first_token, "edit_pattern"),
            ("hook_attn_scores", _double, "edit_scores"),
        ],
        ids=["pattern", "scores"],
    )
    def test_edit_matches_the_same_edit_on_hf(
        self, reference, bridge, masks, site, hook, edit, hf_edit
    ):
        if not _attends_itself(reference, site):
            pytest.skip("LED's encoder attention stays with HF")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with bridge.hooks(fwd_hooks=[(f"{site}.{hook}", edit)]):
                edited = _logits(bridge.original_model, masks)
        assert not [w for w in caught if "edit is discarded" in str(w.message)]
        assert (edited - _logits(reference, masks)).abs().max() > 1e-4
        with patched_hf_softmax(call=SITES[site], **{hf_edit: edit}):
            expected = _logits(reference, masks)
        torch.testing.assert_close(edited, expected, rtol=0, atol=0)

    @pytest.mark.parametrize("site", list(SITES))
    def test_backward_hooks_see_the_gradient(self, reference, bridge, site):
        if not _attends_itself(reference, site):
            pytest.skip("LED's encoder attention stays with HF")
        grads = {}

        def record(grad: torch.Tensor, hook: Any) -> None:
            grads[hook.name] = grad

        names = [f"{site}.hook_attn_scores", f"{site}.hook_pattern"]
        wrapped = bridge.original_model
        with bridge.hooks(bwd_hooks=[(name, record) for name in names]):
            output = wrapped(**_encoder_input(wrapped), decoder_input_ids=DECODER_TOKENS)
            output.logits.square().sum().backward()
        bridge.zero_grad()
        assert sorted(grads) == names
        assert all(grad.abs().max() > 0 for grad in grads.values())
