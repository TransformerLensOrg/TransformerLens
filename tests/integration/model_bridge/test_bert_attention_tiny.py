"""Attention hooks on tiny from_config BERT and RoBERTa models.

Edits to the pattern or the scores are checked against the same edit made with plain PyTorch
hooks on HF's self-attention module, whose output is the mix of values each query reads.
"""

import copy
import warnings
from functools import partial
from typing import Any, Callable

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import (
    BertConfig,
    BertForMaskedLM,
    BertLMHeadModel,
    DynamicCache,
    PreTrainedTokenizerFast,
    RobertaConfig,
    RobertaForMaskedLM,
)

from transformer_lens import patching
from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.model_bridge.sources import build_bridge_from_module

N_LAYERS = 2
N_HEADS = 4
D_HEAD = 8
SCORES = "blocks.0.attn.hook_attn_scores"
PATTERN = "blocks.0.attn.hook_pattern"
SHAPE: dict[str, Any] = dict(
    vocab_size=40,
    hidden_size=N_HEADS * D_HEAD,
    num_hidden_layers=N_LAYERS,
    num_attention_heads=N_HEADS,
    intermediate_size=48,
    max_position_embeddings=16,
    attention_probs_dropout_prob=0.3,
    attn_implementation="eager",
)
MODELS: dict[str, Callable[[], Any]] = {
    "bert": lambda: BertForMaskedLM(BertConfig(**SHAPE)),
    "bert-decoder": lambda: BertLMHeadModel(BertConfig(is_decoder=True, **SHAPE)),
    "roberta": lambda: RobertaForMaskedLM(RobertaConfig(**SHAPE)),
}
TOKENS = torch.tensor([[7, 11, 12, 13, 14, 8], [7, 21, 22, 23, 8, 1]])
MASKS = {"unpadded": None, "right-padded": torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]])}


def _bridge(reference: Any) -> Any:
    return build_bridge_from_module(
        copy.deepcopy(reference),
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
            if name.endswith(("query.weight", "key.weight", "value.weight")):
                param.normal_(std=0.3)
    return model.eval()


@pytest.fixture(scope="module")
def bridge(reference):
    return _bridge(reference)


@pytest.fixture(params=list(MASKS))
def attention_mask(request):
    return MASKS[request.param]


def _hf_attentions(reference: Any, attention_mask: Any) -> tuple[torch.Tensor, ...]:
    # HF leaves its recording hooks on the model; booting a copy of it would add a second set.
    model = copy.deepcopy(reference)
    with torch.no_grad():
        return model(TOKENS, attention_mask=attention_mask, output_attentions=True).attentions


def _self_attention(model: Any, layer: int = 0) -> Any:
    return model.base_model.encoder.layer[layer].attention.self


def _attend_to_first_token(pattern: torch.Tensor, hook: Any = None) -> torch.Tensor:
    edited = torch.zeros_like(pattern)
    edited[..., 0] = 1.0
    return edited


def _swap_keys(scores: torch.Tensor, hook: Any = None) -> torch.Tensor:
    return scores.flip(-1)


def _hf_with_edit(
    model: Any,
    attention_mask: Any,
    edit_scores: Callable[[torch.Tensor], torch.Tensor] = lambda scores: scores,
    edit_pattern: Callable[[torch.Tensor], torch.Tensor] = lambda pattern: pattern,
) -> torch.Tensor:
    """HF's logits when layer 0 attends with edited scores or an edited pattern."""
    attention = _self_attention(model)
    seen: dict[str, torch.Tensor] = {}

    def record(name: str) -> Callable[..., None]:
        def hook(_module: Any, _args: Any, output: torch.Tensor) -> None:
            seen[name] = output.unflatten(-1, (N_HEADS, D_HEAD)).transpose(1, 2)

        return hook

    def record_mask(_module: Any, args: Any, kwargs: Any) -> None:
        mask = kwargs["attention_mask"]
        seen["mask"] = torch.zeros(()) if mask is None else mask

    def recompute(_module: Any, _args: Any, _output: Any) -> tuple[torch.Tensor, torch.Tensor]:
        scores = seen["query"] @ seen["key"].transpose(-1, -2) * D_HEAD**-0.5 + seen["mask"]
        pattern = edit_pattern(edit_scores(scores).softmax(-1))
        return (pattern @ seen["value"]).transpose(1, 2).flatten(-2), pattern

    handles = [
        attention.register_forward_pre_hook(record_mask, with_kwargs=True),
        *(
            getattr(attention, name).register_forward_hook(record(name))
            for name in ("query", "key", "value")
        ),
        attention.register_forward_hook(recompute),
    ]
    try:
        with torch.no_grad():
            return model(TOKENS, attention_mask=attention_mask).logits
    finally:
        for handle in handles:
            handle.remove()


class TestBertAttentionForwardEquivalence:
    # HF softmaxes in the model's own dtype, which float64 shows.
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
    def test_output_is_exactly_hfs_eager_output(self, reference, attention_mask, dtype):
        reference = copy.deepcopy(reference).to(dtype)
        with torch.no_grad():
            output = _bridge(reference)(TOKENS, attention_mask=attention_mask)
            expected = reference(TOKENS, attention_mask=attention_mask).logits
        torch.testing.assert_close(output, expected, rtol=0, atol=0)

    def test_training_mode_applies_hfs_attention_dropout(self, reference):
        reference = copy.deepcopy(reference)
        bridge = _bridge(reference)
        with torch.no_grad():
            without_dropout = reference(TOKENS).logits
            torch.manual_seed(5)
            output = bridge.train()(TOKENS)
            torch.manual_seed(5)
            expected = reference.train()(TOKENS).logits
        assert not torch.allclose(expected, without_dropout)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)

    def test_sdpa_masks_are_understood(self, reference, attention_mask):
        """A module wrapped with sdpa passes boolean masks, or none for a causal decoder."""
        reference = copy.deepcopy(reference)
        reference.set_attn_implementation("sdpa")
        with torch.no_grad():
            output = _bridge(reference)(TOKENS, attention_mask=attention_mask)
            expected = reference(TOKENS, attention_mask=attention_mask).logits
        torch.testing.assert_close(output, expected)

    @pytest.mark.parametrize("attn_implementation", ["eager", "sdpa"])
    def test_queries_that_may_see_no_key_match_hf(self, reference, attn_implementation):
        """HF's eager attention averages the values for such a query; its sdpa gives 0."""
        reference = copy.deepcopy(reference)
        reference.set_attn_implementation(attn_implementation)
        inputs = dict(
            # Left padding hides every key from a decoder's leading pads, full padding from any query.
            attention_mask=torch.tensor([[0, 0, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0]]),
            # The bridge would otherwise number a left-padded row from its first real token.
            position_ids=torch.arange(6).expand(2, 6),
        )
        with torch.no_grad():
            output, cache = _bridge(reference).run_with_cache(TOKENS, **inputs)
            expected = reference(TOKENS, **inputs).logits
        torch.testing.assert_close(output, expected)
        masked = cache[PATTERN][1].sum(dim=-1)
        torch.testing.assert_close(masked, torch.full_like(masked, attn_implementation == "eager"))

    @pytest.mark.parametrize("add_cross_attention", [False, True])
    def test_a_decoder_fills_and_reads_its_cache(self, add_cross_attention):
        torch.manual_seed(0)
        config = BertConfig(is_decoder=True, add_cross_attention=add_cross_attention, **SHAPE)
        reference = BertLMHeadModel(config).eval()
        wrapped = _bridge(reference).original_model
        inputs = {}
        if add_cross_attention:
            inputs["encoder_hidden_states"] = torch.randn(2, 3, N_HEADS * D_HEAD)
        with torch.no_grad():
            expected = reference(TOKENS, **inputs).logits
            prefix = wrapped(TOKENS[:, :4], use_cache=True, **inputs)
            assert prefix.past_key_values.get_seq_length() == 4
            step = wrapped(TOKENS[:, 4:], past_key_values=prefix.past_key_values, **inputs)
        torch.testing.assert_close(step.logits, expected[:, 4:])

    @pytest.mark.parametrize("name", ["past_key_values", "cache"])
    def test_the_attention_reads_its_cache_under_either_name(self, name):
        """transformers >= 5.24 passes the cache as `cache`, earlier ones as past_key_values."""
        torch.manual_seed(0)
        reference = BertLMHeadModel(BertConfig(is_decoder=True, **SHAPE)).eval()
        attention = _bridge(reference).blocks[0].attn
        hidden = torch.randn(2, 6, N_HEADS * D_HEAD)
        cache = DynamicCache()
        with torch.no_grad():
            expected = attention(hidden)[0][:, -1:]
            attention(hidden[:, :5], **{name: cache})
            assert cache.get_seq_length() == 5
            step = attention(hidden[:, 5:], **{name: cache})[0]
        torch.testing.assert_close(step, expected)


class TestBertAttentionHFDelegation:
    def test_hf_still_collects_the_attentions(self, reference, attention_mask):
        """HF records output_attentions with a forward hook on the self-attention module."""
        specials = dict(pad_token="<pad>", unk_token="<unk>", cls_token="<cls>", sep_token="<sep>")
        vocab = {token: i for i, token in enumerate(specials.values())}
        bridge = TransformerBridge.boot_transformers(
            "offline-tiny-bert",
            hf_model=copy.deepcopy(reference),
            tokenizer=PreTrainedTokenizerFast(
                tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>")), **specials
            ),
            device="cpu",
        )
        expected = _hf_attentions(reference, attention_mask)
        with torch.no_grad():
            actual = bridge.original_model(
                TOKENS, attention_mask=attention_mask, output_attentions=True
            ).attentions
        assert len(expected) == len(actual) == N_LAYERS
        for got, want in zip(actual, expected):
            torch.testing.assert_close(got, want, rtol=0, atol=0)


class TestBertAttentionHooks:
    def test_hooks_hold_hfs_pattern_and_the_scores_behind_it(
        self, reference, bridge, attention_mask
    ):
        with torch.no_grad():
            _, cache = bridge.run_with_cache(TOKENS, attention_mask=attention_mask)
        attentions = _hf_attentions(reference, attention_mask)
        assert len(attentions) == N_LAYERS
        for i, attention in enumerate(attentions):
            attn = f"blocks.{i}.attn"
            torch.testing.assert_close(cache[f"{attn}.hook_pattern"], attention)
            q, k = cache[f"{attn}.hook_q"], cache[f"{attn}.hook_k"]
            scores = torch.einsum("bqhd,bkhd->bhqk", q, k) * D_HEAD**-0.5
            visible = attention > 0
            assert visible.any(dim=-1).all()
            torch.testing.assert_close(cache[f"{attn}.hook_attn_scores"][visible], scores[visible])

    @pytest.mark.parametrize(
        "hook_name, edit, hf_edit",
        [
            (PATTERN, _attend_to_first_token, {"edit_pattern": _attend_to_first_token}),
            (SCORES, _swap_keys, {"edit_scores": _swap_keys}),
        ],
        ids=["pattern", "scores"],
    )
    def test_edit_matches_the_same_edit_on_hf(
        self, reference, bridge, attention_mask, hook_name, edit, hf_edit
    ):
        run = partial(bridge.run_with_hooks, TOKENS, attention_mask=attention_mask)
        with torch.no_grad(), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            clean = run()
            edited = run(fwd_hooks=[(hook_name, edit)])
        assert not [w for w in caught if "edit is discarded" in str(w.message)]
        assert (edited - clean).abs().max() > 1e-2
        # The HF side recomputes the attention, so check that it is right when nothing is edited.
        torch.testing.assert_close(clean, _hf_with_edit(reference, attention_mask))
        torch.testing.assert_close(edited, _hf_with_edit(reference, attention_mask, **hf_edit))

    def test_backward_hooks_see_the_gradient(self, bridge):
        grads = {}

        def record(grad: torch.Tensor, hook: Any) -> None:
            grads[hook.name] = grad

        output = bridge.run_with_hooks(TOKENS, bwd_hooks=[(SCORES, record), (PATTERN, record)])
        output.square().sum().backward()
        bridge.zero_grad()
        assert sorted(grads) == [SCORES, PATTERN]
        assert all(grad.abs().max() > 0 for grad in grads.values())

    @torch.no_grad()
    def test_pattern_patching_is_no_longer_refused(self, bridge):
        clean, corrupted = TOKENS[:1], TOKENS[:1].flip(-1)
        _, cache = bridge.run_with_cache(clean)

        def metric(logits: torch.Tensor) -> torch.Tensor:
            return logits[0, -1, 0] - logits[0, -1, 1]

        result = patching.get_act_patch_attn_head_pattern_all_pos(bridge, corrupted, cache, metric)
        assert result.shape == (N_LAYERS, N_HEADS)
        assert (result - metric(bridge(corrupted))).abs().max() > 1e-3
