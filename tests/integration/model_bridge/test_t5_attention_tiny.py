"""Attention hooks on tiny from_config T5, mT5 and LongT5 models, checked against HF."""

import copy
import warnings
from contextlib import suppress
from typing import Any, Callable

import pytest
import torch
from transformers import (
    LongT5Config,
    LongT5ForConditionalGeneration,
    MT5Config,
    MT5ForConditionalGeneration,
    T5Config,
    T5ForConditionalGeneration,
)
from transformers.models.t5.modeling_t5 import T5Attention
from transformers.utils.output_capturing import maybe_install_capturing_hooks

from tests.integration.model_bridge.helpers import patched_hf_softmax
from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.model_bridge.component_setup import setup_submodules
from transformer_lens.model_bridge.sources import build_bridge_from_module
from transformer_lens.model_bridge.supported_architectures.t5 import (
    T5ArchitectureAdapter,
)

N_LAYERS = 2
N_HEADS = 4
SHAPE: dict[str, Any] = dict(
    vocab_size=40,
    d_model=32,
    # Not d_model / num_heads, which T5 checkpoints such as t5-11b don't have either.
    d_kv=6,
    d_ff=48,
    num_layers=N_LAYERS,
    num_decoder_layers=N_LAYERS,
    num_heads=N_HEADS,
    dropout_rate=0.3,
    pad_token_id=0,
    decoder_start_token_id=3,
    attn_implementation="eager",
)
MODELS: dict[str, Callable[[], Any]] = {
    "t5": lambda: T5ForConditionalGeneration(T5Config(**SHAPE)),
    "mt5": lambda: MT5ForConditionalGeneration(MT5Config(**SHAPE)),
    "longt5": lambda: LongT5ForConditionalGeneration(
        LongT5Config(encoder_attention_type="local", local_radius=2, **SHAPE)
    ),
}
TOKENS = torch.tensor([[7, 11, 12, 13, 14, 8], [7, 21, 22, 23, 0, 0]])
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
MASKS: dict[str, dict[str, torch.Tensor]] = {
    "unpadded": {},
    "right-padded": {
        "attention_mask": (TOKENS != 0).long(),
        "decoder_attention_mask": (DECODER_TOKENS != 0).long(),
    },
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
    # Make the position bias matter as much as the tokens do.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("relative_attention_bias.weight"):
                param.normal_()
    return model.eval()


@pytest.fixture(scope="module")
def bridge(reference):
    return _bridge(reference)


@pytest.fixture(params=list(MASKS))
def masks(request):
    return MASKS[request.param]


def _logits(model: Any, masks: dict[str, Any] = {}) -> torch.Tensor:
    """HF's logits, from a plain HF model or the one a bridge wraps."""
    with torch.no_grad():
        return model(input_ids=TOKENS, decoder_input_ids=DECODER_TOKENS, **masks).logits


def _skip_if_hf_runs_the_attention(reference: Any, site: str) -> None:
    if isinstance(reference, LongT5ForConditionalGeneration) and "encoder_blocks" in site:
        pytest.skip("HF still runs LongT5's windowed encoder attention")


def _attend_to_first_token(pattern: torch.Tensor, hook: Any = None) -> torch.Tensor:
    edited = torch.zeros_like(pattern)
    edited[..., 0] = 1.0
    return edited


def _double(scores: torch.Tensor, hook: Any = None) -> torch.Tensor:
    # Doubling HF's finite mask value would overflow.
    return scores.clamp(min=-1e4) * 2


class TestForwardEquivalence:
    # Which dtype HF softmaxes in depends on the transformers version; float64 shows it.
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
    def test_output_is_exactly_hfs_eager_output(self, reference, masks, dtype):
        reference = copy.deepcopy(reference).to(dtype)
        with torch.no_grad():
            output = _bridge(reference)(TOKENS, decoder_input=DECODER_TOKENS, **masks)
        torch.testing.assert_close(output, _logits(reference, masks), rtol=0, atol=0)

    def test_sdpa_masks_are_understood(self, reference, masks):
        """From transformers 5.15 an sdpa module gets boolean masks, or none for a decoder."""
        reference = copy.deepcopy(reference)
        try:
            reference.set_attn_implementation("sdpa")
        except ValueError:
            pytest.skip("this transformers version has no sdpa attention for T5")
        output = _logits(_bridge(reference).original_model, masks)
        torch.testing.assert_close(output, _logits(reference, masks))

    @pytest.mark.parametrize("implementation", ["eager", "sdpa"])
    def test_an_example_with_every_encoder_token_masked(self, reference, implementation):
        """HF masks T5 with a finite minimum, under sdpa too, so the weights are uniform, not 0."""
        reference = copy.deepcopy(reference)
        # Where a model has no sdpa attention, HF raises or only warns and stays on eager.
        with suppress(ValueError):
            reference.set_attn_implementation(implementation)
        if reference.config._attn_implementation != implementation:
            pytest.skip("this transformers version has no sdpa attention for this model")
        masks = {"attention_mask": torch.tensor([[1, 1, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0]])}
        output = _logits(_bridge(reference).original_model, masks)
        torch.testing.assert_close(output, _logits(reference, masks))

    def test_training_mode_applies_hfs_attention_dropout(self, reference):
        reference = copy.deepcopy(reference)
        for module in reference.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
        wrapped = _bridge(reference).original_model
        without_dropout = _logits(reference)
        torch.manual_seed(5)
        output = _logits(wrapped.train())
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
                input_ids=TOKENS, decoder_input_ids=DECODER_TOKENS[:, :3], use_cache=True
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

    def test_hf_still_collects_the_attentions(self, reference, masks):
        # HF leaves its recording hooks on the model, so run it on copies.
        wrapped = _bridge(reference).original_model
        inputs = dict(
            input_ids=TOKENS, decoder_input_ids=DECODER_TOKENS, output_attentions=True, **masks
        )
        with torch.no_grad():
            expected, actual = copy.deepcopy(reference)(**inputs), wrapped(**inputs)
        for kind in ("encoder_attentions", "decoder_attentions", "cross_attentions"):
            assert len(expected[kind]) == len(actual[kind]) == N_LAYERS
            for got, want in zip(actual[kind], expected[kind]):
                torch.testing.assert_close(got, want, rtol=0, atol=0)


class _T5AttentionSince515(T5Attention):
    """The parts of transformers 5.15's T5Attention that differ from earlier versions: the mask
    stays out of the position bias, the softmax keeps the dtype and the pattern is always returned.
    """

    is_causal = False

    def forward(self, hidden_states, mask=None, position_bias=None, **kwargs):
        q, k, v = (
            proj(hidden_states).unflatten(-1, (self.n_heads, -1)).transpose(1, 2)
            for proj in (self.q, self.k, self.v)
        )
        if position_bias is None:
            position_bias = self.compute_bias(q.shape[2], k.shape[2])
        scores = q @ k.transpose(2, 3) + position_bias
        pattern = (scores if mask is None else scores + mask).softmax(-1)
        return self.o((pattern @ v).transpose(1, 2).flatten(2)), position_bias, pattern


@pytest.mark.parametrize("causal", [False, True], ids=["bidirectional", "causal"])
@pytest.mark.parametrize("mask_kind", ["none", "additive", "boolean"])
def test_the_layout_since_transformers_5_15(causal, mask_kind):
    torch.manual_seed(0)
    config = T5Config(**SHAPE)
    attention = _T5AttentionSince515(config, has_relative_attention_bias=True, layer_idx=0)
    attention.double().eval()
    hidden_states = torch.randn(2, 5, config.d_model, dtype=torch.float64)
    visible = torch.ones(2, 1, 5, 5, dtype=torch.bool)
    if causal:
        visible = visible.tril()
        # Under sdpa HF passes a causal decoder no mask and sets this instead.
        attention.is_causal = mask_kind == "none"
    if mask_kind != "none":
        visible[1, :, :, 4] = False
        # A query that sees nothing: HF's finite mask value gives it uniform weights, not 0.
        visible[1, :, 2] = False
    additive = torch.zeros(visible.shape, dtype=torch.float64)
    additive = additive.masked_fill(~visible, torch.finfo(torch.float64).min)
    with torch.no_grad():
        expected = attention(hidden_states, mask=additive)

    adapter = T5ArchitectureAdapter(
        TransformerBridgeConfig(
            d_model=config.d_model,
            d_head=config.d_kv,
            n_heads=N_HEADS,
            n_layers=N_LAYERS,
            n_ctx=16,
            d_vocab=40,
            architecture="T5ForConditionalGeneration",
        )
    )
    bridge = copy.deepcopy(adapter.component_mapping["encoder_blocks"].submodules["attn"])
    bridge.set_original_component(attention)
    setup_submodules(bridge, adapter, attention)
    mask = {"none": None, "additive": additive, "boolean": visible}[mask_kind]
    with torch.no_grad():
        actual = bridge(hidden_states, mask=mask)
    assert len(actual) == len(expected) == 3
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, rtol=0, atol=1e-12)


class TestHooks:
    def test_hooks_hold_hfs_scores_and_pattern(self, reference, bridge, masks):
        with torch.no_grad():
            _, cache = bridge.run_with_cache(TOKENS, decoder_input=DECODER_TOKENS, **masks)
        with patched_hf_softmax() as hf_scores:
            _logits(reference, masks)
        assert len(hf_scores) == len(SITES)
        for site, call in SITES.items():
            if isinstance(reference, LongT5ForConditionalGeneration) and "encoder" in site:
                continue
            scores = cache[f"{site}.hook_attn_scores"]
            assert scores.shape[1] == N_HEADS
            assert torch.equal(scores, hf_scores[call])
            assert torch.equal(cache[f"{site}.hook_pattern"], scores.softmax(-1))

    @pytest.mark.parametrize("site", SITES)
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
        _skip_if_hf_runs_the_attention(reference, site)
        with torch.no_grad(), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            edited = bridge.run_with_hooks(
                TOKENS,
                decoder_input=DECODER_TOKENS,
                fwd_hooks=[(f"{site}.{hook}", edit)],
                **masks,
            )
        assert not [w for w in caught if "edit is discarded" in str(w.message)]
        assert (edited - _logits(reference, masks)).abs().max() > 1e-3
        with patched_hf_softmax(call=SITES[site], **{hf_edit: edit}):
            expected = _logits(reference, masks)
        torch.testing.assert_close(edited, expected, rtol=0, atol=0)

    @pytest.mark.parametrize("site", SITES)
    def test_backward_hooks_see_the_gradient(self, reference, bridge, site):
        _skip_if_hf_runs_the_attention(reference, site)
        grads = {}

        def record(grad: torch.Tensor, hook: Any) -> None:
            grads[hook.name] = grad

        names = [f"{site}.hook_attn_scores", f"{site}.hook_pattern"]
        output = bridge.run_with_hooks(
            TOKENS, decoder_input=DECODER_TOKENS, bwd_hooks=[(name, record) for name in names]
        )
        output.square().sum().backward()
        bridge.zero_grad()
        assert sorted(grads) == names
        assert all(grad.abs().max() > 0 for grad in grads.values())
