"""Attention hooks on tiny from_config HuBERT and Wav2Vec2 encoders, checked against HF."""

import copy
import warnings
from typing import Any, Callable

import pytest
import torch
from transformers import HubertConfig, HubertModel, Wav2Vec2Config, Wav2Vec2ForCTC

from tests.integration.model_bridge.helpers import patched_hf_softmax
from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.model_bridge.sources import build_bridge_from_module

N_LAYERS = 2
N_HEADS = 4
SCORES = "blocks.0.attn.hook_attn_scores"
PATTERN = "blocks.0.attn.hook_pattern"
SHAPE: dict[str, Any] = dict(
    vocab_size=20,
    hidden_size=32,
    num_hidden_layers=N_LAYERS,
    num_attention_heads=N_HEADS,
    intermediate_size=48,
    conv_dim=[16, 16],
    conv_kernel=[10, 3],
    conv_stride=[5, 2],
    num_feat_extract_layers=2,
    num_conv_pos_embeddings=4,
    num_conv_pos_embedding_groups=2,
    apply_spec_augment=False,
    layerdrop=0.0,
    attention_dropout=0.3,
    attn_implementation="eager",
)
MODELS: dict[str, Callable[[], Any]] = {
    "hubert-post-ln": lambda: HubertModel(HubertConfig(**SHAPE)),
    "hubert-pre-ln": lambda: HubertModel(HubertConfig(do_stable_layer_norm=True, **SHAPE)),
    "wav2vec2-ctc": lambda: Wav2Vec2ForCTC(Wav2Vec2Config(**SHAPE)),
}
WAVE = torch.randn(2, 160, generator=torch.Generator().manual_seed(1))
MASKS = {"unpadded": None, "right-padded": (torch.arange(160) < torch.tensor([[160], [90]])).long()}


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
            if name.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight")):
                param.normal_(std=0.3)
    return model.eval()


@pytest.fixture(scope="module")
def bridge(reference):
    return _bridge(reference)


@pytest.fixture(params=list(MASKS))
def attention_mask(request):
    return MASKS[request.param]


def _hf_output(reference: Any, attention_mask: Any = None) -> torch.Tensor:
    with torch.no_grad():
        return reference(WAVE.to(reference.dtype), attention_mask=attention_mask)[0]


def _attend_to_first_frame(pattern: torch.Tensor, hook: Any = None) -> torch.Tensor:
    edited = torch.zeros_like(pattern)
    edited[..., 0] = 1.0
    return edited


def _double(scores: torch.Tensor, hook: Any = None) -> torch.Tensor:
    # Doubling HF's finite mask value would overflow.
    return scores.clamp(min=-1e4) * 2


class TestHubertAttentionForwardEquivalence:
    # HF softmaxes in the model's own dtype, which float64 shows.
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
    def test_output_is_exactly_hfs_eager_output(self, reference, attention_mask, dtype):
        reference = copy.deepcopy(reference).to(dtype)
        with torch.no_grad():
            output = _bridge(reference)(WAVE.to(dtype), attention_mask=attention_mask)
        torch.testing.assert_close(output, _hf_output(reference, attention_mask), rtol=0, atol=0)

    def test_sdpa_masks_are_understood(self, reference, attention_mask):
        """A module wrapped with sdpa passes boolean masks."""
        reference = copy.deepcopy(reference)
        reference.set_attn_implementation("sdpa")
        with torch.no_grad():
            output = _bridge(reference)(WAVE, attention_mask=attention_mask)
        torch.testing.assert_close(output, _hf_output(reference, attention_mask))

    def test_training_mode_applies_hfs_attention_dropout(self, reference):
        reference = copy.deepcopy(reference)
        for module in reference.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
        bridge = _bridge(reference)
        without_dropout = _hf_output(reference)
        torch.manual_seed(5)
        with torch.no_grad():
            output = bridge.train()(WAVE)
        torch.manual_seed(5)
        expected = _hf_output(reference.train())
        assert not torch.allclose(expected, without_dropout)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)


class TestHubertAttentionHFDelegation:
    def test_hf_still_collects_the_attentions(self, reference, attention_mask):
        bridge = TransformerBridge.boot_transformers(
            "offline-tiny-hubert", hf_model=copy.deepcopy(reference), device="cpu"
        )
        inputs = dict(attention_mask=attention_mask, output_attentions=True)
        with torch.no_grad():
            expected = copy.deepcopy(reference)(WAVE, **inputs).attentions
            actual = bridge.original_model(WAVE, **inputs).attentions
        assert len(expected) == len(actual) == N_LAYERS
        for got, want in zip(actual, expected):
            torch.testing.assert_close(got, want, rtol=0, atol=0)


class TestHubertAttentionHooks:
    def test_hooks_hold_hfs_scores_and_pattern(self, reference, bridge, attention_mask):
        with torch.no_grad():
            _, cache = bridge.run_with_cache(WAVE, attention_mask=attention_mask)
        with patched_hf_softmax() as hf_scores:
            _hf_output(reference, attention_mask)
        assert len(hf_scores) == N_LAYERS
        for i, scores in enumerate(hf_scores):
            assert torch.equal(cache[f"blocks.{i}.attn.hook_attn_scores"], scores)
            assert torch.equal(cache[f"blocks.{i}.attn.hook_pattern"], scores.softmax(-1))

    @pytest.mark.parametrize(
        "hook_name, edit, hf_edit",
        [
            (PATTERN, _attend_to_first_frame, {"edit_pattern": _attend_to_first_frame}),
            (SCORES, _double, {"edit_scores": _double}),
        ],
        ids=["pattern", "scores"],
    )
    def test_edit_matches_the_same_edit_on_hf(
        self, reference, bridge, attention_mask, hook_name, edit, hf_edit
    ):
        with torch.no_grad(), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            edited = bridge.run_with_hooks(
                WAVE, attention_mask=attention_mask, fwd_hooks=[(hook_name, edit)]
            )
        assert not [w for w in caught if "edit is discarded" in str(w.message)]
        assert (edited - _hf_output(reference, attention_mask)).abs().max() > 1e-2
        with patched_hf_softmax(**hf_edit):
            expected = _hf_output(reference, attention_mask)
        torch.testing.assert_close(edited, expected, rtol=0, atol=0)

    def test_backward_hooks_see_the_gradient(self, bridge):
        grads = {}

        def record(grad: torch.Tensor, hook: Any) -> None:
            grads[hook.name] = grad

        output = bridge.run_with_hooks(WAVE, bwd_hooks=[(SCORES, record), (PATTERN, record)])
        output.square().sum().backward()
        bridge.zero_grad()
        assert sorted(grads) == [SCORES, PATTERN]
        assert all(grad.abs().max() > 0 for grad in grads.values())
