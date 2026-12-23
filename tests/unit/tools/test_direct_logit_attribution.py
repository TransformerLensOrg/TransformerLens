"""Unit tests for Direct Logit Attribution guards and argument validation.

These exercise the fast-failing checks (argument validation, the Bridge
compatibility-mode requirement, and the structural refusals) without
loading a real model — using a ``spec``-ed mock TransformerBridge so the checks
fire before any forward pass.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.model_bridge.generalized_components import (
    BlockBridge,
    LinearBridge,
)
from transformer_lens.tools.analysis import direct_logit_attribution
from transformer_lens.tools.analysis.direct_logit_attribution import (
    _require_every_writer_decomposed,
)

TOKENS = torch.tensor([[1, 2, 3, 4]])


def _mock_bridge(compatibility_mode=True):
    """A mock TransformerBridge that satisfies isinstance checks."""
    bridge = MagicMock(spec=TransformerBridge)
    bridge.compatibility_mode = compatibility_mode
    return bridge


def test_invalid_unit_raises():
    bridge = _mock_bridge()
    with pytest.raises(ValueError, match="unit must be one of"):
        direct_logit_attribution(bridge, "hi", answer_tokens=" world", unit="neuron")


def test_missing_answer_tokens_raises():
    bridge = _mock_bridge()
    with pytest.raises(ValueError, match="answer_tokens is required"):
        direct_logit_attribution(bridge, "hi")


def test_requires_compatibility_mode():
    bridge = _mock_bridge(compatibility_mode=False)
    with pytest.raises(ValueError, match="compatibility mode"):
        direct_logit_attribution(bridge, "hi", answer_tokens=" world")


def test_layer_unit_refuses_blocks_without_resid_mid_before_any_forward():
    bridge = _mock_bridge()
    bridge.blocks = [SimpleNamespace(), SimpleNamespace()]
    bridge.hook_dict = {"blocks.0.hook_resid_mid": object()}
    with pytest.raises(ValueError, match=r"unit='layer' .* blocks \[1\]"):
        direct_logit_attribution(bridge, "hi", answer_tokens=" world", unit="layer")
    bridge.run_with_cache.assert_not_called()


def _model_over_blocks(*slots_per_block):
    blocks = [
        SimpleNamespace(_modules={slot: object() for slot in slots}) for slots in slots_per_block
    ]
    return SimpleNamespace(
        blocks=blocks, cfg=SimpleNamespace(n_layers=len(blocks), attn_only=False)
    )


def test_component_unit_refuses_a_mixer_decompose_resid_would_not_emit():
    # A mixer beside attention (Falcon-H1) gets its own row, so the parallel block passes.
    _require_every_writer_decomposed(_model_over_blocks(("attn",), ("attn", "mamba")))
    _require_every_writer_decomposed(_model_over_blocks(("attn",), ("mamba",)))
    _require_every_writer_decomposed(_model_over_blocks(("linear_attn",), ("attn",)))
    # An attn-only config drops the MLP slot, and an MLP-typed mixer's row with it.
    model = _model_over_blocks(("attn",), ("mixer",))
    model.cfg.attn_only = True
    model.cfg.layers_block_type = ["attention", "mlp"]
    with pytest.raises(ValueError, match="block 1: its mixer output is not decomposed yet"):
        _require_every_writer_decomposed(model)


def test_component_unit_refuses_an_undecomposed_mixer_before_any_forward():
    bridge = _mock_bridge()
    bridge.cfg = SimpleNamespace(n_layers=2, attn_only=True, layers_block_type=["attention", "mlp"])
    bridge.blocks = [
        SimpleNamespace(_modules={"attn": object()}),
        SimpleNamespace(_modules={"mixer": object()}),
    ]
    with pytest.raises(ValueError, match="block 1: its mixer output is not decomposed yet"):
        direct_logit_attribution(bridge, "hi", answer_tokens=" world", unit="component")
    bridge.run_with_cache.assert_not_called()


def test_direct_logit_attribution_is_exported_from_analysis_package():
    from transformer_lens.tools import analysis

    assert analysis.direct_logit_attribution is direct_logit_attribution


def _native_bridge(compat=True):
    cfg = TransformerBridgeConfig(
        n_layers=2,
        d_model=32,
        d_head=8,
        n_heads=4,
        d_mlp=64,
        d_vocab=16,
        n_ctx=8,
        act_fn="gelu",
        normalization_type="LN",
        seed=0,
    )
    model = TransformerBridge.boot_native(cfg).eval()
    if compat:
        model.enable_compatibility_mode()
    return model


def _forbid_forward(model, monkeypatch, reason="the model was run before the readout-path check"):
    def forward_ran(*args, **kwargs):
        raise AssertionError(reason)

    monkeypatch.setattr(model, "run_with_cache", forward_ran)


class _StackedStreamBlock(BlockBridge):
    hook_out_is_single_residual_stream = False


@pytest.mark.parametrize("compat", [True, False])
def test_rejects_head_transform_component_before_any_forward(compat, monkeypatch):
    model = _native_bridge(compat)
    model.add_module("mlm_head", LinearBridge(name="cls.predictions.transform.dense").eval())
    _forbid_forward(model, monkeypatch)
    with pytest.raises(ValueError, match=r"DLA .* mounts \['mlm_head'\]"):
        direct_logit_attribution(model, TOKENS, answer_tokens=5)


def test_rejects_multi_stream_block_before_any_forward(monkeypatch):
    model = _native_bridge()
    model.blocks[0].__class__ = _StackedStreamBlock
    _forbid_forward(model, monkeypatch)
    with pytest.raises(ValueError, match="DLA requires single-stream"):
        direct_logit_attribution(model, TOKENS, answer_tokens=5)


def test_prompt_path_rejects_a_readout_transform_it_cannot_see():
    model = _native_bridge()
    torch.manual_seed(1)
    dense = torch.nn.Linear(32, 32)
    model.unembed.register_forward_pre_hook(lambda module, args: (torch.tanh(dense(args[0])),))
    with pytest.raises(ValueError, match="differs from the model's own log-probabilities"):
        direct_logit_attribution(model, TOKENS, answer_tokens=5, incorrect_tokens=6)


def _training_flags(model):
    modules = [*model.named_modules(), *model.original_model.named_modules()]
    return [(name, module.training) for name, module in modules]


@pytest.mark.parametrize(
    ("enter_training", "root_training"),
    [
        (lambda model: model.train(), True),
        (lambda model: model.blocks[1].mlp.train(), False),
    ],
    ids=["whole-model", "one-mlp"],
)
def test_prompt_path_refuses_training_mode_before_any_forward(
    monkeypatch, enter_training, root_training
):
    model = _native_bridge()
    enter_training(model)
    flags = _training_flags(model)
    _forbid_forward(model, monkeypatch, "the model was run before the eval-mode check")
    with pytest.raises(ValueError, match=r"direct_logit_attribution\(\) .*model\.eval\(\)"):
        direct_logit_attribution(model, TOKENS, answer_tokens=5)
    assert model.training is root_training
    assert _training_flags(model) == flags


def test_supplied_cache_is_accepted_after_the_model_enters_training_mode(monkeypatch):
    model = _native_bridge()
    _, cache = model.run_with_cache(TOKENS)
    expected = direct_logit_attribution(model, answer_tokens=5, incorrect_tokens=6, cache=cache)
    model.train()
    _forbid_forward(model, monkeypatch, "a supplied cache must not rerun the model")
    result = direct_logit_attribution(model, answer_tokens=5, incorrect_tokens=6, cache=cache)
    assert torch.equal(result.attribution, expected.attribution)
    assert result.labels == expected.labels


class _SimpleWordTokenizer:
    """Minimal whitespace tokenizer supporting right or left padding for unit tests."""

    def __init__(self, padding_side: str = "right"):
        self.padding_side = padding_side
        self.pad_token_id = 0
        self.bos_token = None
        self.eos_token_id = None
        self._vocab = {chr(ord("a") + i): i + 1 for i in range(15)}

    def __call__(
        self,
        texts,
        return_tensors="pt",
        padding=True,
        padding_side=None,
        truncation=True,
        max_length=None,
        return_attention_mask=True,
    ):
        if isinstance(texts, str):
            texts = [texts]
        side = padding_side or self.padding_side
        encoded = [[self._vocab[w] for w in t.split()] for t in texts]
        if max_length is not None:
            encoded = [seq[:max_length] for seq in encoded]
        max_len = max(len(seq) for seq in encoded)
        input_ids = []
        attention_mask = []
        for seq in encoded:
            pad_len = max_len - len(seq)
            if side == "right":
                input_ids.append(seq + [self.pad_token_id] * pad_len)
                attention_mask.append([1] * len(seq) + [0] * pad_len)
            else:
                input_ids.append([self.pad_token_id] * pad_len + seq)
                attention_mask.append([0] * pad_len + [1] * len(seq))
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


@pytest.mark.parametrize("unit", ["component", "layer", "head"])
@pytest.mark.parametrize("padding_side", ["right", "left"])
def test_batched_string_prompts_match_single_prompt_dla(unit, padding_side):
    model = _native_bridge()
    model.tokenizer = _SimpleWordTokenizer(padding_side=padding_side)

    prompts = ["a b c d e", "a b c", "a b"]
    answers = torch.tensor([5, 7, 9])
    incorrect = torch.tensor([6, 8, 10])

    batched = direct_logit_attribution(
        model,
        prompts,
        answer_tokens=answers,
        incorrect_tokens=incorrect,
        unit=unit,
    )
    assert batched.attribution.shape == (len(batched.labels), len(prompts))

    for i, prompt in enumerate(prompts):
        single = direct_logit_attribution(
            model,
            prompt,
            answer_tokens=int(answers[i].item()),
            incorrect_tokens=int(incorrect[i].item()),
            unit=unit,
        )
        assert torch.allclose(batched.attribution[:, i], single.attribution[:, 0], atol=1e-5)


def test_batched_string_prompts_scalar_answer_and_slice_pos():
    from transformer_lens.utilities import Slice

    model = _native_bridge()
    model.tokenizer = _SimpleWordTokenizer(padding_side="right")

    prompts = ["a b c d e", "a b"]
    batched = direct_logit_attribution(model, prompts, answer_tokens=5, pos=Slice(-1))
    assert batched.attribution.shape == (len(batched.labels), len(prompts))

    for i, prompt in enumerate(prompts):
        single = direct_logit_attribution(model, prompt, answer_tokens=5, pos=-1)
        assert torch.allclose(batched.attribution[:, i], single.attribution[:, 0], atol=1e-5)
