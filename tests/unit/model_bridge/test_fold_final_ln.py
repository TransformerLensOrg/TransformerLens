"""fold_ln folds ln_final alone where the block norms cannot be folded.

OLMo 2, GLM and Nemotron adapters (and OLMo 3, FlexOlmo, EXAONE 4 and GLM-4, which
inherit from them) declare ``supports_fold_ln = False`` because of their block norms.
Their ``ln_final`` feeds only the unembedding, so compatibility mode folds it: without
that, DLA refuses these models and ``logit_attrs`` drops the learned final gain.
"""

import copy
import warnings

import pytest
import torch
import transformers

from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.model_bridge.sources._bridge_builder import (
    build_bridge_from_module,
)
from transformer_lens.tools.analysis import direct_logit_attribution

TOKENS = torch.tensor([[3, 17, 41, 4, 25, 8], [9, 12, 33, 14, 5, 6]])
ANSWERS, DISTRACTORS = torch.tensor([5, 7]), torch.tensor([9, 11])
BATCH = torch.arange(2)

_BASE = dict(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=48,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=32,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
)
_MODELS = {
    "Olmo2": {},
    "Olmo3": {},
    "FlexOlmo": dict(num_experts=4, num_experts_per_tok=2),
    "Exaone4": dict(sliding_window=4, sliding_window_pattern=2),
    "Glm": dict(head_dim=8),
    "Glm4": dict(head_dim=8),
    "Nemotron": dict(head_dim=8),
}


def _boot(name: str, tie_word_embeddings: bool = False):
    """A tiny bridge with non-identity norms, and an untouched HF copy."""
    architecture = f"{name}ForCausalLM"
    config = getattr(transformers, f"{name}Config")(
        **{**_BASE, **_MODELS[name]}, tie_word_embeddings=tie_word_embeddings
    )
    config._attn_implementation = "eager"
    config.architectures = [architecture]
    torch.manual_seed(0)
    model = getattr(transformers, architecture)(config).eval()
    with torch.no_grad():
        for param in model.parameters():
            if param.ndim == 1:
                param.add_(0.3 * torch.randn_like(param))
    reference = copy.deepcopy(model)
    bridge = build_bridge_from_module(model, architecture, hf_config=copy.deepcopy(config))
    return bridge.eval(), reference


def _enable_compatibility_mode(bridge: TransformerBridge, **kwargs) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bridge.enable_compatibility_mode(disable_warnings=True, **kwargs)
    return [str(w.message) for w in caught if "fold" in str(w.message)]


def _block_norm_weights(bridge: TransformerBridge) -> dict[str, torch.Tensor]:
    return {
        name: param.detach().clone()
        for name, param in bridge.original_model.named_parameters()
        if "layers." in name and "norm" in name
    }


def _logit_diff(logits: torch.Tensor) -> torch.Tensor:
    return logits[BATCH, -1, ANSWERS] - logits[BATCH, -1, DISTRACTORS]


@pytest.mark.parametrize("tied", [False, True], ids=["untied", "tied"])
@pytest.mark.parametrize("name", _MODELS)
def test_folds_only_ln_final_and_keeps_predictions(name: str, tied: bool) -> None:
    bridge, reference = _boot(name, tied)
    block_norms = _block_norm_weights(bridge)
    embedding = bridge.embed.weight.detach().clone()

    messages = _enable_compatibility_mode(bridge)

    assert any("folds only ln_final" in message for message in messages)
    identity = 0.0 if name == "Nemotron" else 1.0
    assert torch.all(bridge.ln_final.weight == identity)
    if name == "Nemotron":
        assert torch.all(bridge.ln_final.bias == 0)
    assert block_norms
    for key, weight in _block_norm_weights(bridge).items():
        torch.testing.assert_close(weight, block_norms[key], atol=0, rtol=0)
    torch.testing.assert_close(bridge.embed.weight, embedding, atol=0, rtol=0)
    with torch.no_grad():
        torch.testing.assert_close(
            bridge(TOKENS).log_softmax(-1), reference(TOKENS).logits.log_softmax(-1)
        )


@pytest.mark.parametrize("name", _MODELS)
def test_attributions_sum_to_the_reference_logit_difference(name: str) -> None:
    bridge, reference = _boot(name)
    _enable_compatibility_mode(bridge)
    with torch.no_grad():
        expected = _logit_diff(reference(TOKENS).logits)
        expected = expected - (bridge.b_U[ANSWERS] - bridge.b_U[DISTRACTORS])
        _, cache = bridge.run_with_cache(TOKENS)
        components = cache.decompose_resid(pos_slice=-1)
        attributions = cache.logit_attrs(
            components, tokens=ANSWERS, incorrect_tokens=DISTRACTORS, pos_slice=-1
        )
        dla = direct_logit_attribution(
            bridge, TOKENS, answer_tokens=ANSWERS, incorrect_tokens=DISTRACTORS
        )

    torch.testing.assert_close(attributions.sum(0), expected)
    torch.testing.assert_close(dla.attribution.sum(0), expected)


def test_fold_ln_false_leaves_ln_final() -> None:
    bridge, _ = _boot("Olmo2")
    before = bridge.ln_final.weight.detach().clone()

    assert not _enable_compatibility_mode(bridge, fold_ln=False)

    torch.testing.assert_close(bridge.ln_final.weight, before, atol=0, rtol=0)


def test_adapter_without_the_flag_keeps_ln_final() -> None:
    bridge, _ = _boot("Olmo2")
    bridge.adapter.supports_fold_final_ln = False
    before = bridge.ln_final.weight.detach().clone()

    messages = _enable_compatibility_mode(bridge)

    assert any("does not support fold_ln" in message for message in messages)
    torch.testing.assert_close(bridge.ln_final.weight, before, atol=0, rtol=0)
