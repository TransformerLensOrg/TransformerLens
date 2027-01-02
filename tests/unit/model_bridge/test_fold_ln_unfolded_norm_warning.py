"""Weight processing warns, once, about block norms fold_ln leaves holding their gain."""

import copy
import warnings
from unittest.mock import MagicMock

import pytest
import torch
from transformers import AutoModelForCausalLM, GPT2Config, MambaConfig
from transformers.models.recurrent_gemma import RecurrentGemmaConfig

from transformer_lens.factories.architecture_adapter_factory import (
    ArchitectureAdapterFactory,
)
from transformer_lens.model_bridge.bridge import TransformerBridge
from transformer_lens.model_bridge.sources._bridge_builder import (
    build_bridge_config_from_hf,
)

TOKENS = torch.tensor([[3, 17, 99, 4, 250, 8], [1, 2, 3, 4, 5, 6]])


def _boot(config, arch: str, norm_mean: float):
    config.architectures = [arch]
    torch.manual_seed(0)
    hf = AutoModelForCausalLM.from_config(config).eval()
    # Config-built norms are the identity, where folding is a no-op either way.
    with torch.no_grad():
        for name, param in hf.named_parameters():
            if ("norm" in name or ".ln_" in name) and param.ndim == 1 and "bias" not in name:
                param.normal_(norm_mean, 0.3)
    reference = copy.deepcopy(hf)
    cfg = build_bridge_config_from_hf(hf.config, arch, "tiny", torch.float32)
    adapter = ArchitectureAdapterFactory.select_architecture_adapter(cfg)
    return TransformerBridge(model=hf, adapter=adapter, tokenizer=MagicMock()), reference


def _recurrent_gemma():
    config = RecurrentGemmaConfig(
        vocab_size=256,
        hidden_size=80,
        lru_width=80,
        intermediate_size=160,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=20,
        attention_window_size=8,
        block_types=["recurrent", "recurrent", "attention"],
    )
    # Gemma norms scale by (1 + weight).
    return _boot(config, "RecurrentGemmaForCausalLM", 0.3)


def _unfolded_warnings(bridge) -> list:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bridge.enable_compatibility_mode(disable_warnings=True)
    return [w for w in caught if "keeps its gain" in str(w.message)]


def test_recurrent_gemma_warns_once_and_folds_everything_but_ln1():
    bridge, reference = _recurrent_gemma()
    ln1_before = [block.ln1.original_component.weight.detach().clone() for block in bridge.blocks]

    unfolded = _unfolded_warnings(bridge)

    assert len(unfolded) == 1
    assert unfolded[0].category is UserWarning
    assert "blocks.N.ln1" in str(unfolded[0].message)
    for block, before in zip(bridge.blocks, ln1_before):
        assert before.abs().max() > 0.1
        torch.testing.assert_close(block.ln1.original_component.weight, before, atol=0, rtol=0)
        # (1 + 0) is the identity for a Gemma norm.
        assert block.ln2.original_component.weight.abs().max() < 1e-6
    assert bridge.ln_final.original_component.weight.abs().max() < 1e-6
    with torch.no_grad():
        torch.testing.assert_close(
            bridge(TOKENS).log_softmax(-1),
            reference(TOKENS).logits.log_softmax(-1),
            atol=1e-5,
            rtol=0,
        )


def test_mamba_warns_about_its_pre_mixer_norm():
    config = MambaConfig(
        vocab_size=256, hidden_size=32, state_size=8, num_hidden_layers=2, expand=2, conv_kernel=4
    )
    bridge, _ = _boot(config, "MambaForCausalLM", 1.0)
    norm_before = bridge.blocks[0].norm.original_component.weight.detach().clone()

    unfolded = _unfolded_warnings(bridge)

    assert len(unfolded) == 1 and "blocks.N.norm" in str(unfolded[0].message)
    torch.testing.assert_close(
        bridge.blocks[0].norm.original_component.weight, norm_before, atol=0, rtol=0
    )


@pytest.mark.parametrize("fold_ln", [True, False])
def test_no_warning_when_every_norm_folds_or_none_is_asked_to(fold_ln):
    if fold_ln:
        config = GPT2Config(n_layer=2, n_embd=32, n_head=4, vocab_size=256, n_positions=16)
        bridge, _ = _boot(config, "GPT2LMHeadModel", 1.0)
    else:
        bridge, _ = _recurrent_gemma()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bridge.enable_compatibility_mode(disable_warnings=True, fold_ln=fold_ln)
    assert not [w for w in caught if "keeps its gain" in str(w.message)]
