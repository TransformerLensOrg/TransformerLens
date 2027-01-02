"""Block labels: ``layer_types()``, ``ActivationCache._has_mlp`` and the typed mixer row names.

A block's HookPoints are not modules that write to the residual stream, so they must not
appear in its label or count as an MLP.
"""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

from transformer_lens.ActivationCache import ActivationCache
from transformer_lens.hook_points import HookPoint
from transformer_lens.model_bridge.bridge import TransformerBridge
from transformer_lens.model_bridge.generalized_components.base import (
    GeneralizedComponent,
)
from transformer_lens.model_bridge.generalized_components.block import BlockBridge
from transformer_lens.model_bridge.sources._bridge_builder import (
    build_bridge_config_from_hf,
)


def _boot(hf_model, arch):
    from transformer_lens.factories.architecture_adapter_factory import (
        ArchitectureAdapterFactory,
    )

    cfg = build_bridge_config_from_hf(hf_model.config, arch, "tiny", torch.float32)
    adapter = ArchitectureAdapterFactory.select_architecture_adapter(cfg)
    return TransformerBridge(model=hf_model, adapter=adapter, tokenizer=MagicMock())


def _mixer_only_cache(block: nn.Module, layers_block_type=None) -> ActivationCache:
    cfg = SimpleNamespace(attn_only=False, layers_block_type=layers_block_type)
    return ActivationCache({}, SimpleNamespace(cfg=cfg, blocks=nn.ModuleList([block])))


def _mixer_only_block() -> BlockBridge:
    block = BlockBridge(name="layers.0")
    block.norm = GeneralizedComponent(name="norm")
    block.mixer = GeneralizedComponent(name="mixer")
    return block


def test_block_with_hook_mlp_in_and_no_mlp_has_no_mlp():
    block = _mixer_only_block()
    assert isinstance(block.hook_mlp_in, HookPoint)
    assert not _mixer_only_cache(block)._has_mlp(0)


def test_extra_hookpoint_on_a_block_is_not_an_mlp():
    block = _mixer_only_block()
    # Granite and Falcon-H1 blocks carry their own hook_mlp_out / hook_attn_out HookPoints.
    block.hook_mlp_out = HookPoint()
    assert not _mixer_only_cache(block)._has_mlp(0)


@pytest.mark.parametrize(
    "block_type, label",
    [
        ("full_attention", "0_attn_out"),
        ("sliding_attention", "0_attn_out"),
        ("attention", "0_attn_out"),
        ("chunked_attention", "0_attn_out"),
        ("linear_attention", "0_mixer_out"),
        ("recurrent", "0_mixer_out"),
        ("hybrid", "0_mixer_out"),
        ("mlp", "0_mlp_out"),
        ("moe", "0_mlp_out"),
    ],
)
def test_typed_mixer_row_label(block_type, label):
    cache = _mixer_only_cache(_mixer_only_block(), layers_block_type=[block_type])
    assert cache._mixer_label(0, "mixer") == label


def test_mamba_only_blocks_report_no_mlp():
    from transformers import AutoModelForCausalLM
    from transformers.models.mamba2 import Mamba2Config

    torch.manual_seed(0)
    c = Mamba2Config(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=2,
        state_size=16,
        expand=2,
        head_dim=16,
        num_heads=4,
        n_groups=2,
        conv_kernel=4,
        chunk_size=8,
    )
    c.architectures = ["Mamba2ForCausalLM"]
    bridge = _boot(AutoModelForCausalLM.from_config(c).eval(), "Mamba2ForCausalLM")
    cache = ActivationCache({}, bridge)
    assert bridge.layer_types() == ["mixer", "mixer"]
    assert [cache._has_mlp(l) for l in range(2)] == [False, False]


def test_lfm2_short_conv_block_reports_conv_plus_mlp():
    from transformers import AutoModelForCausalLM, Lfm2Config

    torch.manual_seed(0)
    c = Lfm2Config(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=3,
        layer_types=["conv", "full_attention", "conv"],
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        block_auto_adjust_ff_dim=False,
    )
    c.architectures = ["Lfm2ForCausalLM"]
    bridge = _boot(AutoModelForCausalLM.from_config(c).eval(), "Lfm2ForCausalLM")
    cache = ActivationCache({}, bridge)
    assert bridge.layer_types() == ["conv+mlp", "attn+mlp", "conv+mlp"]
    assert "hook_mlp_in" not in bridge.block_submodules(0)
    assert all(cache._has_mlp(l) for l in range(3))
