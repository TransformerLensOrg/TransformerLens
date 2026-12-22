"""The vLLM overlays the registry picks for GPT-2 and GPT-NeoX.

vLLM loads these checkpoints by their HF parameter names, so its module tree
mirrors HF's; a tiny randomly initialized HF model stands in for it here. One
exception: from transformers 5.14 on, HF's GPT-NeoX names its unembedding
``lm_head`` and loads the checkpoint's ``embed_out`` into it (transformers
#47198), while vLLM keeps the checkpoint's name. The real engine is checked by
``scripts/vllm_parity_report.py``.
"""
from __future__ import annotations

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel, GPTNeoXConfig, GPTNeoXForCausalLM

from transformer_lens.factories.architecture_adapter_factory import (
    ArchitectureAdapterFactory,
)
from transformer_lens.model_bridge.sources._bridge_builder import (
    build_bridge_config_from_hf,
)
from transformer_lens.model_bridge.sources._hf_format import (
    determine_architecture_from_hf_config,
)
from transformer_lens.model_bridge.sources.vllm.overlays import GPT2Overlay, get_overlay
from transformer_lens.model_bridge.sources.vllm.worker_extension import resolve_dot_path

CASES = [
    pytest.param(
        GPT2Config(n_layer=2, n_embd=8, n_head=2, vocab_size=32, n_positions=16),
        GPT2LMHeadModel,
        id="gpt2",
    ),
    pytest.param(
        GPTNeoXConfig(
            num_hidden_layers=2,
            hidden_size=8,
            num_attention_heads=2,
            intermediate_size=16,
            vocab_size=32,
            max_position_embeddings=16,
        ),
        GPTNeoXForCausalLM,
        id="gpt_neox",
    ),
]


def _adapter_module_path(adapter, hook_name: str) -> str:
    """The HF module whose output TransformerLens's hook records, from the adapter."""
    parts = hook_name.split(".")[:-1]
    component = adapter.component_mapping[parts[0]]
    path = [component.name]
    for part in parts[1:]:
        if part.isdigit():
            path.append(part)
        else:
            component = component.submodules[part]
            path.append(component.name)
    return ".".join(path)


def _overlay(hf_config):
    return get_overlay(determine_architecture_from_hf_config(hf_config))


@pytest.mark.parametrize("hf_config,model_cls", CASES)
def test_overlay_offers_these_hooks(hf_config, model_cls):
    """The other tests loop over the overlay's own specs, so they miss a dropped hook."""
    expected = {
        "embed.hook_out",
        "blocks.0.hook_out",
        "blocks.0.attn.hook_out",
        "blocks.0.mlp.hook_out",
        "blocks.1.hook_out",
        "blocks.1.attn.hook_out",
        "blocks.1.mlp.hook_out",
        "ln_final.hook_normalized",
    }
    if model_cls is GPT2LMHeadModel:
        expected.add("pos_embed.hook_out")
    assert set(_overlay(hf_config).capture_specs(hf_config)) == expected


@pytest.mark.parametrize("hf_config,model_cls", CASES)
def test_capture_paths_match_the_adapter(hf_config, model_cls):
    architecture = determine_architecture_from_hf_config(hf_config)
    adapter = ArchitectureAdapterFactory.select_architecture_adapter(
        build_bridge_config_from_hf(hf_config, architecture, "tiny", torch.float32)
    )
    specs = _overlay(hf_config).capture_specs(hf_config)
    assert {name: path for name, (path, _width) in specs.items()} == {
        name: _adapter_module_path(adapter, name) for name in specs
    }


@pytest.mark.parametrize("hf_config,model_cls", CASES)
def test_capture_modules_output_spec_width(hf_config, model_cls):
    model = model_cls(hf_config).eval()
    outputs: dict[str, torch.Tensor] = {}
    specs = _overlay(hf_config).capture_specs(hf_config)
    for name, (path, _width) in specs.items():
        module = resolve_dot_path(model, path)
        assert module is not None, name
        module.register_forward_hook(
            lambda _m, _i, out, name=name: outputs.__setitem__(
                name, out[0] if isinstance(out, tuple) else out
            )
        )
    with torch.no_grad():
        model(torch.tensor([[1, 2, 3]]))
    assert {name: outputs[name].shape[-2:] for name in specs} == {
        name: (3, width) for name, (_path, width) in specs.items()
    }


@pytest.mark.parametrize("hf_config,model_cls", CASES)
def test_unembed_path_is_the_output_embedding(hf_config, model_cls):
    model = model_cls(hf_config)
    first = _overlay(hf_config).unembed_paths()[0]
    if first == "embed_out" and not hasattr(model, "embed_out"):
        first = "lm_head"  # HF's name for it from transformers 5.14 on
    assert resolve_dot_path(model, f"{first}.weight") is model.get_output_embeddings().weight


def test_gpt2_declares_no_rotary_hooks():
    assert not [name for name in GPT2Overlay().nonfiring_hooks() if "rot" in name]
