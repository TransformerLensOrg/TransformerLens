"""An explicit dtype on a pre-loaded model leaves its floating buffers as the weights path would."""

import pytest
import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM

from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.model_bridge.sources._bridge_builder import (
    build_bridge_from_module,
)
from transformer_lens.utilities.multi_gpu import maybe_cast_floating_buffers

# Rotary inv_freq; CodeGen's float32 sin/cos table; XGLM's table and Gemma's embed_scale,
# which follow the load dtype; a GLM-4 MoE router bias that stays float32.
_MODELS = {
    "LlamaForCausalLM": (
        "llama",
        dict(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
        ),
    ),
    "CodeGenForCausalLM": (
        "codegen",
        dict(n_embd=32, n_layer=1, n_head=4, rotary_dim=4, n_positions=64, n_ctx=64),
    ),
    "XGLMForCausalLM": (
        "xglm",
        dict(d_model=32, ffn_dim=64, num_layers=1, attention_heads=4, max_position_embeddings=64),
    ),
    "Gemma3ForCausalLM": (
        "gemma3_text",
        dict(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=64,
            layer_types=["full_attention"],
        ),
    ),
    "Glm4MoeForCausalLM": (
        "glm4_moe",
        dict(
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=16,
            num_hidden_layers=2,
            first_k_dense_replace=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            n_routed_experts=4,
            num_experts_per_tok=2,
            n_group=1,
            topk_group=1,
            max_position_embeddings=64,
        ),
    ),
}


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    root = tmp_path_factory.mktemp("buffer_dtype_checkpoints")
    paths = {}
    for arch, (model_type, kwargs) in _MODELS.items():
        config = AutoConfig.for_model(model_type, vocab_size=128, **kwargs)
        paths[arch] = root / model_type
        AutoModelForCausalLM.from_config(config).save_pretrained(paths[arch])
    return paths


def _buffer_handles(model):
    """Floating buffers by name, as (owning module, attribute) so they survive bridging."""
    return {
        f"{module_name}.{name}": (module, name)
        for module_name, module in model.named_modules()
        for name, buf in module._buffers.items()
        if buf is not None and buf.is_floating_point()
    }


def _dtypes(handles):
    return {name: getattr(module, attr).dtype for name, (module, attr) in handles.items()}


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("arch", list(_MODELS))
def test_buffers_match_the_weights_path(checkpoints, arch, dtype):
    weights_path = AutoModelForCausalLM.from_pretrained(checkpoints[arch], dtype=dtype)
    expected = _dtypes(_buffer_handles(weights_path))
    # .double() also widens the buffers a fresh load keeps in float32.
    hf_model = AutoModelForCausalLM.from_pretrained(checkpoints[arch]).double()
    handles = _buffer_handles(hf_model)

    build_bridge_from_module(hf_model, arch, hf_config=hf_model.config, dtype=dtype)

    assert _dtypes(handles) == expected


def test_boot_casts_buffers_of_a_preloaded_model():
    config = AutoConfig.for_model(
        "gpt_neox", hidden_size=32, num_hidden_layers=1, num_attention_heads=4, intermediate_size=64
    )
    hf_model = AutoModelForCausalLM.from_config(config).double()
    handles = _buffer_handles(hf_model)
    assert {d for d in _dtypes(handles).values()} == {torch.float64}

    TransformerBridge.boot_transformers(
        "EleutherAI/pythia-70m", hf_model=hf_model, dtype=torch.float16
    )

    # GPT-NeoX's only floating buffers are its rotary frequencies, float32 on the weights path.
    assert set(_dtypes(handles).values()) == {torch.float32}


def test_no_dtype_leaves_buffers_alone(checkpoints):
    hf_model = AutoModelForCausalLM.from_pretrained(checkpoints["XGLMForCausalLM"]).double()
    handles = _buffer_handles(hf_model)

    build_bridge_from_module(hf_model, "XGLMForCausalLM", hf_config=hf_model.config)

    assert set(_dtypes(handles).values()) == {torch.float64}


def test_module_without_from_config_keeps_rotary_frequencies_in_float32():
    module = nn.Module()
    module.register_buffer("inv_freq", torch.ones(4, dtype=torch.float64))
    module.register_buffer("table", torch.ones(4, dtype=torch.float64), persistent=False)
    module.register_buffer("positions", torch.arange(4))
    module.register_buffer("mask", torch.ones(4, dtype=torch.bool))

    maybe_cast_floating_buffers(module, torch.float16)

    assert module.inv_freq.dtype is torch.float32
    assert module.table.dtype is torch.float16
    assert module.positions.dtype is torch.int64
    assert module.mask.dtype is torch.bool
    assert "table" not in module.state_dict()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_float64_model_reaches_mps_with_float32_dtype(checkpoints):
    hf_model = AutoModelForCausalLM.from_pretrained(checkpoints["LlamaForCausalLM"]).double()
    reference = AutoModelForCausalLM.from_pretrained(checkpoints["LlamaForCausalLM"])
    tokens = torch.tensor([[1, 5, 9, 17, 33]])

    bridge = build_bridge_from_module(
        hf_model,
        "LlamaForCausalLM",
        hf_config=hf_model.config,
        dtype=torch.float32,
        device="mps",
    )

    logits = bridge(tokens.to("mps")).cpu()
    torch.testing.assert_close(logits, reference(tokens).logits, atol=1e-5, rtol=1e-5)
