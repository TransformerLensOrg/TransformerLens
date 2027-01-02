"""Placement and construction of a model booted with ``load_weights=False``."""

from unittest.mock import patch

import pytest
import torch
from torch import nn
from transformers import GPT2LMHeadModel, XGLMForCausalLM

from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.utilities.devices import move_to_and_update_config

TINY_GPT2 = {"n_layer": 1, "n_embd": 8, "n_head": 2, "n_positions": 4, "vocab_size": 20}


def _boot(model_name="gpt2", **kwargs):
    overrides = kwargs.pop("hf_config_overrides", TINY_GPT2 if model_name == "gpt2" else None)
    return TransformerBridge.boot_transformers(
        model_name, hf_config_overrides=overrides, load_weights=False, **kwargs
    )


def _tensor_devices(bridge):
    model = bridge.original_model
    return {t.device.type for t in [*model.parameters(), *model.buffers()]}


@pytest.mark.parametrize(
    "device, expected", [(torch.device("cuda", 1), "cuda:1"), (torch.device("cuda"), "cuda")]
)
def test_move_records_the_device_index(device, expected):
    model = nn.Linear(2, 2)
    model.cfg = type("Cfg", (), {"device": "cpu"})()

    with patch("torch.nn.Module.to", return_value=model):
        move_to_and_update_config(model, device, print_details=False)

    assert model.cfg.device == expected


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_cpu_target_is_honoured_under_a_non_cpu_default_device():
    torch.set_default_device("mps")
    try:
        bridge = _boot(device="cpu")
    finally:
        torch.set_default_device(None)

    assert _tensor_devices(bridge) == {"cpu"}
    assert bridge.cfg.device == "cpu"


def test_concrete_model_class_builds_the_same_model_as_the_auto_class():
    torch.manual_seed(0)
    auto = _boot(device="cpu")
    torch.manual_seed(0)
    concrete = _boot(device="cpu", model_class=GPT2LMHeadModel)

    assert type(concrete.original_model) is GPT2LMHeadModel
    assert concrete.original_model.config._attn_implementation == "eager"
    assert not concrete.original_model.training
    expected = auto.original_model.state_dict()
    for name, tensor in concrete.original_model.state_dict().items():
        torch.testing.assert_close(tensor, expected[name], rtol=0, atol=1e-6)


def test_concrete_model_class_builds_in_the_requested_dtype():
    # XGLM computes its sinusoidal position table at init, so a cast afterwards misses it.
    bridge = _boot(
        "facebook/xglm-564M",
        hf_config_overrides={"num_layers": 1, "d_model": 16, "ffn_dim": 32},
        dtype=torch.float16,
        device="cpu",
        model_class=XGLMForCausalLM,
    )

    assert bridge.original_model.model.embed_positions.weights.dtype == torch.float16
    with torch.no_grad():
        logits = bridge(torch.tensor([[2, 5, 9, 17]]))
    assert logits.dtype == torch.float16
