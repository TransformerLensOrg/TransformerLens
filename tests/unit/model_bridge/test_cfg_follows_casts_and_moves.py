"""``cfg.dtype`` and ``cfg.device`` follow the parameters through every cast and move."""

import re

import pytest
import torch
from torch import nn
from transformers import GPT2Config, GPT2LMHeadModel

from transformer_lens.model_bridge import TransformerBridge
from transformer_lens.model_bridge.sources import build_bridge_from_module


def _bridge(dtype=None):
    config = GPT2Config(vocab_size=32, n_positions=16, n_embd=16, n_layer=1, n_head=4)
    return build_bridge_from_module(
        GPT2LMHeadModel(config), "GPT2LMHeadModel", hf_config=config, dtype=dtype
    )


def _parent(bridge):
    parent = nn.Module()
    parent.add_module("bridge", bridge)
    return parent


def _dtypes(bridge):
    return {p.dtype for p in bridge.original_model.parameters() if p.is_floating_point()}


def _devices(bridge):
    return {p.device.type for p in bridge.original_model.parameters()}


# name: (dtype the bridge starts in, the cast, dtype it leaves the parameters in)
CASTS = {
    "half": (None, lambda bridge: bridge.half(), torch.float16),
    "bfloat16": (None, lambda bridge: bridge.bfloat16(), torch.bfloat16),
    "double": (None, lambda bridge: bridge.double(), torch.float64),
    "float": (torch.float64, lambda bridge: bridge.float(), torch.float32),
    "type": (None, lambda bridge: bridge.type(torch.float64), torch.float64),
    "to-tensor": (
        None,
        lambda bridge: bridge.to(torch.zeros(1, dtype=torch.float64)),
        torch.float64,
    ),
    "parent-to": (None, lambda bridge: _parent(bridge).to(torch.float16), torch.float16),
    "parent-half": (None, lambda bridge: _parent(bridge).half(), torch.float16),
}

# meta is the one target besides cpu that every machine can move to.
MOVES = {
    "to-tensor": lambda bridge: bridge.to(torch.empty(0, device="meta")),
    "to_empty": lambda bridge: bridge.to_empty(device="meta"),
    "parent-to": lambda bridge: _parent(bridge).to("meta"),
}


@pytest.mark.parametrize("start, cast, expected", CASTS.values(), ids=CASTS.keys())
def test_cfg_dtype_follows_a_cast(start, cast, expected):
    bridge = _bridge(start)

    cast(bridge)

    assert _dtypes(bridge) == {expected}
    assert bridge.cfg.dtype == expected


@pytest.mark.parametrize("move", MOVES.values(), ids=MOVES.keys())
def test_cfg_device_follows_a_move(move):
    bridge = _bridge()

    move(bridge)

    assert _devices(bridge) == {"meta"}
    assert bridge.cfg.device == "meta"


def test_cast_torch_refuses_leaves_cfg_dtype_on_the_parameters():
    bridge = _bridge()

    with pytest.raises(TypeError, match="floating point"):
        bridge.to(torch.int64, print_details=False)

    assert _dtypes(bridge) == {torch.float32}
    assert bridge.cfg.dtype == torch.float32


def test_move_torch_refuses_leaves_cfg_device_on_the_parameters():
    bridge = _bridge().to("meta", print_details=False)

    with pytest.raises(NotImplementedError, match="meta tensor"):
        bridge.to("cpu", print_details=False)

    assert _devices(bridge) == {"meta"}
    assert bridge.cfg.device == "meta"


def test_device_torch_cannot_parse_does_not_stay_in_cfg():
    bridge = _bridge()

    with pytest.raises(RuntimeError, match="device string"):
        bridge.to("gpuu", print_details=False)

    assert bridge.cfg.device == "cpu"
    # A name left in cfg would make every later cast fail while reading it back.
    assert bridge.half().cfg.dtype == torch.float16


def test_shorthand_still_returns_the_bridge():
    bridge = _bridge()

    assert bridge.half() is bridge


def test_bridge_without_a_wrapped_model_can_still_be_cast():
    # Non-torch drivers and scaffolds built without __init__ have no module to read back.
    bridge = TransformerBridge.__new__(TransformerBridge)
    nn.Module.__init__(bridge)
    bridge.add_module("layer", nn.Linear(2, 2))

    bridge.half()

    assert bridge.layer.weight.dtype == torch.float16


def test_to_empty_without_recursion_moves_nothing():
    # The bridge registers no parameters of its own, so there is nothing at its top level.
    bridge = _bridge()

    bridge.to_empty(device="meta", recurse=False)

    assert _devices(bridge) == {"cpu"}
    assert bridge.cfg.device == "cpu"


@pytest.mark.parametrize("backend", ["cuda", "xpu", "ipu", "mtia"])
@pytest.mark.parametrize(
    "device, target",
    [
        (None, "'{backend}'"),
        (1, "'{backend}:1'"),
        ("torch.device", "device(type='{backend}', index=2)"),
    ],
    ids=["default", "index", "torch.device"],
)
def test_backend_shorthand_is_refused_like_to_on_a_dispatched_model(backend, device, target):
    # The refusal quotes the target, which shows how the shorthand read its argument.
    bridge = _bridge()
    bridge.cfg.n_devices = 2
    if device == "torch.device":
        device = torch.device(backend, 2)
    refusal = re.escape(f"to({target.format(backend=backend)}) ignored")

    with pytest.warns(UserWarning, match=refusal):
        getattr(bridge, backend)(device)

    assert _devices(bridge) == {"cpu"}
    assert bridge.cfg.device == "cpu"
