"""``sync_cfg_to_parameters`` rewrites ``cfg`` only where it no longer describes the model."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from transformer_lens.utilities.multi_gpu import sync_cfg_to_parameters


def _model_on(device):
    """A stand-in whose one parameter reports ``device``, which no test machine need have."""
    parameter = SimpleNamespace(
        device=torch.device(device), dtype=torch.float32, is_floating_point=lambda: True
    )
    return SimpleNamespace(parameters=lambda: iter([parameter]))


class _Dispatched(nn.Module):
    """First parameter on one device, input embedding on another, as under a vision tower."""

    def __init__(self):
        super().__init__()
        self.tower = nn.Linear(2, 2).to("meta")
        self.embed = nn.Embedding(4, 2)
        self.hf_device_map = {"tower": "meta", "embed": "cpu"}

    def get_input_embeddings(self):
        return self.embed


@pytest.mark.parametrize(
    "recorded, actual, expected",
    [
        ("cuda", "cuda:0", "cuda"),
        ("cuda", "cuda:1", "cuda:1"),
        ("cuda:1", "cuda:1", "cuda:1"),
        ("cpu", "cuda:0", "cuda:0"),
        (None, "cpu", "cpu"),
    ],
)
def test_cfg_device_keeps_its_spelling_unless_it_names_another_device(recorded, actual, expected):
    cfg = SimpleNamespace(device=recorded, dtype=torch.float32)

    sync_cfg_to_parameters(cfg, _model_on(actual))

    assert cfg.device == expected


def test_cfg_device_follows_a_dispatched_models_input_embedding():
    cfg = SimpleNamespace(device="meta", dtype=torch.float32)

    sync_cfg_to_parameters(cfg, _Dispatched())

    assert cfg.device == "cpu"


def test_model_without_parameters_leaves_cfg_alone():
    cfg = SimpleNamespace(device="cuda", dtype=torch.float16)

    sync_cfg_to_parameters(cfg, nn.Module())

    assert (cfg.device, cfg.dtype) == ("cuda", torch.float16)
