"""TransformersDriver renames `past_key_values` only when the model takes the cache by another name."""

from types import SimpleNamespace

import torch
from torch import nn

from tests.unit.model_bridge.supported_architectures.helpers import make_bridge_cfg
from transformer_lens.model_bridge.sources.transformers_driver import TransformersDriver


def _forward_past_key_values(model: nn.Module):
    driver = TransformersDriver(model, SimpleNamespace(cfg=make_bridge_cfg("Mock")), tokenizer=None)
    cache = torch.ones(1, 4)
    assert driver.forward(torch.ones(1, 2), past_key_values=cache).logits is cache


def test_model_declaring_both_names_keeps_past_key_values():
    class BothNamesModel(nn.Module):
        def forward(self, input_ids, cache=None, past_key_values=None):
            return past_key_values

    _forward_past_key_values(BothNamesModel())


def test_model_declaring_only_cache_params_gets_it():
    class CacheParamsModel(nn.Module):
        def forward(self, input_ids, cache_params=None, **kwargs):
            return cache_params

    _forward_past_key_values(CacheParamsModel())


def test_positional_only_cache_keeps_past_key_values():
    class PositionalCacheModel(nn.Module):
        def forward(self, input_ids, cache=None, /, **kwargs):
            return kwargs.get("past_key_values")

    _forward_past_key_values(PositionalCacheModel())


def test_uninspectable_forward_keeps_past_key_values():
    class UninspectableForward:
        # A non-Signature __signature__ makes inspect.signature raise.
        __signature__ = "not a signature"

        def __call__(self, input_ids, **kwargs):
            return kwargs.get("past_key_values")

    model = nn.Module()
    model.forward = UninspectableForward()
    _forward_past_key_values(model)
