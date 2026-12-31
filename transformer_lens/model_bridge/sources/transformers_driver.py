"""HuggingFace transformers Driver."""
from __future__ import annotations

import warnings
from difflib import get_close_matches
from functools import cached_property
from inspect import Parameter, signature
from typing import Any, Iterator, Mapping

import torch
from torch import nn
from transformers.utils.generic import TransformersKwargs

from transformer_lens.model_bridge.driver_protocol import (
    ForwardResult,
    Intervention,
    TensorLike,
)
from transformer_lens.model_bridge.sources._driver_base import DriverBase

# Names the bridge adds itself, whether or not the wrapped model reads them.
_BRIDGE_KWARGS = frozenset(
    {
        "attention_mask",
        "cache_position",
        "labels",
        "past_key_values",
        "position_ids",
        "shortformer_pos_embed",
        "token_type_ids",
        "use_cache",
    }
)


class TransformersDriver(DriverBase):
    """Wraps an HF ``nn.Module``. PyTorch hooks fire via module replacement during the
    real forward; this driver just runs the engine and threads the native output back."""

    _supported_features = frozenset(
        {"gradients", "parameters", "state_dict", "weight_access", "intervention_callbacks"}
    )

    def __init__(self, model: nn.Module, adapter: Any, tokenizer: Any) -> None:
        super().__init__(adapter.cfg, tokenizer)
        self._model = model
        self._adapter = adapter

    @cached_property
    def _uses_cache_keyword(self) -> bool:
        try:
            params = signature(self._model.forward).parameters
        except (TypeError, ValueError):
            return False
        cache = params.get("cache")
        return (
            cache is not None
            and cache.kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
            and "past_key_values" not in params
        )

    @cached_property
    def _known_kwargs(self) -> frozenset[str]:
        """Every name some forward in the wrapped model declares, plus HF's shared kwargs."""
        # HF's decorators consume return_dict before any forward sees it.
        known = {"return_dict", *TransformersKwargs.__annotations__}
        for module in self._model.modules():
            try:
                known.update(signature(module.forward).parameters)
            except (TypeError, ValueError):
                continue
        return frozenset(known)

    def _warn_unknown_kwargs(self, kwargs: Mapping[str, Any]) -> None:
        """HF forwards that take ``**kwargs`` drop a misspelled name without an error."""
        for name in kwargs:
            if name in _BRIDGE_KWARGS or name in self._known_kwargs:
                continue
            close = get_close_matches(name, self._known_kwargs, n=1, cutoff=0.8)
            hint = f" Did you mean {close[0]!r}?" if close else ""
            warnings.warn(
                f"{type(self._model).__name__} does not declare the keyword argument "
                f"{name!r}, so it probably has no effect.{hint}",
                stacklevel=2,
            )

    def forward(
        self,
        input_ids: TensorLike | None = None,
        *,
        capture: tuple[str, ...] = (),
        intervene: Mapping[str, Intervention] | None = None,
        max_new_tokens: int = 1,
        return_logits: bool = True,
        **kwargs: Any,
    ) -> ForwardResult:
        # Module-replacement dialect: these args are served by the bridge's
        # HookPoints, not here — silently ignoring them would be a lie.
        if capture:
            raise NotImplementedError(
                "TransformersDriver.forward does not serve capture=: on the HF "
                "backend activations are captured through the bridge's HookPoint "
                "system — use run_with_cache()/run_with_hooks() on the bridge."
            )
        if intervene is not None:
            raise NotImplementedError(
                "TransformersDriver.forward does not serve intervene=: on the HF "
                "backend interventions are torch hooks — use run_with_hooks() on "
                "the bridge."
            )
        if max_new_tokens != 1:
            raise NotImplementedError(
                "TransformersDriver.forward does not generate; use "
                "bridge.generate() for multi-token decoding."
            )
        # Recent HF models renamed the argument; the bridge's public name stays unchanged.
        if "past_key_values" in kwargs and self._uses_cache_keyword:
            kwargs.setdefault("cache", kwargs.pop("past_key_values"))
        self._warn_unknown_kwargs(kwargs)
        if input_ids is not None:
            raw = self._model(input_ids, **kwargs)
        else:
            raw = self._model(**kwargs)

        logits = None
        if return_logits:
            if hasattr(raw, "logits"):
                logits = raw.logits
            elif isinstance(raw, tuple) and len(raw) > 0:
                # HF tuple outputs prepend loss when labels are supplied.
                logits = raw[1] if kwargs.get("labels") is not None and len(raw) > 1 else raw[0]
            elif hasattr(raw, "last_hidden_state"):
                # Bare encoder models (ViTModel, DeiTModel, BertModel, etc. without
                # a task head) return e.g. BaseModelOutput/BaseModelOutputWithPooling,
                # which has neither `.logits` nor tuple semantics. Fall back to
                # `last_hidden_state` so return_type="logits" still yields a plain
                # tensor rather than silently handing back the raw HF output object.
                logits = raw.last_hidden_state
            else:
                logits = raw

        return ForwardResult(logits=logits, raw_output=raw)

    def parameters(self) -> Iterator[torch.Tensor]:
        return self._model.parameters()

    def named_parameters(
        self,
        prefix: str = "",
        recurse: bool = True,
        remove_duplicate: bool = True,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        return self._model.named_parameters(prefix, recurse, remove_duplicate)

    @property
    def underlying_model(self) -> nn.Module:
        """Escape hatch for code that needs the raw HF module. Driver-specific."""
        return self._model

    def set_underlying_model(self, value: nn.Module) -> None:
        """Used by weight-processing paths that move the model to a different
        device. Non-torch drivers don't implement this."""
        self._model = value
        self.__dict__.pop("_uses_cache_keyword", None)
