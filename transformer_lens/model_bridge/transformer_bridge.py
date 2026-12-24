"""Bridge module for connecting different model architectures.

This module provides the bridge components that wrap remote model components and provide
a consistent interface for accessing their weights and performing operations.
"""

import inspect
import logging
import re
import warnings
from collections.abc import Generator
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)

import einops
import numpy as np
import torch
import tqdm
from torch import nn
from torch.nn import functional as F
from torch.utils.hooks import RemovableHandle
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from transformer_lens import utilities as utils
from transformer_lens.ActivationCache import ActivationCache
from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.FactoredMatrix import FactoredMatrix
from transformer_lens.hook_points import HookIntrospectionMixin, HookPoint
from transformer_lens.model_bridge.architecture_adapter import ArchitectureAdapter
from transformer_lens.model_bridge.bridge_core import (
    _BLOCK_LIST_ATTRS,
    _SELF_ATTENTION_NAMES,
    BridgeCore,
    _validate_execution_kwargs,
)
from transformer_lens.model_bridge.component_setup import (
    refresh_container_state_owners,
    set_original_components,
)
from transformer_lens.model_bridge.composition_scores import CompositionScores
from transformer_lens.model_bridge.driver_protocol import (
    TensorLike,
    to_torch,
    validate_driver,
)
from transformer_lens.model_bridge.exceptions import StopAtLayerException
from transformer_lens.model_bridge.generalized_components.base import (
    GeneralizedComponent,
)
from transformer_lens.model_bridge.generalized_components.block import (
    _BLOCK_INTERNAL_MODULES,
    VARIANT_SUBMODULE_NAMES,
    BlockBridge,
)
from transformer_lens.model_bridge.generalized_components.mlp import (
    weight_layout_in_out,
)
from transformer_lens.model_bridge.generalized_components.moe import (
    fold_scale_into_moe_block,
    has_batched_experts,
)
from transformer_lens.model_bridge.get_params_util import get_bridge_params
from transformer_lens.utilities.activation_functions import softcap_enabled
from transformer_lens.utilities.devices import move_to_and_update_config
from transformer_lens.utilities.multi_gpu import sync_cfg_to_parameters
from transformer_lens.utilities.position_ids import accepts_mask_derived_position_ids
from transformer_lens.utilities.quantization import require_readable_weight

if TYPE_CHECKING:
    pass

_BLOCK_PATTERN = re.compile("blocks\\.(\\d+)")


def _resolve_attr_path(obj: nn.Module, attr_path: str) -> Optional[torch.Tensor]:
    """Walk a dot-separated attribute path and return the final tensor (None if bias-free)."""
    result = obj
    for attr in attr_path.split("."):
        result = getattr(result, attr)
    return cast(torch.Tensor, result)


def _storage_group_keys(state_dict: dict[str, torch.Tensor]) -> set[str]:
    """Keys whose current tensor shares underlying storage with another key's.

    Covers every direction of the desync #1637 reported: a partial view onto
    a combined weight (e.g. a split QKV/gate-up component's ``torch.tensor_split``
    view into ``c_attn``/``gate_up_proj``), the combined weight itself (writing
    it directly would silently orphan the views that share its storage), and a
    same-size tied pair (e.g. tied embed/unembed weights, #1725) -- none of
    which reliably show up via ``Tensor._base``, since wrapping in
    ``nn.Parameter`` doesn't preserve that tracking here.

    Meta tensors are excluded from the comparison: every meta tensor reports
    ``untyped_storage().data_ptr() == 0`` (it has no real backing memory), so
    comparing meta tensors by data pointer would spuriously group every
    unrelated offloaded parameter in the model together. A key whose current
    target is meta falls through to ordinary ``assign=True`` handling instead
    (the standard way to materialize a meta tensor from a real one).
    """
    by_storage: dict[int, list[str]] = {}
    for key, tensor in state_dict.items():
        if tensor.is_meta:
            continue
        by_storage.setdefault(tensor.untyped_storage().data_ptr(), []).append(key)
    return {key for keys in by_storage.values() if len(keys) > 1 for key in keys}


def _storage_span(tensor: torch.Tensor) -> tuple[int, int, int]:
    """Storage identity plus the first and one-past-last byte ``tensor`` reads from it.

    Keyed on the storage object, not its data pointer, which is 0 for every meta tensor.
    """
    start = int(tensor.storage_offset())
    last = start + sum(
        (int(size) - 1) * int(step) for size, step in zip(tensor.shape, tensor.stride())
    )
    return (
        tensor.untyped_storage()._cdata,
        start * tensor.element_size(),
        (last + 1) * tensor.element_size(),
    )


def _stop_on_block_exit(module: nn.Module, args: Any, output: Any) -> None:
    """Module forward hook ending the run with the residual a block just returned."""
    raise StopAtLayerException(output[0] if isinstance(output, (tuple, list)) else output)


def _extend_prompt_attention_mask(prompt_mask: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """Extend a prompt mask over ``tokens``' generated tail; shared by the loop and cache replay."""
    n_generated = tokens.shape[1] - prompt_mask.shape[1]
    return torch.cat(
        [
            prompt_mask.to(tokens.device),
            torch.ones(
                (tokens.shape[0], n_generated), dtype=prompt_mask.dtype, device=tokens.device
            ),
        ],
        dim=1,
    )


def _match_mask_to_input(mask: torch.Tensor, input: torch.Tensor) -> torch.Tensor:
    """Broadcast a single-row ``[1, T]`` mask over ``input``'s batch; reject any other mismatch."""
    batch, seq_len = input.shape[0], input.shape[1]
    # A mask may be longer than the input: it also spans any cached prefix.
    if mask.shape[0] not in (1, batch) or mask.shape[1] < seq_len:
        raise ValueError(
            f"attention_mask of shape {tuple(mask.shape)} does not fit input of shape "
            f"{tuple(input.shape)}: it needs one row per input row (or a single row "
            "shared by all) and a column for every input position."
        )
    return mask.expand(batch, -1)


def _output_cache(
    output: Any, fields: tuple[str, ...] = ("cache", "past_key_values", "cache_params")
) -> Any:
    """First non-None cache field; transformers >= 5.24 names it ``cache``, SSMs ``cache_params``."""
    for field in fields:
        cache = getattr(output, field, None)
        if cache is not None:
            return cache
    return None


def _extend_prompt_position_ids(
    positions: torch.Tensor, tokens: torch.Tensor, prompt_mask: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Keep prompt coordinates and advance from each row's last attended position."""
    n_generated = tokens.shape[1] - positions.shape[1]
    offsets = torch.arange(1, n_generated + 1, dtype=positions.dtype, device=tokens.device)
    positions = positions.to(tokens.device)
    start = positions[:, -1:]
    if prompt_mask is not None:
        # Trailing pad columns may hold any position; generation follows the last attended one.
        positions = positions.expand(tokens.shape[0], -1)
        columns = torch.arange(prompt_mask.shape[1], device=tokens.device)
        last = columns.masked_fill(prompt_mask.to(tokens.device) == 0, 0).amax(dim=-1, keepdim=True)
        start = positions.gather(1, last)
    return torch.cat([positions, start + offsets], dim=-1)


def _extend_prompt_token_type_ids(
    token_type_ids: torch.Tensor, tokens: torch.Tensor
) -> torch.Tensor:
    """Repeat each row's last segment id over ``tokens``' generated tail, as HF's generate does."""
    n_generated = tokens.shape[1] - token_type_ids.shape[1]
    token_type_ids = token_type_ids.to(tokens.device)
    return torch.cat([token_type_ids, token_type_ids[:, -1:].repeat(1, n_generated)], dim=-1)


class TransformerBridge(BridgeCore, HookIntrospectionMixin, nn.Module):
    """Torch-backed bridge: HF, vLLM-via-torch, anything that wraps an ``nn.Module``.

    Provides a standardized interface to access components of a transformer
    model, regardless of the underlying architecture. It uses an architecture adapter
    to map between the TransformerLens and HuggingFace model structures.

    Stateless reparametrization is unsupported
    ------------------------------------------

    ``torch.func.functional_call`` (and ``torch.nn.utils.stateless``) fails to
    restore parameters through this tree: each replaced component is registered
    both inside the wrapped HF model and as a bridge submodule, and torch's
    tied-weight handling double-swaps the shared slot, leaving the override
    installed. For temporary weight edits use
    :func:`transformer_lens.utilities.temporarily_swap_parameter`.

    Tokenization notes
    ------------------

    :meth:`to_tokens`, :meth:`to_str_tokens`, :meth:`get_token_position`,
    :meth:`forward` (string input), and :meth:`generate` accept ``prepend_bos``
    to control BOS prepending. Resolution: explicit arg →
    ``cfg.default_prepend_bos`` (defaults ``True``, even for non-BOS-trained
    models — attention heads tend to use position 0 as a resting state).
    **Pass ``prepend_bos=False`` when tokenizing a fragment of a larger
    prompt** — off-by-one position errors usually trace back here.

    Reconciliation with ``cfg.tokenizer_prepends_bos`` (tokenizers that add
    BOS automatically) is handled internally — pass the value you want;
    the bridge adds or strips manually as needed. When
    ``cfg.tokenizer_appends_eos=True`` (OLMo, Apertus, etc.),
    :meth:`to_tokens` also strips trailing EOS tokens so the model receives
    a continuation rather than a terminated sequence; this path is
    bridge-specific.

    BPE/SentencePiece tokenizers treat ``"hello"``, ``" hello"``, and
    ``"Hello"`` as distinct tokens. Concatenated prompts may not tokenize
    as the sum of parts — inspect with :meth:`to_str_tokens` when in doubt.
    """

    # hook_aliases inherited from BridgeCore

    def __init__(
        self,
        model: nn.Module,
        adapter: ArchitectureAdapter,
        tokenizer: Any,
        *,
        driver: Any = None,
    ):
        """Initialize the bridge.

        Args:
            model: The model to bridge (must be a PyTorch nn.Module or PreTrainedModel)
            adapter: The architecture adapter to use
            tokenizer: The tokenizer to use (required)
            driver: Optional pre-built :class:`Driver`. Sources that construct
                exotic drivers (vLLM, Inspect) pass them here. When ``None``,
                a :class:`TransformersDriver` is built from the supplied
                ``model``/``adapter``/``tokenizer`` — kept for backward
                compatibility with direct ``TransformerBridge(...)`` callers.
        """
        nn.Module.__init__(self)
        self._n_params_total = sum(parameter.numel() for parameter in model.parameters())
        self.__dict__["original_model"] = model
        # Production sources construct their Driver and pass it via ``driver=``.
        # The fallback covers tests / direct callers with a hand-rolled triple.
        if driver is None:
            from transformer_lens.model_bridge.sources.transformers_driver import (
                TransformersDriver,
            )

            driver = TransformersDriver(model, adapter, tokenizer)
        BridgeCore.__init__(self, adapter, tokenizer, driver)
        # real_components maps TL keys to (remote_path, actual_instance) tuples;
        # for list components, actual_instance is a list of instances.
        self.real_components: Dict[str, tuple] = {}
        if not hasattr(self.cfg, "device") or self.cfg.device is None:
            try:
                self.cfg.device = str(next(self.original_model.parameters()).device)
            except StopIteration:
                self.cfg.device = "cpu"
        set_original_components(self, self.adapter, self.__dict__["original_model"])
        self._initialize_hook_registry()
        self._register_aliases()
        self._register_all_aliases_recursive()
        # Re-scan after alias registration so alias names (hook_resid_pre, …)
        # join the registry alongside their canonical targets. Shared HookPoint
        # instances, so no double-firing.
        self._scan_existing_hooks(self, "")
        self._setup_hook_compatibility()
        # Backfill supported_hook_points = registry − non_fireable. Whitelist-
        # semantic drivers (Inspect) declared their own non-empty set and skip.
        if not self._driver.supported_hook_points:
            self._driver.supported_hook_points = (
                frozenset(self._hook_registry) - self._driver.non_fireable_hook_points
            )
        # Fail fast on a misshapen driver here, not at first capture.
        validate_driver(self._driver, after_bridge_construction=True)
        self.processor = None
        # Bridge wrappers are inserted into the HF module tree after
        # from_pretrained's eval(), and nn.Module defaults to training=True —
        # without re-syncing, reconstruction paths apply dropout at inference.
        # train() recurses, so this stamps the wrappers with the model's mode.
        model.train(model.training)
        self.train(model.training)
        self.cfg._bind_bridge(self)

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore runtime config routing after deepcopy or deserialization."""
        super().__setstate__(state)
        self.cfg._bind_bridge(self)

    # Source packages attach these entry points at runtime. Declaring their
    # signatures only while type checking keeps the bridge -> sources import
    # direction intact while exposing the public API to typed callers.
    if TYPE_CHECKING:

        @staticmethod
        def boot_transformers(
            model_name: str,
            hf_config_overrides: Optional[dict] = None,
            device: Optional[Union[str, torch.device]] = None,
            dtype: Optional[torch.dtype] = None,
            tokenizer: Optional[PreTrainedTokenizerBase] = None,
            load_weights: bool = True,
            trust_remote_code: bool = False,
            model_class: Optional[Any] = None,
            hf_model: Optional[Any] = None,
            n_ctx: Optional[int] = None,
            revision: Optional[str] = None,
            code_revision: Optional[str] = None,
            checkpoint_index: Optional[int] = None,
            checkpoint_value: Optional[int] = None,
            device_map: Optional[Union[str, dict[str, Union[str, int]]]] = None,
            n_devices: Optional[int] = None,
            max_memory: Optional[dict[Union[str, int], Union[str, int]]] = None,
            offload_folder: Optional[str] = None,
        ) -> "TransformerBridge":
            ...

        @staticmethod
        def boot_native(
            config: Union[TransformerBridgeConfig, dict[str, Any]],
            tokenizer: Optional[Any] = None,
            device: Optional[Union[str, torch.device]] = None,
            dtype: Optional[torch.dtype] = None,
            model_name: str = "native",
        ) -> "TransformerBridge":
            ...

        @staticmethod
        def boot_tl_legacy(
            model_name: str,
            checkpoint_index: Optional[int] = None,
            checkpoint_value: Optional[int] = None,
            device: Optional[Union[str, torch.device]] = None,
            dtype: torch.dtype = torch.float32,
            tokenizer: Optional[Any] = None,
        ) -> "TransformerBridge":
            ...

        @staticmethod
        def list_supported_models(
            architecture: Optional[str] = None,
            verified_only: bool = False,
        ) -> list[str]:
            """List all models supported by TransformerLens."""
            ...

        @staticmethod
        def check_model_support(model_id: str) -> dict:
            """Detailed support info for a model: ``is_supported``, ``architecture_id``, ``verified``, ``suggestion``."""
            ...

    @property
    def original_model(self) -> nn.Module:
        """The wrapped ``nn.Module``. Raises :class:`AttributeError` for
        non-torch drivers (vLLM, Inspect) that don't expose a local module."""
        driver = getattr(self, "_driver", None)
        if driver is None:
            # Bridges assembled without __init__ (object.__new__ scaffolds) keep the
            # module in the __dict__ mirror the setter maintains.
            model = self.__dict__.get("original_model")
            if model is None:
                raise AttributeError(f"'{type(self).__name__}' has no driver and no original_model")
            return model
        underlying = getattr(driver, "underlying_model", None)
        if underlying is None:
            raise AttributeError(
                f"{type(driver).__name__} does not expose an nn.Module — "
                "non-torch drivers (vLLM, Inspect) operate without a local module."
            )
        return underlying

    @original_model.setter
    def original_model(self, value: nn.Module) -> None:
        """Used by weight-processing paths that move the model across devices."""
        self.__dict__["original_model"] = value
        # Sync via the driver's public API; non-torch drivers don't implement it.
        setter = getattr(getattr(self, "_driver", None), "set_underlying_model", None)
        if callable(setter):
            setter(value)

    def init_weights(self) -> None:
        """Reinitialize a TL-native model in place using the bridge config."""
        from transformer_lens.model_bridge.sources.native.init import (
            initialize_native_model,
        )
        from transformer_lens.model_bridge.sources.native.model import NativeModel

        model = self.original_model
        if not isinstance(model, NativeModel):
            raise RuntimeError(
                "TransformerBridge.init_weights() is only supported for TL-native "
                "bridges created with TransformerBridge.boot_native(...); this bridge "
                f"wraps {type(model).__name__}."
            )
        initialize_native_model(model, self.cfg)

    def _set_processed_weight_attributes(self) -> None:
        """Create 3D processed weight attributes for attention components.

        For each attention component, if it has 2D weights (q.weight, k.weight, v.weight),
        reshape them to 3D format [n_heads, d_model, d_head] and set as:
        - _processed_W_Q
        - _processed_W_K
        - _processed_W_V
        - _processed_b_Q
        - _processed_b_K
        - _processed_b_V

        This allows property aliases (W_Q, W_K, W_V) to return 3D format for
        HookedTransformer compatibility while keeping 2D format for calculations.
        """

        n_heads = self.cfg.n_heads
        d_head = self.cfg.d_head
        d_model = self.cfg.d_model
        blocks_iter = []
        for bl_name in _BLOCK_LIST_ATTRS:
            if hasattr(self, bl_name):
                blocks_iter.append(getattr(self, bl_name))
        if not blocks_iter:
            return
        for block in [b for bl in blocks_iter for b in bl]:
            if "attn" not in block._modules:
                continue
            attn = block.attn
            if not (hasattr(attn, "q") and hasattr(attn.q, "weight")):
                continue
            try:
                w_q_2d = attn.q.weight.data
                w_k_2d = attn.k.weight.data
                w_v_2d = attn.v.weight.data
                attn._processed_W_Q = einops.rearrange(
                    w_q_2d, "m (i h) -> i m h", i=n_heads, h=d_head
                )
                attn._processed_W_K = einops.rearrange(
                    w_k_2d, "m (i h) -> i m h", i=n_heads, h=d_head
                )
                attn._processed_W_V = einops.rearrange(
                    w_v_2d, "m (i h) -> i m h", i=n_heads, h=d_head
                )
                if hasattr(attn.q, "bias") and attn.q.bias is not None:
                    b_q_2d = attn.q.bias.data
                    b_k_2d = attn.k.bias.data
                    b_v_2d = attn.v.bias.data
                    attn._processed_b_Q = einops.rearrange(
                        b_q_2d, "(i h) -> i h", i=n_heads, h=d_head
                    )
                    attn._processed_b_K = einops.rearrange(
                        b_k_2d, "(i h) -> i h", i=n_heads, h=d_head
                    )
                    attn._processed_b_V = einops.rearrange(
                        b_v_2d, "(i h) -> i h", i=n_heads, h=d_head
                    )
                if hasattr(attn, "o") and hasattr(attn.o, "weight"):
                    w_o_2d = attn.o.weight.data
                    w_o_transposed = w_o_2d.T
                    attn._processed_W_O = einops.rearrange(
                        w_o_transposed, "m (i h) -> i h m", i=n_heads, h=d_head
                    )
                    if hasattr(attn.o, "bias") and attn.o.bias is not None:
                        attn._processed_b_O = attn.o.bias.data
            except Exception:
                pass

    def _register_all_aliases_recursive(self) -> None:
        """Recursively register aliases on all bridge components.

        This walks through all components and calls _register_aliases() on each one.
        Used after weight processing to ensure aliases point to processed weights.
        """
        if hasattr(self, "_register_aliases"):
            self._register_aliases()
        for module in self.modules():
            if module is not self and hasattr(module, "_register_aliases"):
                getattr(module, "_register_aliases")()

    def __setattr__(self, name: str, value: Any) -> None:
        """Override setattr to track HookPoint objects dynamically."""
        # nn.Module.__setattr__ claims Module values before any data descriptor runs, so the
        # original_model property setter would never fire. object.__setattr__ invokes it:
        # a registered copy aliases every HF weight into state_dict and makes .to() move twice.
        if name == "original_model":
            object.__setattr__(self, name, value)
            return
        super().__setattr__(name, value)
        if isinstance(value, HookPoint):
            value.name = name
            self._hook_registry[name] = value
        elif hasattr(value, "get_hooks") and callable(getattr(value, "get_hooks")):
            component_hooks = value.get_hooks()
            for hook_name, hook in component_hooks.items():
                full_name = f"{name}.{hook_name}"
                hook.name = full_name
                self._hook_registry[full_name] = hook

    def _scan_existing_hooks(self, module: nn.Module, prefix: str = "") -> None:
        """Scan existing modules for hooks and add them to registry."""
        visited = set()
        # Protect canonical HookPoint names from alias overwrites. Seeded with
        # already-registered hooks so the post-alias-registration re-scan adds
        # alias registry entries without renaming shared HookPoint instances
        # (dir() sorts alphabetically, so block-level alias attributes like
        # hook_mlp_out are visited before the mlp child they point into).
        named_hook_ids: set = {id(hp) for hp in self._hook_registry.values() if hp.name is not None}

        def scan_module(mod: nn.Module, path: str = "") -> None:
            obj_id = id(mod)
            if obj_id in visited:
                return
            visited.add(obj_id)
            if hasattr(mod, "get_hooks") and callable(getattr(mod, "get_hooks")):
                component_hooks = mod.get_hooks()  # type: ignore[operator]
                if isinstance(component_hooks, dict):
                    hooks_dict = cast(Dict[str, HookPoint], component_hooks)
                    for hook_name, hook in hooks_dict.items():
                        full_name = f"{path}.{hook_name}" if path else hook_name
                        hook_id = id(hook)
                        if hook_id not in named_hook_ids:
                            hook.name = full_name
                            named_hook_ids.add(hook_id)
                        self._hook_registry[full_name] = hook
            for attr_name in dir(mod):
                if attr_name.startswith("_"):
                    continue
                if attr_name == "original_component" or attr_name == "original_model":
                    continue
                if attr_name in [
                    "OV",
                    "QK",
                    "W_V",
                    "W_O",
                    "W_Q",
                    "W_K",
                    "W_in",
                    "W_gate",
                    "W_out",
                    "b_V",
                    "b_O",
                    "b_Q",
                    "b_K",
                    "b_in",
                    "b_out",
                ]:
                    continue
                try:
                    attr = getattr(mod, attr_name)
                except (AttributeError, NameError, RuntimeError, TypeError):
                    continue
                name = f"{path}.{attr_name}" if path else attr_name
                if isinstance(attr, HookPoint):
                    hook_id = id(attr)
                    if hook_id not in named_hook_ids:
                        attr.name = name
                        named_hook_ids.add(hook_id)
                    self._hook_registry[name] = attr
            for child_name, child_module in mod.named_children():
                if (
                    child_name == "original_component"
                    or child_name == "_original_component"
                    or child_name == "original_model"
                ):
                    continue
                child_path = f"{path}.{child_name}" if path else child_name
                scan_module(child_module, child_path)

        scan_module(module, prefix)

    @property
    def n_params_total(self) -> int:
        """Number of parameters in the wrapped model before bridge instrumentation.

        This follows PyTorch's parameter iteration semantics, counting tied
        parameters once. Bridge-created split views and synthetic zero tensors
        are excluded, so the result can differ from
        :attr:`HookedTransformer.n_params_total` and :meth:`tl_parameters`.

        Returns:
            int: Parameter count of the uninstrumented wrapped model.
        """
        return self._n_params_total

    def __getattr__(self, name: str) -> Any:
        """Provide a clear error message for missing attributes."""
        # Re-invoke original_model's property so its descriptive AttributeError
        # for non-torch drivers isn't shadowed by the __dict__ fallback below.
        if name == "original_model":
            prop = type(self).__dict__.get("original_model")
            if isinstance(prop, property) and prop.fget is not None:
                return prop.fget(self)
        if name in self.__dict__:  # type: ignore[arg-type]
            return self.__dict__[name]
        # Use __dict__ directly to avoid recursion
        if "_modules" in self.__dict__ and name in self.__dict__["_modules"]:  # type: ignore[arg-type]
            return self.__dict__["_modules"][name]
        adapter = self.__dict__.get("adapter")
        component_mapping = getattr(adapter, "component_mapping", None)
        if component_mapping is not None and name in component_mapping:
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
        if "original_model" in self.__dict__ and self.__dict__["original_model"] is not None:
            try:
                name_split = name.split(".")
                if len(name_split) > 1:
                    current = getattr(self.__dict__["original_model"], name_split[0])
                    for part in name_split[1:]:  # type: ignore[operator]
                        current = getattr(current, part)
                    return current
                else:
                    return getattr(self.__dict__["original_model"], name)
            except AttributeError:
                pass  # type: ignore[operator,assignment]
        # A class property whose fget raised AttributeError lands here with the
        # informative message discarded (CPython drops it before __getattr__).
        # Re-invoke the property so its own diagnostic (e.g. "bias-free
        # projection") surfaces instead of a generic missing-attribute error.
        descriptor = getattr(type(self), name, None)
        if isinstance(descriptor, property) and descriptor.fget is not None:
            descriptor.fget(self)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def __str__(self) -> str:
        """One-line-per-component summary of the bridge.

        Returns:
            A string describing the bridge's components.
        """
        lines = ["TransformerBridge:"]
        mapping = self.adapter.get_component_mapping()

        def _describe(component_mapping, indent):
            pad = "  " * indent
            for name, component in component_mapping.items():
                lines.append(f"{pad}{name}: {type(component).__name__}")
                submodules = getattr(component, "submodules", None)
                if submodules:
                    _describe(submodules, indent + 1)

        _describe(mapping, 1)
        return "\n".join(lines)

    def enable_compatibility_mode(
        self,
        disable_warnings: bool = False,
        no_processing: bool = False,
        fold_ln: bool = True,
        center_writing_weights: bool = True,
        center_unembed: bool = True,
        fold_value_biases: bool = True,
        refactor_factored_attn_matrices: bool = False,
    ) -> None:
        """Apply HookedTransformer-equivalent weight processing and legacy hook compatibility.

        Defaults match HookedTransformer's load-time processing (fold_ln + weight
        centering) — required for analyses that reason in HookedTransformer's
        post-processed coordinate system: logit lens, direct logit attribution,
        residual-stream norms. Also enables legacy hook/component name aliases.

        Hook semantic parity (issue #1317): ``hook_q_input``, ``hook_k_input``,
        ``hook_v_input``, ``hook_attn_in``, and ``hook_mlp_in`` fire on the
        pre-norm residual. Carve-outs: post-norm architectures (OLMo 2,
        BERT-style) read the post-attention residual instead, and MLA blocks
        (DeepSeek V2/V3/R1) do not expose the split-qkv aliases. ``hook_mlp_in``
        is gated on ``cfg.use_hook_mlp_in``; toggle it via
        :py:meth:`set_use_hook_mlp_in`.

        Args:
            disable_warnings: Whether to disable warnings about legacy components/hooks
            no_processing: Whether to disable ALL pre-processing steps of the model.
                If True, overrides fold_ln, center_writing_weights, and center_unembed to False.
            fold_ln: Whether to fold layer norm weights into the subsequent linear layers.
                Default: True. Ignored if no_processing=True.
            center_writing_weights: Whether to center the writing weights (W_out in attention and MLPs).
                Default: True. Ignored if no_processing=True.
            center_unembed: Whether to center the unembedding matrix.
                Default: True. Ignored if no_processing=True.
            fold_value_biases: Whether to fold value biases into output bias.
                Default: True. Ignored if no_processing=True.
            refactor_factored_attn_matrices: Whether to refactor factored attention matrices.
                Default: False. Ignored if no_processing=True.
        """
        from transformer_lens.utilities.bridge_components import (
            apply_fn_to_all_components,
        )

        if not getattr(self.adapter, "supports_compatibility_mode", True):
            raise RuntimeError(
                f"{type(self.adapter).__name__} does not support compatibility mode: "
                "its stored-processed-weights path is known to diverge from the "
                "reference model. Use the default bridge forward instead."
            )

        hf_device_map = getattr(self.original_model, "hf_device_map", None)
        if hf_device_map and not no_processing:
            offloaded = {k for k, v in hf_device_map.items() if str(v).lower() in ("cpu", "disk")}
            if offloaded:
                raise RuntimeError(
                    "enable_compatibility_mode() with weight processing "
                    "(fold_ln/center_writing_weights/center_unembed/fold_value_biases) is not "
                    "supported on a bridge with an offloaded device_map "
                    f"({sorted(offloaded)} are CPU/disk-offloaded). Weight processing reads and "
                    "rewrites parameters directly across many components at once, not through a "
                    "single component's own forward() call the way the default (non-compat-mode) "
                    "bridge forward does, so it isn't covered by GeneralizedComponent's per-call "
                    "materialization and hits raw meta tensors. Load without a CPU/disk device_map "
                    "for compatibility mode, or call enable_compatibility_mode(no_processing=True) "
                    "for the hook/component compatibility layer without the weight transforms."
                )

        if getattr(self.cfg, "is_audio_model", False) and not getattr(
            self.cfg, "is_audio_seq2seq", False
        ):
            # Audio encoders have no text embed/unembed for the legacy weight
            # processing to operate on; without this guard the processing path
            # dies later with an opaque KeyError ('embed.weight').
            raise NotImplementedError(
                "enable_compatibility_mode() is not supported for audio encoder models: "
                "the legacy weight processing (fold_ln/centering) assumes a text "
                "embed/unembed, which audio encoders do not have. Use the bridge's "
                "native hooks (run_with_cache / run_with_hooks) directly."
            )

        self.compatibility_mode = True

        def set_compatibility_mode(component: Any) -> None:
            """Set compatibility mode on a component."""
            component.compatibility_mode = True
            component.disable_warnings = disable_warnings

        apply_fn_to_all_components(self, set_compatibility_mode)
        self.clear_hook_registry()
        # Drop block capture-hook handles from any prior call so they don't accumulate.
        if hasattr(self, "blocks"):
            for block in self.blocks:
                if hasattr(block, "_teardown_capture_hooks"):
                    block._teardown_capture_hooks()
        try:
            if not no_processing:
                self.process_weights(
                    fold_ln=fold_ln,
                    center_writing_weights=center_writing_weights,
                    center_unembed=center_unembed,
                    fold_value_biases=fold_value_biases,
                    refactor_factored_attn_matrices=refactor_factored_attn_matrices,
                )
        finally:
            # Re-initialize hooks even on failure so bridge stays usable
            self._initialize_hook_registry()
            self._setup_hook_compatibility()
            self._register_all_aliases_recursive()
            for block in getattr(self, "blocks", []):
                if hasattr(block, "_maybe_wire_capture_hooks"):
                    block._maybe_wire_capture_hooks()

    def _setup_hook_compatibility(self) -> None:
        """Setup hook compatibility transformations to match HookedTransformer behavior.

        This method sets up hook conversions and wrappers that ensure Bridge hooks
        have the same shapes and behavior as HookedTransformer hooks. This includes:
        1. hook_z reshaping from [batch, seq, d_model] to [batch, seq, n_heads, d_head]
        2. Wrapping HF attention forward to inject position embeddings/attention masks
        3. Architecture-specific setup (e.g., rotary embedding references)

        This is called during __init__ and should always be run, regardless of whether
        compatibility mode or weight processing is enabled.

        Note: This method is idempotent - can be called multiple times safely.
        """
        if hasattr(self.adapter, "setup_hook_compatibility"):
            self.adapter.setup_hook_compatibility(self)
        elif hasattr(self.adapter, "setup_no_processing_hooks"):
            self.adapter.setup_no_processing_hooks(self)
        blocks_to_process = []
        for block_list_name in (
            "blocks",
            "encoder_blocks",
            "decoder_blocks",
            "L_blocks",
            "H_blocks",
        ):
            if hasattr(self, block_list_name):
                blocks_to_process.extend(getattr(self, block_list_name))
        # A vision tower's layers are not a top-level block list, so they were
        # skipped here and their attention never had q/k/v/z reshaping set up --
        # those hooks fired flat, ignoring the tower's head count.
        vision_encoder = getattr(self, "vision_encoder", None)
        vision_layers = getattr(vision_encoder, "encoder_layers", None)
        if vision_layers is not None:
            blocks_to_process.extend(vision_layers)
        for block in blocks_to_process:
            for attn_name in ["attn", "self_attn", "cross_attn"]:
                if hasattr(block, attn_name):
                    attn = getattr(block, attn_name)
                    if hasattr(attn, "setup_hook_compatibility"):
                        attn.setup_hook_compatibility()
                    elif hasattr(attn, "setup_no_processing_hooks"):
                        attn.setup_no_processing_hooks()

    def process_weights(
        self,
        verbose: bool = False,
        fold_ln: bool = True,
        center_writing_weights: bool = True,
        center_unembed: bool = True,
        fold_value_biases: bool = True,
        refactor_factored_attn_matrices: bool = False,
    ) -> None:
        """Process weights directly using ProcessWeights and architecture adapter.

        This method applies weight processing transformations to improve model interpretability
        without requiring a reference HookedTransformer model. Works with all architectures
        supported by TransformerBridge. Adapters may gate individual steps (GPT-OSS keeps
        value biases unfolded).

        Args:
            verbose: If True, print detailed progress messages. Default: False
            fold_ln: Fold LayerNorm weights/biases into subsequent layers. Default: True
            center_writing_weights: Center weights that write to residual stream. Default: True
            center_unembed: Center unembedding weights (translation invariant). Default: True
            fold_value_biases: Fold value biases into output bias. Default: True
            refactor_factored_attn_matrices: Experimental QK/OV factorization. Default: False
        """
        # Match HookedTransformer: warn and skip rather than raise. Folding and centering
        # read their own factors out of the weights and neutralize them, so a repeat pass
        # is a no-op for every architecture — but adapters that fold a factor held outside
        # the weights would double-apply it, and notebook cell re-runs make that routine.
        if self._weights_processed:
            logging.warning(
                "process_weights was already applied to this bridge. Skipping: re-running "
                "it would re-apply adapter weight folds. Boot a fresh bridge with "
                "TransformerBridge.boot_transformers(...) to process with different options."
            )
            return

        # Folding and centering do arithmetic on raw weights, so packed or
        # scale-separated storage would produce silent garbage. The forward
        # path stays usable when quantized; only this transformation does not.
        for name, param in self.original_model.named_parameters():
            # No name filter: modern batched-MoE experts are Parameters that do
            # NOT end in .weight (mlp.experts.gate_up_proj), and those are the
            # very tensors the converters had to guard. unreadable_weight_reason
            # is dtype-driven, so every full-width float parameter still passes.
            # Routed through the shared helper so meta gets its own "load with
            # real weights" message instead of being silently skipped — folding
            # on meta tensors yields meta tensors, which is the same
            # silent-garbage failure this guard exists to stop.
            require_readable_weight(
                param,
                operation=f"process weights ({name})",
                owner=self.original_model,
                remedy=(
                    "Load the model dequantized, or use the bridge without weight "
                    "processing (enable_compatibility_mode(no_processing=True))."
                ),
            )

        # A failed or partial processing attempt is no longer guaranteed to retain
        # the raw HuggingFace basis, so invalidate that contract before any work.
        self._weights_processed = True
        from transformer_lens.weight_processing import ProcessWeights

        if verbose:
            print(f"Processing weights for {self.cfg.model_name}...")

        # Soft capping (tanh) is not translation-invariant; centering would change output.
        if center_unembed and softcap_enabled(getattr(self.cfg, "output_logits_soft_cap", None)):
            logging.warning(
                "center_unembed=True is incompatible with logit softcapping "
                "(output_logits_soft_cap=%.1f). Disabling center_unembed.",
                self.cfg.output_logits_soft_cap,
            )
            center_unembed = False
        # A bare encoder (ViTModel, DeiTModel) has no unembedding to center.
        if "unembed" not in (self.adapter.component_mapping or {}):
            center_unembed = False

        if verbose:
            print("  Extracting state dict from existing model...")
        # Only the mapped weights: the passes below address tensors by component key.
        raw_state_dict = self.original_model.state_dict()
        state_dict = {
            tl_key: raw_state_dict[actual_keys[0]]
            for tl_key, actual_keys in self._mapped_tl_keys(raw_state_dict)[0].items()
        }
        adapter = self.adapter

        # Untie the unembedding from the embedding it shares storage with (GPT-2's embed,
        # Whisper's decoder_embed) so centering affects only unembed
        unembed_key = "unembed.weight"
        unembed = state_dict.get(unembed_key)
        if unembed is not None and any(
            key != unembed_key and value.data_ptr() == unembed.data_ptr()
            for key, value in state_dict.items()
        ):
            if verbose:
                print("  Breaking weight tying between embed and unembed in state dict...")
            state_dict[unembed_key] = unembed.clone()

        if adapter is not None:
            # A square weight's shape cannot tell Conv1D's [in, out] from nn.Linear's
            # [out, in], so record the [in, out] ones for the layout-sensitive folds.
            adapter._in_out_weight_keys = {
                key
                for key in state_dict
                if key.endswith(".weight") and self._stores_weight_in_out(key[: -len(".weight")])
            }

        if adapter and hasattr(adapter, "preprocess_weights"):
            adapter._fold_ln_requested = fold_ln  # type: ignore[union-attr]
            adapter._center_unembed_requested = center_unembed
            state_dict = adapter.preprocess_weights(state_dict)

        # Use the unified ProcessWeights.process_weights() pipeline.
        # Float32 upcasting for precision is handled centrally in process_weights().
        if verbose:
            print("  Processing weights (fold_ln, center_writing_weights, etc.)...")
        state_dict = ProcessWeights.process_weights(
            state_dict,
            self.cfg,
            fold_ln=fold_ln,
            center_writing_weights=center_writing_weights,
            center_unembed=center_unembed,
            fold_value_biases=fold_value_biases,
            refactor_factored_attn_matrices=refactor_factored_attn_matrices,
            adapter=adapter,
        )

        # Normalize HF-prefix keys to TL format for weight routing
        import re

        hf_to_tl_prefix = {}
        for tl_name, (remote_path, _component) in self.real_components.items():
            if remote_path and remote_path != tl_name:
                hf_to_tl_prefix[remote_path] = tl_name

        normalized_state_dict = {}
        for key, value in state_dict.items():
            new_key = key
            for hf_prefix, tl_prefix in hf_to_tl_prefix.items():
                if key.startswith(hf_prefix + "."):
                    suffix = key[len(hf_prefix) + 1 :]
                    new_key = f"{tl_prefix}.{suffix}"
                    break
            normalized_state_dict[self._block_submodule_key_to_bridge(new_key)] = value
        state_dict = normalized_state_dict

        if verbose:
            print("  Distributing weights to generalized components...")
        ProcessWeights.distribute_weights_to_components(
            state_dict=state_dict,
            component_mapping=self.real_components,
        )
        if fold_ln:
            self._fold_layer_norms_into_batched_experts()
        if adapter is not None:
            # For writes no component maps, such as ViT's embeddings.
            adapter._center_writing_weights_requested = center_writing_weights
            adapter.postprocess_weights(self)

    def _block_submodule_key_to_bridge(self, key: str) -> str:
        """Rename a block key's HF submodule segment to the bridge name that owns it.

        Encoder-decoder state dicts keep HF names inside blocks (``self_attn_layer_norm``),
        but a block routes processed weights by bridge name (``ln1``); bridge names pass through.
        """
        parts = key.split(".")
        if len(parts) < 3 or not parts[1].isdigit() or not self.adapter.component_mapping:
            return key
        submodules = getattr(self.adapter.component_mapping.get(parts[0]), "submodules", None)
        if not submodules or parts[2] in submodules:
            return key
        for bridge_name, submodule in submodules.items():
            if submodule.name == parts[2]:
                return ".".join([parts[0], parts[1], bridge_name, *parts[3:]])
        return key

    def _stores_weight_in_out(self, module_name: str) -> bool:
        """Whether the component at module_name wraps a Conv1D-style [in, out] weight."""
        try:
            module = self.get_submodule(module_name)
        except AttributeError:
            return False
        return weight_layout_in_out(module) is True

    def _fold_layer_norms_into_batched_experts(self) -> None:
        """Fold each batched-expert MoE layer's ln2 into the weights that read it.

        transformers stores a whole expert stack in one 3-D Parameter, which is not a
        ``weight``/``bias`` leaf of a declared bridge submodule and so never appears in
        the state dict ProcessWeights folds. Left alone those layers keep their learned
        FFN gains while attention and dense layers of the same model lose theirs, and
        the mixed basis surfaces only in DLA / logit-lens / factored-matrix reads.

        Runs on the live model because the readers include tensors ProcessWeights
        never receives: batched experts, and the shared-expert MLPs that Qwen2-MoE and
        GLM4-MoE hang off the same norm.
        """
        # An adapter that declares fold_ln unsupported cannot have its norms folded
        # weight-preservingly. ProcessWeights already warns and skips for these; folding
        # the expert stack anyway leaves the model diverging from the reference.
        if not getattr(self.adapter, "supports_fold_ln", True):
            return

        uses_offset = bool(getattr(self.cfg, "rmsnorm_uses_offset", False))
        skipped: list[str] = []
        for list_name in ("blocks", "encoder_blocks", "decoder_blocks"):
            for index, block in enumerate(getattr(self, list_name, None) or []):
                mlp = getattr(block, "mlp", None)
                if mlp is None or not has_batched_experts(mlp):
                    continue
                label = f"{list_name}.{index}"
                norm = getattr(block, "ln2", None)
                weight = getattr(norm, "weight", None) if norm is not None else None
                if not isinstance(weight, torch.Tensor) or weight.ndim != 1:
                    skipped.append(label)
                    continue
                if getattr(norm, "bias", None) is not None:
                    # Folding the gain but not the shift would change the block's output.
                    skipped.append(label)
                    continue
                scale = weight.detach().clone()
                if uses_offset:
                    scale += 1.0
                if not fold_scale_into_moe_block(mlp, scale):
                    skipped.append(label)
                    continue
                with torch.no_grad():
                    weight.fill_(0.0 if uses_offset else 1.0)
        if skipped:
            logging.warning(
                "fold_ln could not reach the expert weights of %s, so those layers keep "
                "their FFN norm gains while the rest of the model is folded. Direct "
                "logit attribution and logit lens will mix two bases.",
                ", ".join(skipped),
            )

    def to_tokens(
        self,
        input: Union[str, List[str]],
        prepend_bos: Optional[bool] = None,
        padding_side: Optional[str] = None,
        move_to_device: bool = True,
        truncate: bool = True,
    ) -> torch.Tensor:
        """Converts a string to a tensor of tokens.

        See the class-level "Tokenization notes" for full ``prepend_bos``
        semantics, the ``default_prepend_bos`` /
        ``tokenizer_prepends_bos`` interaction, and the whitespace-
        sensitivity gotcha. **Pass ``prepend_bos=False`` whenever you're
        tokenizing only part of a prompt.**

        Args:
            input: The input to tokenize.
            prepend_bos: Overrides ``self.cfg.default_prepend_bos``. Defaults
                to ``None`` (use the cfg setting). Pass ``True`` or ``False``
                to override locally.
            padding_side: Which side to pad on when tokenizing multiple
                strings of different lengths. Defaults to the tokenizer's
                ``padding_side``.
            move_to_device: Whether to move the result to ``cfg.device``.
            truncate: Whether to truncate inputs longer than ``cfg.n_ctx``.

        Returns:
            Token tensor of shape ``[batch, pos]``.
        """
        return self._to_tokens_and_mask(
            input,
            prepend_bos=prepend_bos,
            padding_side=padding_side,
            move_to_device=move_to_device,
            truncate=truncate,
        )[0]

    def _to_tokens_and_mask(
        self,
        input: Union[str, List[str]],
        prepend_bos: Optional[bool] = None,
        padding_side: Optional[str] = None,
        move_to_device: bool = True,
        truncate: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """``to_tokens`` plus the tokenizer's attention mask, sliced in lockstep with the tokens.

        Rebuilding the mask from the token ids can't tell a pad from a real token with
        the pad's id (a literal ``<|endoftext|>`` on GPT-2), so string callers keep this one.
        """
        assert self.tokenizer is not None, "Cannot use to_tokens without a tokenizer"
        if prepend_bos is None:
            prepend_bos = getattr(self.cfg, "default_prepend_bos", True)
        if padding_side is None:
            padding_side = getattr(self.tokenizer, "padding_side", "right")
        tokenizer_prepends_bos = getattr(self.cfg, "tokenizer_prepends_bos", True)
        if prepend_bos and (not tokenizer_prepends_bos):
            bos = self.tokenizer.bos_token
            encodes_atomically = (
                bos is not None
                and len(self.tokenizer(bos, add_special_tokens=False)["input_ids"]) == 1
            )
            if encodes_atomically:
                input = utils.get_input_with_manually_prepended_bos(bos, input)
            # else: the fallback BOS is not an atom in this vocab (e.g.
            # '<|endoftext|>' installed on BERT); prepending the string would
            # tokenize to subword garbage, so skip rather than pollute the input.
        if isinstance(input, str):
            input = [input]
        strip_eos = (
            getattr(self.cfg, "tokenizer_appends_eos", False)
            and self.tokenizer.eos_token_id is not None
        )
        # Truncation keeps the appended EOS, so leave room for it; it is stripped below.
        max_length = self.cfg.n_ctx + int(strip_eos) if truncate else None
        encoded = self.tokenizer(
            input,
            return_tensors="pt",
            padding=True,
            padding_side=padding_side,
            truncation=truncate,
            max_length=max_length,
            return_attention_mask=True,
        )
        tokens = encoded["input_ids"]
        mask: Optional[torch.Tensor] = encoded.get("attention_mask")
        # Strip auto-appended EOS tokens (e.g., OLMo)
        if strip_eos:
            # Remove trailing EOS, keep at least 1 token
            while tokens.shape[-1] > 1 and (tokens[:, -1] == self.tokenizer.eos_token_id).all():
                tokens = tokens[:, :-1]
                if mask is not None:
                    mask = mask[:, :-1]
            if truncate and tokens.shape[-1] > self.cfg.n_ctx:
                # Right-padded rows end in pads, which block the strip; the last column
                # then holds only full rows' EOS and shorter rows' pads.
                tokens = tokens[:, : self.cfg.n_ctx]
                if mask is not None:
                    mask = mask[:, : self.cfg.n_ctx]
        if not prepend_bos and tokenizer_prepends_bos:
            n_cols = tokens.shape[-1]
            tokens = utils.get_tokens_with_bos_removed(
                self.tokenizer, tokens, padding_side=padding_side
            )
            if mask is not None and tokens.shape[-1] < n_cols:
                # Each row loses one real token, so its pads stay where they were.
                mask = mask[..., :-1] if padding_side == "left" else mask[..., 1:]
        if mask is None:
            # Remote-code tokenizers may omit the mask; fall back to reading the pads,
            # which only a multi-row batch can have.
            if (
                tokens.shape[0] > 1
                and isinstance(self.tokenizer, PreTrainedTokenizerBase)
                and self.tokenizer.pad_token_id is not None
            ):
                mask = utils.get_attention_mask(
                    self.tokenizer, tokens, prepend_bos, padding_side=padding_side
                )
            else:
                mask = torch.ones_like(tokens)
        mask = mask.long()
        if mask.shape[-1] > 0:
            # An empty prompt keeps one pad as context; an all-masked row softmaxes to NaN.
            empty = ~mask.bool().any(dim=-1)
            mask[empty, -1 if padding_side == "left" else 0] = 1
        if move_to_device:
            tokens = tokens.to(self.cfg.device)
            mask = mask.to(self.cfg.device)
        return tokens, mask

    def encoder_output(
        self,
        frames: torch.Tensor,
        one_zero_attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run the audio encoder from precomputed frames, skipping feature extraction.

        The audio-path analogue of ``start_at_layer``: ``frames`` is
        ``[batch, frames, d_model]``, the tensor the conv front end would have
        produced (observable at ``feat_proj.hook_out``), so callers can inject or
        reuse frames without re-running the waveform convolutions. Positional
        convolution and the encoder layer norm are applied first, exactly as the
        full path does, then the blocks run. Mirrors
        ``HookedAudioEncoder.encoder_output``.

        Hooks on the bridged components fire as usual, so this composes with
        ``add_hook`` / ``get_caching_hooks``.

        Args:
            frames: ``[batch, frames, d_model]`` precomputed encoder frames.
            one_zero_attention_mask: Optional ``[batch, frames]`` mask, 1 for
                real frames and 0 for padding.

        Returns:
            The residual stream leaving the final block, ``[batch, frames, d_model]``.
        """
        self._require_frame_entry_support()
        if frames.ndim != 3:
            raise ValueError(
                "encoder_output expects precomputed frames [batch, frames, d_model]; "
                f"got a {frames.ndim}D tensor. Pass a waveform to forward() instead."
            )
        frames = frames.to(self.cfg.device)

        if one_zero_attention_mask is not None:
            # HF zeroes pad frames before the positional conv (kernel 128 smears
            # pad content into real frames otherwise); masked_fill, not HF's
            # in-place write, so the caller's tensor survives.
            frames = frames.masked_fill(
                ~one_zero_attention_mask.to(frames.device).bool().unsqueeze(-1), 0.0
            )

        resid = frames + self.conv_pos_embed(frames)
        # Post-LN encoders (do_stable_layer_norm=False: hubert-base,
        # wav2vec2-base) normalize before the blocks; stable-LN encoders
        # (wav2vec2-large and kin) apply this same module AFTER the blocks —
        # HF's Wav2Vec2EncoderStableLayerNorm.forward. Mirror the real order or
        # every stable-LN activation is silently wrong.
        stable_ln = self._audio_encoder_is_stable_layer_norm()
        if not stable_ln:
            resid = self.embed_ln(resid)

        additive_attention_mask = None
        if one_zero_attention_mask is not None:
            mask = one_zero_attention_mask.to(self.cfg.device)
            additive_attention_mask = torch.where(
                mask[:, None, None, :] == 0,
                torch.tensor(float("-inf"), dtype=resid.dtype, device=resid.device),
                torch.tensor(0.0, dtype=resid.dtype, device=resid.device),
            )

        for block in self.blocks:
            output = block(resid, attention_mask=additive_attention_mask)
            resid = output[0] if isinstance(output, tuple) else output
        if stable_ln:
            resid = self.embed_ln(resid)
        return resid

    def _audio_encoder_is_stable_layer_norm(self) -> bool:
        """Whether the wrapped audio encoder is the pre-LN ("stable") variant.

        Structural, not config-driven: build_bridge_from_module never runs the
        adapter's prepare_loading, so cfg.do_stable_layer_norm can be absent
        on that path while the module class is authoritative on both.
        """
        model = self.original_model
        for attr in ("encoder", "wav2vec2", "hubert", "model"):
            candidate = getattr(model, attr, None)
            if candidate is None:
                continue
            encoder = candidate if attr == "encoder" else getattr(candidate, "encoder", None)
            if encoder is not None:
                return type(encoder).__name__.endswith("StableLayerNorm")
        return bool(getattr(self.cfg, "do_stable_layer_norm", False))

    def _require_frame_entry_support(self) -> None:
        """Reject models with no conv-frame stage to re-enter."""
        if not getattr(self.cfg, "is_audio_model", False):
            raise NotImplementedError(
                "encoder_output is an audio-encoder entry point; this bridge is not an "
                "audio model. Use start_at_layer for residual re-entry on text models."
            )
        missing = [
            name
            for name in ("conv_pos_embed", "embed_ln", "blocks")
            if self._modules.get(name) is None
        ]
        if missing:
            raise NotImplementedError(
                "encoder_output needs a waveform encoder with a convolutional front end "
                f"(missing {missing}). Spectrogram encoders such as AST have no "
                "precomputed-frame stage to re-enter, so there is nothing to bypass."
            )

    def to_sentence_pair_tokens(
        self,
        sentence_a: str,
        sentence_b: str,
        move_to_device: bool = True,
        truncate: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Pair-tokenize two sentences as ``[CLS] a [SEP] b [SEP]``.

        Returns ``input_ids``, ``token_type_ids`` and ``attention_mask``. The
        segment ids are not decorative: without them a BERT NSP head sees both
        sentences as one segment and its logits collapse. Mirrors
        ``BertNextSentencePrediction.to_tokens``.

        Args:
            sentence_a: First sentence of the pair.
            sentence_b: Second sentence of the pair.
            move_to_device: Move the returned tensors to ``cfg.device``.
            truncate: Truncate to the model's context window.
        """
        assert self.tokenizer is not None, "Cannot pair-tokenize without a tokenizer"
        encodings = self.tokenizer(
            sentence_a,
            sentence_b,
            return_tensors="pt",
            padding=True,
            truncation=truncate,
            max_length=self.cfg.n_ctx if truncate else None,
        )
        if "token_type_ids" not in encodings:
            raise ValueError(
                f"{type(self.tokenizer).__name__} emits no token_type_ids, so it cannot "
                "express a sentence pair. Next-sentence prediction needs a "
                "segment-aware tokenizer (e.g. BERT's)."
            )
        keys = ("input_ids", "token_type_ids", "attention_mask")
        tokens = {key: encodings[key] for key in keys if key in encodings}
        if move_to_device:
            tokens = {key: value.to(self.cfg.device) for key, value in tokens.items()}
        return tokens

    def predict_next_sentence(
        self,
        sentence_a: str,
        sentence_b: str,
        return_type: Optional[str] = "predictions",
        truncate: bool = True,
    ) -> Any:
        """Run next-sentence prediction over a sentence pair given as strings.

        Owns the ``token_type_ids`` plumbing that a hand-rolled pair forward has
        to remember. Requires a bridge booted onto an NSP head — otherwise the
        model has no 2-class output to decode. Mirrors
        ``BertNextSentencePrediction.forward``.

        Args:
            sentence_a: First sentence of the pair.
            sentence_b: Second sentence of the pair.
            return_type: ``"predictions"`` for the decoded verdict, or
                ``"logits"`` for the raw 2-class scores.
            truncate: Truncate to the model's context window.
        """
        tokens = self.to_sentence_pair_tokens(sentence_a, sentence_b, truncate=truncate)
        forward_kwargs: Dict[str, Any] = {
            key: value for key, value in tokens.items() if key != "input_ids"
        }
        logits = self(tokens["input_ids"], return_type="logits", **forward_kwargs)
        if logits.shape[-1] != 2:
            raise ValueError(
                "predict_next_sentence needs a next-sentence-prediction head, but this "
                f"bridge produces {logits.shape[-1]} output classes. Boot it with "
                "model_class=BertForNextSentencePrediction."
            )
        if return_type == "logits":
            return logits
        return self._finalize_return(return_type, logits, tokens["input_ids"])

    def to_string(
        self, tokens: Union[List[int], torch.Tensor, np.ndarray]
    ) -> Union[str, List[str]]:
        """Convert tokens to string(s).

        Args:
            tokens: Tokens to convert

        Returns:
            Decoded string(s)
        """
        if not isinstance(tokens, torch.Tensor):
            tokens = torch.tensor(tokens)
        if len(tokens.shape) == 2:
            return self.tokenizer.batch_decode(tokens, clean_up_tokenization_spaces=False)
        elif len(tokens.shape) <= 1:
            return self.tokenizer.decode(tokens, clean_up_tokenization_spaces=False)
        else:
            raise ValueError(f"Invalid shape passed in: {tokens.shape}")

    def to_str_tokens(
        self,
        input: Union[str, torch.Tensor, np.ndarray, List],
        prepend_bos: Optional[bool] = None,
        padding_side: Optional[str] = None,
    ) -> Union[List[str], List[List[str]]]:
        """Map text or tokens to a list of tokens as strings.

        See the class-level "Tokenization notes" for full ``prepend_bos``
        semantics. **Pass ``prepend_bos=False`` whenever you're tokenizing
        only part of a prompt.** When ``input`` is already a tensor or
        array, ``prepend_bos`` and ``padding_side`` are ignored.

        Args:
            input: A string, list of strings, or tensor/array of token IDs.
            prepend_bos: Overrides ``self.cfg.default_prepend_bos``. Only
                applies when ``input`` is a string. Defaults to ``None``
                (use the cfg setting).
            padding_side: Which side to pad on. Only applies when ``input``
                is a string.

        Returns:
            List of token strings.
        """
        if isinstance(input, list):
            return cast(
                List[List[str]],
                [self.to_str_tokens(item, prepend_bos, padding_side) for item in input],
            )
        elif isinstance(input, str):
            tokens = self.to_tokens(input, prepend_bos=prepend_bos, padding_side=padding_side)[0]
        elif isinstance(input, torch.Tensor):
            tokens = input.squeeze()
            if tokens.dim() == 0:
                tokens = tokens.unsqueeze(0)
            assert (
                tokens.dim() == 1
            ), f"Invalid tokens input to to_str_tokens, has shape: {tokens.shape}"
        elif isinstance(input, np.ndarray):
            tokens_np = input.squeeze()
            if tokens_np.ndim == 0:
                tokens_np = np.expand_dims(tokens_np, axis=0)
            assert (
                tokens_np.ndim == 1
            ), f"Invalid tokens input to to_str_tokens, has shape: {tokens_np.shape}"
            tokens = torch.tensor(tokens_np)
        else:
            raise ValueError(f"Invalid input type to to_str_tokens: {type(input)}")
        # v5 compat: wrap each token so batch_decode decodes them individually
        tokens_list = [[int(t)] for t in tokens.tolist()]
        str_tokens = self.tokenizer.batch_decode(tokens_list, clean_up_tokenization_spaces=False)
        return str_tokens

    def to_single_token(self, string: str) -> int:
        """Map a string that makes up a single token to the id for that token.

        Args:
            string: The string to convert

        Returns:
            Token ID

        Raises:
            AssertionError: If string is not a single token
        """
        token = self.to_tokens(string, prepend_bos=False).squeeze()
        if token.numel() != 1:
            raise AssertionError(f"Input string: {string} is not a single token!")
        return int(token.item())

    def get_token_position(
        self,
        single_token: Union[str, int],
        input: Union[str, torch.Tensor],
        mode="first",
        prepend_bos: Optional[Union[bool, None]] = None,
        padding_side: Optional[Union[Literal["left", "right"], None]] = None,
    ):
        """Get the position of a single_token in a string or sequence of tokens.

        Raises an error if the token is not present.

        When ``input`` is a string it's tokenized internally — see the
        class-level "Tokenization notes" for ``prepend_bos`` semantics.
        Off-by-one position errors usually mean ``prepend_bos`` is on
        when it shouldn't be (or vice versa); pass ``prepend_bos=False``
        when ``input`` is a fragment of a larger prompt.

        Args:
            single_token (Union[str, int]): The token to search for. Can
                be a token index, or a string (but the string must correspond to a single token).
            input (Union[str, torch.Tensor]): The sequence to
                search in. Can be a string or a rank 1 tensor of tokens or a rank 2 tensor of tokens
                with a dummy batch dimension.
            mode (str, optional): If there are multiple matches, which match to return. Supports
                "first" or "last". Defaults to "first".
            prepend_bos (bool, optional): Overrides ``self.cfg.default_prepend_bos``. Only
                applies when ``input`` is a string. Defaults to ``None`` (use the cfg setting).
            padding_side (Union[Literal["left", "right"], None], optional): Specifies which
                side to pad when tokenizing multiple strings of different lengths.
        """
        if isinstance(input, str):
            tokens = self.to_tokens(input, prepend_bos=prepend_bos, padding_side=padding_side)
        else:
            tokens = input
        if len(tokens.shape) == 2:
            assert (
                tokens.shape[0] == 1
            ), f"If tokens are rank two, they must have shape [1, seq_len], not {tokens.shape}"
            tokens = tokens[0]
        if isinstance(single_token, str):
            single_token = self.to_single_token(single_token)
        elif isinstance(single_token, torch.Tensor):
            single_token = single_token.item()
        indices = torch.arange(len(tokens), device=tokens.device)[tokens == single_token]
        assert len(indices) > 0, "The token does not occur in the prompt"
        if mode == "first":
            return indices[0].item()
        elif mode == "last":
            return indices[-1].item()
        else:
            raise ValueError(f"mode must be 'first' or 'last', not {mode}")

    def to_single_str_token(self, int_token: int) -> str:
        """Get the single token corresponding to an int in string form.

        Args:
            int_token: The token ID

        Returns:
            The token string
        """
        assert isinstance(int_token, int)
        token = self.to_str_tokens(torch.tensor([int_token]))
        if isinstance(token, list) and len(token) == 1:
            return str(token[0])
        raise AssertionError("Expected a single string token.")

    def _enumerate_blocks(self) -> List[Tuple[int, Any]]:
        """(index, block) over every registered block list, encoder before decoder.

        Decoder-only models register a single ``blocks``, so the indices are the
        plain layer indices. Encoder-decoder models register ``encoder_blocks``
        and ``decoder_blocks`` instead; those are concatenated into one index
        space, matching ``HookedEncoderDecoder``'s ``chain(encoder, decoder)``.

        Non-standard architectures (e.g. Raven/Huginn's ``prelude`` /
        ``core_block`` / ``coda``) register block lists under other names
        entirely, so ``_BLOCK_LIST_ATTRS`` alone would silently enumerate zero
        blocks for them (#1791). After the known names, any other
        ``nn.ModuleList`` in ``_modules`` whose items are *all* list-item
        components (``is_list_item``, which ``setup_components`` sets on every
        block of a stack it builds) is discovered structurally and appended in
        registration order, so a new adapter's block lists are picked up
        automatically without a name to add here. This is the same criterion the
        named path accepts, so block types that never set
        ``hook_out_is_single_residual_stream`` (T5, AltUp, T5Gemma, DeepSeek V4)
        are enumerated regardless of the name they are registered under. A list
        mixing blocks with other modules is skipped whole rather than partly
        enumerated.
        """
        pairs: List[Tuple[int, Any]] = []
        modules = self.__dict__.get("_modules") or {}
        known_names = set(_BLOCK_LIST_ATTRS)
        for list_name in _BLOCK_LIST_ATTRS:
            block_list = modules.get(list_name)
            if not isinstance(block_list, nn.ModuleList):
                continue
            for block in block_list:
                pairs.append((len(pairs), block))
        for list_name, block_list in modules.items():
            if list_name in known_names or not isinstance(block_list, nn.ModuleList):
                continue
            if len(block_list) == 0 or not all(
                getattr(block, "is_list_item", False) for block in block_list
            ):
                continue
            for block in block_list:
                pairs.append((len(pairs), block))
        return pairs

    def _resolve_submodule_name(self, block: Any, submodule: str) -> Optional[str]:
        """The block's actual name for ``submodule``.

        Encoder blocks name self-attention ``attn`` while decoder blocks name it
        ``self_attn``, so a caller asking for ``attn`` means "this block's
        self-attention" on either side. Cross-attention is never resolved here:
        ``HookedEncoderDecoder`` omits it from stacked weights, and this mirrors
        that so the two stacks line up layer for layer.
        """
        for candidate in _SELF_ATTENTION_NAMES.get(submodule, (submodule,)):
            if candidate in block._modules:
                return candidate
        return None

    def _rewrite_submodule_path(self, attr_path: str, submodule: str, actual: Optional[str]) -> str:
        """Re-point ``attr_path``'s leading segment at the block's actual submodule."""
        if actual is None or actual == submodule:
            return attr_path
        if attr_path.split(".")[0] != submodule:
            return attr_path
        return actual + attr_path[len(submodule) :]

    def blocks_with(self, submodule: str) -> List[Tuple[int, "GeneralizedComponent"]]:
        """Return (index, block) pairs for blocks with the named bridged submodule.

        Checks _modules (not hasattr) so HF-internal attrs don't match.
        Use instead of assuming blocks[0] is representative on hybrid models.
        On encoder-decoder models the indices span encoder then decoder blocks,
        and ``"attn"`` matches the decoder's ``self_attn`` too.
        """
        return [
            (index, block)
            for index, block in self._enumerate_blocks()
            if self._resolve_submodule_name(block, submodule) is not None
        ]

    def stack_params_for(
        self, submodule: str, attr_path: str, reshape_fn: Optional[Callable] = None
    ) -> Tuple[List[int], torch.Tensor]:
        """Stack a parameter across matching blocks only. Returns (layer_indices, tensor).

        Use for hybrid models where not all blocks have the submodule.
        """
        matching = self.blocks_with(submodule)
        if not matching:
            raise ValueError(
                f"No blocks have submodule '{submodule}'. "
                f"Available submodules can be checked with blocks_with()."
            )
        indices: List[int] = []
        weights: List[torch.Tensor] = []
        for idx, block in matching:
            resolved = self._resolve_submodule_name(block, submodule)
            w = _resolve_attr_path(
                block, self._rewrite_submodule_path(attr_path, submodule, resolved)
            )
            if w is None:
                raise AttributeError(
                    f"blocks[{idx}].{attr_path} is None — this checkpoint has no such "
                    f"parameter (bias-free projection)."
                )
            if reshape_fn is not None:
                w = reshape_fn(w)
            weights.append(w)
            indices.append(idx)
        return indices, torch.stack(weights, dim=0)

    def _stack_block_params(
        self, attr_path: str, reshape_fn: Optional[Callable] = None
    ) -> torch.Tensor:
        """Stack a parameter across all blocks; falls back to matching-only on hybrids.

        Filters on FULL-path resolution, not the first segment: on interleaved
        MoE, every block has `mlp` but only dense layers expose `mlp.W_in`, so
        a first-segment filter matched everything and the sparse layer's
        AttributeError killed the accessor for the whole model.
        """
        first_attr = attr_path.split(".")[0]
        all_blocks = self._enumerate_blocks()
        matching_blocks: List[Tuple[int, torch.Tensor]] = []
        for i, block in all_blocks:
            resolved = self._resolve_submodule_name(block, first_attr)
            if resolved is None:
                continue
            try:
                weight = _resolve_attr_path(
                    block, self._rewrite_submodule_path(attr_path, first_attr, resolved)
                )
            except AttributeError:
                continue
            if weight is None:
                # Bias-free checkpoints (e.g. qkv_bias=False) expose None here;
                # stacking would raise an opaque TypeError.
                raise AttributeError(
                    f"blocks[{i}].{attr_path} is None — this checkpoint has no "
                    f"such parameter (bias-free projection). Bias-free models expose no "
                    f"stacked {attr_path.rsplit('.', 1)[-1]}; construct zeros explicitly "
                    f"if your analysis needs one."
                )
            matching_blocks.append((i, weight))

        if len(matching_blocks) == 0:
            raise AttributeError(
                f"No blocks resolve '{attr_path}'. "
                f"Use bridge.blocks_with('{first_attr}') to check availability."
            )

        if len(matching_blocks) < len(all_blocks):
            indices = [i for i, _ in matching_blocks]
            logging.warning(
                "Hybrid model: only %d/%d blocks resolve '%s'. Returning stacked tensor "
                "for layers %s only. Tensor index i corresponds to original layer "
                "indices[i], not layer i. For explicit index mapping, use "
                "bridge.stack_params_for('%s', '%s').",
                len(matching_blocks),
                len(all_blocks),
                attr_path,
                indices,
                first_attr,
                attr_path,
            )

        weights: List[torch.Tensor] = []
        for _, weight in matching_blocks:
            w = reshape_fn(weight) if reshape_fn is not None else weight
            weights.append(w)
        # Under a device_map split, per-block tensors live on different devices.
        # torch.stack requires a common device; gather onto cfg.device (the embedding /
        # input device — a natural "home" for cross-layer reductions).
        if getattr(self.cfg, "n_devices", 1) > 1 and weights and self.cfg.device is not None:
            target_device = torch.device(self.cfg.device)
            weights = [w.to(target_device) for w in weights]
        return torch.stack(weights, dim=0)

    def _reshape_qkv(self, w: torch.Tensor) -> torch.Tensor:
        """Reshape 2D [d_model, d_model] QKV weight to 3D [n_heads, d_model, d_head]."""
        if w.shape == (self.cfg.d_model, self.cfg.d_model):
            d_head = self.cfg.d_model // self.cfg.n_heads
            return w.reshape(self.cfg.n_heads, self.cfg.d_model, d_head)
        return w

    def _reshape_o(self, w: torch.Tensor) -> torch.Tensor:
        """Reshape 2D [d_model, d_model] O weight to 3D [n_heads, d_head, d_model]."""
        if w.shape == (self.cfg.d_model, self.cfg.d_model):
            d_head = self.cfg.d_model // self.cfg.n_heads
            return w.reshape(self.cfg.n_heads, d_head, self.cfg.d_model)
        return w

    def _expand_kv_heads(self, w: torch.Tensor) -> torch.Tensor:
        """Expand stacked grouped K/V weights along the head axis to n_heads.

        GQA models store one K/V projection per key-value head while W_Q/W_O are
        per-query-head, so weight circuits must repeat the grouped K/V up to
        n_heads before factoring: query head h reads kv head
        h // (n_heads // n_kv_heads), i.e. repeat_interleave — the same layout
        GroupedQueryAttention.W_K/W_V expose on HookedTransformer. No-op for MHA,
        where the head axes already match.
        """
        if w.ndim != 4 or w.shape[1] == self.cfg.n_heads:
            return w
        n_kv_heads = w.shape[1]
        if self.cfg.n_heads % n_kv_heads != 0:
            raise ValueError(
                f"Cannot expand {n_kv_heads} key-value heads to {self.cfg.n_heads} "
                f"query heads: n_heads must be a multiple of n_kv_heads."
            )
        return w.repeat_interleave(self.cfg.n_heads // n_kv_heads, dim=1)

    @property
    def W_K(self) -> torch.Tensor:
        """Stack the key weights across all layers."""
        return self._stack_block_params("attn.W_K", self._reshape_qkv)

    @property
    def W_Q(self) -> torch.Tensor:
        """Stack the query weights across all layers."""
        return self._stack_block_params("attn.W_Q", self._reshape_qkv)

    @property
    def W_V(self) -> torch.Tensor:
        """Stack the value weights across all layers."""
        return self._stack_block_params("attn.W_V", self._reshape_qkv)

    @property
    def W_O(self) -> torch.Tensor:
        """Stack the attn output weights across all layers."""
        return self._stack_block_params("attn.W_O", self._reshape_o)

    @property
    def W_in(self) -> torch.Tensor:
        """Stack the MLP input weights across all layers."""
        return self._stack_block_params("mlp.W_in")

    @property
    def W_gate(self) -> Union[torch.Tensor, None]:
        """Stack the MLP gate weights across all layers (gated MLPs only)."""
        if getattr(self.cfg, "gated_mlp", False):
            return self._stack_block_params("mlp.W_gate")
        return None

    @property
    def W_out(self) -> torch.Tensor:
        """Stack the MLP output weights across all layers."""
        return self._stack_block_params("mlp.W_out")

    @property
    def b_K(self) -> torch.Tensor:
        """Stack the key biases across all layers."""
        return self._stack_block_params("attn.b_K")

    @property
    def b_Q(self) -> torch.Tensor:
        """Stack the query biases across all layers."""
        return self._stack_block_params("attn.b_Q")

    @property
    def b_V(self) -> torch.Tensor:
        """Stack the value biases across all layers."""
        return self._stack_block_params("attn.b_V")

    @property
    def b_O(self) -> torch.Tensor:
        """Stack the attn output biases across all layers."""
        return self._stack_block_params("attn.b_O")

    @property
    def b_in(self) -> torch.Tensor:
        """Stack the MLP input biases across all layers."""
        return self._stack_block_params("mlp.b_in")

    @property
    def b_out(self) -> torch.Tensor:
        """Stack the MLP output biases across all layers."""
        return self._stack_block_params("mlp.b_out")

    @property
    def W_U(self) -> torch.Tensor:
        """Unembedding matrix (d_model, d_vocab). Maps residual stream to logits."""
        return self.unembed.W_U

    @property
    def b_U(self) -> torch.Tensor:
        """Unembedding bias (d_vocab)."""
        return self.unembed.b_U

    @property
    def W_E(self) -> torch.Tensor:
        """Token embedding matrix (d_vocab, d_model)."""
        return self.embed.W_E

    @property
    def W_pos(self) -> torch.Tensor:
        """Positional embedding matrix (n_ctx, d_model).

        Only defined for models with learned absolute positional embeddings;
        rotary/ALiBi models have no such matrix. Reflects the weights as
        currently processed, like every other accessor — equal to
        ``HookedTransformer.W_pos`` only under matching processing
        (``from_pretrained_no_processing`` vs the bridge default, or
        compatibility mode vs HT defaults).
        """
        pos_embed = getattr(self, "pos_embed", None)
        pos_type = getattr(self.cfg, "positional_embedding_type", "unknown")
        if pos_embed is None or not hasattr(pos_embed, "W_pos"):
            raise AttributeError(
                "W_pos is only defined for models with a learned absolute positional "
                f"embedding component; this model exposes none "
                f"(positional_embedding_type={pos_type!r})."
            )
        w = pos_embed.W_pos
        # T5-family adapters map pos_embed to the relative attention bias — a
        # [num_buckets, n_heads] table, not a positional matrix. The legacy
        # accessor refused these models; keep refusing rather than hand back a
        # wrong-shaped tensor.
        if w.ndim != 2 or w.shape[-1] != self.cfg.d_model:
            raise AttributeError(
                "W_pos is only defined for learned absolute positional embeddings; "
                f"this model's pos_embed holds a {tuple(w.shape)} table "
                f"(positional_embedding_type={pos_type!r})."
            )
        # OPT/BART-family checkpoints allocate max_position_embeddings + 2 rows
        # (positions are offset by 2 in HF's forward). HookedTransformer's
        # converters slice those rows off; mirror that so shapes and values agree.
        if w.shape[0] == self.cfg.n_ctx + 2:
            return w[2:]
        return w

    @property
    def W_E_pos(self) -> torch.Tensor:
        """Concatenated ``[W_E; W_pos]`` (d_vocab + n_ctx, d_model).

        A full (overcomplete) basis of the input space, used for full QK/OV
        circuits. Mirrors ``HookedTransformer.W_E_pos``.
        """
        return torch.cat([self.W_E, self.W_pos], dim=0)

    @property
    def QK(self):
        """QK circuit. On hybrids, returns attn layers only (with warning). See QK_for_attn_layers()."""
        return FactoredMatrix(self.W_Q, self._expand_kv_heads(self.W_K).transpose(-2, -1))

    @property
    def OV(self):
        """OV circuit. On hybrids, returns attn layers only (with warning). See OV_for_attn_layers()."""
        return FactoredMatrix(self._expand_kv_heads(self.W_V), self.W_O)

    def QK_for_attn_layers(self) -> Tuple[List[int], FactoredMatrix]:
        """QK circuit for attention layers only. Returns (layer_indices, FactoredMatrix)."""
        q_indices, W_Q = self.stack_params_for("attn", "attn.W_Q", self._reshape_qkv)
        _, W_K = self.stack_params_for("attn", "attn.W_K", self._reshape_qkv)
        return q_indices, FactoredMatrix(W_Q, self._expand_kv_heads(W_K).transpose(-2, -1))

    def OV_for_attn_layers(self) -> Tuple[List[int], FactoredMatrix]:
        """OV circuit for attention layers only. Returns (layer_indices, FactoredMatrix)."""
        v_indices, W_V = self.stack_params_for("attn", "attn.W_V", self._reshape_qkv)
        _, W_O = self.stack_params_for("attn", "attn.W_O", self._reshape_o)
        return v_indices, FactoredMatrix(self._expand_kv_heads(W_V), W_O)

    # ------------------------------------------------------------------
    # Mechanistic interpretability analysis methods
    # ------------------------------------------------------------------

    def tokens_to_residual_directions(
        self,
        tokens: Union[str, int, torch.Tensor],
    ) -> torch.Tensor:
        """Map tokens to their unembedding vectors (residual stream directions).

        Returns the columns of W_U corresponding to the given tokens — i.e. the
        directions in the residual stream that the model dots with to produce the
        logit for each token.

        WARNING: If you use this without folding in LayerNorm (compatibility mode),
        the results will be misleading because LN weights change the unembed map.

        Args:
            tokens: A single token (str, int, or scalar tensor), a 1-D tensor of
                token IDs, or a 2-D batch of token IDs.

        Returns:
            Tensor of unembedding vectors with shape matching the input token shape
            plus a trailing d_model dimension.
        """
        if isinstance(tokens, torch.Tensor) and tokens.numel() > 1:
            residual_directions = self.W_U[:, tokens]
            residual_directions = einops.rearrange(
                residual_directions, "d_model ... -> ... d_model"
            )
            return residual_directions
        else:
            if isinstance(tokens, str):
                token = self.to_single_token(tokens)
            elif isinstance(tokens, int):
                token = tokens
            elif isinstance(tokens, torch.Tensor) and tokens.numel() == 1:
                token = int(tokens.item())
            else:
                raise ValueError(f"Invalid token type: {type(tokens)}")
            residual_direction = self.W_U[:, token]
            return residual_direction

    # Variant → attr paths for the output bias that feeds the residual stream.
    _VARIANT_OUTPUT_BIAS_ATTRS: Dict[str, tuple] = {
        "attn": ("b_O",),
        "linear_attn": ("out_proj.bias",),
        "mamba": ("out_proj.bias",),
        "mixer": ("out_proj.bias",),
        "ssm": ("out_proj.bias",),
        "conv": ("out_proj.bias",),
    }

    def _get_block_variant_bias(self, block: "GeneralizedComponent") -> Optional[torch.Tensor]:
        """Return the output bias from this block's variant submodule, or None."""
        for name in VARIANT_SUBMODULE_NAMES:
            if name not in block._modules:
                continue
            variant = block._modules[name]
            for attr_path in self._VARIANT_OUTPUT_BIAS_ATTRS.get(name, ()):
                obj = variant
                try:
                    for attr in attr_path.split("."):
                        obj = getattr(obj, attr)
                except AttributeError:
                    continue
                if obj is not None and isinstance(obj, torch.Tensor):
                    return obj
        return None

    def accumulated_bias(
        self,
        layer: int,
        mlp_input: bool = False,
        include_mlp_biases: bool = True,
    ) -> torch.Tensor:
        """Sum of variant + MLP output biases through the residual stream up to `layer`.

        Includes all layer types (attn, SSM, linear-attn). Set mlp_input=True
        to target ``layer``'s MLP input, adding its variant bias unless the block is parallel.
        """
        # Walk registered submodules via nn.Module rather than self.parameters(), which
        # delegates to original_model and raises on bridges without a wrapped module
        # (nn.Module.parameters calls self.named_parameters, so use named_parameters).
        first_param: Optional[nn.Parameter] = None
        param_dtype: Optional[torch.dtype] = None
        if "_modules" in self.__dict__:
            for _, param in nn.Module.named_parameters(self):
                if first_param is None:
                    first_param = param
                if param.is_floating_point() and param.dtype.itemsize >= 2:
                    param_dtype = param.dtype
                    break
        cfg_dtype = getattr(self.cfg, "dtype", None)
        dtype = param_dtype or (cfg_dtype if isinstance(cfg_dtype, torch.dtype) else None)
        device = (
            self.cfg.device
            if getattr(self.cfg, "n_devices", 1) > 1 and self.cfg.device is not None
            else (first_param.device if first_param is not None else self.cfg.device)
        )
        accumulated = torch.zeros(self.cfg.d_model, device=device, dtype=dtype)
        # Per-channel layer scales (DINOv2) multiply each sublayer's output, bias included.
        apply_layer_scale = ActivationCache._apply_layer_scale
        for i in range(layer):
            block = self.blocks[i]
            scale = getattr(block, "residual_contribution_scale", 1.0)
            b_O = self._get_block_variant_bias(block)
            if b_O is not None:
                b_O = apply_layer_scale(b_O, block, "attn_layer_scale")
                accumulated = accumulated + b_O.to(accumulated.device) * scale
            if include_mlp_biases and "mlp" in block._modules:
                b_out = getattr(block.mlp, "b_out", None)
                if b_out is not None:
                    mlp_scale = getattr(block, "mlp_contribution_scale", scale) * getattr(
                        block.mlp, "_neuron_contribution_scale", 1.0
                    )
                    b_out = apply_layer_scale(b_out, block, "mlp_layer_scale")
                    accumulated = accumulated + b_out.to(accumulated.device) * mlp_scale
        if mlp_input:
            assert layer < self.cfg.n_layers, "Cannot include attn_bias from beyond the final layer"
            block = self.blocks[layer]
            if getattr(block, "mlp_input_includes_attn", True):
                scale = getattr(block, "residual_contribution_scale", 1.0)
                b_O = self._get_block_variant_bias(block)
                if b_O is not None:
                    b_O = apply_layer_scale(b_O, block, "attn_layer_scale")
                    accumulated = accumulated + b_O.to(accumulated.device) * scale
        return accumulated

    def all_composition_scores(self, mode: str) -> CompositionScores:
        """Composition scores for all attention head pairs. Returns CompositionScores.

        See https://transformer-circuits.pub/2021/framework/index.html
        On hybrid models, only attention layers are included; layer_indices
        maps tensor position i to original layer number.
        """
        self._reject_encoder_decoder_composition()
        attn_blocks = self.blocks_with("attn")
        if not attn_blocks:
            raise ValueError("No attention layers found — cannot compute composition scores.")

        indices = [idx for idx, _ in attn_blocks]
        blocks_list = [block for _, block in attn_blocks]

        def _stack(attr_path: str, reshape_fn: Optional[Callable] = None) -> torch.Tensor:
            weights: List[torch.Tensor] = []
            for block_idx, block in zip(indices, blocks_list):
                w = _resolve_attr_path(block, attr_path)
                if w is None:
                    raise AttributeError(
                        f"blocks[{block_idx}].{attr_path} is None — this checkpoint has "
                        f"no such parameter (bias-free projection)."
                    )
                if reshape_fn is not None:
                    w = reshape_fn(w)
                weights.append(w)
            # See _stack_block_params: gather per-block tensors onto cfg.device when split.
            if getattr(self.cfg, "n_devices", 1) > 1 and weights and self.cfg.device is not None:
                target_device = torch.device(self.cfg.device)
                weights = [w.to(target_device) for w in weights]
            return torch.stack(weights, dim=0)

        W_V = self._expand_kv_heads(_stack("attn.W_V", self._reshape_qkv))
        W_O = _stack("attn.W_O", self._reshape_o)
        left = FactoredMatrix(W_V, W_O)

        if mode == "Q":
            W_Q = _stack("attn.W_Q", self._reshape_qkv)
            W_K = self._expand_kv_heads(_stack("attn.W_K", self._reshape_qkv))
            right = FactoredMatrix(W_Q, W_K.transpose(-2, -1))
        elif mode == "K":
            W_Q = _stack("attn.W_Q", self._reshape_qkv)
            W_K = self._expand_kv_heads(_stack("attn.W_K", self._reshape_qkv))
            right = FactoredMatrix(W_Q, W_K.transpose(-2, -1)).T
        elif mode == "V":
            right = left
        else:
            raise ValueError(f"mode must be one of ['Q', 'K', 'V'] not {mode}")

        scores = utils.composition_scores(left, right, broadcast_dims=True)
        n_attn = len(indices)
        idx_tensor = torch.arange(n_attn, device=self.cfg.device)
        mask = idx_tensor[:, None, None, None] < idx_tensor[None, None, :, None]
        scores = torch.where(mask, scores, torch.zeros_like(scores))

        labels = [f"L{l}H{h}" for l in indices for h in range(self.cfg.n_heads)]
        return CompositionScores(scores=scores, layer_indices=indices, head_labels=labels)

    def _reject_encoder_decoder_composition(self) -> None:
        """Composition scores live in one residual stream; enc-dec models have two."""
        if any(hasattr(self, a) for a in ("encoder_blocks", "decoder_blocks")):
            raise NotImplementedError(
                "Composition scores are not defined across an encoder-decoder "
                "model's two residual streams (HookedTransformer never "
                "supported them there either)."
            )

    def composition_layer_indices(self) -> List[int]:
        """Original layer indices for attention layers (maps composition score positions)."""
        self._reject_encoder_decoder_composition()
        return [idx for idx, _ in self.blocks_with("attn")]

    def block_hooks(self, layer_idx: int) -> List[str]:
        """Sorted hook names available on block `layer_idx` (block-relative paths)."""
        prefix = f"blocks.{layer_idx}."
        return sorted(name[len(prefix) :] for name in self.hook_dict if name.startswith(prefix))

    def block_submodules(self, layer_idx: int) -> List[str]:
        """Return bridged submodule names on block `layer_idx`."""
        block = self.blocks[layer_idx]
        return [name for name in block._modules if name not in _BLOCK_INTERNAL_MODULES]

    def layer_types(self) -> List[str]:
        """Per-block type labels, e.g. ["attn+mlp", "ssm+mlp", ...]. Deterministic order."""
        types = []
        for block in self.blocks:
            variants = [n for n in VARIANT_SUBMODULE_NAMES if n in block._modules]
            universals = sorted(BlockBridge.universal_submodules(block._modules))
            parts = variants + universals
            types.append("+".join(parts) if parts else "unknown")
        return types

    @property
    def all_head_labels(self) -> list[str]:
        """Human-readable labels for all attention heads, e.g. ['L0H0', 'L0H1', ...].

        Encoder-decoder models use ``HookedEncoderDecoder``'s ``EL{l}H{h}`` /
        ``DL{l}H{h}`` scheme so encoder and decoder heads stay distinguishable;
        a plain ``L{l}H{h}`` list would name only half of them.
        """
        encoder_blocks = self._modules.get("encoder_blocks")
        decoder_blocks = self._modules.get("decoder_blocks")
        if isinstance(encoder_blocks, nn.ModuleList) and isinstance(decoder_blocks, nn.ModuleList):
            heads = range(self.cfg.n_heads)
            return [f"EL{l}H{h}" for l in range(len(encoder_blocks)) for h in heads] + [
                f"DL{l}H{h}" for l in range(len(decoder_blocks)) for h in heads
            ]
        return [f"L{l}H{h}" for l in range(self.cfg.n_layers) for h in range(self.cfg.n_heads)]

    @property
    def attn_head_labels(self) -> list[str]:
        """Head labels for attention layers only — matches all_composition_scores() dims."""
        self._reject_encoder_decoder_composition()
        return [
            f"L{l}H{h}" for l in self.composition_layer_indices() for h in range(self.cfg.n_heads)
        ]

    def parameters(self, recurse: bool = True) -> Iterator[nn.Parameter]:
        """Returns parameters following standard PyTorch semantics.

        This method delegates to the underlying HuggingFace model's parameters().
        For TransformerLens-style parameter generator, use tl_parameters() instead.

        Args:
            recurse: If True, yields parameters of this module and all submodules

        Returns:
            Iterator of nn.Parameter objects
        """
        return self.original_model.parameters(recurse=recurse)

    def named_parameters(
        self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True
    ) -> Iterator[tuple[str, nn.Parameter]]:
        """Returns named parameters following standard PyTorch semantics.

        This method delegates to the underlying HuggingFace model's named_parameters().
        For TransformerLens-style generator, use tl_named_parameters() instead.

        Args:
            prefix: Prefix to prepend to all parameter names
            recurse: If True, yields parameters of this module and all submodules
            remove_duplicate: If True, removes duplicate parameters

        Returns:
            Iterator of (name, parameter) tuples
        """
        return self.original_model.named_parameters(prefix, recurse, remove_duplicate)

    def tl_parameters(self) -> dict[str, torch.Tensor]:
        """Returns TransformerLens-style parameter dictionary.

        Parameter names follow TransformerLens conventions (e.g., 'blocks.0.attn.W_Q') and may
        include processed weights (non-leaf tensors). This format is expected by SVDInterpreter
        among other analysis tools.

        Returns:
            Dictionary mapping TransformerLens parameter names to tensors

        Example:
            >>> bridge = TransformerBridge.boot_transformers("gpt2")
            >>> tl_params = bridge.tl_parameters()
            >>> W_Q = tl_params["blocks.0.attn.W_Q"]  # Shape: [n_heads, d_model, d_head]
        """
        return self.get_params()

    def tl_named_parameters(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Returns iterator of TransformerLens-style named parameters.

        This provides the same parameters as tl_parameters() but as an iterator
        for consistency with PyTorch's named_parameters() API pattern.

        Returns:
            Iterator of (name, tensor) tuples with TransformerLens naming conventions

        Example:
            >>> bridge = TransformerBridge.boot_transformers("gpt2")
            >>> for name, param in bridge.tl_named_parameters():
            ...     if "attn.W_Q" in name:
            ...         print(f"{name}: {param.shape}")  # doctest: +ELLIPSIS
            blocks.0.attn.W_Q: torch.Size([12, 768, 64])
            ...
        """
        return iter(self.get_params().items())

    def input_to_embed(
        self,
        input: Union[str, List[str], torch.Tensor],
        prepend_bos: Optional[bool] = None,
        padding_side: Optional[str] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, None, Optional[torch.Tensor]]:
        """Convert input to the residual stream entering block 0 (``resid_pre[0]``).

        Bridge analog of :meth:`HookedTransformer.input_to_embed`. Returns
        ``(residual, tokens, shortformer_pos_embed, attention_mask)``; feed the
        residual to ``forward(..., start_at_layer=0)`` to resume the pass.
        ``attention_mask`` is the caller's mask, else the tokenizer's for a padded
        string batch on either padding side, else one read off the pad token for a
        token tensor when ``forward`` would mask its ``padding_side`` (left padding, or
        any padding on a bidirectional or encoder-decoder model), or, with no
        ``padding_side``, when the tokenizer pads left; else ``None``.

        ``shortformer_pos_embed`` is always ``None``: no model returns a separate
        positional stream. Shortformer blocks re-derive positions themselves, so a
        shortformer model's returned residual carries no positions.
        """
        if isinstance(input, (str, list)):
            assert self.tokenizer is not None, "Must provide a tokenizer for string input."
            tokens, string_mask = self._to_tokens_and_mask(
                input, prepend_bos=prepend_bos, padding_side=padding_side
            )
            if attention_mask is None and not bool(string_mask.all()):
                attention_mask = string_mask
        else:
            tokens = input
            if isinstance(tokens, torch.Tensor) and tokens.ndim == 1:
                tokens = tokens.unsqueeze(0)
            # An explicit padding_side says how the tensor was padded, so the mask is
            # the one forward() would use for it.
            _explicit_needs_mask = padding_side is not None and self._padding_needs_mask(
                padding_side == "left"
            )
            if attention_mask is None and _explicit_needs_mask:
                if self.tokenizer is None or self.tokenizer.pad_token_id is None:
                    raise ValueError(
                        "padding_side=... on token input reads the padding off the pad "
                        "token, which needs a tokenizer with a pad_token_id. Pass "
                        "attention_mask=... to state the padding directly instead."
                    )
            if (
                attention_mask is None
                and self.tokenizer is not None
                and (
                    _explicit_needs_mask or (padding_side or self.tokenizer.padding_side) == "left"
                )
            ):
                _prepend = self.cfg.default_prepend_bos if prepend_bos is None else prepend_bos
                attention_mask = utils.get_attention_mask(
                    self.tokenizer, tokens, _prepend, padding_side=padding_side
                )
        residual = self.forward(tokens, stop_at_layer=0, attention_mask=attention_mask)
        return residual, tokens, None, attention_mask

    def _padding_needs_mask(self, left_padded: bool) -> bool:
        """Whether padding changes real-token outputs unless it is masked.

        Left padding shifts positions. Right padding is harmless for a causal model's
        real tokens, so it stays unmasked to match HookedTransformer, but bidirectional
        and encoder-decoder models attend to it.
        """
        underlying_model = getattr(getattr(self, "_driver", None), "underlying_model", None)
        model_config = getattr(underlying_model, "config", None)
        return (
            left_padded
            or bool(getattr(model_config, "is_encoder_decoder", False))
            or not self.adapter.supports_causal_loss
            or getattr(self.cfg, "attention_dir", "causal") != "causal"
        )

    def _accepts_derived_position_ids(self) -> bool:
        """Whether it is safe to hand the wrapped model a mask-derived ``position_ids``.

        Two families of model must be left alone, so the injection below is
        gated on the target the same way ``output_attentions`` is in
        :meth:`BridgeCore.run_with_cache`:

        * **Fixed-signature models.** Remote-code forwards such as
          ``LLaDAModelLM.forward`` take neither ``position_ids`` nor
          ``**kwargs``, so passing it raises ``TypeError`` where the model
          previously returned logits.
        * **Models that own their position derivation.** mRoPE architectures
          (Qwen2-VL, Qwen2.5-VL, Qwen3-VL, GLM-4V) build a 3-D temporal /
          height / width index in ``get_rope_index``, and only while
          ``position_ids is None``; a supplied 2-D tensor is silently expanded
          across all three streams instead. Their derivation already scatters
          positions onto attended slots only, so it handles left padding
          correctly on its own and needs no help from us.
        * **Mask-consuming positional embeddings.** OPT's
          ``OPTLearnedPositionalEmbedding.forward`` takes the mask and derives
          the same positions we would, so injection buys nothing — but it does
          replace the model's own padding-slot convention with ours, which
          shows up as a whole-tensor diff.

        Non-torch drivers (vLLM, Inspect) expose no module to introspect and
        manage positions internally, so they are excluded as well.
        """
        underlying = getattr(self._driver, "underlying_model", None)
        if underlying is None:
            return False

        cached = self.__dict__.get("_derived_position_ids_ok")
        if cached is not None and cached[0] is underlying:
            return bool(cached[1])

        accepts = accepts_mask_derived_position_ids(underlying)
        self.__dict__["_derived_position_ids_ok"] = (underlying, accepts)
        return accepts

    def _check_token_range_on_mps(self, tokens: torch.Tensor) -> None:
        """Raise on out-of-range token ids, which the MPS embedding lookup returns silently."""
        # Multimodal models legitimately pass placeholder ids beyond the text table.
        if tokens.dtype == torch.bool or tokens.numel() == 0 or self.cfg.is_multimodal:
            return
        get_input_embeddings = getattr(self.original_model, "get_input_embeddings", None)
        try:
            embed = get_input_embeddings() if callable(get_input_embeddings) else None
        except NotImplementedError:
            embed = None
        rows = getattr(embed, "num_embeddings", None)
        n_rows = rows if isinstance(rows, int) else self.cfg.d_vocab
        low, high = torch.stack(torch.aminmax(tokens)).tolist()
        if low < 0 or high >= n_rows:
            raise ValueError(
                f"Token ids span [{low}, {high}] but must lie in [0, {n_rows}) for this "
                f"model's input embedding (d_vocab={self.cfg.d_vocab})."
            )

    @staticmethod
    def _seq2seq_loss(
        logits: torch.Tensor,
        labels: torch.Tensor,
        native_loss: Any,
        *,
        per_token: bool,
    ) -> torch.Tensor:
        """Return encoder-decoder loss without the causal LM token shift."""
        if labels.device != logits.device:
            labels = labels.to(logits.device)
        if labels.shape != logits.shape[:-1]:
            raise ValueError(
                "seq2seq labels must match the decoder logits batch and position "
                f"dimensions, got labels {tuple(labels.shape)} and logits "
                f"{tuple(logits.shape)}"
            )
        # A half-precision native mean can overflow; one in at least float32 is kept, as it
        # may carry model-specific terms (e.g. Switch Transformers' router losses).
        if (
            not per_token
            and isinstance(native_loss, torch.Tensor)
            and native_loss.dtype == torch.promote_types(native_loss.dtype, torch.float32)
        ):
            return native_loss

        losses = F.cross_entropy(
            logits.flatten(0, 1),
            labels.flatten(),
            reduction="none",
            ignore_index=-100,
        ).view_as(labels)
        if per_token:
            return losses
        total = losses.sum(dtype=torch.promote_types(losses.dtype, torch.float32))
        return total / (labels != -100).sum()

    def _finalize_seq2seq_return(
        self,
        return_type: str,
        logits: torch.Tensor,
        labels: torch.Tensor,
        native_output: Any,
        *,
        loss_per_token: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        loss = self._seq2seq_loss(
            logits,
            labels,
            getattr(native_output, "loss", None),
            per_token=loss_per_token,
        )
        return (logits, loss) if return_type == "both" else loss

    def forward(
        self,
        input: Union[str, List[str], torch.Tensor],
        return_type: Optional[str] = "logits",
        loss_per_token: bool = False,
        prepend_bos: Optional[bool] = None,
        padding_side: Optional[str] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        start_at_layer: Optional[int] = None,
        stop_at_layer: Optional[int] = None,
        pixel_values: Optional[torch.Tensor] = None,
        input_values: Optional[torch.Tensor] = None,
        past_key_values: Optional[Any] = None,
        **kwargs,
    ) -> Any:
        """Forward pass through the model.

        Args:
            input: Input to the model
            return_type: Type of output to return ('logits', 'loss', 'both', 'predictions',
                'logits_and_cache', None). 'logits_and_cache' returns
                ``(logits, past_key_values)`` — the HuggingFace cache after this step, to
                feed back on the next call for incremental decoding.
            loss_per_token: Whether to return loss per token
            prepend_bos: Whether to prepend BOS token
            padding_side: Which side to pad on when tokenizing a list of strings, whose
                mask is the tokenizer's own. For a token tensor, the side it was already
                padded on: the attention mask is then read off the pad token. Pass
                ``attention_mask`` instead when the pad id also occurs as a real token.
            labels: Explicit language-model targets. Encoder-decoder models require
                labels for loss; decoder-only models fall back to input IDs when omitted.
            past_key_values: HuggingFace KV cache from a prior ``use_cache=True`` step
                (e.g. the second element of a ``return_type='logits_and_cache'`` return).
                When provided, KV caching is enabled automatically and only the new
                tokens' keys/values are computed; HF derives the position offset from the
                cache length. This is the bridge's manual KV-cache entry point — it uses
                HF's native cache object rather than a TransformerLens cache.
            start_at_layer: Resume the forward from block ``k``, treating ``input`` as
                the residual-stream tensor ``[batch, pos, d_model]`` entering that block
                (mirrors HookedTransformer). Blocks 0..k-1 still execute internally (their
                output is discarded when block k swaps in the residual) but are excluded
                from ``run_with_cache`` output. Requires an HF model that accepts
                ``inputs_embeds``; only supported on the standard ``blocks`` stack.
                Pass the original ``attention_mask`` and any explicit ``position_ids``
                when resuming. Mask-derived positions follow the same policy as token
                input; ordinary external ``inputs_embeds`` retain HF's position defaults.
                Positions on resume come from the ``attention_mask`` passed with the
                residual, so a mask that differs from the original forward's (e.g. one
                that hides a token from later layers) also moves every position after
                the change; pass explicit ``position_ids`` to pin them. A ``[1, pos]``
                mask is shared by every row of the batch.
            stop_at_layer: Return the residual stream entering this block instead of the
                model output. ``n_layers`` returns what leaves the last block, before the
                final norm and unembed, and a value outside ``[-n_layers, n_layers]``
                raises ``ValueError``. Only supported on the
                standard ``blocks`` stack; architectures that register no ``blocks``
                (e.g. Raven's ``prelude``/``core_block``/``coda``) raise
                ``NotImplementedError`` rather than running to completion.
            pixel_values: Optional image tensor for multimodal models (e.g., LLaVA, Gemma3)
                and vision models (eg. ViT, DeiT).
                The tensor is passed directly to the underlying HuggingFace model.
                Only valid when cfg.is_multimodal is True or cfg.is_visual_model is True.
            input_values: Optional audio waveform tensor for audio models (e.g., HuBERT).
                The tensor is passed directly to the underlying HuggingFace model.
                Only valid when cfg.is_audio_model is True. Audio seq2seq models
                (cfg.is_audio_seq2seq, e.g. Whisper) instead take their features as
                ``input`` and require ``decoder_input`` (decoder token ids) or ``labels``,
                with one row per clip or a single row shared by every clip.
            **kwargs: Additional arguments passed to the model. Hook/cache helper
                options belong to run_with_hooks, run_with_cache or hooks, not forward;
                misplaced options and singular fwd_hook/bwd_hook raise TypeError.

        Returns:
            Model output based on return_type
        """

        _validate_execution_kwargs(kwargs, "forward")
        underlying_model = getattr(getattr(self, "_driver", None), "underlying_model", None)
        model_config = getattr(underlying_model, "config", None)
        is_encoder_decoder = bool(getattr(model_config, "is_encoder_decoder", False))
        if return_type in ("loss", "both"):
            if is_encoder_decoder and labels is None:
                raise ValueError(
                    "labels are required for seq2seq return_type='loss' or 'both'; "
                    "encoder input_ids are not decoder targets"
                )
        if (
            return_type in ("loss", "both")
            and not is_encoder_decoder
            and not self.adapter.supports_causal_loss
        ):
            architecture = self.cfg.architecture or type(self.adapter).__name__
            raise NotImplementedError(
                f"{architecture} does not support TransformerBridge's shifted causal "
                "loss. Request return_type='logits' and compute the architecture-specific "
                "masked-token objective explicitly."
            )

        if labels is not None:
            kwargs["labels"] = labels

        # Resolved before start_at_layer is armed, so a bad value leaves nothing to tear down.
        effective_stop_at_layer: Optional[int] = None
        if stop_at_layer is not None:
            if not self._has_registered_blocks():
                raise NotImplementedError(
                    "stop_at_layer requires a 'blocks' stack; this architecture "
                    "does not register one."
                )
            effective_stop_at_layer = self._resolve_stop_at_layer(stop_at_layer, len(self.blocks))
        if start_at_layer is not None:
            input = self._setup_start_at_layer(input, start_at_layer)
        # A float input other than audio or an image goes to HF as inputs_embeds, so the
        # token embedding is skipped just as on a resumed run.
        skip_embedding = start_at_layer is not None or (
            isinstance(input, torch.Tensor)
            and input.is_floating_point()
            and not any(
                getattr(self.cfg, flag, False)
                for flag in ("is_audio_model", "is_audio_seq2seq", "is_visual_model")
            )
        )
        self._note_run(
            effective_stop_at_layer, start_layer=start_at_layer, skip_embedding=skip_embedding
        )
        # Armed by position in the bridge's own stack: HF module names (h.N, layers.N,
        # encoder.layer.N, ...) are too varied to parse back into an index.
        if effective_stop_at_layer is not None and effective_stop_at_layer < len(self.blocks):
            self.blocks[effective_stop_at_layer]._stop_at_layer_idx = effective_stop_at_layer

        # Map HookedEncoderDecoder-style kwargs to HF-compatible names
        if "decoder_input" in kwargs:
            kwargs["decoder_input_ids"] = kwargs.pop("decoder_input")
        if "one_zero_attention_mask" in kwargs:
            if attention_mask is None:
                attention_mask = kwargs.pop("one_zero_attention_mask")
            else:
                kwargs.pop("one_zero_attention_mask")

        # Detect batched list input that may need padding. Forward follows the
        # requested/tokenizer side; generation separately forces left-padding.
        _is_batched_list = (
            isinstance(input, list)
            and len(input) > 1
            and not getattr(self.cfg, "is_audio_model", False)
            and not getattr(self.cfg, "is_visual_model", False)
        )
        _string_mask: Optional[torch.Tensor] = None
        _resolved_padding_side = padding_side
        if _resolved_padding_side is None and self.tokenizer is not None:
            _resolved_padding_side = getattr(self.tokenizer, "padding_side", "right")

        final_stop_handle: Optional[RemovableHandle] = None
        try:
            # Blocks stop on entry and nothing follows the last one, so that stop fires as it
            # exits. On the module rather than hook_out: raising in a HookPoint's forward hook
            # would cut off its backward hooks, and not every block's output reaches hook_out.
            if effective_stop_at_layer is not None and effective_stop_at_layer == len(self.blocks):
                final_stop_handle = self.blocks[-1].register_forward_hook(_stop_on_block_exit)
            if isinstance(input, (str, list)):
                if getattr(self.cfg, "is_audio_seq2seq", False):
                    raise ValueError(
                        "Audio seq2seq models take the audio features tensor as `input` "
                        f"(passed to the model as {self.adapter.audio_input_name!r}); "
                        "decoder token ids go in decoder_input."
                    )
                if getattr(self.cfg, "is_audio_model", False):
                    raise ValueError(
                        "Audio models require tensor input (raw waveform), not text. "
                        "Pass a torch.Tensor or use the input_values parameter."
                    )
                if getattr(self.cfg, "is_visual_model", False):
                    raise ValueError(
                        "Visual models require tensor input (pixel values), not text. "
                        "Pass a torch.Tensor or use the pixel_values parameter."
                    )
                if _is_batched_list:
                    input_ids, _string_mask = self._to_tokens_and_mask(
                        input, prepend_bos=prepend_bos, padding_side=_resolved_padding_side
                    )
                else:
                    input_ids = self.to_tokens(
                        input, prepend_bos=prepend_bos, padding_side=padding_side
                    )
            else:
                input_ids = input
                # Promote 1D integer token tensors to 2D [batch=1, seq] to match
                # HookedTransformer's contract. Float tensors (inputs_embeds,
                # audio waveforms) are passed through unchanged.
                if (
                    isinstance(input_ids, torch.Tensor)
                    and input_ids.ndim == 1
                    and not input_ids.is_floating_point()
                ):
                    input_ids = input_ids.unsqueeze(0)

            # Detect inputs_embeds: if the tensor is floating point, it's pre-computed
            # embeddings (e.g., from multimodal models) rather than token IDs.
            _is_inputs_embeds = (
                isinstance(input_ids, torch.Tensor) and input_ids.is_floating_point()
            )
            if (
                isinstance(input_ids, torch.Tensor)
                and input_ids.device.type == "mps"
                and not _is_inputs_embeds
            ):
                self._check_token_range_on_mps(input_ids)

            # A token tensor carries no record of its padding. As in generate(), an
            # explicit padding_side says how it was padded, so the mask is read off
            # the pad token; without one the tensor is used as given.
            _is_padded_tokens = (
                padding_side is not None
                and isinstance(input, torch.Tensor)
                and not _is_inputs_embeds
            )

            # Left padding needs a mask and corrected positions; see _padding_needs_mask.
            _layout_needs_mask = self._padding_needs_mask(_resolved_padding_side == "left")
            # The loss is the exception: it must skip the transitions into the pads
            # whichever side they are on, for strings and token input alike.
            _loss_needs_mask = (_is_batched_list or _is_padded_tokens) and return_type in (
                "loss",
                "both",
            )
            _loss_attention_mask: Optional[torch.Tensor] = None
            if (
                (_is_batched_list or _is_padded_tokens)
                and attention_mask is None
                and not _is_inputs_embeds
                and (_layout_needs_mask or _loss_needs_mask)
            ):
                if self.tokenizer is None or self.tokenizer.pad_token_id is None:
                    if _is_padded_tokens:
                        raise ValueError(
                            "padding_side=... on token input reads the padding off the "
                            "pad token, which needs a tokenizer with a pad_token_id. "
                            "Pass attention_mask=... to state the padding directly instead."
                        )
                else:
                    derived_mask = (
                        _string_mask
                        if _string_mask is not None
                        else utils.get_attention_mask(
                            self.tokenizer,
                            input_ids,
                            prepend_bos=(
                                getattr(self.cfg, "default_prepend_bos", True)
                                if prepend_bos is None
                                else prepend_bos
                            ),
                            padding_side=_resolved_padding_side,
                        )
                    ).to(self.cfg.device)
                    # A tensor with no pads stays on the unmasked path, so its logits are unchanged.
                    _is_unpadded = _is_padded_tokens and bool(derived_mask.all())
                    if not _is_unpadded and not _layout_needs_mask:
                        # Causal right padding: the model still runs unmasked, so the
                        # logits are unchanged, and only the loss reads the mask.
                        _loss_attention_mask = derived_mask
                    elif not _is_unpadded:
                        # Positions come from the mask-derivation below, so a padded string
                        # batch and the same tokens with this mask share one rule.
                        attention_mask = derived_mask

            # A resumed residual travels as inputs_embeds but is indexed in token coordinates.
            _in_token_coordinates = isinstance(input_ids, torch.Tensor) and (
                start_at_layer is not None or (not _is_inputs_embeds and input_ids.ndim == 2)
            )
            if _in_token_coordinates and attention_mask is not None and attention_mask.ndim == 2:
                attention_mask = _match_mask_to_input(attention_mask, input_ids)

            # Any masked-out token shifts the absolute position of every real token
            # after it, so positions must be derived from the mask rather than left
            # to HF's default arange. This is the same derivation HookedTransformer
            # applies in pos_embed; without it the bridge silently returns wrong
            # logits. An all-ones mask reduces to arange, so this is a no-op there.
            #
            # The mask spans any cached prefix as well as the new tokens, so it is
            # offset back to just the tokens actually being passed — matching how
            # AbstractAttention/PosEmbed use past_kv_pos_offset.
            if (
                attention_mask is not None
                and "position_ids" not in kwargs
                and _in_token_coordinates
                and attention_mask.ndim == 2
                and attention_mask.shape[1] >= input_ids.shape[1]
                and self._accepts_derived_position_ids()
            ):
                # .long() because callers may hand in a float 0/1 mask, and
                # positions index an embedding table.
                _derived = utils.get_offset_position_ids(0, attention_mask.long())
                _arange = torch.arange(attention_mask.shape[1], device=_derived.device)
                # Decide per row, not per batch. A row only needs the derived
                # positions when its mask actually moves one of its attended
                # tokens off the default position — i.e. a masked token precedes
                # a real one (left padding, or an interior gap). Rows that are
                # unpadded or purely right-padded keep arange verbatim, so one
                # left-padded row in a batch cannot perturb its neighbours.
                _needs = ((_derived != _arange) & (attention_mask != 0)).any(dim=1, keepdim=True)
                if bool(_needs.any()):
                    _positions = torch.where(_needs, _derived, _arange.expand_as(_derived))
                    kwargs["position_ids"] = _positions[
                        :, attention_mask.shape[1] - input_ids.shape[1] :
                    ]

            if attention_mask is not None:
                kwargs["attention_mask"] = attention_mask
            if past_key_values is not None:
                # Manual KV-cache injection: hand HF its own cache back and let it
                # extend it, computing only the new tokens' keys/values.
                kwargs["past_key_values"] = past_key_values
                kwargs["use_cache"] = True
            if kwargs.pop("use_past_kv_cache", False) or kwargs.get("use_cache", False):
                kwargs["use_cache"] = True
            is_audio_seq2seq = getattr(self.cfg, "is_audio_seq2seq", False)
            # Auto-generate decoder_input_ids for encoder-decoder models. Audio
            # seq2seq is excluded: its encoder input is audio, not decoder tokens.
            if (
                "decoder_input_ids" not in kwargs
                and labels is None
                and is_encoder_decoder
                and not is_audio_seq2seq
            ):
                decoder_start_token_id = getattr(
                    self.original_model.config, "decoder_start_token_id", None
                )
                if decoder_start_token_id is not None:
                    shifted = input_ids[:, :-1]
                    start_tokens = torch.full(
                        (input_ids.shape[0], 1),
                        decoder_start_token_id,
                        dtype=input_ids.dtype,
                        device=input_ids.device,
                    )
                    kwargs["decoder_input_ids"] = torch.cat([start_tokens, shifted], dim=1)
                else:
                    kwargs["decoder_input_ids"] = input_ids

            # Tell PosEmbedBridge to expand batch=1 position_ids to full batch.
            if hasattr(self, "pos_embed"):
                self.pos_embed._current_batch_size = input_ids.shape[0]

            # Handle pixel_values for multimodal and vision models
            if pixel_values is not None:
                if not (
                    getattr(self.cfg, "is_multimodal", False)
                    or getattr(self.cfg, "is_visual_model", False)
                ):
                    raise ValueError(
                        "pixel_values can only be passed to multimodal or vision models "
                        "(cfg.is_multimodal or cfg.is_visual_model must be True)"
                    )
                kwargs["pixel_values"] = pixel_values

            # Handle input_values for audio models
            if input_values is not None:
                if not getattr(self.cfg, "is_audio_model", False):
                    raise ValueError(
                        "input_values can only be passed to audio models "
                        "(cfg.is_audio_model must be True)"
                    )
                kwargs["input_values"] = input_values

            if is_audio_seq2seq:
                if input_values is not None:
                    raise ValueError(
                        "Audio seq2seq models take the audio features tensor as `input` "
                        f"(passed to the model as {self.adapter.audio_input_name!r}), "
                        "not input_values."
                    )
                if "decoder_input_ids" not in kwargs and labels is None:
                    raise ValueError(
                        "Audio seq2seq models require decoder_input (decoder token ids, "
                        "e.g. the start-of-transcript prompt) or labels."
                    )
                assert isinstance(input, torch.Tensor)  # str/list input is rejected above
                n_clips = input.shape[0]
                decoder_input_ids = kwargs.get("decoder_input_ids")
                if isinstance(decoder_input_ids, torch.Tensor):
                    kwargs["decoder_input_ids"] = self._align_decoder_batch(
                        decoder_input_ids, n_clips, "decoder_input"
                    )
                if labels is not None:
                    labels = self._align_decoder_batch(labels, n_clips, "labels")
                    kwargs["labels"] = labels
                decoder_attention_mask = kwargs.get("decoder_attention_mask")
                if isinstance(decoder_attention_mask, torch.Tensor):
                    kwargs["decoder_attention_mask"] = self._align_decoder_batch(
                        decoder_attention_mask, n_clips, "decoder_attention_mask"
                    )
                kwargs[self.adapter.audio_input_name] = input
                result = self._driver.forward(**kwargs)
            # Audio models use input_values (waveform), not input_ids
            elif getattr(self.cfg, "is_audio_model", False):
                if input_values is not None:
                    result = self._driver.forward(**kwargs)
                elif isinstance(input, torch.Tensor):
                    kwargs["input_values"] = input
                    result = self._driver.forward(**kwargs)
                else:
                    raise ValueError(
                        "Audio models require tensor input (raw waveform). "
                        "Pass a torch.Tensor or use input_values parameter."
                    )
            elif getattr(self.cfg, "is_visual_model", False):
                # "pixel_values" may already be in kwargs from the "if pixel_values is not None:"
                # gate above (explicit pixel_values=... call); otherwise treat `input` itself as
                # the image tensor, matching how the audio branch treats `input` as the waveform.
                if "pixel_values" not in kwargs:
                    if isinstance(input, torch.Tensor):
                        kwargs["pixel_values"] = input
                    else:
                        raise ValueError(
                            "Visual models require tensor input (pixel values). "
                            "Pass a torch.Tensor as `input` or use the pixel_values parameter."
                        )
                result = self._driver.forward(**kwargs)
            elif _is_inputs_embeds:
                result = self._driver.forward(inputs_embeds=input_ids, **kwargs)
            else:
                # By keyword so kw-only ``input_ids`` drivers don't TypeError.
                result = self._driver.forward(input_ids=input_ids, **kwargs)
            output = result.raw_output
            # No-op for HF (its hooks already fired); load-bearing for vLLM/Inspect.
            if result.captured:
                self._replay_captures(result.captured)
            # Convert TensorLike to torch at the boundary; let weird shapes
            # (audio/CTC dataclasses, tuple-of-tuples) pass through unchanged —
            # downstream return_type branches catch them with specific errors.
            logits = result.logits
            if isinstance(logits, torch.Tensor):
                pass
            elif logits is not None and isinstance(logits, TensorLike):
                logits = to_torch(logits)
            # Stash only the cache object (not the full output) for generate().
            if getattr(self, "_capture_hf_cache", False):
                # The KV replay feeds this back as past_key_values. SSMs reach it from transformers
                # 5.24 (huggingface/transformers#50585 renamed cache_params to cache); before
                # that they recompute each step.
                self._last_hf_cache = _output_cache(output, ("cache", "past_key_values"))
            if return_type == "logits_and_cache":
                return (logits, _output_cache(output))
            if is_encoder_decoder and return_type in ("loss", "both"):
                assert isinstance(
                    logits, torch.Tensor
                ), f"Expected seq2seq logits tensor, got {type(logits)}"
                assert isinstance(labels, torch.Tensor)
                return self._finalize_seq2seq_return(
                    return_type,
                    logits,
                    labels,
                    output,
                    loss_per_token=loss_per_token,
                )
            return self._finalize_return(
                return_type,
                logits,
                input_ids,
                attention_mask=(
                    attention_mask if attention_mask is not None else _loss_attention_mask
                ),
                labels=labels,
                is_audio_model=getattr(self.cfg, "is_audio_model", False),
                is_visual_model=getattr(self.cfg, "is_visual_model", False),
                inputs_embeds_was_used=_is_inputs_embeds,
                loss_per_token=loss_per_token,
            )
        except StopAtLayerException as e:
            # Execution stopped at the requested layer
            return e.layer_output
        finally:
            # Clean up state that may be inconsistent after StopAtLayerException
            if final_stop_handle is not None:
                final_stop_handle.remove()
            if stop_at_layer is not None:
                for bl_name in (
                    "blocks",
                    "encoder_blocks",
                    "decoder_blocks",
                    "L_blocks",
                    "H_blocks",
                ):
                    if hasattr(self, bl_name):
                        for block in getattr(self, bl_name):
                            block._stop_at_layer_idx = None

                # Clear any stale KV cache — layers after the stop point didn't
                # execute, so the cache is incomplete and would corrupt subsequent
                # generate() calls that expect a full cache.
                if hasattr(self, "_last_hf_cache"):
                    del self._last_hf_cache

            if start_at_layer is not None:
                self._teardown_start_at_layer()

    @staticmethod
    def _align_decoder_batch(ids: torch.Tensor, n_clips: int, name: str) -> torch.Tensor:
        """Line decoder ids or masks up with the audio batch: one row per clip, or one shared row.

        HF does not check this, and a single row against several clips returns one row
        of logits that matches none of them.
        """
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
        if ids.shape[0] == n_clips:
            return ids
        if ids.shape[0] == 1:
            return ids.repeat(n_clips, 1)
        raise ValueError(
            f"{name} has batch size {ids.shape[0]} but the audio features have {n_clips}; "
            "pass one row per clip, or a single row shared by every clip."
        )

    def _audio_generation_inputs(
        self, input: Any, kwargs: Dict[str, Any], max_new_tokens: int
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Audio features, decoder prompt and timestamp flag for audio seq2seq generation.

        The prompt is ``decoder_input`` if given. Otherwise it is built as HF's Whisper
        generate builds it: <|startoftranscript|>, the language (``language``, else
        ``generation_config.language``, else detected from the audio on a multilingual
        checkpoint), the task (``task``, else ``generation_config.task``, default
        transcribe), and <|notimestamps|> unless ``return_timestamps`` (else
        ``generation_config.return_timestamps``). A tokenizer whose prefix already names a
        language (``tokenizer.set_prefix_tokens``) supplies the prompt when neither the
        call nor the generation config sets language or task, as does a checkpoint
        without language tokens.
        """
        if not (isinstance(input, torch.Tensor) and input.is_floating_point()):
            raise ValueError(
                "Audio seq2seq generation takes the audio features tensor (e.g. Whisper's "
                "log-mel input_features) as input, not text or token ids. Pass the "
                "decoder prompt as decoder_input."
            )
        features = input.to(self.cfg.device)
        language = kwargs.pop("language", None)
        task = kwargs.pop("task", None)
        return_timestamps = kwargs.pop("return_timestamps", None)
        if return_timestamps is None:
            generation_config = getattr(self.original_model, "generation_config", None)
            return_timestamps = getattr(generation_config, "return_timestamps", None)
        return_timestamps = bool(return_timestamps)
        prompt = kwargs.pop("decoder_input", None)
        if prompt is None:
            prompt = kwargs.pop("decoder_input_ids", None)
        if prompt is not None and (language is not None or task is not None):
            raise ValueError(
                "Pass the decoder prompt either as decoder_input or through language and "
                "task, not both."
            )
        if prompt is None:
            prompt = self._audio_decoder_prompt(features, language, task, return_timestamps)
        prompt = self._align_decoder_batch(
            torch.as_tensor(prompt, device=self.cfg.device), features.shape[0], "decoder_input"
        )
        if prompt.shape[1] + max_new_tokens > self.cfg.n_ctx:
            raise ValueError(
                f"The decoder prompt ({prompt.shape[1]} tokens) plus max_new_tokens "
                f"({max_new_tokens}) exceeds the decoder's {self.cfg.n_ctx} positions."
            )
        return features, prompt, return_timestamps

    def _audio_decoder_prompt(
        self,
        features: torch.Tensor,
        language: Optional[Union[str, Sequence[str]]],
        task: Optional[str],
        return_timestamps: bool,
    ) -> torch.Tensor:
        """The default decoder prompt for audio seq2seq generation; see
        :meth:`_audio_generation_inputs`."""
        generation_config = getattr(self.original_model, "generation_config", None)
        lang_to_id = getattr(generation_config, "lang_to_id", None) or {}
        task_to_id = getattr(generation_config, "task_to_id", None) or {}
        no_timestamps = getattr(generation_config, "no_timestamps_token_id", None)
        start = getattr(generation_config, "decoder_start_token_id", None)
        if start is None:
            start = self.cfg.decoder_start_token_id
        if start is None:
            raise ValueError("Audio seq2seq generation needs a decoder_start_token_id.")
        tokenizer_language = getattr(self.tokenizer, "language", None)

        if (language is not None or task is not None) and not lang_to_id:
            raise ValueError(
                "This checkpoint's generation config has no language tokens (an English-only "
                "model), so language and task do not apply."
            )
        if lang_to_id:
            if language is None:
                language = getattr(generation_config, "language", None)
            if task is None:
                task = getattr(generation_config, "task", None)
        if not lang_to_id or (language is None and task is None and tokenizer_language):
            prefix = list(getattr(self.tokenizer, "prefix_tokens", None) or [start])
            if return_timestamps and prefix and prefix[-1] == no_timestamps:
                prefix = prefix[:-1]
            return torch.tensor([prefix])

        if task is not None and task not in task_to_id:
            raise ValueError(f"task must be one of {sorted(task_to_id)}, got {task!r}")

        # HF's rules (WhisperGenerationMixin._retrieve_init_tokens): with neither language
        # nor task, the checkpoint's forced_decoder_ids extend the prompt; real checkpoints
        # force [[1, None], [2, <|transcribe|>]], where None means detect the language.
        init: list[Optional[int]] = [start]
        if language is None and task is None:
            forced = getattr(generation_config, "forced_decoder_ids", None) or getattr(
                self.original_model.config, "forced_decoder_ids", None
            )
            for position, token in forced or []:
                if position != len(init):
                    break
                init.append(token)

        batch = features.shape[0]
        if language is not None:
            languages = [language] * batch if isinstance(language, str) else list(language)
            if len(languages) != batch:
                raise ValueError(
                    f"language has {len(languages)} entries but the audio features have "
                    f"{batch} clips; pass one language, or one per clip."
                )
            lang_ids = [self._whisper_language_id(lang, lang_to_id) for lang in languages]
        elif len(init) <= 1 or init[1] is None:
            detected = self._detect_audio_language(features, start, list(lang_to_id.values()))
            lang_ids = detected.tolist()
        else:
            lang_ids = [cast(int, init[1])] * batch

        task_ids = set(task_to_id.values())
        rows = []
        for lang_id in lang_ids:
            row = [start, lang_id] + init[2:]
            if task is not None:
                if any(token in task_ids for token in row):
                    row = [task_to_id[task] if token in task_ids else token for token in row]
                else:
                    row.append(task_to_id[task])
            elif language is not None and "transcribe" in task_to_id:
                if not any(token in task_ids for token in row):
                    row.append(task_to_id["transcribe"])
            if not return_timestamps and no_timestamps is not None and row[-1] != no_timestamps:
                row.append(no_timestamps)
            elif return_timestamps and row[-1] == no_timestamps:
                row = row[:-1]
            rows.append([token for token in row if token is not None])
        return torch.tensor(rows)

    @staticmethod
    def _whisper_language_id(language: str, lang_to_id: Dict[str, int]) -> int:
        """A language token id from a code ("en"), a name ("english") or a token ("<|en|>")."""
        from transformers.models.whisper.tokenization_whisper import TO_LANGUAGE_CODE

        name = language.lower()
        if name in lang_to_id:
            token = name
        elif name in TO_LANGUAGE_CODE:
            token = f"<|{TO_LANGUAGE_CODE[name]}|>"
        else:
            token = f"<|{name}|>"
        if token not in lang_to_id:
            raise ValueError(f"Unsupported language {language!r} for this checkpoint.")
        return lang_to_id[token]

    def _detect_audio_language(
        self, features: torch.Tensor, start: int, language_ids: list[int]
    ) -> torch.Tensor:
        """The most likely language token per clip, as HF's Whisper ``detect_language`` picks
        it; one forward through the bridge, so encoder and decoder hooks fire on it."""
        start_ids = torch.full((features.shape[0], 1), start, device=features.device)
        with torch.no_grad():
            logits = self(features, decoder_input=start_ids)[:, -1]
        allowed = torch.full_like(logits, float("-inf"))
        allowed[:, language_ids] = 0.0
        return (logits + allowed).argmax(dim=-1)

    def _setup_start_at_layer(self, input: Any, start_at_layer: int) -> torch.Tensor:
        """Arm residual-stream injection at block ``start_at_layer``.

        ``input`` is the residual entering that block. It is returned (batch-promoted)
        to drive the HF forward as ``inputs_embeds`` so position ids / attention mask
        are computed for the right sequence length; block ``start_at_layer`` then swaps
        it back in for its own input, discarding whatever blocks 0..k-1 produced.
        """
        if getattr(self.cfg, "is_visual_model", False):
            raise NotImplementedError(
                "start_at_layer is not supported for vision models: the residual "
                "re-entry path assumes token inputs_embeds."
            )
        if getattr(self.cfg, "is_audio_model", False):
            raise NotImplementedError(
                "start_at_layer is not supported for audio models: audio encoders "
                "process waveforms through convolutional feature extraction before "
                "the transformer blocks, making residual-stream injection infeasible."
            )
        for alt in ("encoder_blocks", "decoder_blocks", "L_blocks", "H_blocks"):
            if hasattr(self, alt):
                raise NotImplementedError(
                    "start_at_layer is only supported on the standard 'blocks' stack, "
                    f"not {alt!r}."
                )
        if not self._has_registered_blocks():
            raise NotImplementedError("start_at_layer requires a 'blocks' stack.")

        if not (isinstance(input, torch.Tensor) and input.is_floating_point()):
            raise ValueError(
                "start_at_layer requires a residual-stream tensor [batch, pos, d_model]; "
                f"got {type(input).__name__}. Capture it from a prior run_with_cache "
                "(e.g. cache['blocks.k.hook_in'])."
            )
        residual = input if input.ndim == 3 else input.unsqueeze(0)
        n_blocks = len(self.blocks)
        if start_at_layer < 0:
            start_at_layer += n_blocks
        if not 0 <= start_at_layer < n_blocks:
            raise ValueError(f"start_at_layer={start_at_layer} out of range [0, {n_blocks}).")
        start_block = self.blocks[start_at_layer]
        if not callable(getattr(start_block, "_maybe_inject_start_residual", None)):
            raise NotImplementedError(
                f"start_at_layer is not supported on {type(start_block).__name__} blocks: "
                "they carry no single residual stream to swap the caller's tensor in for."
            )
        # The returned tensor is fed to HF as inputs_embeds; stash a clone so an
        # architecture that mutates inputs_embeds in place can't corrupt the value
        # block ``start_at_layer`` swaps back in.
        injected = residual.clone()
        start_block._start_at_layer_idx = start_at_layer
        start_block._start_residual = injected
        return residual

    def _teardown_start_at_layer(self) -> None:
        """Clear the residual-injection state set by ``_setup_start_at_layer``."""
        if hasattr(self, "blocks"):
            for block in self.blocks:
                block._start_at_layer_idx = None
                block._start_residual = None

    # loss_fn inherited from BridgeCore

    def _resolve_stopping_criteria(
        self,
        stop_strings: Optional[Union[str, List[str]]],
        stopping_criteria: Optional[Any],
    ) -> Optional[Any]:
        """Combine ``stop_strings`` and ``stopping_criteria`` into one StoppingCriteriaList.

        Returns ``None`` when neither is supplied (or both reduce to no-ops),
        so callers can cheaply check whether any extra stop signal is active.
        ``stop_strings`` is turned into a HuggingFace ``StopStringCriteria`` (which reproduces
        HF's exact partial-token-aware, end-anchored matching: it fires when the stop string
        ends the generated text, even if the string straddles token boundaries) and therefore
        requires a tokenizer.
        A user-supplied ``stopping_criteria`` may be a single ``StoppingCriteria``,
        a list of them, or a ``StoppingCriteriaList``.

        Raises:
            ValueError: if ``stop_strings`` is supplied without a tokenizer.
            TypeError: if ``stopping_criteria`` is not a ``StoppingCriteria``, a
                list/tuple of them, or a ``StoppingCriteriaList``.
        """
        if stop_strings is None and stopping_criteria is None:
            return None

        from transformers import (  # local import: matches the file's transformers usage
            StoppingCriteria,
            StoppingCriteriaList,
            StopStringCriteria,
        )

        criteria = StoppingCriteriaList()

        if stop_strings is not None:
            strings = [stop_strings] if isinstance(stop_strings, str) else list(stop_strings)
            strings = [s for s in strings if s]  # drop empty strings (HF errors on them)
            if strings:
                if self.tokenizer is None:
                    raise ValueError(
                        "stop_strings requires a tokenizer (stop strings are detected by "
                        "matching against the tokenizer vocabulary), but this TransformerBridge "
                        "has no tokenizer. Pass a stopping_criteria callable that operates on "
                        "token ids instead, or use hf_generate()."
                    )
                criteria.append(StopStringCriteria(tokenizer=self.tokenizer, stop_strings=strings))

        if stopping_criteria is not None:
            if isinstance(stopping_criteria, StoppingCriteriaList):
                criteria.extend(stopping_criteria)
            elif isinstance(stopping_criteria, (list, tuple)):
                criteria.extend(stopping_criteria)
            elif isinstance(stopping_criteria, StoppingCriteria):
                criteria.append(stopping_criteria)
            else:
                raise TypeError(
                    "stopping_criteria must be a transformers.StoppingCriteria, a list of "
                    f"them, or a StoppingCriteriaList, but got {type(stopping_criteria).__name__}."
                )

        return criteria if len(criteria) > 0 else None

    def _encdec_ngram_processor(self) -> Optional[Any]:
        """generation_config.no_repeat_ngram_size as transformers' own
        processor, or None. HF applies it by default; parity for models whose
        greedy decode needs it to escape token attractors."""
        size = getattr(
            getattr(self.original_model, "generation_config", None),
            "no_repeat_ngram_size",
            None,
        )
        if not size:
            return None
        from transformers.generation.logits_process import NoRepeatNGramLogitsProcessor

        return NoRepeatNGramLogitsProcessor(size)

    def _encdec_forced_eos_token_id(self) -> Optional[int]:
        """generation_config.forced_eos_token_id, or None. HF forces EOS as the
        final token when max length is reached; BART-family configs set it by
        default and their summaries otherwise end mid-sentence."""
        value = getattr(
            getattr(self.original_model, "generation_config", None),
            "forced_eos_token_id",
            None,
        )
        return value if isinstance(value, int) else None

    def _encdec_suppress_processors(self, prompt_length: int) -> list[Any]:
        """generation_config.suppress_tokens / begin_suppress_tokens as transformers'
        own processors. HF applies both by default; Whisper sets them so greedy
        decoding neither emits its non-speech symbols nor ends before any text."""
        generation_config = getattr(self.original_model, "generation_config", None)
        device = str(self.cfg.device or "cpu")
        processors: list[Any] = []
        suppress = getattr(generation_config, "suppress_tokens", None)
        if suppress:
            from transformers.generation.logits_process import (
                SuppressTokensLogitsProcessor,
            )

            processors.append(SuppressTokensLogitsProcessor(suppress, device=device))
        begin_suppress = getattr(generation_config, "begin_suppress_tokens", None)
        if begin_suppress:
            from transformers.generation.logits_process import (
                SuppressTokensAtBeginLogitsProcessor,
            )

            processors.append(
                SuppressTokensAtBeginLogitsProcessor(begin_suppress, prompt_length, device=device)
            )
        return processors

    def _whisper_timestamp_processor(self, prompt_length: int) -> Any:
        """HF's Whisper timestamp rules for return_timestamps: timestamps come in pairs,
        never decrease, and the first is at most max_initial_timestamp_index."""
        generation_config = getattr(self.original_model, "generation_config", None)
        if (
            generation_config is None
            or getattr(generation_config, "no_timestamps_token_id", None) is None
        ):
            raise ValueError(
                "return_timestamps needs generation_config.no_timestamps_token_id, which "
                "this checkpoint does not set."
            )
        from transformers.generation.logits_process import (
            WhisperTimeStampLogitsProcessor,
        )

        return WhisperTimeStampLogitsProcessor(generation_config, begin_index=prompt_length)

    def _encoder_decoder_setup(
        self,
        input_tokens: torch.Tensor,
        forced_bos_token_id: Optional[int],
        decoder_prompt: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[int]]:
        """Share decoder initialization and length defaults across generation paths.

        ``decoder_prompt`` replaces the decoder_start seed (audio seq2seq models start
        from a multi-token prompt such as Whisper's <|startoftranscript|> prefix).
        """
        config = self.original_model.config
        generation_config = getattr(self.original_model, "generation_config", None)
        if forced_bos_token_id is None:
            # HF defaults such as bart-large-cnn's forced BOS apply to both loops.
            forced_bos_token_id = getattr(generation_config, "forced_bos_token_id", None)
        min_decoder_length = getattr(generation_config, "min_length", None)
        if decoder_prompt is not None:
            return decoder_prompt, min_decoder_length
        start = getattr(config, "decoder_start_token_id", None)
        if start is None:
            # HF falls back to BOS, then EOS; IndicBART starts decoding from EOS.
            start = getattr(config, "bos_token_id", None)
            if start is None:
                start = getattr(config, "eos_token_id", None)
            if isinstance(start, (list, tuple)):
                start = start[0]
            if start is None:
                start = 0
        seed = torch.full(
            (input_tokens.shape[0], 1),
            start,
            dtype=input_tokens.dtype,
            device=input_tokens.device,
        )
        if forced_bos_token_id is not None:
            # Multilingual seq2seq selects the target language after decoder_start.
            forced = torch.full_like(seed, forced_bos_token_id)
            seed = torch.cat([seed, forced], dim=1)
        return seed, min_decoder_length

    def _set_decode_step_position_ids(
        self,
        forward_kwargs: Dict[str, Any],
        running_attention_mask: Optional[torch.Tensor],
        current_tokens: torch.Tensor,
    ) -> None:
        """Give a cached one-token decode step the new token's ``position_ids``."""
        # Slice explicit positions too; only derived positions use the
        # model-compatibility gate.
        if "position_ids" in forward_kwargs:
            forward_kwargs["position_ids"] = forward_kwargs["position_ids"][:, -1:]
        # Both the mask-derived position and the last-index fallback sit behind the
        # gate: a model that refuses derived positions would otherwise be handed
        # pad-counting positions.
        elif self._accepts_derived_position_ids():
            if running_attention_mask is not None:
                # The last index counts pad slots, so it is wrong for a left-padded
                # prompt. Derive the new token's position from the mask instead.
                forward_kwargs["position_ids"] = utils.get_offset_position_ids(
                    0, running_attention_mask.long()
                )[:, -1:]
            else:
                forward_kwargs["position_ids"] = torch.full(
                    (current_tokens.shape[0], 1),
                    current_tokens.shape[1] - 1,
                    dtype=torch.long,
                    device=current_tokens.device,
                )

    def _generate_tokens(
        self,
        current_tokens: torch.Tensor,
        input_tokens: torch.Tensor,
        batch_size: int,
        *,
        max_new_tokens: int,
        do_sample: bool,
        top_k: Optional[int],
        top_p: Optional[float],
        temperature: float,
        freq_penalty: float,
        repetition_penalty: float,
        stop_at_eos: bool,
        stop_tokens: List[int],
        eos_token_for_padding: int,
        finished_sequences: torch.Tensor,
        use_past_kv_cache: bool,
        use_stateful_cache: bool,
        mamba_cache: Any,
        mamba_conv_kernel: int,
        is_encoder_decoder: bool,
        batched_prompt_mask: Optional[torch.Tensor],
        _generate_from_embeds: bool,
        encoder_input: Optional[torch.Tensor],
        decoder_tokens: Optional[torch.Tensor],
        generated_token_ids: Optional[List[torch.Tensor]],
        pixel_values: Optional[torch.Tensor],
        multimodal_kwargs: Dict[str, Any],
        verbose: bool,
        stopping_criteria_list: Optional[Any] = None,
        initial_attention_mask: Optional[torch.Tensor] = None,
        min_decoder_length: Optional[int] = None,
        ngram_processor: Optional[Any] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        forced_eos_token_id: Optional[int] = None,
        suppress_processors: Sequence[Any] = (),
        encoder_outputs: Optional[Any] = None,
        prompt_position_ids: Optional[torch.Tensor] = None,
    ) -> Generator[Tuple[torch.Tensor, torch.Tensor, bool], None, None]:
        """Core generation loop. Yields (sampled_tokens, raw_logits, all_finished) per step.

        Owns the forward pass, sampling, stop handling (EOS and any
        ``stopping_criteria_list``), token accumulation, and KV cache management. Callers
        are responsible for try/finally cleanup of ``_capture_hf_cache``.

        ``stopping_criteria_list`` (from ``_resolve_stopping_criteria``) is evaluated on
        the running sequence each step and folded into the finished-sequence mask alongside
        EOS, so when it is ``None`` the loop runs the EOS-only path unchanged.
        """
        last_prompt_positions = None
        if (
            initial_attention_mask is not None
            and not is_encoder_decoder
            and not use_stateful_cache
            and not _generate_from_embeds
            and pixel_values is None
            and not multimodal_kwargs
        ):
            columns = torch.arange(
                initial_attention_mask.shape[1], device=initial_attention_mask.device
            )
            last_prompt_positions = columns.masked_fill(initial_attention_mask == 0, -1).amax(
                dim=-1
            )
            if bool((last_prompt_positions < 0).any()):
                raise ValueError("Each prompt row must have at least one attended token.")

        _hf_kv_cache = None
        # A prior multimodal forward caches mrope deltas on the wrapped model, and a
        # text-only generation would inherit them through the KV-cache position path
        # (HF's own generate recomputes them at prefill; driving forward() directly
        # makes that reset this loop's job).
        base = getattr(self.original_model, "base_model", self.original_model)
        if getattr(base, "rope_deltas", None) is not None:
            base.rope_deltas = None
        # A row may finish via EOS and/or any of the configured stopping criteria.
        any_stop_active = stop_at_eos or stopping_criteria_list is not None

        # Models that own their position derivation (the gate refuses them) cache
        # mRoPE deltas on the module between calls; a text-only prefill never
        # refreshes them, so a stale delta from an earlier multimodal forward gets
        # added to every cached-step position. HF's generate recomputes them at
        # prefill via prepare_inputs_for_generation, which this loop bypasses —
        # so match it by clearing before the prompt pass. A multimodal prefill
        # recomputes its own fresh deltas regardless.
        if not self._accepts_derived_position_ids():
            underlying = getattr(self, "original_model", None)
            for module in (
                underlying,
                getattr(underlying, "model", None),
                getattr(underlying, "language_model", None),
            ):
                if module is not None and hasattr(module, "rope_deltas"):
                    module.rope_deltas = None

        # Pure-SSM models (Mamba-1/2) take the stateful cache as `cache_params`;
        # modern hybrids (Bamba, NemotronH, FalconH1) take `past_key_values` and
        # would receive a duplicate cache_params via **kwargs cascade otherwise.
        # transformers >= 5.24 names it `cache` on both.
        stateful_cache_kwarg = "cache_params"
        if use_stateful_cache:
            forward_params = inspect.signature(self.original_model.forward).parameters
            if "cache" in forward_params:
                stateful_cache_kwarg = "cache"
            elif "cache_params" not in forward_params:
                stateful_cache_kwarg = "past_key_values"

        # Vision models apply their own per-step token_type_ids rules (Gemma 3 drops
        # them after prefill), so only text generation carries them past the prompt.
        prompt_token_type_ids = multimodal_kwargs.get("token_type_ids")
        if pixel_values is not None or not isinstance(prompt_token_type_ids, torch.Tensor):
            prompt_token_type_ids = None

        for gen_step_idx in tqdm.tqdm(range(max_new_tokens), disable=not verbose):
            with torch.no_grad():
                if is_encoder_decoder:
                    assert encoder_input is not None
                    encdec_kwargs: Dict[str, Any] = {}
                    if encoder_attention_mask is not None:
                        encdec_kwargs["attention_mask"] = encoder_attention_mask.to(
                            encoder_input.device
                        )
                    if encoder_outputs is not None:
                        encdec_kwargs["encoder_outputs"] = encoder_outputs
                    logits = self(
                        encoder_input,
                        return_type="logits",
                        decoder_input=decoder_tokens,
                        **encdec_kwargs,
                    )
                else:
                    forward_kwargs: Dict[str, Any] = {}
                    # A prompt mask covers only the prompt, so extend it by one
                    # attended column per token generated so far. position_ids are
                    # left to forward(), which derives them from the mask for the
                    # models that can take them.
                    running_attention_mask: Optional[torch.Tensor] = None
                    if initial_attention_mask is not None:
                        running_attention_mask = _extend_prompt_attention_mask(
                            initial_attention_mask, current_tokens
                        )
                        forward_kwargs["attention_mask"] = running_attention_mask
                    # Compute attention mask and position_ids for batched
                    # inputs with padding.
                    if initial_attention_mask is None and batched_prompt_mask is not None:
                        attn_mask = _extend_prompt_attention_mask(
                            batched_prompt_mask, current_tokens
                        )
                        forward_kwargs["attention_mask"] = attn_mask
                        # Same target gate as the forward() path: the mask is safe
                        # for every model, the derived positions are not (#1626).
                        if self._accepts_derived_position_ids():
                            position_ids = attn_mask.long().cumsum(-1) - 1
                            position_ids.masked_fill_(attn_mask == 0, 1)
                            forward_kwargs["position_ids"] = position_ids
                    if gen_step_idx == 0:
                        if pixel_values is not None:
                            forward_kwargs["pixel_values"] = pixel_values
                        if multimodal_kwargs:
                            forward_kwargs.update(multimodal_kwargs)
                    if prompt_token_type_ids is not None:
                        forward_kwargs["token_type_ids"] = _extend_prompt_token_type_ids(
                            prompt_token_type_ids, current_tokens
                        )
                    if prompt_position_ids is not None:
                        forward_kwargs["position_ids"] = _extend_prompt_position_ids(
                            prompt_position_ids, current_tokens, initial_attention_mask
                        )
                    if use_stateful_cache:
                        forward_kwargs[stateful_cache_kwarg] = mamba_cache
                        forward_kwargs["use_cache"] = True
                        if gen_step_idx == 0:
                            # Mamba's conv-window warmup positions vs standard
                            # full-prompt positions for past_key_values hybrids.
                            prefill_len = (
                                mamba_conv_kernel
                                if stateful_cache_kwarg == "cache_params"
                                else current_tokens.shape[1]
                            )
                            cache_position = torch.arange(0, prefill_len, device=self.cfg.device)
                            forward_kwargs["cache_position"] = cache_position
                            logits = self(
                                current_tokens,
                                return_type="logits",
                                **forward_kwargs,
                            )
                        else:
                            if not self.adapter.stateful_decode_takes_attention_mask:
                                forward_kwargs.pop("attention_mask", None)
                            input_seq_pos = input_tokens.shape[1] + gen_step_idx - 1
                            cache_position = torch.tensor([input_seq_pos], device=self.cfg.device)
                            forward_kwargs["cache_position"] = cache_position
                            if stateful_cache_kwarg == "cache_params":
                                # As HF's generate does for pure SSMs: the one-token step
                                # would otherwise mask with the full running-length mask.
                                forward_kwargs.pop("attention_mask", None)
                            # HF >= 5.4 ignores cache_position; Bamba then puts the token at 0.
                            self._set_decode_step_position_ids(
                                forward_kwargs, running_attention_mask, current_tokens
                            )
                            logits = self(
                                current_tokens[:, -1:],
                                return_type="logits",
                                **forward_kwargs,
                            )
                    elif use_past_kv_cache:
                        forward_kwargs["use_cache"] = True
                        if _hf_kv_cache is not None:
                            forward_kwargs["past_key_values"] = _hf_kv_cache
                            # HF v5 + macOS-arm64 NaNs when these are inferred
                            # from cache state alone. Mirror HF generate(): pass
                            # both an (batch, total_len) attention_mask and a
                            # (batch, 1) position_ids for the new token.
                            batch_size = current_tokens.shape[0]
                            total_len = current_tokens.shape[1]
                            device = current_tokens.device
                            if "attention_mask" not in forward_kwargs:
                                forward_kwargs["attention_mask"] = torch.ones(
                                    (batch_size, total_len),
                                    dtype=torch.long,
                                    device=device,
                                )
                            if "token_type_ids" in forward_kwargs:
                                forward_kwargs["token_type_ids"] = forward_kwargs["token_type_ids"][
                                    :, -1:
                                ]
                            self._set_decode_step_position_ids(
                                forward_kwargs, running_attention_mask, current_tokens
                            )
                            if not self.adapter.stateful_decode_takes_attention_mask:
                                # As in the stateful branch: Mamba's one-token step takes no mask.
                                forward_kwargs.pop("attention_mask", None)
                            logits = self(
                                current_tokens[:, -1:],
                                return_type="logits",
                                **forward_kwargs,
                            )
                        else:
                            logits = self(
                                current_tokens,
                                return_type="logits",
                                **forward_kwargs,
                            )
                    else:
                        logits = self(current_tokens, return_type="logits", **forward_kwargs)
                    if use_past_kv_cache and hasattr(self, "_last_hf_cache"):
                        _hf_kv_cache = self._last_hf_cache or _hf_kv_cache
                        del self._last_hf_cache
                raw_logits = logits[:, -1, :]
                if gen_step_idx == 0 and last_prompt_positions is not None:
                    # Decode from the last real prompt token, not a right pad.
                    rows = torch.arange(logits.shape[0], device=logits.device)
                    raw_logits = logits[rows, last_prompt_positions.to(logits.device), :]
                # Clone so processors may edit scores in place without leaking into raw_logits.
                final_logits = raw_logits.clone()

                # Sample next token
                penalty_tokens = (
                    torch.stack(generated_token_ids, dim=1)
                    if _generate_from_embeds and generated_token_ids
                    else None
                )
                # transformers' own NoRepeatNGramLogitsProcessor, honoring
                # generation_config (bart-large-cnn pins 3; without it greedy
                # decoding falls into a BOS attractor and emits nothing).
                if ngram_processor is not None and decoder_tokens is not None:
                    final_logits = ngram_processor(decoder_tokens, final_logits)
                if decoder_tokens is not None:
                    for processor in suppress_processors:
                        final_logits = processor(decoder_tokens, final_logits)
                # HF's generate() suppresses EOS below generation_config.min_length
                # (bart-large-cnn pins 56); without this the loop can EOS on step
                # one and emit an empty summary.
                if (
                    min_decoder_length is not None
                    and is_encoder_decoder
                    and decoder_tokens is not None
                    and decoder_tokens.shape[1] < min_decoder_length
                    and stop_tokens
                ):
                    final_logits[:, stop_tokens] = float("-inf")
                # Force EOS as the last allowed token, applied after the other
                # processors so it wins — the same ordering HF uses for
                # ForcedEOSTokenLogitsProcessor.
                if forced_eos_token_id is not None and gen_step_idx == max_new_tokens - 1:
                    final_logits = torch.full_like(final_logits, float("-inf"))
                    final_logits[:, forced_eos_token_id] = 0.0
                if do_sample:
                    sampled_tokens = utils.sample_logits(
                        final_logits,
                        top_k=top_k,
                        top_p=top_p,
                        temperature=temperature,
                        freq_penalty=freq_penalty,
                        repetition_penalty=repetition_penalty,
                        tokens=(
                            penalty_tokens
                            if _generate_from_embeds
                            else (decoder_tokens if is_encoder_decoder else current_tokens)
                        ),
                    ).to(self.cfg.device)
                else:
                    sampled_tokens = utils.sample_logits(
                        final_logits,
                        temperature=0.0,
                        # Greedy ignores the penalty but still validates it.
                        freq_penalty=freq_penalty,
                        repetition_penalty=repetition_penalty,
                        tokens=(
                            penalty_tokens
                            if _generate_from_embeds
                            else (decoder_tokens if is_encoder_decoder else current_tokens)
                        ),
                    ).to(self.cfg.device)

                # Freeze rows that finished on an earlier step so they stop emitting
                # real tokens. Applies to every active stop mechanism, not just EOS.
                if any_stop_active:
                    sampled_tokens[finished_sequences] = eos_token_for_padding

                # Fold this step's EOS matches into the finished mask.
                if stop_at_eos:
                    finished_sequences.logical_or_(
                        torch.isin(
                            sampled_tokens.to(self.cfg.device),
                            torch.tensor(stop_tokens).to(self.cfg.device),
                        )
                    )

                # Update token sequences
                if is_encoder_decoder:
                    assert decoder_tokens is not None
                    decoder_tokens = torch.cat([decoder_tokens, sampled_tokens.unsqueeze(1)], dim=1)
                elif _generate_from_embeds:
                    assert generated_token_ids is not None
                    generated_token_ids.append(sampled_tokens)
                    embed_fn = self.original_model.get_input_embeddings()  # type: ignore[operator]
                    assert embed_fn is not None
                    new_embed = embed_fn(sampled_tokens.unsqueeze(1)).to(current_tokens.dtype)
                    current_tokens = torch.cat([current_tokens, new_embed], dim=1)
                else:
                    current_tokens = torch.cat([current_tokens, sampled_tokens.unsqueeze(1)], dim=1)

                # Fold stop_strings / stopping_criteria into the finished mask. They are
                # evaluated on the full running sequence (prompt + everything generated so
                # far, including the token just appended) with this step's logits as the
                # scores argument, matching transformers' StoppingCriteria contract. The
                # combined list returns a per-row bool [batch] OR-ing every criterion.
                # generate()/generate_stream() guarantee this is plain decoder-only token
                # generation, so current_tokens is the running token sequence.
                if stopping_criteria_list is not None:
                    criteria_finished = stopping_criteria_list(current_tokens, final_logits).to(
                        device=self.cfg.device, dtype=torch.bool
                    )
                    if criteria_finished.shape != finished_sequences.shape:
                        raise ValueError(
                            "A stopping criterion returned shape "
                            f"{tuple(criteria_finished.shape)}, expected a per-row bool of "
                            f"shape {tuple(finished_sequences.shape)} (one entry per sequence)."
                        )
                    finished_sequences.logical_or_(criteria_finished)

                all_finished = bool(any_stop_active and finished_sequences.all().item())

            yield sampled_tokens, raw_logits, all_finished

            if all_finished:
                return

    def _resolve_generation_caching(self, use_past_kv_cache: bool, batched: bool) -> bool:
        """Honor adapter caching/batching limits (recurrent/conv decoders have no KV
        cache; batching is rejected where padding can't be masked, not mis-generated)."""
        if batched and not getattr(self.adapter, "supports_batched_generation", True):
            architecture = self.cfg.architecture or type(self.adapter).__name__
            raise NotImplementedError(
                f"Batched generation is not supported by {architecture}: its forward does not "
                "apply an attention mask, so padded rows would corrupt the output. Generate one "
                "sequence at a time, or pass equal-length inputs as a tensor."
            )
        if not getattr(self.adapter, "supports_kv_cache", True):
            return False
        return use_past_kv_cache

    def _refuse_alibi_prompt_mask_gaps(
        self, api_name: str, prompt_mask: Optional[torch.Tensor]
    ) -> None:
        """Reject a prompt mask with a masked column after an attended one on column-index ALiBi."""
        adapter = self.__dict__.get("adapter")
        if prompt_mask is None or not getattr(adapter, "alibi_from_column_index", False):
            return
        attended = prompt_mask != 0
        # Left padding is the only layout whose attended columns keep their ALiBi distances.
        if bool((attended.cummax(dim=-1).values != attended).any()):
            raise ValueError(
                "Right-padded or gapped prompts are not supported in generation on ALiBi "
                f"models: a {api_name}() prompt row has a masked column after an attended "
                "one. Left-pad the batch instead, or generate the rows separately."
            )

    def _refuse_stateful_right_padding(
        self, where: str, prompt_mask: Optional[torch.Tensor]
    ) -> None:
        """Reject a prompt mask with a row that ends in masked columns on a stateful model."""
        if prompt_mask is None or not bool((prompt_mask[:, -1] == 0).any()):
            return
        # The recurrent state has already run over the trailing pads, so no choice
        # of logit column recovers the row.
        raise ValueError(
            f"Right-padded prompts are not supported on stateful models in {where}: a "
            "prompt row ends in masked columns. Left-pad the batch instead, or generate "
            "the rows separately."
        )

    def _ensure_generation_supported(self, api_name: str) -> None:
        """Reject autoregressive generation for forward-only architectures."""
        if not self.adapter.supports_generation:
            architecture = self.cfg.architecture or type(self.adapter).__name__
            hint = (
                " Use diffusion_generate() — this architecture samples by iterative denoising, "
                "not left-to-right."
                if getattr(self.adapter, "native_sampler", None)
                else ""
            )
            raise NotImplementedError(
                f"TransformerBridge.{api_name}() generation is not supported by "
                f"the {architecture} architecture.{hint}"
            )

    def _padded_prompt_mask(
        self,
        api_name: str,
        tokens: torch.Tensor,
        padding_side: str,
        prepend_bos: Optional[bool],
    ) -> Optional[torch.Tensor]:
        """Read a padded token prompt's mask off the pad token; None when nothing is padded."""
        # Without a tokenizer or pad id the argument would be inert; say so rather than
        # quietly generate with the pads as context.
        if not isinstance(self.tokenizer, PreTrainedTokenizerBase):
            raise ValueError(
                f"{api_name}(padding_side=...) reads the padding off the pad token, "
                "which needs a tokenizer; this bridge has none. Pass "
                "attention_mask=... to state the padding directly instead."
            )
        if self.tokenizer.pad_token_id is None:
            raise ValueError(
                f"{api_name}(padding_side=...) reads the padding off the pad token, "
                "but this tokenizer has no pad_token_id. Set one, or pass "
                "attention_mask=... to state the padding directly instead."
            )
        prepend = self.cfg.default_prepend_bos if prepend_bos is None else prepend_bos
        mask = utils.get_attention_mask(self.tokenizer, tokens, prepend, padding_side=padding_side)
        if (
            padding_side == "right"
            and prepend
            and self.tokenizer.bos_token_id == self.tokenizer.pad_token_id
            and tokens.shape[-1] > 0
        ):
            # A BOS-only row otherwise looks entirely like trailing padding.
            mask[..., 0] = 1
        # An all-ones mask is what the model assumes anyway; skipping it keeps the
        # unpadded path byte-identical.
        return None if bool(mask.all()) else mask

    def _prompt_position_ids(
        self,
        api_name: str,
        position_ids: torch.Tensor,
        input_tokens: torch.Tensor,
        unsupported_input: bool,
    ) -> torch.Tensor:
        """Validate explicit prompt positions and move them to the prompt's device."""
        if unsupported_input:
            raise NotImplementedError(
                f"Explicit position_ids in {api_name}() are supported only for decoder-only "
                "text inputs. Encoder-decoder, stateful/SSM, inputs_embeds and pixel_values "
                "inputs do not take a position schedule."
            )
        if (
            position_ids.ndim != 2
            or position_ids.shape[0] not in (1, input_tokens.shape[0])
            or position_ids.shape[1] != input_tokens.shape[1]
            or position_ids.shape[1] == 0
        ):
            raise ValueError(
                "position_ids must have shape [batch, prompt_pos] (or [1, prompt_pos]) "
                "covering exactly the prompt tokens."
            )
        if position_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("position_ids must have integer dtype (int32 or int64).")
        return position_ids.to(input_tokens.device)

    def _decode_generated_tokens(
        self, output_tokens: torch.Tensor, input_type: str
    ) -> str | list[str]:
        assert self.tokenizer is not None
        if input_type == "str":
            return self.tokenizer.decode(output_tokens[0], skip_special_tokens=True)
        decoded = [self.tokenizer.decode(row, skip_special_tokens=True) for row in output_tokens]
        return decoded[0] if len(decoded) == 1 else decoded

    def generate(
        self,
        input: Union[str, List[str], torch.Tensor] = "",
        max_new_tokens: int = 10,
        stop_at_eos: bool = True,
        eos_token_id: Optional[int] = None,
        do_sample: bool = True,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        temperature: float = 1.0,
        freq_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
        use_past_kv_cache: bool = True,
        prepend_bos: Optional[bool] = None,
        padding_side: Optional[str] = None,
        return_type: Optional[str] = "input",
        verbose: bool = True,
        output_logits: bool = False,
        return_cache: bool = False,
        return_input_tokens: bool = False,
        names_filter: Optional[Union[str, List[str], Callable[[str], bool]]] = None,
        device: Optional[Union[str, torch.device]] = None,
        pixel_values: Optional[torch.Tensor] = None,
        stop_strings: Optional[Union[str, List[str]]] = None,
        stopping_criteria: Optional[Any] = None,
        attention_mask: Optional[torch.Tensor] = None,
        forced_bos_token_id: Optional[int] = None,
        position_ids: Optional[torch.Tensor] = None,
        **multimodal_kwargs,
    ) -> (
        str
        | list[str]
        | torch.Tensor
        | Any
        | tuple[Any, ActivationCache]
        | tuple[Any, torch.Tensor]
    ):  # Any for transformers.utils.ModelOutput
        # Any: beartype forward ref limitation (beartype#546)
        """Sample tokens from the model.

        Sample tokens from the model until the model outputs eos_token or max_new_tokens is reached.
        This implementation is based on HookedTransformer.generate() to ensure consistent behavior.

        Args:
            input: Text string, list of strings, or tensor of tokens. Audio seq2seq models
                (e.g. Whisper) take the audio features tensor instead and decode from
                ``decoder_input`` (one row, shared by every clip, or one per clip). Without
                it, the prompt is built as HF's Whisper generate builds it, from the
                ``language`` (a code, name or token, or one per clip; detected from the
                audio when omitted on a multilingual checkpoint) and ``task``
                ("transcribe" or "translate") keyword arguments, each defaulting to the
                generation config's value as in HF; ``return_timestamps=True``
                drops <|notimestamps|> and applies Whisper's timestamp rules. The audio is
                encoded once per call, so encoder hooks fire once (twice when the language
                is detected) and decoder hooks fire every step. The default return is the
                decoder tokens, prompt included, and ``return_type="str"`` gives the
                transcripts. For audio longer than one 30-second window, use
                :meth:`hf_generate` with the processor's untruncated features and
                attention mask: HF's long-form decoding runs through the bridge's
                components, so their hooks fire on every window.
            max_new_tokens: Maximum number of tokens to generate
            stop_at_eos: If True, stop generating tokens when the model outputs eos_token
            eos_token_id: The token ID to use for end of sentence
            do_sample: If True, sample from the model's output distribution. Otherwise, use greedy search
            top_k: Number of tokens to sample from. If None, sample from all tokens
            top_p: Probability mass to sample from. If 1.0, sample from all tokens
            temperature: Temperature for sampling. Higher values will make the model more random
            freq_penalty: Non-negative frequency penalty for sampling - how much to penalise
                previous tokens (applied only when do_sample=True; negative values raise
                ValueError). Nonzero values require the hooked generation loop; a
                stateful/SSM model that falls back to hf_generate() raises
                NotImplementedError.
            repetition_penalty: HuggingFace-style repetition penalty. Values > 1.0 discourage
                repetition by dividing positive logits and multiplying negative logits for
                previously seen tokens. Default 1.0 (no penalty).
            use_past_kv_cache: If True, use KV caching for faster generation
            prepend_bos: Whether to prepend a BOS token when tokenizing string inputs.
                Defaults to None (uses ``cfg.default_prepend_bos``, typically True).
                Pass ``prepend_bos=False`` when the input is pre-formatted chat-template
                text that already contains the BOS token to avoid double-BOS.
                Never prepended to a token tensor, where it only tells ``padding_side``
                whether the prompt was tokenized with one.
            padding_side: For a token tensor, the side it was already padded on: the prompt
                mask is then read off the pad token (see ``attention_mask``). Ignored for
                string input, which the bridge pads itself.
            return_type: The type of output to return - 'input', 'str', or 'tokens'
            verbose: Not used in Bridge (kept for API compatibility)
            output_logits: If True, return a ModelOutput with sequences and a tuple of raw
                per-step model logits, before decoding constraints or sampling transforms.
            return_cache: If True, also return an ActivationCache for the full prompt +
                generated sequence, identical to ``run_with_cache(output)`` with the
                effective prompt attention mask extended over the generated tokens. The call
                returns an ``(output, cache)`` tuple. Implemented as one extra clean forward
                over the output, so the cache includes every hook point (attention patterns
                included). Supported only for single-sequence, decoder-only text generation;
                encoder-decoder, SSM, multimodal, batched, and inputs_embeds inputs raise
                NotImplementedError. The cache spans prompt + actually generated tokens and can be large,
                use ``names_filter`` to scope it and/or ``device`` to offload it.
            return_input_tokens: If True, return an ``(output, input_tokens)`` tuple where
                ``input_tokens`` is the token tensor that was actually fed to the model
                (after BOS handling). Useful for debugging tokenization, especially when
                using chat templates where BOS handling can be subtle. Can be combined
                with ``return_cache`` to get ``(output, cache, input_tokens)``.
            names_filter: Passed to ``run_with_cache`` when ``return_cache=True``; restricts
                which activations are cached (str, list of str, or callable).
            device: Passed through when ``return_cache=True`` to offload the cached tensors
                to this device (e.g. "cpu") to save accelerator memory.
            pixel_values: Optional image tensor for multimodal models. Only passed on the
                first generation step (the vision encoder processes the image once, then
                embeddings are part of the token sequence for subsequent steps).
            stop_strings: Optional string or list of strings. A sequence stops once its
                generated text ends with one of these strings, using HuggingFace's
                StopStringCriteria (partial-token-aware, end-anchored) matching.
                Requires a tokenizer (raises ValueError otherwise).
                Independent of stop_at_eos: either can stop a sequence.
            stopping_criteria: Optional HuggingFace stopping criteria, a single
                transformers.StoppingCriteria, a list of them, or a StoppingCriteriaList.
                Each is called as criterion(input_ids, scores) after every step and ORed
                with the other stop signals, where input_ids is the running sequence and
                scores is this step's logits ([batch, d_vocab]). Each criterion must return
                a per-row bool [batch] (or a scalar bool). stop_strings and stopping_criteria
                are supported only for standard decoder-only text generation. Encoder-decoder,
                inputs_embeds, and multimodal generation always raise NotImplementedError.
                Stateful/SSM models raise only when run with use_past_kv_cache=False (the
                default keeps them on the hooked loop). Each error names the supported
                alternative.
            attention_mask: Optional ``[batch, pos]`` 0/1 mask over the prompt, marking
                which prompt tokens are real. Required to generate correctly from an
                already-padded token tensor: without it the pad tokens are treated as
                real context and every real token's position is shifted, so the
                continuation differs from the same prompt unpadded. The mask is extended
                by one attended column per generated token. Takes precedence over the
                ``padding_side`` heuristic, and unlike it can express an interior gap or
                a pad id that also occurs as a real token. Passing ``padding_side``
                instead reads the padding off the pad token, which is enough for the
                common single-edge case, and raises if this bridge has no tokenizer
                or pad id to read it from. On the encoder-decoder and inputs_embeds
                paths the mask is forwarded to the model as-is rather than grown per
                step, which is what processors emitting one alongside
                ``pixel_values`` expect.
                For ordinary decoder-only text generation, the first token is
                sampled from each row's last attended prompt token, and every
                row must contain at least one attended token. Stateful models in cached
                generation raise on right padding (a row ending in masked columns).
                MPT, whose ALiBi distances ignore the mask, raises on right padding or a
                masked gap inside a prompt row.
            forced_bos_token_id: Optional token id seeded as the first decoder token
                after ``decoder_start`` on encoder-decoder models. Multilingual
                translators (M2M100/MBart/NLLB) select their target language this way.
                Raises ValueError on decoder-only models.
            position_ids: Optional integer ``[batch, prompt_pos]`` positions for
                decoder-only text generation; a single row may broadcast over the batch.
                Preserve these prompt coordinates and extend each row by one from its
                last attended position per generated token, overriding mask-derived
                positions.
                Cache replay uses the same positions. Encoder-decoder, stateful/SSM,
                inputs_embeds and multimodal inputs are not supported.

        Returns:
            Generated sequence as string, list of strings, or tensor depending on input type and return_type.
            If output_logits=True, returns a ModelOutput-like object with 'sequences' and 'logits' attributes.
            If return_cache=True, returns an ``(output, ActivationCache)`` tuple where ``output`` is the
            value that would otherwise be returned and the cache equals ``run_with_cache(output)``
            with the effective prompt attention mask extended over the generated tokens.
            If return_input_tokens=True, returns an ``(output, input_tokens)`` tuple.
            If both return_cache and return_input_tokens are True, returns ``(output, cache, input_tokens)``.

        Example:
            ``out, cache = model.generate(prompt, max_new_tokens=20, return_cache=True)`` returns a
            normal ActivationCache over the full prompt + generated sequence (equivalent to
            ``run_with_cache(out)``).

            ``out, input_tokens = model.generate(prompt, return_input_tokens=True)`` returns
            the tokens that were fed to the model, useful for verifying BOS handling with
            chat templates.
        """
        self._ensure_generation_supported("generate")
        # Match HF generate; with no steps the loop has nothing to concatenate.
        if max_new_tokens < 1:
            raise ValueError(f"`max_new_tokens` must be greater than 0, but is {max_new_tokens}.")

        # Stateful dispatch is decided after input parsing so we can fall back
        # to hf_generate() for input types the stateful loop doesn't handle.
        is_stateful_model = getattr(self.cfg, "is_stateful", False)

        _is_batched_list = isinstance(input, list) and len(input) > 1
        use_past_kv_cache = self._resolve_generation_caching(use_past_kv_cache, _is_batched_list)

        _generate_from_embeds = False
        _encdec_early = hasattr(self.original_model, "config") and getattr(
            self.original_model.config, "is_encoder_decoder", False
        )
        audio_decoder_prompt: Optional[torch.Tensor] = None
        audio_timestamps = False
        _list_prompt_mask: Optional[torch.Tensor] = None
        if getattr(self.cfg, "is_audio_seq2seq", False):
            (
                input_tokens,
                audio_decoder_prompt,
                audio_timestamps,
            ) = self._audio_generation_inputs(input, multimodal_kwargs, max_new_tokens)
            input_type = "audio"
        elif isinstance(input, str):
            if _encdec_early:
                # Deliberate divergence: prepend_bos is IGNORED for enc-dec
                # string/list input. Encoder input follows the tokenizer's own
                # recipe (lang token + trailing </s>); to_tokens' decoder-style
                # BOS policy corrupts it — m2m100 degenerates to loops.
                input_tokens = self.tokenizer(input, return_tensors="pt")["input_ids"].to(
                    self.cfg.device
                )
            else:
                input_tokens = self.to_tokens(
                    input, prepend_bos=prepend_bos, move_to_device=True, truncate=False
                )
            input_type = "str"
        elif isinstance(input, list):
            if _encdec_early:
                # Same native-recipe rule as the str branch: to_tokens' BOS
                # policy corrupts encoder inputs (stray <s>, dropped </s>).
                # Keep the tokenizer's mask too — unequal rows otherwise
                # attend over pads in the encoder.
                _enc_batch = self.tokenizer(input, return_tensors="pt", padding=True)
                input_tokens = _enc_batch["input_ids"].to(self.cfg.device)
                if attention_mask is None and "attention_mask" in _enc_batch:
                    attention_mask = _enc_batch["attention_mask"].to(self.cfg.device)
            else:
                # Force left-padding for batched generation so real tokens are
                # flush-right and logits[:, -1, :] is always the last real token.
                # Passed as a kwarg rather than assigned: a raise between assignment
                # and restore would pin the shared tokenizer left for the session.
                input_tokens, _list_prompt_mask = self._to_tokens_and_mask(
                    input,
                    prepend_bos=prepend_bos,
                    padding_side="left" if _is_batched_list else None,
                    move_to_device=True,
                    truncate=False,
                )
            input_type = "list"
        elif isinstance(input, torch.Tensor) and input.is_floating_point():
            # inputs_embeds: pre-computed embeddings (e.g., from multimodal models)
            input_tokens = input.to(self.cfg.device)
            input_type = "embeds"
            _generate_from_embeds = True
        else:
            input_tokens = input.to(self.cfg.device)
            input_type = "tokens"

        if position_ids is not None:
            position_ids = self._prompt_position_ids(
                "generate",
                position_ids,
                input_tokens,
                unsupported_input=bool(
                    _encdec_early
                    or is_stateful_model
                    or _generate_from_embeds
                    or pixel_values is not None
                ),
            )

        # Without one of these a pre-padded tensor generates as though its pads were
        # real context, shifting every real token's position (#1612). An explicit
        # mask wins; otherwise the padding is read off the tokens, but only when the
        # caller asked for that by passing padding_side. Deriving a mask on the
        # default path would silently change behaviour for every existing caller,
        # and would demand a real tokenizer where today none is required.
        if attention_mask is None and padding_side is not None and input_type == "tokens":
            attention_mask = self._padded_prompt_mask(
                "generate", input_tokens, padding_side, prepend_bos
            )
        initial_attention_mask: Optional[torch.Tensor] = attention_mask
        if initial_attention_mask is not None and (
            _generate_from_embeds
            or getattr(getattr(self.original_model, "config", None), "is_encoder_decoder", False)
        ):
            # Growing the mask per step only means something for decoder-only token
            # generation. On these paths the mask used to arrive via
            # **multimodal_kwargs and be forwarded to the model untouched — as
            # processors emit it alongside pixel_values — so keep doing that rather
            # than reject a call that worked before this parameter existed.
            multimodal_kwargs = {**multimodal_kwargs, "attention_mask": initial_attention_mask}
            initial_attention_mask = None
        if initial_attention_mask is not None:
            if initial_attention_mask.shape != input_tokens.shape:
                raise ValueError(
                    f"attention_mask shape {tuple(initial_attention_mask.shape)} does not "
                    f"match the prompt shape {tuple(input_tokens.shape)}. Pass a 0/1 mask "
                    "covering exactly the prompt tokens; generate() extends it itself."
                )
            initial_attention_mask = initial_attention_mask.to(self.cfg.device)
            self._refuse_alibi_prompt_mask_gaps("generate", initial_attention_mask)

        # Determine return type
        if return_type == "input":
            if input_type in ["str", "list"]:
                return_type = "str"
            elif input_type == "embeds":
                return_type = "tokens"
            else:
                return_type = "tokens"

        batch_size = input_tokens.shape[0]

        # Setup EOS token handling
        stop_tokens = []
        eos_token_for_padding = 0
        if stop_at_eos:
            tokenizer_has_eos_token = (
                self.tokenizer is not None and self.tokenizer.eos_token_id is not None
            )
            if eos_token_id is None:
                # Some chat models use a turn-end token that differs from the
                # tokenizer's primary EOS. Let adapters provide the full stop
                # set via cfg.eos_token_id; otherwise fall back to the tokenizer.
                eos_token_id = getattr(self.cfg, "eos_token_id", None)
                if eos_token_id is None:
                    assert (
                        tokenizer_has_eos_token
                    ), "Must pass eos_token_id if stop_at_eos is True and tokenizer is None or has no eos_token_id"
                    assert self.tokenizer is not None
                    eos_token_id = self.tokenizer.eos_token_id

            if isinstance(eos_token_id, int):
                stop_tokens = [eos_token_id]
                eos_token_for_padding = eos_token_id
            else:
                stop_tokens = list(eos_token_id)
                if tokenizer_has_eos_token:
                    assert self.tokenizer is not None
                    eos_token_for_padding = self.tokenizer.eos_token_id
                else:
                    eos_token_for_padding = eos_token_id[0]

        # Track which sequences have finished
        finished_sequences = torch.zeros(batch_size, dtype=torch.bool, device=self.cfg.device)

        # Optionally collect logits at each generation step for downstream tooling/tests
        logits_seq_list: list[torch.Tensor] | None = [] if output_logits else None

        # Detect encoder-decoder models (T5, BART, etc.)
        is_encoder_decoder = hasattr(self.original_model, "config") and getattr(
            self.original_model.config, "is_encoder_decoder", False
        )
        if forced_bos_token_id is not None and not is_encoder_decoder:
            # Raise before any state mutation (_capture_hf_cache) and before
            # the stateful hf_generate early-return would drop the kwarg.
            raise ValueError("forced_bos_token_id is only meaningful for encoder-decoder models")

        # return_cache recomputes run_with_cache on the generated output (see issue #697).
        # That is well-defined only for single-sequence, decoder-only text generation, so
        # reject the paths whose cache would be wrong/undefined, with a clear pointer to the
        # run_with_cache workaround. Fail fast here, before any generation work.
        if return_cache:
            if is_encoder_decoder:
                raise NotImplementedError(
                    "generate(return_cache=True) is not supported for encoder-decoder "
                    "models yet. Run run_with_cache on the generated output instead."
                )
            if is_stateful_model:
                raise NotImplementedError(
                    "generate(return_cache=True) is not supported for stateful/SSM models "
                    "(e.g. Mamba); they do not expose standard transformer hook points."
                )
            if pixel_values is not None or multimodal_kwargs:
                raise NotImplementedError(
                    "generate(return_cache=True) is not supported for multimodal generation "
                    "yet. Run run_with_cache on the generated output instead."
                )
            if _generate_from_embeds:
                raise NotImplementedError(
                    "generate(return_cache=True) requires token input, not inputs_embeds."
                )
            if batch_size > 1:
                raise NotImplementedError(
                    "generate(return_cache=True) is not supported for batched/multi-prompt "
                    "generation yet. Pass a single prompt, or run run_with_cache on each "
                    "output sequence."
                )

        # HF cache flows opaquely through the component chain via
        # _reconstruct_attention() → _update_kv_cache() on each layer.
        _hf_kv_cache = None
        if use_past_kv_cache and is_encoder_decoder:
            # Encoder-decoder models (T5, BART) don't support the opaque
            # cache path — silently disable rather than crash, since
            # use_past_kv_cache=True is the default.
            use_past_kv_cache = False

        # SSMs (Mamba/Mamba-2) run through a dedicated cache path so hooks
        # fire on every step. Unsupported input types fall back to hf_generate().
        use_stateful_cache = (
            is_stateful_model
            and use_past_kv_cache
            and not is_encoder_decoder
            and not _generate_from_embeds
            and pixel_values is None
            and not multimodal_kwargs
        )
        if use_stateful_cache:
            self._refuse_stateful_right_padding("cached generation", initial_attention_mask)

        # stop_strings / stopping_criteria are applied inside the hooked _generate_tokens
        # loop, so they are supported only on the standard decoder-only text path. Reject
        # the paths that route around that loop with a clear error rather than silently
        # dropping the kwargs. This must run before the stateful delegation below.
        stopping_criteria_list = self._resolve_stopping_criteria(stop_strings, stopping_criteria)
        if stopping_criteria_list is not None:
            if is_encoder_decoder:
                _unsupported = "encoder-decoder models"
            elif _generate_from_embeds:
                _unsupported = "inputs_embeds generation"
            elif pixel_values is not None or multimodal_kwargs:
                _unsupported = "multimodal (pixel_values) generation"
            else:
                _unsupported = None
            if _unsupported is not None:
                raise NotImplementedError(
                    f"stop_strings/stopping_criteria are not supported for {_unsupported} in "
                    "TransformerBridge.generate(). Call hf_generate(...), which runs "
                    "HuggingFace's own generation loop and supports HF-native stopping on "
                    "those inputs."
                )
            if is_stateful_model and not use_stateful_cache:
                # Reached only for a stateful/SSM model with use_past_kv_cache=False: the
                # hooked loop needs the stateful cache, so generate() would otherwise fall
                # back to hf_generate() and drop these kwargs. The default cache setting
                # keeps generation on the hooked loop, where stopping is applied.
                raise NotImplementedError(
                    "stop_strings/stopping_criteria on a stateful/SSM model require the "
                    "stateful cache path, which runs only with use_past_kv_cache=True (the "
                    "default). With use_past_kv_cache=False generate() falls back to "
                    "hf_generate(). Set use_past_kv_cache=True to keep stopping on the hooked "
                    "loop, or call hf_generate(...) directly for HF-native stopping."
                )
            # Finished rows are overwritten with this id so they stop emitting real tokens
            # while the rest of a batch keeps going. stop_at_eos already set a sensible
            # value, otherwise fall back to the tokenizer pad/eos id. (For a single
            # sequence this id is never read: the loop exits when the row finishes.)
            if not stop_at_eos:
                _pad_id = None
                if self.tokenizer is not None:
                    _pad_id = (
                        self.tokenizer.pad_token_id
                        if self.tokenizer.pad_token_id is not None
                        else self.tokenizer.eos_token_id
                    )
                if _pad_id is not None:
                    eos_token_for_padding = _pad_id
                elif batch_size > 1:
                    raise ValueError(
                        "Batched generation with stopping_criteria and stop_at_eos=False "
                        "needs a padding token to freeze finished rows, but no tokenizer "
                        "pad/eos id is available. Set stop_at_eos=True, use a tokenizer with "
                        "a pad or eos token, or generate one sequence at a time."
                    )

        if is_stateful_model and not use_stateful_cache:
            if freq_penalty != 0.0:
                # Only use_past_kv_cache=False is fixable by the caller; the other
                # fallback triggers persist with the flag already set.
                if is_encoder_decoder:
                    _fallback_cause = "encoder-decoder models"
                elif _generate_from_embeds:
                    _fallback_cause = "inputs_embeds generation"
                elif pixel_values is not None or multimodal_kwargs:
                    _fallback_cause = "multimodal (pixel_values or extra model kwargs) generation"
                else:
                    _fallback_cause = None
                if _fallback_cause is not None:
                    raise NotImplementedError(
                        f"freq_penalty is not supported for {_fallback_cause} on a "
                        "stateful/SSM model: generate() falls back to hf_generate(), which "
                        "has no equivalent frequency penalty. Drop freq_penalty or use "
                        "repetition_penalty, which the fallback forwards."
                    )
                raise NotImplementedError(
                    "freq_penalty requires use_past_kv_cache=True for stateful/SSM models. "
                    "The HF generation fallback has no equivalent frequency penalty."
                )
            hf_kwargs: dict[str, Any] = {
                # HF validates these, so a misspelled kwarg raises instead of vanishing.
                **multimodal_kwargs,
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "temperature": temperature,
                "repetition_penalty": repetition_penalty,
                # hf_generate defaults this to True, so omitting it would make
                # generate(stop_at_eos=False) silently stop at EOS on this path.
                "stop_at_eos": stop_at_eos,
            }
            if top_k is not None:
                hf_kwargs["top_k"] = top_k
            if top_p is not None:
                hf_kwargs["top_p"] = top_p
            if eos_token_id is not None:
                hf_kwargs["eos_token_id"] = eos_token_id
            # generate() already derived and shape-validated this mask; dropping it here
            # would let the model attend to pad positions on the stateful fallback.
            if initial_attention_mask is not None:
                hf_kwargs["attention_mask"] = initial_attention_mask
            if is_encoder_decoder or _generate_from_embeds or pixel_values is not None:
                return self.hf_generate(input, **hf_kwargs)

            # Reuse the prepared prompt so BOS handling, padding and the returned
            # input tokens all describe the same HF generation call.
            if initial_attention_mask is None and _list_prompt_mask is not None:
                hf_kwargs["attention_mask"] = _list_prompt_mask
            hf_kwargs["return_dict_in_generate"] = output_logits
            if output_logits:
                hf_kwargs["output_logits"] = True
            fallback_result = self.hf_generate(input_tokens, return_type="tokens", **hf_kwargs)
            from transformers.utils import ModelOutput

            # transformers >= 5.24 names the returned cache `cache`.
            cache_fields = ("cache", "past_key_values")
            if isinstance(fallback_result, ModelOutput) and any(
                f in fallback_result for f in cache_fields
            ):
                # Match the hooked loop's result and release the cache, which on hybrids
                # holds a KV cache for as long as the caller keeps the result.
                fallback_result = type(fallback_result)(
                    **{k: v for k, v in fallback_result.items() if k not in cache_fields}
                )
            if not output_logits and return_type == "str":
                assert isinstance(fallback_result, torch.Tensor)
                fallback_result = self._decode_generated_tokens(fallback_result, input_type)
            return (fallback_result, input_tokens) if return_input_tokens else fallback_result

        # SSM cache is built once and mutated in place across forward calls.
        # Adapter owns the cache-type choice; new SSMs just override
        # create_stateful_cache().
        mamba_cache: Any = None
        mamba_conv_kernel: int = 0
        if use_stateful_cache:
            hf_model: Any = self.original_model
            mamba_conv_kernel = int(getattr(hf_model.config, "conv_kernel", 4))
            cache_dtype = self.cfg.dtype or torch.float32
            mamba_cache = self.adapter.create_stateful_cache(
                hf_model=hf_model,
                batch_size=batch_size,
                device=self.cfg.device,
                dtype=cache_dtype,
            )

        if use_past_kv_cache and not use_stateful_cache:
            self._capture_hf_cache = True  # Signal forward() to stash cache

        # Generate tokens
        current_tokens = input_tokens.clone()
        # For inputs_embeds generation, also track generated token IDs for decoding
        if _generate_from_embeds:
            generated_token_ids: list[torch.Tensor] = []
        sampled_tokens_list = []

        # For encoder-decoder models, keep encoder input fixed and grow decoder input
        min_decoder_length = None
        suppress_processors: list[Any] = []
        audio_encoder_outputs = None
        if is_encoder_decoder:
            encoder_input = input_tokens.clone()
            decoder_tokens, min_decoder_length = self._encoder_decoder_setup(
                input_tokens, forced_bos_token_id, decoder_prompt=audio_decoder_prompt
            )
            suppress_processors = self._encdec_suppress_processors(decoder_tokens.shape[1])
            if audio_timestamps:
                suppress_processors.append(
                    self._whisper_timestamp_processor(decoder_tokens.shape[1])
                )
            if audio_decoder_prompt is not None:
                # Encode the audio once, as HF's generate does: re-encoding every frame
                # for each new token dominates the cost. Encoder hooks fire on this pass.
                # output_attentions=False stops HF from holding every layer's
                # [frames, frames] attention weights until the pass ends; the bridge's
                # attention hooks capture their patterns regardless.
                with torch.no_grad():
                    encoder = getattr(self.original_model, "get_encoder")()
                    audio_encoder_outputs = encoder(
                        **{self.adapter.audio_input_name: encoder_input},
                        output_attentions=False,
                    )

        try:
            for sampled_tokens, raw_logits, all_finished in self._generate_tokens(
                current_tokens,
                input_tokens,
                batch_size,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
                freq_penalty=freq_penalty,
                repetition_penalty=repetition_penalty,
                stop_at_eos=stop_at_eos,
                stop_tokens=stop_tokens,
                eos_token_for_padding=eos_token_for_padding,
                finished_sequences=finished_sequences,
                use_past_kv_cache=use_past_kv_cache,
                use_stateful_cache=use_stateful_cache,
                mamba_cache=mamba_cache,
                mamba_conv_kernel=mamba_conv_kernel,
                is_encoder_decoder=is_encoder_decoder,
                batched_prompt_mask=(
                    _list_prompt_mask
                    if _is_batched_list
                    and isinstance(input, list)
                    and not is_encoder_decoder
                    and initial_attention_mask is None
                    else None
                ),
                _generate_from_embeds=_generate_from_embeds,
                encoder_input=encoder_input if is_encoder_decoder else None,
                decoder_tokens=decoder_tokens if is_encoder_decoder else None,
                generated_token_ids=generated_token_ids if _generate_from_embeds else None,
                pixel_values=pixel_values,
                multimodal_kwargs=multimodal_kwargs if multimodal_kwargs else {},
                verbose=verbose,
                stopping_criteria_list=stopping_criteria_list,
                initial_attention_mask=initial_attention_mask,
                min_decoder_length=min_decoder_length,
                ngram_processor=(self._encdec_ngram_processor() if is_encoder_decoder else None),
                encoder_attention_mask=(attention_mask if is_encoder_decoder else None),
                forced_eos_token_id=(
                    self._encdec_forced_eos_token_id() if is_encoder_decoder else None
                ),
                suppress_processors=suppress_processors,
                encoder_outputs=audio_encoder_outputs,
                prompt_position_ids=position_ids,
            ):
                sampled_tokens_list.append(sampled_tokens.unsqueeze(1))
                if logits_seq_list is not None:
                    logits_seq_list.append(raw_logits.clone())
                if all_finished:
                    break
        finally:
            self._capture_hf_cache = False
            if hasattr(self, "_last_hf_cache"):
                del self._last_hf_cache

        sampled_tokens = torch.cat(sampled_tokens_list, dim=1)
        if is_encoder_decoder:
            # Reconstruct full decoder sequence: start token + generated tokens
            output_tokens = torch.cat([decoder_tokens, sampled_tokens], dim=1)
        elif _generate_from_embeds:
            # For inputs_embeds, we only have the generated token IDs (no input token IDs)
            output_tokens = sampled_tokens
        else:
            output_tokens = torch.cat([input_tokens, sampled_tokens], dim=1)

        # Build the formatted output (shape unchanged: ModelOutput / str / list[str] / tokens).
        result: Any
        if output_logits and logits_seq_list is not None:
            from transformers.utils import ModelOutput  # type: ignore

            def _logits_to_tuple(logits_list: list[torch.Tensor]) -> tuple[torch.Tensor, ...]:
                assert logits_list is not None
                # Convert list of [batch, vocab] tensors to tuple
                return tuple(logits_list)

            try:
                from transformers.generation.utils import GenerateDecoderOnlyOutput

                # HF-compatible ModelOutput structure.
                # GenerateDecoderOnlyOutput expects: sequences, scores (optional), logits (optional)
                result = GenerateDecoderOnlyOutput(
                    sequences=cast(torch.LongTensor, output_tokens),
                    # HF's type hint says tuple[FloatTensor] but should be tuple[FloatTensor, ...]
                    # (variable-length tuple with one element per generated token)
                    logits=_logits_to_tuple(logits_seq_list),  # type: ignore[arg-type]
                )
            except (ImportError, AttributeError):
                # Fallback if GenerateDecoderOnlyOutput not available in this transformers version
                result = ModelOutput(
                    sequences=output_tokens,
                    logits=_logits_to_tuple(logits_seq_list),
                )
        elif return_type == "str":
            result = self._decode_generated_tokens(output_tokens, input_type)
        else:  # return_type == "tokens"
            result = output_tokens

        if not return_cache and not return_input_tokens:
            return result

        if return_cache:
            # Replay the loop's final mask so the cache sees the context and positions
            # generation did.
            cache_forward_kwargs: Dict[str, Any] = {}
            if position_ids is not None:
                cache_forward_kwargs["position_ids"] = _extend_prompt_position_ids(
                    position_ids, output_tokens, initial_attention_mask
                )
            _, cache = self.run_with_cache(
                output_tokens,
                names_filter=names_filter,
                device=device,
                attention_mask=(
                    _extend_prompt_attention_mask(initial_attention_mask, output_tokens)
                    if initial_attention_mask is not None
                    else None
                ),
                **cache_forward_kwargs,
            )
            if return_input_tokens:
                return result, cache, input_tokens
            return result, cache

        # return_input_tokens only (no cache)
        return result, input_tokens

    @torch.no_grad()
    def diffusion_generate(
        self,
        input: Union[str, List[str], torch.Tensor],
        max_new_tokens: int = 32,
        prepend_bos: Optional[bool] = None,
        **kwargs: Any,
    ) -> Union[str, torch.Tensor]:
        """Sample from a non-autoregressive (diffusion) architecture.

        Delegates to the model's own sampler, which calls the model through
        ``__call__`` so bridge hooks fire on every denoising step.
        """
        sampler_name = getattr(self.adapter, "native_sampler", None)
        architecture = self.cfg.architecture or type(self.adapter).__name__
        if sampler_name is None:
            raise NotImplementedError(
                f"{architecture} has no native sampler; use generate() for autoregressive "
                "architectures."
            )
        sampler = getattr(self.original_model, sampler_name, None)
        if sampler is None:
            raise NotImplementedError(
                f"{architecture} declares native_sampler={sampler_name!r} but the loaded model "
                "has no such method."
            )

        was_string = isinstance(input, str)
        if isinstance(input, list) and len(input) > 1:
            # Unequal prompts would be right-padded into the sampler's canvas,
            # where pad tokens read as real context. generate() gates batching
            # for the same reason; do not silently corrupt rows here.
            raise NotImplementedError(
                f"diffusion_generate() does not support batched prompts for {architecture}: "
                "the native samplers condition on a padded canvas. Sample one prompt at a time."
            )
        if isinstance(input, torch.Tensor):
            tokens = input.to(self.cfg.device)
        else:
            # Tokenization is the bridge's concern, not the sampler's — absorb
            # prepend_bos here rather than forwarding it into native kwargs.
            tokens = self.to_tokens(
                input, prepend_bos=prepend_bos, move_to_device=True, truncate=False
            )

        sampler_kwargs = self.adapter.native_sampler_kwargs(max_new_tokens, tokens.shape[-1])
        sampler_kwargs.update(kwargs)
        output = sampler(tokens, **sampler_kwargs)
        # Samplers return either bare ids or a generation output object.
        sequences = getattr(output, "sequences", output)
        # They also disagree on whether the prompt is included: Dream and Gidd
        # return the whole canvas, LLaDA2 slices it off. Normalize to
        # generate()'s contract (prompt + continuation).
        if isinstance(sequences, torch.Tensor) and sequences.ndim == tokens.ndim:
            prompt_len = tokens.shape[-1]
            # Compare on one device: torch.equal raises on a device mismatch,
            # which some samplers produce by assembling output on CPU.
            sequences = sequences.to(tokens.device)
            includes_prompt = sequences.shape[-1] >= prompt_len and torch.equal(
                sequences[..., :prompt_len], tokens
            )
            if not includes_prompt:
                sequences = torch.cat([tokens, sequences], dim=-1)

        if was_string and self.tokenizer is not None:
            return self.tokenizer.decode(sequences[0], skip_special_tokens=True)
        return sequences

    @torch.no_grad()
    def generate_stream(
        self,
        input: Union[str, List[str], torch.Tensor] = "",
        max_new_tokens: int = 10,
        max_tokens_per_yield: int = 25,
        stop_at_eos: bool = True,
        eos_token_id: Optional[int] = None,
        do_sample: bool = True,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        temperature: float = 1.0,
        freq_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
        use_past_kv_cache: bool = True,
        prepend_bos: Optional[bool] = None,
        padding_side: Optional[str] = None,
        return_type: Optional[str] = "input",
        verbose: bool = True,
        stop_strings: Optional[Union[str, List[str]]] = None,
        stopping_criteria: Optional[Any] = None,
        attention_mask: Optional[torch.Tensor] = None,
        forced_bos_token_id: Optional[int] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Generator[Union[torch.Tensor, str, List[str]], None, None]:
        """Stream tokens from the model as they are generated.

        Yields batches of tokens progressively during generation rather than
        waiting for the entire sequence. Uses the same core loop as generate().

        Args:
            input: Text string, list of strings, or tensor of tokens.
            max_new_tokens: Maximum number of tokens to generate.
            max_tokens_per_yield: Yield accumulated tokens every this many steps.
            stop_at_eos: If True, stop when eos_token is produced.
            eos_token_id: Token ID(s) for end of sentence. Defaults to tokenizer's.
            do_sample: If True, sample; otherwise greedy.
            top_k: Top-k sampling. None means no filtering.
            top_p: Nucleus sampling threshold.
            temperature: Sampling temperature.
            freq_penalty: Non-negative frequency penalty for previous tokens (applied only
                when do_sample=True; negative values raise ValueError).
            repetition_penalty: HF-style repetition penalty (>1.0 discourages repeats).
            use_past_kv_cache: Use KV caching for faster generation.
            prepend_bos: Whether to prepend a BOS token when tokenizing string inputs.
                Defaults to None (uses ``cfg.default_prepend_bos``, typically True).
                Pass ``prepend_bos=False`` when the input is pre-formatted chat-template
                text that already contains the BOS token to avoid double-BOS.
                Never prepended to a token tensor, where it only tells ``padding_side``
                whether the prompt was tokenized with one.
            padding_side: For a token tensor, the side it was already padded on: the prompt
                mask is then read off the pad token, as in generate(). Ignored for string
                input, which the bridge pads itself.
            return_type: 'input' (match input type), 'str', or 'tokens'.
            verbose: Show progress bar.
            stop_strings: Optional string or list of strings. A sequence stops once its
                generated text ends with one of them (HF StopStringCriteria). Requires a
                tokenizer. See generate() for details.
            stopping_criteria: Optional transformers StoppingCriteria, list, or
                StoppingCriteriaList, called as criterion(input_ids, scores) each step
                (scores is the step's logits). See generate() for the full contract.
            attention_mask: Optional ``[batch, pos]`` 0/1 mask over the prompt. An
                already-padded token tensor needs this or ``padding_side`` to generate
                correctly; the mask wins when both are passed. Extended by one attended
                column per generated token on decoder-only models; forwarded to the
                encoder as-is on encoder-decoder models. On decoder-only text models the
                first token is sampled from each row's last attended prompt token. MPT
                raises on right padding or a masked gap inside a prompt row, and stateful
                models (Mamba and similar) raise on right padding. See generate() for the
                full contract.
            forced_bos_token_id: Optional token id seeded as the first decoder token
                after ``decoder_start`` on encoder-decoder models, overriding any
                generation_config default. Raises ValueError on decoder-only models.
            position_ids: Optional integer ``[batch, prompt_pos]`` prompt positions for
                decoder-only text generation, extended per generated token as in
                generate(). Encoder-decoder, stateful/SSM and inputs_embeds inputs are
                not supported.

        Yields:
            Token tensors [batch, seq_len], or decoded text when return_type='str' -
            a bare string for a single sequence and one string per batch row for a
            larger batch, matching generate(). Chunks accumulate up to
            max_tokens_per_yield tokens between yields; the first yield includes the
            input tokens and subsequent yields contain only new tokens. For encoder-decoder
            models, the first yield includes the decoder start token (and configured
            forced BOS token), not the encoder input. Encoder-decoder streaming uses
            the uncached loop, as generate() does; custom stopping criteria are unsupported.
        """
        self._ensure_generation_supported("generate_stream")
        if max_new_tokens < 1:
            raise ValueError(f"`max_new_tokens` must be greater than 0, but is {max_new_tokens}.")
        if getattr(self.cfg, "is_audio_seq2seq", False):
            raise NotImplementedError(
                "generate_stream() is not supported for audio seq2seq models yet; use "
                "generate(input_features, decoder_input=...) instead."
            )
        # --- Input parsing (mirrors generate()) ---
        _is_batched_list = isinstance(input, list) and len(input) > 1
        use_past_kv_cache = self._resolve_generation_caching(use_past_kv_cache, _is_batched_list)

        _encdec_early = hasattr(self.original_model, "config") and getattr(
            self.original_model.config, "is_encoder_decoder", False
        )
        encoder_attention_mask = None
        _list_prompt_mask: Optional[torch.Tensor] = None
        if _encdec_early:
            use_past_kv_cache = False
        if isinstance(input, str):
            if _encdec_early:
                # Native recipe: to_tokens' BOS policy corrupts encoder inputs.
                encoded = self.tokenizer(input, return_tensors="pt")
                input_tokens = encoded["input_ids"].to(self.cfg.device)
                encoder_attention_mask = encoded.get("attention_mask")
            else:
                input_tokens = self.to_tokens(
                    input, prepend_bos=prepend_bos, move_to_device=True, truncate=False
                )
            input_type = "str"
        elif isinstance(input, list):
            if _encdec_early:
                encoded = self.tokenizer(input, return_tensors="pt", padding=True)
                input_tokens = encoded["input_ids"].to(self.cfg.device)
                encoder_attention_mask = encoded.get("attention_mask")
            else:
                # Pass the side as a kwarg, as generate() does, instead of mutating the tokenizer.
                input_tokens, _list_prompt_mask = self._to_tokens_and_mask(
                    input,
                    prepend_bos=prepend_bos,
                    padding_side="left" if _is_batched_list else None,
                    move_to_device=True,
                    truncate=False,
                )
            input_type = "list"
        else:
            input_tokens = input.to(self.cfg.device)
            input_type = "tokens"

        if position_ids is not None:
            position_ids = self._prompt_position_ids(
                "generate_stream",
                position_ids,
                input_tokens,
                unsupported_input=bool(
                    _encdec_early
                    or getattr(self.cfg, "is_stateful", False)
                    or (isinstance(input, torch.Tensor) and input.is_floating_point())
                ),
            )

        if return_type == "input":
            return_type = "str" if input_type in ["str", "list"] else "tokens"

        if forced_bos_token_id is not None and not _encdec_early:
            raise ValueError("forced_bos_token_id is only meaningful for encoder-decoder models")

        # An explicit mask wins over any tokenizer-derived one (mirrors generate()):
        # the encoder consumes it as-is, a decoder-only prompt mask is grown per step.
        # Without one, padding_side on token input stands in for the mask it implies.
        if attention_mask is None and padding_side is not None and input_type == "tokens":
            attention_mask = self._padded_prompt_mask(
                "generate_stream", input_tokens, padding_side, prepend_bos
            )
        initial_attention_mask: Optional[torch.Tensor] = None
        if attention_mask is not None:
            if _encdec_early:
                encoder_attention_mask = attention_mask
            else:
                if attention_mask.shape != input_tokens.shape:
                    raise ValueError(
                        f"attention_mask shape {tuple(attention_mask.shape)} does not "
                        f"match the prompt shape {tuple(input_tokens.shape)}. Pass a 0/1 "
                        "mask covering exactly the prompt tokens; generate_stream() "
                        "extends it itself."
                    )
                initial_attention_mask = attention_mask.to(self.cfg.device)
                self._refuse_alibi_prompt_mask_gaps("generate_stream", initial_attention_mask)
                # Each step recomputes the whole sequence, so the state runs over the pads.
                if getattr(self.cfg, "is_stateful", False):
                    self._refuse_stateful_right_padding("generate_stream()", initial_attention_mask)

        batch_size = input_tokens.shape[0]

        # --- EOS setup ---
        stop_tokens: List[int] = []
        eos_token_for_padding = 0
        if stop_at_eos:
            tokenizer_has_eos_token = (
                self.tokenizer is not None and self.tokenizer.eos_token_id is not None
            )
            if eos_token_id is None:
                # Some chat models use a turn-end token that differs from the
                # tokenizer's primary EOS. Let adapters provide the full stop
                # set via cfg.eos_token_id; otherwise fall back to the tokenizer.
                eos_token_id = getattr(self.cfg, "eos_token_id", None)
                if eos_token_id is None:
                    assert (
                        tokenizer_has_eos_token
                    ), "Must pass eos_token_id if stop_at_eos is True and tokenizer is None or has no eos_token_id"
                    assert self.tokenizer is not None
                    eos_token_id = self.tokenizer.eos_token_id
            if isinstance(eos_token_id, int):
                stop_tokens = [eos_token_id]
                eos_token_for_padding = eos_token_id
            else:
                stop_tokens = list(eos_token_id)
                if tokenizer_has_eos_token:
                    assert self.tokenizer is not None
                    eos_token_for_padding = self.tokenizer.eos_token_id
                else:
                    eos_token_for_padding = eos_token_id[0]

        finished_sequences = torch.zeros(batch_size, dtype=torch.bool, device=self.cfg.device)

        stopping_criteria_list = self._resolve_stopping_criteria(stop_strings, stopping_criteria)
        if _encdec_early and stopping_criteria_list is not None:
            raise NotImplementedError(
                "stop_strings/stopping_criteria are not supported for encoder-decoder "
                "generation in TransformerBridge.generate_stream(). Call hf_generate(...) "
                "for HF-native stopping on those inputs."
            )
        if stopping_criteria_list is not None and not stop_at_eos:
            _pad_id = None
            if self.tokenizer is not None:
                _pad_id = (
                    self.tokenizer.pad_token_id
                    if self.tokenizer.pad_token_id is not None
                    else self.tokenizer.eos_token_id
                )
            if _pad_id is not None:
                eos_token_for_padding = _pad_id
            elif batch_size > 1:
                raise ValueError(
                    "Batched generate_stream with stopping_criteria and stop_at_eos=False "
                    "needs a padding token to freeze finished rows, but no tokenizer pad/eos "
                    "id is available. Set stop_at_eos=True or use a tokenizer with a pad/eos "
                    "token."
                )

        # --- Cache setup ---
        if use_past_kv_cache:
            self._capture_hf_cache = True

        current_tokens = input_tokens.clone()
        encoder_input = input_tokens if _encdec_early else None
        decoder_tokens = None
        stream_prefix = input_tokens
        min_decoder_length = None
        if _encdec_early:
            decoder_tokens, min_decoder_length = self._encoder_decoder_setup(
                input_tokens, forced_bos_token_id
            )
            stream_prefix = decoder_tokens

        # --- Streaming loop ---
        # All yields are token tensors [batch, seq_len]. Each yield contains
        # only the newly generated tokens since the previous yield (the first
        # yield additionally prepends the input tokens for context).
        accumulated_tokens: Optional[torch.Tensor] = None
        tokens_since_last_yield = 0

        # Decoding each chunk alone splits any character whose bytes straddle a yield
        # boundary into U+FFFD, and concatenating chunks cannot rebuild it. Decode the
        # whole stream each time, emit only the new text, and hold back a trailing
        # incomplete character until the tokens that finish it arrive.
        decoded_history: Optional[torch.Tensor] = None
        emitted_chars = [0] * batch_size

        def _decode_delta(hold_incomplete: bool) -> List[str]:
            assert self.tokenizer is not None and decoded_history is not None
            deltas = []
            for row_idx, row in enumerate(decoded_history):
                text = self.tokenizer.decode(row, skip_special_tokens=True)
                if hold_incomplete:
                    text = text.rstrip("�")
                deltas.append(text[emitted_chars[row_idx] :])
                emitted_chars[row_idx] = len(text)
            return deltas

        def _maybe_decode(tokens: torch.Tensor) -> Union[torch.Tensor, str, List[str]]:
            nonlocal decoded_history
            if return_type != "str":
                return tokens
            decoded_history = (
                tokens if decoded_history is None else torch.cat([decoded_history, tokens], dim=-1)
            )
            deltas = _decode_delta(hold_incomplete=True)
            return deltas[0] if len(deltas) == 1 else deltas

        def _flush_held() -> Optional[Union[str, List[str]]]:
            """Emit a withheld partial character at stream end rather than dropping it."""
            if return_type != "str" or decoded_history is None:
                return None
            deltas = _decode_delta(hold_incomplete=False)
            if not any(deltas):
                return None
            return deltas[0] if len(deltas) == 1 else deltas

        try:
            for step_idx, (sampled_tokens, _, all_finished) in enumerate(
                self._generate_tokens(
                    current_tokens,
                    input_tokens,
                    batch_size,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temperature,
                    freq_penalty=freq_penalty,
                    repetition_penalty=repetition_penalty,
                    stop_at_eos=stop_at_eos,
                    stop_tokens=stop_tokens,
                    eos_token_for_padding=eos_token_for_padding,
                    finished_sequences=finished_sequences,
                    use_past_kv_cache=use_past_kv_cache,
                    use_stateful_cache=False,
                    mamba_cache=None,
                    mamba_conv_kernel=0,
                    is_encoder_decoder=_encdec_early,
                    batched_prompt_mask=(
                        _list_prompt_mask
                        if _is_batched_list
                        and isinstance(input, list)
                        and not _encdec_early
                        and initial_attention_mask is None
                        else None
                    ),
                    _generate_from_embeds=False,
                    encoder_input=encoder_input,
                    decoder_tokens=decoder_tokens,
                    generated_token_ids=None,
                    pixel_values=None,
                    multimodal_kwargs={},
                    verbose=verbose,
                    stopping_criteria_list=stopping_criteria_list,
                    initial_attention_mask=initial_attention_mask,
                    min_decoder_length=min_decoder_length,
                    ngram_processor=(self._encdec_ngram_processor() if _encdec_early else None),
                    encoder_attention_mask=encoder_attention_mask,
                    forced_eos_token_id=(
                        self._encdec_forced_eos_token_id() if _encdec_early else None
                    ),
                    suppress_processors=(
                        self._encdec_suppress_processors(decoder_tokens.shape[1])
                        if decoder_tokens is not None
                        else ()
                    ),
                    prompt_position_ids=position_ids,
                )
            ):
                new_tokens = sampled_tokens.unsqueeze(-1)

                if step_idx == 0:
                    accumulated_tokens = torch.cat([stream_prefix, new_tokens], dim=-1)
                    tokens_since_last_yield = accumulated_tokens.shape[1]
                else:
                    if accumulated_tokens is None:
                        accumulated_tokens = new_tokens
                    else:
                        accumulated_tokens = torch.cat([accumulated_tokens, new_tokens], dim=-1)
                    tokens_since_last_yield += 1

                if tokens_since_last_yield >= max_tokens_per_yield:
                    yield _maybe_decode(accumulated_tokens)
                    tokens_since_last_yield = 0
                    accumulated_tokens = None

                if all_finished:
                    if accumulated_tokens is not None:
                        yield _maybe_decode(accumulated_tokens)
                        accumulated_tokens = None
                    break

            # Yield remainder after loop completes without break
            if accumulated_tokens is not None:
                yield _maybe_decode(accumulated_tokens)
            held_back = _flush_held()
            if held_back is not None:
                yield held_back
        finally:
            self._capture_hf_cache = False
            if hasattr(self, "_last_hf_cache"):
                del self._last_hf_cache

    def hf_generate(
        self,
        input: str | list[str] | torch.Tensor = "",
        max_new_tokens: int = 10,
        stop_at_eos: bool = True,
        eos_token_id: int | Sequence[int] | None = None,
        do_sample: bool = True,
        top_k: int | None = None,
        top_p: float | None = None,
        temperature: float = 1.0,
        use_past_kv_cache: bool = True,
        return_type: str | None = "input",
        pixel_values: torch.Tensor | None = None,
        **generation_kwargs,
    ) -> str | list[str] | torch.Tensor | Any:  # Any for HF ModelOutput types
        # Any: beartype forward ref limitation (beartype#546)
        """Generate text using the underlying HuggingFace model with full HF API support.

        This method provides direct access to HuggingFace's generation API, forwarding all
        generation parameters (including output_scores, output_logits, output_attentions,
        output_hidden_states) directly to the underlying HF model. Use this when you need
        full HuggingFace generation features not supported by the standard generate() method.

        For the standard TransformerLens generation interface, use generate() instead.

        Args:
            input: Text string, list of strings, or tensor of tokens
            max_new_tokens: Maximum number of tokens to generate
            stop_at_eos: If True, stop generating tokens when the model outputs eos_token.
                If False, disable EOS stopping, including the model's configured EOS.
                Custom stopping criteria still apply.
            eos_token_id: The token ID (or sequence of IDs) to stop on. Ignored
                when stop_at_eos=False, matching generate().
            do_sample: If True, sample from the model's output distribution
            top_k: Number of tokens to sample from
            top_p: Probability mass to sample from
            temperature: Temperature for sampling
            use_past_kv_cache: If True, use KV caching for faster generation
            return_type: The type of output to return - 'input', 'str', or 'tokens'
            **generation_kwargs: Additional HuggingFace generation parameters including:
                - output_scores: Return generation scores
                - output_logits: Return generation logits
                - output_attentions: Return attention weights
                - output_hidden_states: Return hidden states
                - return_dict_in_generate: Return ModelOutput object
                - And any other HF generation parameters

        Returns:
            Generated sequence as string, list of strings, tensor, or HF ModelOutput
            depending on input type, return_type, and generation_kwargs.

        Example::

            # Get full HF ModelOutput with logits and attentions
            from transformer_lens import TransformerBridge
            model = TransformerBridge.boot_transformers("tiny-stories-1M")
            result = model.hf_generate(
                "Hello world",
                max_new_tokens=5,
                output_logits=True,
                output_attentions=True,
                return_dict_in_generate=True
            )
            print(result.sequences)  # Generated tokens
            print(result.logits)  # Logits for each generation step
            print(result.attentions)  # Attention weights
        """
        self._ensure_generation_supported("hf_generate")
        input_attention_mask: torch.Tensor | None = None
        # Handle string input by tokenizing it
        if isinstance(input, str):
            inputs = self.tokenizer(input, return_tensors="pt", padding=False, truncation=False).to(
                self.cfg.device
            )
            input_ids = inputs["input_ids"]
            input_type = "str"
        elif isinstance(input, list):
            is_encoder_decoder = getattr(
                getattr(self.original_model, "config", None), "is_encoder_decoder", False
            )
            tokenizer_kwargs = {} if is_encoder_decoder else {"padding_side": "left"}
            inputs = self.tokenizer(
                input,
                return_tensors="pt",
                padding=True,
                truncation=False,
                **tokenizer_kwargs,
            ).to(self.cfg.device)
            input_ids = inputs["input_ids"]
            input_attention_mask = inputs["attention_mask"]
            input_type = "list"
        else:
            input_ids = input
            # cfg.device is a str; comparing it to a torch.device is always unequal.
            if self.cfg.device is not None and input_ids.device != torch.device(self.cfg.device):
                input_ids = input_ids.to(self.cfg.device)
            input_type = "tokens"

        # Build generation_kwargs from explicit args and kwargs
        generation_kwargs = dict(generation_kwargs) if generation_kwargs is not None else {}
        if input_attention_mask is not None:
            generation_kwargs["attention_mask"] = input_attention_mask
        generation_kwargs.update(
            {
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
            }
        )
        # Without a tokenizer, HF takes the pad id from the model's generation_config.
        if self.tokenizer is not None:
            generation_kwargs.setdefault("pad_token_id", self.tokenizer.eos_token_id)
        # Temperature only matters when sampling. Whisper's generate samples whenever a
        # temperature above 0 is passed, so a greedy call must not send one.
        if do_sample:
            generation_kwargs["temperature"] = temperature

        if top_k is not None:
            generation_kwargs["top_k"] = top_k
        if top_p is not None:
            generation_kwargs["top_p"] = top_p
        if not stop_at_eos:
            # Omitting the kwarg would restore generation_config's EOS stopping.
            generation_kwargs["eos_token_id"] = None
        elif eos_token_id is not None:
            # cfg.eos_token_id can carry a chat model's full stop set; HF takes
            # int or list, so normalize any other sequence to a list.
            generation_kwargs["eos_token_id"] = (
                eos_token_id if isinstance(eos_token_id, int) else list(eos_token_id)
            )
        else:
            tokenizer_eos = self.tokenizer.eos_token_id if self.tokenizer is not None else None
            cfg_eos = getattr(self.cfg, "eos_token_id", None)
            if cfg_eos is None:
                stop_ids = []
            elif isinstance(cfg_eos, int):
                stop_ids = [cfg_eos]
            else:
                stop_ids = list(cfg_eos)
            if tokenizer_eos is not None and tokenizer_eos not in stop_ids:
                stop_ids.append(tokenizer_eos)
            if stop_ids:
                generation_kwargs["eos_token_id"] = stop_ids[0] if len(stop_ids) == 1 else stop_ids

        if pixel_values is not None:
            generation_kwargs["pixel_values"] = pixel_values

        if use_past_kv_cache:
            generation_kwargs["use_cache"] = True

        # HF dict flags that trigger ModelOutput returns
        hf_dict_flags = (
            "output_scores",
            "output_logits",
            "output_attentions",
            "output_hidden_states",
        )

        # If any HF-style output flags are provided, ensure return_dict_in_generate is set
        any_flag_set = False
        for f in hf_dict_flags:
            if generation_kwargs.get(f) is not None:
                generation_kwargs[f] = bool(generation_kwargs[f])
                any_flag_set = True

        if any_flag_set:
            generation_kwargs.setdefault("return_dict_in_generate", True)

        with torch.no_grad():
            outputs = self.original_model.generate(input_ids, **generation_kwargs)  # type: ignore[operator]

        # Check if output is a ModelOutput
        try:
            from transformers.utils import ModelOutput  # type: ignore

            is_model_output = isinstance(outputs, ModelOutput)
        except Exception:
            is_model_output = False

        # Return based on return_type and input format
        if return_type == "input" or return_type is None:
            if input_type == "str":
                # Decode the full output back to string
                if is_model_output and hasattr(outputs, "sequences"):
                    return self.tokenizer.decode(outputs.sequences[0], skip_special_tokens=True)
                return self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            elif input_type == "list":
                # Decode each sequence in the batch
                if is_model_output and hasattr(outputs, "sequences"):
                    return [
                        self.tokenizer.decode(seq, skip_special_tokens=True)
                        for seq in outputs.sequences
                    ]
                return [self.tokenizer.decode(seq, skip_special_tokens=True) for seq in outputs]
            else:
                # Return the full token sequence including input
                return outputs
        elif return_type == "tokens":
            return outputs
        else:
            # For other return types, default to the decoded text
            if input_type == "str":
                if is_model_output and hasattr(outputs, "sequences"):
                    return self.tokenizer.decode(outputs.sequences[0], skip_special_tokens=True)
                return self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            elif input_type == "list":
                if is_model_output and hasattr(outputs, "sequences"):
                    return [
                        self.tokenizer.decode(seq, skip_special_tokens=True)
                        for seq in outputs.sequences
                    ]
                return [self.tokenizer.decode(seq, skip_special_tokens=True) for seq in outputs]
            else:
                return outputs

    def prepare_multimodal_inputs(
        self,
        text: Union[str, List[str]],
        images: Optional[Any] = None,
    ) -> Dict[str, torch.Tensor]:
        """Prepare multimodal inputs using the model's processor.

        Converts text and images into model-ready tensors (input_ids, pixel_values,
        attention_mask, etc.) using the HuggingFace processor loaded during boot().

        Args:
            text: Text prompt(s), typically containing image placeholder tokens
                (e.g., "<image>" for LLaVA).
            images: PIL Image or list of PIL Images to process. Pass None for
                text-only inputs on a multimodal model.

        Returns:
            Dictionary with 'input_ids', 'pixel_values', 'attention_mask', etc.
            All tensors are moved to the model's device.

        Raises:
            ValueError: If model is not multimodal or processor is not available.
        """
        if not getattr(self.cfg, "is_multimodal", False):
            raise ValueError(
                "prepare_multimodal_inputs() requires a multimodal model "
                "(cfg.is_multimodal must be True)"
            )
        if self.processor is None:
            raise ValueError(
                "No processor available. Load model with boot_transformers() or "
                "set bridge.processor = AutoProcessor.from_pretrained(...) manually."
            )
        inputs = self.processor(text=text, images=images, return_tensors="pt")
        return {k: v.to(self.cfg.device) if hasattr(v, "to") else v for k, v in inputs.items()}

    def to(self, *args, **kwargs) -> "TransformerBridge":
        """Move model to device and/or change dtype.

        ``cfg.device`` and ``cfg.dtype`` follow the parameters, here and through every other
        cast or move that reaches the bridge (``half()``, a parent module's ``to()``).

        Args:
            args: Positional arguments for nn.Module.to
            kwargs: Keyword arguments for nn.Module.to
            print_details: Whether to print details about device/dtype changes (default: True)

        Returns:
            Self for chaining
        """
        # Extract print_details if provided
        print_details = kwargs.pop("print_details", True)

        # Handle both device and dtype changes
        # torch.nn.Module.to() supports: to(device), to(dtype), to(device, dtype),
        # to(device=...), to(dtype=...), to(device=..., dtype=...)
        target_device, target_dtype = None, None

        if len(args) >= 1:
            first_arg = args[0]
            if isinstance(first_arg, (torch.device, str)):
                target_device = first_arg
            elif isinstance(first_arg, torch.dtype):
                target_dtype = first_arg
        if len(args) >= 2:
            second_arg = args[1]
            if isinstance(second_arg, torch.dtype):
                target_dtype = second_arg

        # these override positional args
        if "device" in kwargs:
            target_device = kwargs["device"]
        if "dtype" in kwargs:
            target_dtype = kwargs["dtype"]

        # Moving a multi-device (device_map-dispatched) model to a single device would
        # collapse the split and break accelerate's hook routing. Warn and drop the
        # device move; still honor dtype changes.
        if target_device is not None and getattr(self.cfg, "n_devices", 1) > 1:
            warnings.warn(
                f"TransformerBridge.to({target_device!r}) ignored: model is dispatched "
                f"across {self.cfg.n_devices} devices via device_map. Reload with "
                "device=... (and no device_map/n_devices) to move to a single device.",
                stacklevel=2,
            )
            target_device = None

        try:
            if target_device is not None:
                move_to_and_update_config(self, target_device, print_details)
            if target_dtype is not None:
                move_to_and_update_config(self, target_dtype, print_details)

            # A device move dropped for a multi-device model must not reach the
            # wrapped module either.
            if target_device is None and (len(args) > 0 or "device" in kwargs):
                kwargs.pop("device", None)
                args = tuple(a for a in args if not isinstance(a, (torch.device, str)))
            self.original_model = self.original_model.to(*args, **kwargs)
        finally:
            # cfg is written before the move, so a move torch refuses would leave it wrong,
            # and a tensor or int target is never parsed above.
            self._sync_cfg_to_parameters()
        return self

    def _apply(self, fn: Any, recurse: bool = True) -> "TransformerBridge":
        """Re-read cfg after the traversal: half(), a parent's to() and the like skip to()."""
        super()._apply(fn, recurse=recurse)
        self._sync_cfg_to_parameters()
        return self

    def _sync_cfg_to_parameters(self) -> None:
        """Make cfg.dtype and cfg.device describe the wrapped model, when there is one."""
        try:
            model, cfg = self.original_model, self.cfg
        except AttributeError:
            # Non-torch drivers and __new__ scaffolds have no local module to read.
            return
        sync_cfg_to_parameters(cfg, model)

    def _to_backend(
        self, backend: str, device: Optional[Union[int, torch.device]]
    ) -> "TransformerBridge":
        """Shared body of cuda(), xpu(), ipu() and mtia(): an int is that backend's index."""
        if isinstance(device, int):
            return self.to(f"{backend}:{device}")
        return self.to(backend if device is None else device)

    def cuda(self, device: Optional[Union[int, torch.device]] = None) -> "TransformerBridge":
        """Move model to CUDA.

        Args:
            device: CUDA device

        Returns:
            Self for chaining
        """
        return self._to_backend("cuda", device)

    def xpu(self, device: Optional[Union[int, torch.device]] = None) -> "TransformerBridge":
        """Move model to XPU.

        Args:
            device: XPU device

        Returns:
            Self for chaining
        """
        return self._to_backend("xpu", device)

    def ipu(self, device: Optional[Union[int, torch.device]] = None) -> "TransformerBridge":
        """Move model to IPU.

        Args:
            device: IPU device

        Returns:
            Self for chaining
        """
        return self._to_backend("ipu", device)

    def mtia(self, device: Optional[Union[int, torch.device]] = None) -> "TransformerBridge":
        """Move model to MTIA.

        Args:
            device: MTIA device

        Returns:
            Self for chaining
        """
        return self._to_backend("mtia", device)

    def cpu(self) -> "TransformerBridge":
        """Move model to CPU.

        Returns:
            Self for chaining
        """
        return self.to(torch.device("cpu"))

    def mps(self) -> "TransformerBridge":
        """Move model to MPS.

        Returns:
            Self for chaining
        """
        return self.to(torch.device("mps"))

    def train(self, mode: bool = True) -> "TransformerBridge":
        """Set training mode, propagating to the wrapped source model.

        ``original_model`` lives in ``__dict__`` rather than the registered
        module tree, so the inherited ``nn.Module.train()`` recursion does not
        reach it.
        """
        super().train(mode)
        original = getattr(self, "original_model", None)
        if isinstance(original, torch.nn.Module):
            original.train(mode)
        return self

    def set_use_attn_result(self, use_attn_result: bool):
        """Toggle whether to explicitly calculate and expose the result for each attention head.

        Useful for interpretability but can easily burn through GPU memory.
        """
        if use_attn_result:
            self._validate_attention_fork_supported("use_attn_result")
        self.cfg._set_bridge_managed_hook_flag("use_attn_result", use_attn_result)
        self._propagate_attention_flag("use_attn_result", use_attn_result)

    def set_use_split_qkv_input(self, use_split_qkv_input: bool):
        """Toggle independent residual copies for Q/K/V so each path can be patched alone.

        Mutually exclusive with `use_attn_in` — set that flag off first if it's on.
        """
        if use_split_qkv_input:
            if bool(getattr(self.cfg, "use_attn_in", False)):
                raise ValueError(
                    "use_split_qkv_input and use_attn_in are mutually exclusive. "
                    "Call set_use_attn_in(False) before enabling use_split_qkv_input."
                )
            self._validate_attention_fork_supported("use_split_qkv_input")
        self.cfg._set_bridge_managed_hook_flag("use_split_qkv_input", use_split_qkv_input)
        self._propagate_attention_flag("use_split_qkv_input", use_split_qkv_input)

    def set_use_attn_in(self, use_attn_in: bool):
        """Toggle a single 4D residual copy feeding all three Q/K/V projections.

        Mutually exclusive with `use_split_qkv_input` — set that flag off first
        if it's on. When on, `hook_attn_in` fires at
        `[batch, pos, n_heads, d_model]`, enabling coarse-grained interventions
        on the residual-stream copy shared across Q/K/V.
        """
        if use_attn_in:
            if bool(getattr(self.cfg, "use_split_qkv_input", False)):
                raise ValueError(
                    "use_attn_in and use_split_qkv_input are mutually exclusive. "
                    "Call set_use_split_qkv_input(False) before enabling use_attn_in."
                )
            self._validate_attention_fork_supported("use_attn_in")
        self.cfg._set_bridge_managed_hook_flag("use_attn_in", use_attn_in)
        self._propagate_attention_flag("use_attn_in", use_attn_in)

    def set_use_hook_mlp_in(self, use_hook_mlp_in: bool) -> None:
        """Toggle the ``hook_mlp_in`` HookPoint (the MLP-branch entry: pre-ln2, or
        the MLP input on post-norm blocks), matching legacy semantics.

        Raises ``NotImplementedError`` on parallel blocks with no pre-MLP norm, where
        ``hook_mlp_in`` has nothing to capture; ``blocks.N.mlp.hook_in`` carries the MLP input there.
        """
        if use_hook_mlp_in and hasattr(self, "blocks"):
            uncaptured = {
                idx: type(block).__name__
                for idx, block in enumerate(self.blocks)
                if isinstance(block, BlockBridge)
                and "hook_mlp_in" not in block.hook_aliases
                and block._mlp_in_capture_target() is None
            }
            if uncaptured:
                raise NotImplementedError(
                    f"use_hook_mlp_in: blocks {list(uncaptured)} "
                    f"({sorted(set(uncaptured.values()))}) have no pre-MLP norm for "
                    "hook_mlp_in to capture (attention and MLP read the same input in "
                    "parallel), so it would never fire there. Hook blocks.N.mlp.hook_in "
                    "for the MLP input instead."
                )
        self.cfg._set_bridge_managed_hook_flag("use_hook_mlp_in", use_hook_mlp_in)
        if not hasattr(self, "blocks"):
            return
        for block in self.blocks:
            block_cfg = getattr(block, "config", None)
            if block_cfg is not None and block_cfg is not self.cfg:
                try:
                    self._write_propagated_hook_flag(block_cfg, "use_hook_mlp_in", use_hook_mlp_in)
                except (AttributeError, TypeError):
                    pass
            block._use_hook_mlp_in = use_hook_mlp_in

    @staticmethod
    def _write_propagated_hook_flag(config: Any, flag_name: str, value: bool) -> None:
        """Write a cloned config flag without dispatching through its live Bridge."""
        if isinstance(config, TransformerBridgeConfig):
            config._set_bridge_managed_hook_flag(flag_name, value)
        else:
            object.__setattr__(config, flag_name, value)

    def _propagate_attention_flag(self, flag_name: str, value: bool) -> None:
        """Mirror `bridge.cfg.<flag>` onto every block's attention config.

        Some adapters (Llama family) deep-copy the block template during
        `setup_blocks_bridge`, cloning the attention bridge's config along
        with it. Others (Pythia, GPT-2) override `__deepcopy__` to share the
        config. Setting the flag only on `self.cfg` silently misses the
        cloned-config case. Propagating explicitly keeps both patterns
        honest — a no-op when configs are shared, a correctness fix when
        they aren't.
        """
        if not hasattr(self, "blocks"):
            return
        for block in self.blocks:
            attn = block._modules.get("attn") if hasattr(block, "_modules") else None
            if attn is None:
                continue
            attn_cfg = getattr(attn, "config", None)
            if attn_cfg is not None and attn_cfg is not self.cfg:
                try:
                    self._write_propagated_hook_flag(attn_cfg, flag_name, value)
                except (AttributeError, TypeError):
                    # Some config-like objects reject attributes even when
                    # bypassing their custom __setattr__ implementation.
                    pass

    def _validate_attention_fork_supported(self, flag_name: str) -> None:
        """Raise / warn if the model can't honor a fine-grained attention flag.

        The post-ln1 fork path lives on JointQKVAttentionBridge and
        PositionEmbeddingsAttentionBridge. Plain AttentionBridge delegates to
        HF and exposes no fork point; we raise rather than setting the flag
        silently. For hybrid models (some attention layers, some not), we warn
        and list which layers will honor the flag.
        """
        # Deferred imports: tight circular dependency with bridge setup.
        from transformer_lens.model_bridge.generalized_components.joint_qkv_attention import (
            JointQKVAttentionBridge,
        )
        from transformer_lens.model_bridge.generalized_components.position_embeddings_attention import (
            PositionEmbeddingsAttentionBridge,
        )

        if not hasattr(self, "blocks"):
            raise NotImplementedError(
                f"{flag_name}: this bridge has no `blocks` attribute, so no "
                "attention bridges to apply the flag to."
            )
        supported_classes = (JointQKVAttentionBridge, PositionEmbeddingsAttentionBridge)
        supporting_layers: list[int] = []
        attn_classes: set[str] = set()
        total_with_attn = 0
        for idx, block in enumerate(self.blocks):
            attn = block._modules.get("attn") if hasattr(block, "_modules") else None
            if attn is None:
                continue
            total_with_attn += 1
            attn_classes.add(type(attn).__name__)
            supports_flag = (
                bool(getattr(attn, "supports_attn_result", False))
                if flag_name == "use_attn_result"
                else isinstance(attn, supported_classes)
            )
            if supports_flag:
                supporting_layers.append(idx)
        if total_with_attn == 0:
            raise NotImplementedError(f"{flag_name}: no attention bridges found on self.blocks.")
        if not supporting_layers:
            if flag_name == "use_attn_result":
                capability_detail = "Per-head result computation is unavailable."
            else:
                capability_detail = "No hook point is available before the Q/K/V projections."
            raise NotImplementedError(
                f"{flag_name}: none of this model's attention bridges support "
                "the requested fine-grained attention hook. Found attention classes: "
                f"{sorted(attn_classes)}. Supported classes: "
                f"{[c.__name__ for c in supported_classes]}. {capability_detail}"
            )
        if len(supporting_layers) < total_with_attn:
            skipped = total_with_attn - len(supporting_layers)
            warnings.warn(
                f"{flag_name}: {skipped} of {total_with_attn} attention layers "
                "use an attention-bridge class that cannot honor this flag "
                f"(attention classes present: {sorted(attn_classes)}). "
                f"The flag will affect layers: {supporting_layers}.",
                stacklevel=3,
            )

    def _is_valid_bridge_path(self, hf_path: str) -> bool:
        """Check if a HuggingFace path corresponds to a valid bridge component.

        This validates that the path follows the bridge component structure and doesn't
        contain nested HuggingFace components that should have been wrapped.

        Args:
            hf_path: HuggingFace path after removing _original_component

        Returns:
            True if the path is valid, False if it contains nested HF components
        """
        parts = hf_path.split(".")

        # Get the component mapping for validation
        component_mapping = self.adapter.component_mapping
        if not component_mapping:
            return True  # If no mapping, accept all keys

        # Walk through the path and check if each level is a registered bridge component
        # For example, transformer.h.0.mlp.in.weight should be valid
        # but transformer.h.0.mlp.c_fc.weight should be invalid (c_fc is nested HF component)

        # Start from the root
        current_component = None
        idx = 0

        # Find which top-level component this belongs to
        for tl_name, component in component_mapping.items():
            if component.name and hf_path.startswith(component.name + "."):
                current_component = component
                # Skip past the HF prefix
                remaining_path = hf_path[len(component.name) + 1 :]
                parts = remaining_path.split(".")
                idx = 0
                break

        if current_component is None:
            return True  # Path doesn't match any component, let it through

        # Special handling for blocks
        if hasattr(current_component, "is_list_item") and current_component.is_list_item:
            # Skip the layer index
            if idx < len(parts) and parts[idx].isdigit():
                idx += 1

        # Now validate the rest of the path against submodules
        while idx < len(parts):
            part = parts[idx]

            # If we hit 'weight' or 'bias', we're at a parameter - this is valid
            if part in ("weight", "bias"):
                return True

            # Check if this part is a registered submodule
            if hasattr(current_component, "submodules") and current_component.submodules:
                if part in current_component.submodules:
                    current_component = current_component.submodules[part]
                    idx += 1
                    continue
                else:
                    # This part is not a registered bridge component
                    # It's likely a nested HF component (like c_fc, c_proj, c_attn)
                    return False
            else:
                # No submodules to check, but not at a parameter yet
                # Check if next is weight/bias
                if idx + 1 < len(parts) and parts[idx + 1] in ("weight", "bias"):
                    return True
                # Otherwise this is likely a nested HF component
                return False

            idx += 1

        return True

    def _normalize_bridge_key_to_hf(self, key: str) -> str:
        """Normalize a key that uses bridge attribute names to use HF module names.

        PyTorch's state_dict uses the Python attribute names (e.g., 'ln1')
        but the conversion logic expects HF module names (e.g., 'ln_1'). This
        function only replaces non-nested component names, leaving bridge
        subcomponents (like 'in', 'out', 'q', 'k', 'v') unchanged since they're
        handled by the component structure.

        Args:
            key: Key that may use bridge attribute names

        Returns:
            Key with attribute names replaced by module names where needed
        """
        component_mapping = self.adapter.component_mapping
        if not component_mapping:
            return key

        # Build a mapping of only the direct module attribute names to HF names
        # We only care about top-level and block-level component names, NOT subcomponents
        attr_to_hf = {}

        # Map top-level components
        block_list_names = {"blocks", "L_blocks", "H_blocks", "encoder_blocks", "decoder_blocks"}
        for tl_name, component in component_mapping.items():
            if component.name and tl_name not in block_list_names:
                # Skip if TL name is already a segment of its HF path (avoids doubling).
                if tl_name != component.name and tl_name not in component.name.split("."):
                    attr_to_hf[tl_name] = component.name

        # Map block-level components (ln1, ln2, attn, mlp) per block list: an encoder and
        # a decoder can give one name different HF modules (BART-family ln2 is the
        # encoder's final_layer_norm but the decoder's encoder_attn_layer_norm).
        block_attr_to_hf: dict[str, dict[str, str]] = {}
        for bl_name in sorted(block_list_names):
            blocks_component = component_mapping.get(bl_name)
            if blocks_component and hasattr(blocks_component, "submodules"):
                names = {
                    tl_subname: subcomponent.name
                    for tl_subname, subcomponent in blocks_component.submodules.items()
                    if subcomponent.name and tl_subname != subcomponent.name
                }
                attr_to_hf.update(names)
                if blocks_component.name:
                    block_attr_to_hf[blocks_component.name] = names
        block_path = next((path for path in block_attr_to_hf if key.startswith(path + ".")), None)
        if block_path is not None:
            attr_to_hf = {**attr_to_hf, **block_attr_to_hf[block_path]}

        # Replace only these specific attribute names in the key
        # We need to be careful to only replace whole path components, not substrings
        parts = key.split(".")
        result_parts = []

        for part in parts:
            if part in attr_to_hf:
                result_parts.append(attr_to_hf[part])
            else:
                result_parts.append(part)

        return ".".join(result_parts)

    def state_dict(self, destination=None, prefix="", keep_vars=False):
        """Get state dict with TransformerLens format keys.

        Converts HuggingFace format keys to TransformerLens format and drops the
        _original_component aliases of weights a bridge component already exposes.
        Weights and buffers no bridge component maps (batched MoE experts, SSM
        parameters, learned vision embeddings, ...) are kept under the name of the
        closest mapped component plus their own path below it, so the result always
        describes the whole model. The exception is a fused projection a component
        split into its own weights (q/k/v, gate/in): forward() no longer reads it.

        A direct no-argument call returns a clean state dict with bridge component
        paths converted to TL format. Calls that supply ``destination`` or
        ``prefix`` use standard ``nn.Module`` recursive semantics so a Bridge can
        compose inside a parent module.

        Args:
            destination: Optional dict to store state dict in
            prefix: Optional prefix to add to all keys
            keep_vars: Whether to keep variables as Variables instead of tensors

        Returns:
            Direct calls return TransformerLens-format keys; recursive calls
            return the supplied destination with standard module-tree keys.
        """
        if destination is not None or prefix:
            return super().state_dict(
                destination=destination,
                prefix=prefix,
                keep_vars=keep_vars,
            )

        raw_state_dict = self.original_model.state_dict(keep_vars=keep_vars)

        return {
            tl_key: raw_state_dict[actual_keys[0]]
            for tl_key, actual_keys in self._tl_key_to_actual_keys(raw_state_dict).items()
        }

    def _mapped_tl_keys(
        self, raw_state_dict: dict[str, torch.Tensor]
    ) -> tuple[dict[str, list[str]], list[tuple[str, str]]]:
        """Split the raw keys into those a bridge component maps and the rest.

        Returns the TL-format key of every mapped weight with all raw paths that
        reach it, and ``(TL-format key, raw key)`` pairs for the remaining keys. A
        fused projection the bridge split into its own weights is in neither.
        """
        component_names: dict[nn.Module, str] = {}
        split_projections: set[nn.Module] = set()
        for name, module in self.named_modules(remove_duplicate=False):
            if isinstance(module, GeneralizedComponent):
                if not any(part.startswith("_") for part in name.split(".")):
                    component_names.setdefault(module, name)
                split_projection = module.split_projection()
                if split_projection is not None:
                    split_projections.add(split_projection)

        def unmapped_tl_key(actual_key: str) -> Optional[str]:
            """The deepest component's name plus the tensor's own path under it."""
            parts = actual_key.split(".")
            owner, own_path = "", parts
            module: nn.Module = self.original_model
            for depth, part in enumerate(parts, start=1):
                child = module._modules.get(part)
                if child is None:
                    break
                module = child
                if module in split_projections:
                    return None
                if module in component_names:
                    owner, own_path = component_names[module], parts[depth:]
            path = [part for part in own_path if part != "_original_component"]
            return ".".join([owner, *path] if owner else path)

        mapped: dict[str, list[str]] = {}
        unmapped: list[tuple[str, str]] = []
        for actual_key in raw_state_dict:
            if actual_key == "_original_component" or actual_key.startswith("_original_component."):
                continue
            clean_key = actual_key.replace("._original_component", "")
            if self._is_valid_bridge_path(clean_key):
                # Normalize bridge component names to HF names for conversion
                # (e.g., 'ln1' -> 'ln_1', 'mlp.in' -> 'mlp.c_fc')
                hf_key = self._normalize_bridge_key_to_hf(clean_key)
                tl_key = self.adapter.convert_hf_key_to_tl_key(hf_key)
                mapped.setdefault(tl_key, []).append(actual_key)
            else:
                unmapped_key = unmapped_tl_key(actual_key)
                if unmapped_key is not None:
                    unmapped.append((unmapped_key, actual_key))
        return mapped, unmapped

    def _tl_key_to_actual_keys(
        self, raw_state_dict: dict[str, torch.Tensor]
    ) -> dict[str, list[str]]:
        """Map each key state_dict() emits to every raw parameter/buffer path behind it.

        Shared by state_dict() and load_state_dict() so the two stay inverses.
        Bridge components frequently expose the same underlying parameter
        through more than one attribute path (e.g. GPT-2's split q/k/v weights
        are views into the wrapped module's combined c_attn weight, reachable
        both via a block-level shortcut and via the nested _original_component
        chain) - all of those aliases must be written for the round trip to
        actually change what forward() reads, not just what state_dict() shows.
        """
        mapping, unmapped = self._mapped_tl_keys(raw_state_dict)

        # Most unmapped paths are aliases of a mapped weight. Keep the ones that are not:
        # nothing else in the state dict would record their values.
        owners: dict[int, list[tuple[int, int, str]]] = {}

        def claim(tl_key: str, actual_key: str) -> None:
            storage, start, stop = _storage_span(raw_state_dict[actual_key])
            owners.setdefault(storage, []).append((start, stop, tl_key))

        for tl_key, actual_keys in mapping.items():
            for actual_key in actual_keys:
                claim(tl_key, actual_key)
        mapped_keys = set(mapping)
        for tl_key, actual_key in unmapped:
            if tl_key in mapped_keys:
                continue
            storage, start, stop = _storage_span(raw_state_dict[actual_key])
            owner = next(
                (key for lo, hi, key in owners.get(storage, []) if start < hi and lo < stop), None
            )
            if owner is None:
                mapping.setdefault(tl_key, []).append(actual_key)
                claim(tl_key, actual_key)
            elif owner not in mapped_keys:
                mapping[owner].append(actual_key)
        return mapping

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Load state dict into the model, handling both clean keys and original keys with _original_component references.

        Accepts three key formats: TL-format keys as emitted by state_dict()
        (e.g. "blocks.0.attn.q.weight"), raw native parameter paths (e.g. for
        ``boot_native`` / tracr-style loading), and raw paths with
        "_original_component" segments stripped.

        Args:
            state_dict: Dictionary containing a whole state of the module
            strict: Whether to strictly enforce that the keys in state_dict match the keys returned by this module's state_dict() function
            assign: Whether to assign items in the state dictionary to their corresponding keys in the module instead of copying them

        Returns:
            NamedTuple with missing_keys and unexpected_keys fields
        """
        current_state_dict = self.original_model.state_dict(keep_vars=True)
        clean_to_actual = {}
        for actual_key in current_state_dict.keys():
            if actual_key != "_original_component":
                clean_to_actual[actual_key.replace("._original_component", "")] = actual_key

        tl_to_actual = self._tl_key_to_actual_keys(current_state_dict)

        mapped_state_dict = {}
        unexpected_keys = []
        for input_key, value in state_dict.items():
            if input_key in current_state_dict:
                mapped_state_dict[input_key] = value
            elif input_key in clean_to_actual:
                mapped_state_dict[clean_to_actual[input_key]] = value
            elif input_key in tl_to_actual:
                for actual_key in tl_to_actual[input_key]:
                    mapped_state_dict[actual_key] = value
            else:
                unexpected_keys.append(input_key)

        # A TL key's actual-key aliases share the same underlying storage (see
        # _tl_key_to_actual_keys), so writing any one of them already updates
        # what forward() reads for all of them. Treat the group as satisfied
        # if any alias was written -- e.g. a caller supplying clean/raw keys
        # (the branch above maps each clean key to exactly one actual key)
        # shouldn't have the *other*, unwritten aliases reported as missing.
        missing_keys = sorted(
            actual_key
            for actual_keys in tl_to_actual.values()
            if not any(k in mapped_state_dict for k in actual_keys)
            for actual_key in actual_keys
        )

        if strict and (missing_keys or unexpected_keys):
            error_msgs = []
            if unexpected_keys:
                error_msgs.append(
                    "Unexpected key(s) in state_dict: "
                    + ", ".join(f'"{k}"' for k in sorted(unexpected_keys))
                )
            if missing_keys:
                error_msgs.append(
                    "Missing key(s) in state_dict: " + ", ".join(f'"{k}"' for k in missing_keys)
                )
            raise RuntimeError(
                "Error(s) in loading state_dict for {}:\n\t{}".format(
                    type(self.original_model).__name__, "\n\t".join(error_msgs)
                )
            )

        if not assign:
            result = self.original_model.load_state_dict(
                mapped_state_dict, strict=False, assign=False
            )
            return type(result)(missing_keys=missing_keys, unexpected_keys=unexpected_keys)

        # assign=True normally makes nn.Module.load_state_dict *replace* each
        # target parameter/buffer with the incoming tensor rather than copying
        # into existing storage. Any key whose current tensor shares storage
        # with another key -- a split QKV/gate-up component's view into a
        # combined weight, the combined weight itself (writing it directly
        # would silently orphan the views), or a tied pair like embed/unembed
        # -- would desync from whatever it shares storage with: the bridge
        # might keep reading a stale value, or a live view not even part of
        # this load would silently keep the pre-load data while
        # original_model.state_dict() (what save_pretrained() exports) shows
        # the new one. Route every key in a storage-sharing group through an
        # explicit in-place .data.copy_() instead, regardless of the caller's
        # assign=True, so those relationships survive.
        shared_keys = _storage_group_keys(current_state_dict)

        copy_items: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        passthrough_items = {}
        errors = []
        for key, value in mapped_state_dict.items():
            target = current_state_dict.get(key)
            if target is None or key not in shared_keys:
                passthrough_items[key] = value
                continue
            problems = []
            if target.is_meta:
                # copy_() onto a meta tensor silently no-ops rather than
                # raising, so a meta target would otherwise report a
                # successful load while never actually materializing.
                problems.append(
                    "the current parameter is a meta tensor; an in-place copy "
                    "can't materialize it, and this key shares storage with "
                    "another parameter so ordinary assign=True replacement "
                    "isn't safe here either"
                )
            else:
                if tuple(target.shape) != tuple(value.shape):
                    problems.append(f"shape {tuple(value.shape)} != expected {tuple(target.shape)}")
                if target.dtype != value.dtype:
                    problems.append(f"dtype {value.dtype} != expected {target.dtype}")
                if target.device != value.device:
                    problems.append(f"device {value.device} != expected {target.device}")
            if problems:
                errors.append(f'"{key}": ' + "; ".join(problems))
            else:
                copy_items[key] = (target, value)

        if errors:
            raise RuntimeError(
                "Cannot load the following key(s) with assign=True: each shares "
                "storage with another parameter/buffer (e.g. a split QKV/"
                "gate-up component's view into a combined weight, or a tied "
                "pair like embed/unembed), so it can only be loaded via an "
                "in-place copy, which requires an exact match.\n\t" + "\n\t".join(errors)
            )

        for target, value in copy_items.values():
            with torch.no_grad():
                target.data.copy_(value)

        result = self.original_model.load_state_dict(passthrough_items, strict=False, assign=True)
        refresh_container_state_owners(self)
        return type(result)(missing_keys=missing_keys, unexpected_keys=unexpected_keys)

    def get_params(self):
        """Access to model parameters in the format expected by SVDInterpreter.

        For missing weights, returns zero tensors of appropriate shape instead of raising exceptions.
        This ensures compatibility across different model architectures.

        Returns:
            dict: Dictionary of parameter tensors with TransformerLens naming convention

        Raises:
            ValueError: If configuration is inconsistent (e.g., cfg.n_layers != len(blocks))
        """
        return get_bridge_params(self)

    # NOTE: list_supported_models and check_model_support are attached to this class
    # dynamically by transformer_lens.model_bridge.sources.transformers module.
    # These are HuggingFace-specific methods that belong in the transformers source module.
