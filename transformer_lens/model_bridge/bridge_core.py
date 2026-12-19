"""Framework-agnostic bridge surface shared by TransformerBridge and RemoteBridge."""
from __future__ import annotations

import functools
import gc
import inspect
import re
import warnings
from contextlib import contextmanager
from functools import lru_cache, partial
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    Iterator,
    List,
    Literal,
    Mapping,
    Optional,
    Tuple,
    Union,
    cast,
    overload,
)

import torch
from torch.nn import functional as F

from transformer_lens.ActivationCache import ActivationCache
from transformer_lens.hook_points import HookPoint, LensHandle, _mark_caching_hook
from transformer_lens.model_bridge.architecture_adapter import ArchitectureAdapter
from transformer_lens.model_bridge.driver_protocol import to_torch
from transformer_lens.model_bridge.exceptions import StopAtLayerException
from transformer_lens.model_bridge.generalized_components.base import alias_generation
from transformer_lens.utilities.aliases import resolve_alias
from transformer_lens.utilities.lm_utils import lm_cross_entropy_loss
from transformer_lens.utilities.slice import Slice, SliceInput

# Aliased: the caching methods take a ``remove_batch_dim`` flag that would shadow it.
from transformer_lens.utilities.tensors import remove_batch_dim as drop_batch_dim

_BLOCK_PATTERN = re.compile("blocks\\.(\\d+)")

# Block-list container attributes a bridge may expose.
_BLOCK_LIST_ATTRS = ("blocks", "encoder_blocks", "decoder_blocks", "L_blocks", "H_blocks")
# Encoder blocks name self-attention ``attn``; decoder blocks name it ``self_attn``
# (``cross_attn`` is a separate submodule, deliberately excluded from stacking).
_SELF_ATTENTION_NAMES = {"attn": ("attn", "self_attn")}


def _gc_paused(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Pause Python's cyclic garbage collector for the duration of a hooked run.

    A hooked run allocates thousands of short-lived objects (hook closures, torch hook
    handles, cache entries). Each allocation burst triggers generational collections
    that walk the whole heap, which a loaded model makes large (~0.5M tracked objects
    for GPT-2): about a quarter of ``run_with_cache``'s wall time. The objects are freed
    by refcounting anyway; any cycles are collected after the run, once the collector
    is re-enabled. Nested calls and callers who disabled gc themselves are left alone.
    """

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if not gc.isenabled():
            return fn(*args, **kwargs)
        gc.disable()
        try:
            return fn(*args, **kwargs)
        finally:
            gc.enable()

    return wrapper


def _validate_execution_kwargs(kwargs: Mapping[str, Any], caller: str) -> None:
    """Reject helper-only arguments before they can disappear into a driver's kwargs."""
    # None is what input_to_embed returns, so the HookedTransformer resume idiom still runs.
    if kwargs.get("shortformer_pos_embed") is not None:
        raise ValueError(
            f"{caller}() does not use shortformer_pos_embed: shortformer blocks re-derive "
            "their positions from position_ids, so a tensor passed here would be ignored. "
            "Pass position_ids to change the positions."
        )
    for name in kwargs:
        if name in ("fwd_hook", "bwd_hook"):
            correct = f"{name}s"
            hint = f"use run_with_hooks({correct}=...) or hooks({correct}=...)."
        elif name in ("fwd_hooks", "bwd_hooks"):
            hint = f"use run_with_hooks({name}=...) or hooks({name}=...)."
        elif name in ("names_filter", "incl_bwd", "pos_slice", "return_cache_object"):
            hint = f"use run_with_cache({name}=...) to scope caching."
        elif name in ("reset_hooks_end", "clear_contexts", "remove_batch_dim"):
            hint = f"use run_with_hooks({name}=...) or run_with_cache({name}=...)."
        else:
            continue
        raise TypeError(f"{caller}() got an unexpected keyword argument {name!r}; {hint}")


def _input_batch_size(*inputs: Any) -> Optional[int]:
    """The batch size of the first input that states it (a string, list of strings or tensor).

    A 1-D tensor is one sequence. Returns None when no input says, so the caller can fall
    back to inferring it from what was cached.
    """
    for value in inputs:
        if isinstance(value, str):
            return 1
        if isinstance(value, list) and value and all(isinstance(v, str) for v in value):
            return len(value)
        if isinstance(value, torch.Tensor) and value.ndim > 0:
            return 1 if value.ndim == 1 else int(value.shape[0])
    return None


def build_alias_to_canonical_map(hook_dict: Any, prefix: str = "") -> dict:
    """Map alias hook names to their canonical names (where ``.name`` differs from the key)."""
    aliases: dict = {}
    for key, value in hook_dict.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            aliases.update(build_alias_to_canonical_map(value, full_key))
        elif hasattr(value, "name"):
            if key != value.name:
                aliases[full_key] = value.name
    return aliases


class _FiredHookTracker:
    """Which of one run's caller-supplied forward hooks fired, and whether it mattered.

    A hook can attach to a hook point the forward never reaches (a switched-on fork the
    attention bridge does not implement, say); the caller then reads or edits nothing
    and nothing says so. A resumed run (``start_at_layer=k``) is the converse: HF still
    computes blocks below ``k`` and the embedding stage from a placeholder input, so
    hooks there fire on activations block ``k`` then throws away. One warning per kind
    per run names such hooks.
    """

    def __init__(self) -> None:
        self.fired: Dict[str, bool] = {}
        self.discarded: set[str] = set()
        self.layers: Dict[str, List[int]] = {}
        self.embedding_labels: set[str] = set()
        self.other_labels: set[str] = set()
        self.ran_embedding = False
        self.ran_to_the_end = False
        self.furthest_stop = 0
        self.run_start: Optional[int] = None
        self.positions_reach_blocks = False

    def track(self, label: str, name: str, hook_fn: Callable) -> Callable:
        """Wrap ``hook_fn`` so its calls mark ``label`` as fired, or as fired on a discarded path."""
        # Library cache callbacks are attached to every hook point, silent ones included.
        if getattr(hook_fn, "_is_caching_hook", False):
            return hook_fn
        layer: Optional[int] = None
        if name.startswith("blocks."):
            index = name.split(".")[1]
            layer = int(index) if index.isdigit() else None
        embedding = layer is None and BridgeCore._is_embedding_stage_hook(name)
        positional = embedding and (name == "hook_pos_embed" or name.startswith("pos_embed."))
        self.fired.setdefault(label, False)
        if layer is not None:
            self.layers.setdefault(label, []).append(layer)
        elif embedding:
            self.embedding_labels.add(label)
        else:
            self.other_labels.add(label)

        def discarded() -> bool:
            if self.run_start is None:
                return False
            if layer is not None:
                return layer < self.run_start
            # A shortformer feeds its position embedding to every block's attention.
            return embedding and not (positional and self.positions_reach_blocks)

        def tracked(tensor: Any, hook: Any, _fn: Callable = hook_fn, _label: str = label) -> Any:
            if discarded():
                self.discarded.add(_label)
            else:
                self.fired[_label] = True
            # By keyword, as HookPoint calls it: a caller's hook may take `hook` keyword-only.
            return _fn(tensor, hook=hook)

        return tracked

    def note_run(
        self,
        stop_layer: Optional[int],
        *,
        start_layer: Optional[int] = None,
        skip_embedding: bool = False,
        positions_reach_blocks: bool = False,
    ) -> None:
        self.ran_embedding |= not skip_embedding
        if stop_layer is None:
            self.ran_to_the_end = True
        else:
            self.furthest_stop = max(self.furthest_stop, stop_layer)
        # Firings are judged against the run in progress, which is the last one noted.
        self.run_start = start_layer
        self.positions_reach_blocks = positions_reach_blocks

    def never_fired(self) -> List[str]:
        """Labels whose hooks were reachable by some run and never called."""
        dead = []
        for label, fired in self.fired.items():
            if fired or label in self.discarded:
                continue
            if (
                (self.ran_embedding and label in self.embedding_labels)
                or (self.ran_to_the_end and label in self.other_labels)
                or any(
                    self.ran_to_the_end or layer < self.furthest_stop
                    for layer in self.layers.get(label, [])
                )
            ):
                dead.append(label)
        return dead

    def only_discarded(self) -> List[str]:
        """Labels whose hooks fired only below a resumed run's start layer."""
        return [
            label for label, fired in self.fired.items() if not fired and label in self.discarded
        ]

    def warn(self, api: str, stacklevel: int) -> None:
        dead = self.never_fired()
        if dead:
            warnings.warn(
                f"{api}: {len(dead)} forward hook(s) were attached and never fired: {dead}. "
                "The model's forward pass does not reach those hook points, so the hook "
                "read and changed nothing.",
                stacklevel=stacklevel,
            )
        discarded = self.only_discarded()
        if discarded:
            warnings.warn(
                f"{api}: {len(discarded)} forward hook(s) ran only below start_at_layer: "
                f"{discarded}. A resumed run still computes the blocks and embeddings before "
                "start_at_layer from a placeholder input and discards the result, so the hook "
                "read placeholder activations and its edits did not reach the output.",
                stacklevel=stacklevel,
            )


class BridgeCore:
    """Framework-agnostic bridge surface: hooks, cache, run_with_*, driver wiring.

    Holds state shared by every bridge (adapter, cfg, tokenizer, driver, hook
    registries). Subclasses add framework-specific state — ``TransformerBridge``
    walks the wrapped ``nn.Module``; ``RemoteBridge`` builds components from
    adapter metadata.
    """

    hook_aliases: Dict[str, Union[str, List[str]]] = {
        # Prefer embed_ln.hook_out for post-LN models (Bloom, BERT)
        "hook_embed": ["embed_ln.hook_out", "embed.hook_out"],
        # Rotary models add no positional embedding to the residual stream, so they
        # have none; their cos/sin tables are rotary_emb.hook_cos / hook_sin.
        "hook_pos_embed": "pos_embed.hook_out",
        "hook_unembed": "unembed.hook_out",
    }

    def __init__(
        self,
        adapter: ArchitectureAdapter,
        tokenizer: Any,
        driver: Any,
    ) -> None:
        """Subclasses call this AFTER ``nn.Module.__init__`` (if applicable),
        then do framework-specific setup."""
        self.adapter = adapter
        self.cfg = adapter.cfg
        self._tokenizer = None
        if tokenizer is not None:
            self.tokenizer = tokenizer  # Use the property setter
        if self.cfg.d_vocab_out == -1:
            self.cfg.d_vocab_out = self.cfg.d_vocab
        self.compatibility_mode = False
        self._weights_processed = False
        self._hook_cache = None
        self._hook_registry: Dict[str, HookPoint] = {}
        self._hook_registry_initialized = False
        self._hook_alias_registry: Dict[str, Union[str, List[str]]] = {}
        self._block_alias_cache: Optional[Tuple[Tuple[int, int], Dict[str, str]]] = None
        self._property_alias_registry: Dict[str, str] = {}
        self.context_level = 0
        self._hook_trackers: List[_FiredHookTracker] = []
        self._driver = driver
        if not hasattr(adapter, "component_mapping") or adapter.component_mapping is None:
            raise ValueError("Adapter must have a component_mapping attribute")

    # ---- tokenizer property ----

    @property
    def tokenizer(self) -> Any:
        """The tokenizer used for encoding/decoding text."""
        return self._tokenizer

    @tokenizer.setter
    def tokenizer(self, value: Any) -> None:
        """Set tokenizer and re-run wiring (d_vocab, BOS/EOS detection, padding).

        On initial assignment (during __init__), the boot path has already called
        configure_tokenizer, so we skip calling it again. However, we still infer
        d_vocab if it wasn't set from the model config (d_vocab == -1).

        On reassignment, we re-run configure_tokenizer and update d_vocab to keep
        cfg in sync with the new tokenizer.
        """
        is_reassignment = getattr(self, "_tokenizer", None) is not None
        cfg = getattr(self, "cfg", None)
        if value is not None and cfg is not None:
            if is_reassignment:
                from transformer_lens.model_bridge.sources._bridge_builder import (
                    configure_tokenizer,
                )

                value = configure_tokenizer(value, cfg)

            # Infer d_vocab: on initial assignment only if not set (-1),
            # on reassignment always update to match new tokenizer.
            # Use getattr for cfg attributes since tests may use SimpleNamespace.
            d_vocab = getattr(cfg, "d_vocab", None)
            if d_vocab == -1 or is_reassignment:
                if hasattr(value, "get_vocab"):
                    vocab = value.get_vocab()
                    cfg.d_vocab = max(vocab.values()) + 1
                elif hasattr(value, "vocab"):
                    cfg.d_vocab = max(value.vocab.values()) + 1
                else:
                    cfg.d_vocab = getattr(value, "vocab_size", 50257)
            d_vocab_out = getattr(cfg, "d_vocab_out", None)
            if d_vocab_out == -1 or is_reassignment:
                cfg.d_vocab_out = getattr(cfg, "d_vocab", d_vocab_out)
        self._tokenizer = value

    # ---- hook registry ----

    def _initialize_hook_registry(self) -> None:
        """Initialize the hook registry by scanning existing components."""
        if self._hook_registry_initialized:
            return
        self._scan_existing_hooks(self, "")
        self._hook_registry_initialized = True

    def _scan_existing_hooks(self, module: Any, prefix: str = "") -> None:
        """Walk components for HookPoint instances. Framework-specific."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement _scan_existing_hooks "
            "(walks the component tree to find HookPoint instances)."
        )

    def clear_hook_registry(self) -> None:
        """Clear the hook registry and force re-initialization."""
        self._hook_registry.clear()
        self._hook_registry_initialized = False

    @property
    def hook_dict(self) -> dict[str, HookPoint]:
        """All HookPoint objects, including aliases — TransformerLens-compatible."""
        hooks = self._hook_registry.copy()
        self._add_aliases_to_hooks(hooks)
        return hooks

    @property
    def mod_dict(self) -> Dict[str, Any]:
        """Module/hook name -> object, HookedRootModule-compatible.

        Union of the named-module tree and the aliased hook view, so both
        canonical (``blocks.0.mlp.hook_out``) and HT-style
        (``blocks.0.hook_mlp_out``) names resolve to the same HookPoint.
        """
        # BridgeCore is a mixin; concrete bridges (TransformerBridge/RemoteBridge)
        # are nn.Modules, so named_modules() is always present at runtime.
        mods: Dict[str, Any] = {
            name: module
            for name, module in cast(torch.nn.Module, self).named_modules()
            if name != ""
        }
        mods.update(self.hook_dict)
        return mods

    # ---- alias registry ----

    def _register_aliases(self) -> None:
        """Register bridge-level aliases (hook_embed, hook_pos_embed, etc.) by
        resolving each alias target path and installing the target HookPoint
        as a direct attribute under the alias name."""
        if self.hook_aliases:
            self._hook_alias_registry.update(self.hook_aliases)
            for alias_name, target_path in self.hook_aliases.items():
                try:
                    if isinstance(target_path, list):
                        for single_target in target_path:
                            try:
                                target_obj = self
                                for part in single_target.split("."):
                                    target_obj = getattr(target_obj, part)
                                object.__setattr__(self, alias_name, target_obj)
                                break
                            except AttributeError:
                                continue
                    else:
                        target_obj = self
                        for part in target_path.split("."):
                            target_obj = getattr(target_obj, part)
                        object.__setattr__(self, alias_name, target_obj)
                except AttributeError:
                    pass

    def _collect_component_aliases(
        self, component_mapping: Any, prefix: str = "", _ancestors: FrozenSet[int] = frozenset()
    ) -> dict:
        """Recursively collect aliases from the architecture's component templates.

        ``_ancestors`` is path-scoped, not globally-visited: a cycle is cut
        (else RecursionError at boot) while a diamond-shared component still
        contributes aliases under both names.
        """
        aliases: dict = {}
        if id(component_mapping) in _ancestors:
            return aliases
        _ancestors = _ancestors | {id(component_mapping)}
        if isinstance(component_mapping, dict):
            for name, component in component_mapping.items():
                sub_prefix = f"{prefix}.{name}" if prefix else name
                aliases.update(self._collect_component_aliases(component, sub_prefix, _ancestors))
        else:
            if hasattr(component_mapping, "hook_aliases") and component_mapping.hook_aliases:
                for alias_name, target in component_mapping.hook_aliases.items():
                    full_alias = f"{prefix}.{alias_name}" if prefix else alias_name
                    if isinstance(target, list):
                        # Fallback chain: candidates in declared priority order.
                        full_target: Any = tuple(f"{prefix}.{t}" if prefix else t for t in target)
                    else:
                        full_target = f"{prefix}.{target}" if prefix else target
                    aliases[full_alias] = full_target
            if hasattr(component_mapping, "submodules") and component_mapping.submodules:
                for sub_name, sub_component in component_mapping.submodules.items():
                    sub_prefix = f"{prefix}.{sub_name}" if prefix else sub_name
                    aliases.update(
                        self._collect_component_aliases(sub_component, sub_prefix, _ancestors)
                    )
        return aliases

    @staticmethod
    @lru_cache(maxsize=128)
    def _compute_hook_aliases_cached(
        hook_names_tuple: Tuple[str, ...],
        component_aliases_tuple: Tuple[Tuple[str, Union[str, Tuple[str, ...]]], ...],
    ) -> Tuple[Tuple[str, str], ...]:
        """Cached computation of hook aliases."""
        aliases: dict = {}
        # For list-valued (fallback-chain) targets, remember which candidate
        # resolved each alias so an earlier (higher-priority) candidate wins.
        alias_priority: dict = {}
        component_aliases = dict(component_aliases_tuple)
        for hook_name in hook_names_tuple:
            for alias_pattern, target_patterns in component_aliases.items():
                candidates = (
                    target_patterns if isinstance(target_patterns, tuple) else (target_patterns,)
                )
                for priority, target_pattern in enumerate(candidates):
                    if "blocks." in target_pattern and "blocks." in hook_name:
                        block_match = _BLOCK_PATTERN.search(hook_name)
                        if not block_match:
                            continue
                        block_num = block_match.group(1)
                        dynamic_alias_pattern = alias_pattern.replace(
                            "blocks.", f"blocks.{block_num}."
                        )
                        dynamic_target_pattern = target_pattern.replace(
                            "blocks.", f"blocks.{block_num}."
                        )
                        if hook_name.endswith(dynamic_target_pattern):
                            target_len = len(dynamic_target_pattern)
                            alias_name = hook_name[:-target_len] + dynamic_alias_pattern
                            if alias_priority.get(alias_name, len(candidates)) > priority:
                                aliases[alias_name] = hook_name
                                alias_priority[alias_name] = priority
                    elif hook_name.endswith(target_pattern):
                        target_len = len(target_pattern)
                        alias_name = hook_name[:-target_len] + alias_pattern
                        if alias_priority.get(alias_name, len(candidates)) > priority:
                            aliases[alias_name] = hook_name
                            alias_priority[alias_name] = priority
        return tuple(aliases.items())

    def _collect_hook_aliases_from_registry(self) -> dict:
        """Collect aliases based on existing hooks in the registry."""
        if hasattr(self.adapter, "component_mapping"):
            component_aliases = self._collect_component_aliases(self.adapter.component_mapping)
            hook_names_tuple = tuple(sorted(self._hook_registry.keys()))
            component_aliases_tuple = tuple(sorted(component_aliases.items()))
            aliases_tuple = self._compute_hook_aliases_cached(
                hook_names_tuple, component_aliases_tuple
            )
            aliases = dict(aliases_tuple)
            aliases.update(self._collect_block_instance_aliases())
            return aliases
        return {}

    def _collect_block_instance_aliases(self) -> Dict[str, str]:
        """Collect per-block-instance aliases, overriding template-derived ones.

        Templates cannot see per-layer rebinds (OlmoHybrid, MoE dense/sparse).
        Memoized on (registry size, alias generation): size alone misses a
        dense<->sparse rebind, which changes targets without changing size.
        """
        cache_key = (len(self._hook_registry), alias_generation())
        cached = self._block_alias_cache
        if cached is not None and cached[0] == cache_key:
            return cached[1]
        aliases: Dict[str, str] = {}
        unresolved: List[str] = []
        for bl_name in _BLOCK_LIST_ATTRS:
            block_list = getattr(self, bl_name, None)
            if block_list is None:
                continue
            for i, block in enumerate(block_list):
                # A block with no registered hooks means the registry hasn't
                # scanned it yet — unresolved aliases there are timing, not drops.
                block_prefix = f"{bl_name}.{i}."
                if f"{block_prefix}hook_in" not in self._hook_registry:
                    continue
                # Walk the block and its submodule tree: components rebind
                # aliases per layer at bind time either at block level
                # (OlmoHybrid) or one level down (MoEBridge's dense/sparse
                # dispatch). id()-seen guards against shared/cyclic submodule
                # references, which would otherwise hang boot.
                # (prefix, component, ids-on-this-path): path-scoped rather than
                # globally-visited so a cycle is cut while a component shared
                # under two names still contributes aliases at both.
                stack: List[Tuple[str, Any, FrozenSet[int]]] = [("", block, frozenset())]
                while stack:
                    sub_prefix, component, ancestors = stack.pop()
                    if id(component) in ancestors:
                        continue
                    ancestors = ancestors | {id(component)}
                    component_aliases = getattr(component, "hook_aliases", None)
                    if component_aliases:
                        for alias_name, target in component_aliases.items():
                            targets = target if isinstance(target, list) else [target]
                            for single_target in targets:
                                full_target = f"{block_prefix}{sub_prefix}{single_target}"
                                if full_target in self._hook_registry:
                                    aliases[f"{block_prefix}{sub_prefix}{alias_name}"] = full_target
                                    break
                            else:
                                unresolved.append(f"{block_prefix}{sub_prefix}{alias_name}")
                    for nested_name, nested in (
                        getattr(component, "submodules", None) or {}
                    ).items():
                        stack.append((f"{sub_prefix}{nested_name}.", nested, ancestors))
        if unresolved:
            # Surface drops instead of silently swallowing, mirroring
            # GeneralizedComponent._register_aliases.
            warnings.warn(
                f"{len(unresolved)} block hook alias(es) did not resolve to a "
                f"registered hook (e.g. '{unresolved[0]}'). Any such alias falls "
                "back to the architecture template's mapping, which for a "
                "per-layer rebind is the wrong tensor for this layer.",
                stacklevel=2,
            )
        self._block_alias_cache = (cache_key, aliases)
        return aliases

    def _add_aliases_to_hooks(self, hooks: Dict[str, HookPoint]) -> None:
        """Add aliases to hooks in place. Registry-first so RemoteBridge works."""
        component_aliases = self._collect_hook_aliases_from_registry()
        all_aliases = {**self.hook_aliases, **component_aliases}
        if not all_aliases:
            return
        for alias_name, target in all_aliases.items():
            targets = target if isinstance(target, list) else [target]
            for t in targets:
                hp = self._hook_registry.get(t)
                if hp is not None:
                    hooks[alias_name] = hp
                    break
                # Fall back to attribute walk for TransformerBridge nested paths
                # not directly keyed in the registry.
                try:
                    target_hook = resolve_alias(self, alias_name, {alias_name: t})
                    if target_hook is not None:
                        hooks[alias_name] = target_hook
                        break
                except AttributeError:
                    continue

    # ---- captures from driver ----

    def _replay_captures(self, captured: Mapping[str, Any]) -> None:
        """Fire driver-delivered captures through the registry. Unknown names dropped silently."""
        for hook_name, activation in captured.items():
            hp = self._hook_registry.get(hook_name)
            if hp is None:
                continue
            hp(to_torch(activation))

    # ---- driver dispatch (subclasses concrete-override) ----

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Subclasses implement how the driver gets called."""
        raise NotImplementedError(f"{type(self).__name__} must implement forward()")

    def to_tokens(self, *args: Any, **kwargs: Any) -> Any:
        """Subclasses implement against their tokenizer surface."""
        raise NotImplementedError(f"{type(self).__name__} must implement to_tokens()")

    def close(self) -> None:
        """Release driver-managed resources. Idempotent — safe to call multiple times."""
        self._driver.close()

    def _input_device(self) -> Any:
        """Driver's expected device for inputs; None for remote / meta / dispatched drivers."""
        if not self._driver.supports("parameters"):
            return None
        params = getattr(self._driver, "parameters", None)
        if not callable(params):
            return None
        try:
            device = next(params()).device
        except (StopIteration, NotImplementedError, RuntimeError):
            return None
        # Meta device → inputs would silently become meta tensors with no data.
        if device.type == "meta":
            return None
        return device

    def loss_fn(
        self,
        logits: torch.Tensor,
        tokens: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        per_token: bool = False,
    ) -> torch.Tensor:
        """Cross-entropy loss matching HookedTransformer's formula (log_softmax + gather)."""
        if tokens.device != logits.device:
            tokens = tokens.to(logits.device)
        if attention_mask is not None:
            if attention_mask.device != logits.device:
                attention_mask = attention_mask.to(logits.device)
            attention_mask = self._prepare_loss_attention_mask(attention_mask, tokens)
        return lm_cross_entropy_loss(logits, tokens, attention_mask, per_token)

    def _causal_labels_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        per_token: bool = False,
    ) -> torch.Tensor:
        """Compute shifted causal loss against explicit labels, ignoring ``-100``."""
        if labels.device != logits.device:
            labels = labels.to(logits.device)
        if labels.shape != logits.shape[:-1]:
            raise ValueError(
                "causal labels must match the logits batch and position dimensions, "
                f"got labels {tuple(labels.shape)} and logits {tuple(logits.shape)}"
            )

        losses = F.cross_entropy(
            logits[:, :-1].flatten(0, 1),
            labels[:, 1:].flatten(),
            reduction="none",
            ignore_index=-100,
        ).view_as(labels[:, 1:])
        valid_targets = labels[:, 1:] != -100
        if attention_mask is not None:
            if attention_mask.device != logits.device:
                attention_mask = attention_mask.to(logits.device)
            token_mask = self._prepare_loss_attention_mask(attention_mask, labels)
            valid_targets &= token_mask[:, :-1] & token_mask[:, 1:]
        losses = losses.masked_fill(~valid_targets, 0.0)
        if per_token:
            return losses
        sum_dtype = torch.promote_types(losses.dtype, torch.float32)
        total = losses.sum(dtype=sum_dtype)
        return total / valid_targets.sum()

    def _prepare_loss_attention_mask(
        self, attention_mask: torch.Tensor, tokens: torch.Tensor
    ) -> torch.Tensor:
        """Reduce a forward mask using the adapter's 4D boolean polarity."""
        batch, pos = tokens.shape
        if attention_mask.ndim not in (2, 4):
            raise ValueError(
                "attention_mask must be 2D [batch, key_pos] or 4D "
                f"[batch, *, query_pos, key_pos], got shape {tuple(attention_mask.shape)}"
            )
        if attention_mask.shape[0] != batch:
            raise ValueError(
                "attention_mask batch dimension must match tokens, "
                f"got {attention_mask.shape[0]} and {batch}"
            )

        if attention_mask.ndim == 2:
            if attention_mask.shape[1] < pos:
                raise ValueError(
                    "attention_mask must cover every scored token, "
                    f"got length {attention_mask.shape[1]} for {pos} tokens"
                )
            return attention_mask[:, -pos:].bool()

        query_pos, key_pos = attention_mask.shape[-2:]
        if key_pos < pos:
            raise ValueError(
                "attention_mask must cover every scored token, "
                f"got key length {key_pos} for {pos} tokens"
            )

        if attention_mask.dtype is torch.bool:
            blocked = ~attention_mask if self.adapter.bool_4d_mask_is_keep else attention_mask
        else:
            blocked = attention_mask < -1.0
        if query_pos == 1:
            # Broadcast key-only masks use one query row for the full sequence.
            keep = ~blocked[..., 0, -pos:]
        else:
            if query_pos < pos:
                raise ValueError(
                    "attention_mask must contain a query row for every scored token, "
                    f"got {query_pos} rows for {pos} tokens"
                )
            # The aligned diagonal excludes causal masking while retaining padding.
            diagonal = torch.diagonal(
                blocked,
                offset=key_pos - query_pos,
                dim1=-2,
                dim2=-1,
            )
            if diagonal.shape[-1] < pos:
                raise ValueError(
                    "attention_mask diagonal must cover every scored token, "
                    f"got length {diagonal.shape[-1]} for {pos} tokens"
                )
            keep = ~diagonal[..., -pos:]

        # A token is padding only when every broadcast/head mask blocks its key.
        return keep.reshape(batch, -1, pos).any(dim=1)

    def _finalize_return(
        self,
        return_type: Optional[str],
        logits: Optional[torch.Tensor],
        input_ids: Optional[torch.Tensor],
        *,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        is_audio_model: bool = False,
        is_visual_model: bool = False,
        inputs_embeds_was_used: bool = False,
        loss_per_token: bool = False,
    ) -> Any:
        """Post-process driver output into the user's requested return_type."""
        if return_type == "logits":
            return logits
        if return_type is None:
            return None
        self._check_loss_supported(return_type)
        if return_type == "loss":
            if is_audio_model:
                raise ValueError(
                    "Audio models do not support return_type='loss'. "
                    "CTC loss requires aligned frame-level labels."
                )
            if is_visual_model:
                raise ValueError(
                    "Vision classification models do not support return_type='loss' "
                    "via this path (no next-token LM target exists for image "
                    "classification). Compute cross-entropy against `labels` "
                    "yourself from the returned logits, or use hf_generate()-style "
                    "direct access to self.original_model for HF's own loss."
                )
            if inputs_embeds_was_used and labels is None:
                raise ValueError(
                    "Cannot compute loss with inputs_embeds — token IDs required for labels."
                )
            assert isinstance(logits, torch.Tensor), f"Expected logits tensor, got {type(logits)}"
            if labels is not None:
                return self._causal_labels_loss(
                    logits,
                    labels,
                    attention_mask=attention_mask,
                    per_token=loss_per_token,
                )
            assert input_ids is not None, "input_ids required for return_type='loss'"
            return self.loss_fn(
                logits,
                input_ids,
                attention_mask=attention_mask,
                per_token=loss_per_token,
            )
        if return_type == "both":
            if is_audio_model:
                raise ValueError(
                    "Audio models do not support return_type='both'. "
                    "CTC loss requires aligned frame-level labels."
                )
            if is_visual_model:
                raise ValueError(
                    "Vision classification models do not support return_type='both' "
                    "via this path (no next-token LM target exists for image "
                    "classification). Compute cross-entropy against `labels` "
                    "yourself from the returned logits."
                )
            if inputs_embeds_was_used and labels is None:
                raise ValueError(
                    "Cannot compute loss with inputs_embeds — token IDs required for labels."
                )
            assert isinstance(logits, torch.Tensor), f"Expected logits tensor, got {type(logits)}"
            if labels is not None:
                loss = self._causal_labels_loss(
                    logits,
                    labels,
                    attention_mask=attention_mask,
                    per_token=loss_per_token,
                )
            else:
                assert input_ids is not None, "input_ids required for return_type='both'"
                loss = self.loss_fn(
                    logits,
                    input_ids,
                    attention_mask=attention_mask,
                    per_token=loss_per_token,
                )
            return (logits, loss)
        if return_type == "predictions":
            assert self.tokenizer is not None, "Tokenizer required for return_type='predictions'"
            assert isinstance(logits, torch.Tensor), f"Expected logits tensor, got {type(logits)}"
            if logits.shape[-1] == 2:
                # Next Sentence Prediction — 2-class output
                logprobs = logits.log_softmax(dim=-1)
                predictions = [
                    "The sentences are sequential",
                    "The sentences are NOT sequential",
                ]
                return predictions[int(logprobs.argmax(dim=-1).item())]
            else:
                # Masked Language Modeling — decode [MASK] tokens
                assert input_ids is not None, "input_ids required for MLM predictions"
                # Without a mask token nothing is selected and the decode is an empty string.
                if self.tokenizer.mask_token_id is None:
                    raise ValueError(
                        "return_type='predictions' decodes [MASK] tokens, but this "
                        "tokenizer has no mask token; use return_type='logits' instead."
                    )
                mask = input_ids == self.tokenizer.mask_token_id
                # A prompt with no mask would silently drop out of the decoded result.
                if not mask.any(dim=-1).all():
                    raise ValueError(
                        "return_type='predictions' needs a mask token in every prompt, but a "
                        "prompt has no mask token; use return_type='logits' instead."
                    )
                logprobs = logits[mask].log_softmax(dim=-1)
                preds = self.tokenizer.decode(logprobs.argmax(dim=-1))
                if " " in preds:
                    parts = preds.split(" ")
                    return [f"Prediction {i}: {p}" for i, p in enumerate(parts)]
                return preds
        raise ValueError(f"Invalid return_type: {return_type}")

    def _check_loss_supported(self, return_type: Optional[str]) -> None:
        """Loss needs full-sequence logits; final-position-only drivers would NaN."""
        if return_type in ("loss", "both") and not getattr(
            self._driver, "provides_sequence_logits", True
        ):
            raise NotImplementedError(
                f"return_type={return_type!r} is unsupported on this driver: it "
                "provides next-token logits for the final position only, so loss "
                "over earlier positions is undefined. Use return_type='logits' "
                "and read logits[..., -1, :]."
            )

    # ---- hook lookup / mutation ----

    @staticmethod
    def _is_embedding_stage_hook(name: str) -> bool:
        """Hooks belonging to the pre-block token/positional embedding stage.

        Excluded from ``start_at_layer`` output: the caller's residual already
        carries the embedding, so the embedding stage is logically skipped even
        though HF still computes (and discards) it. ``unembed``/``hook_unembed``
        are the output stage and deliberately not matched.
        """
        return name in ("hook_embed", "hook_pos_embed", "hook_tokens") or name.startswith(
            ("embed.", "pos_embed.")
        )

    def _check_hook_fireable(self, *names: str) -> None:
        """Fail loud when the driver declares it can't fire a requested hook —
        attaching anyway would yield a silently-unhooked forward / empty cache."""
        non_fireable: frozenset = getattr(self._driver, "non_fireable_hook_points", frozenset())
        for name in names:
            if name in non_fireable:
                raise NotImplementedError(
                    f"this backend cannot fire {name!r}; use boot_transformers() "
                    "for full hook coverage."
                )

    def _resolve_hook_point(
        self, name: str, aliases: Dict[str, str], hook_dict: Dict[str, HookPoint]
    ) -> Tuple[str, HookPoint]:
        """Resolve an (aliased) string hook name to its HookPoint, enforcing
        fireability. A name that resolves to nothing raises — a typo'd name must
        not run unhooked."""
        canonical = aliases.get(name, name)
        self._check_hook_fireable(name, canonical)
        hook_point = hook_dict.get(canonical)
        if hook_point is None:
            raise KeyError(f"Hook name {name!r} does not exist on this model.")
        return canonical, hook_point

    def get_hook_point(self, hook_name: str) -> Optional[HookPoint]:
        """Get a hook point by name from the bridge's hook system."""
        if hook_name in self._hook_registry:
            return self._hook_registry[hook_name]
        try:
            parts = hook_name.split(".")
            current: Any = self
            for part in parts:
                current = getattr(current, part)
            if isinstance(current, HookPoint):
                return current
        except AttributeError:
            pass
        return None

    def check_hooks_to_add(
        self,
        hook_point: HookPoint,
        hook_point_name: str,
        hook: Callable,
        dir: Literal["fwd", "bwd"] = "fwd",
        is_permanent: bool = False,
        prepend: bool = False,
    ) -> None:
        """Validate a hook before it is added; override to add checks.

        Raises for a gated-off hook point — a targeted attach there would
        silently never fire. Every explicit-name attach path routes through
        here; filter sweeps pre-skip gated matches (with a warning) before
        reaching it, since a filter was not necessarily targeting them.

        Gating keys on the POINT's own canonical name, not the requested
        spelling: on adapters with ``hook_alias_overrides`` a gated HT name
        (e.g. ``blocks.0.hook_mlp_in`` on BERT) resolves to an always-firing
        point, and refusing it would reject a hook that works.
        Driver-fireability is enforced separately in ``_check_hook_fireable``.
        """
        reason = self._gated_hook_reason(hook_point.name or hook_point_name)
        if reason is not None:
            raise ValueError(
                f"Cannot add hook {hook_point_name} because {reason} is False. "
                f"Call set_{reason}(True) first."
            )

    def _add_fn_to_hook_point(
        self,
        hook_point: HookPoint,
        name: str,
        hook_fn: Callable,
        dir: Literal["fwd", "bwd"],
        is_permanent: bool,
        level: Optional[int] = None,
        prepend: bool = False,
    ) -> None:
        """Run the extension-point check, then attach the hook function."""
        self.check_hooks_to_add(
            hook_point, name, hook_fn, dir=dir, is_permanent=is_permanent, prepend=prepend
        )
        hook_point.add_hook(
            hook_fn, dir=dir, is_permanent=is_permanent, level=level, prepend=prepend
        )

    def _gated_hook_reason(self, hook_point_name: str) -> Optional[str]:
        """Return the disabled setter name if hook_point_name is gated off, else None."""
        if hook_point_name.endswith("attn.hook_result") and not self.cfg.use_attn_result:
            return "use_attn_result"
        if (
            hook_point_name.endswith(("hook_q_input", "hook_k_input", "hook_v_input"))
            and not self.cfg.use_split_qkv_input
        ):
            return "use_split_qkv_input"
        if hook_point_name.endswith("mlp_in") and not self.cfg.use_hook_mlp_in:
            return "use_hook_mlp_in"
        if hook_point_name.endswith("attn_in") and not self.cfg.use_attn_in:
            return "use_attn_in"
        return None

    def _open_hook_trackers(self) -> List[_FiredHookTracker]:
        """Trackers of the hook runs in progress; created on demand for bridges built without __init__."""
        trackers = self.__dict__.get("_hook_trackers")
        if trackers is None:
            trackers = self.__dict__["_hook_trackers"] = []
        return trackers

    def _note_run(
        self,
        stop_layer: Optional[int],
        *,
        start_layer: Optional[int] = None,
        skip_embedding: bool = False,
    ) -> None:
        """Record which parts of the model the forward pass can reach, and where it resumes."""
        if start_layer is not None and start_layer < 0:
            n_blocks = self._registered_block_count()
            if n_blocks is not None:
                start_layer += n_blocks
        positional_type = getattr(getattr(self, "cfg", None), "positional_embedding_type", None)
        positions_reach_blocks = str(positional_type).lower() == "shortformer"
        for tracker in self._open_hook_trackers():
            tracker.note_run(
                stop_layer,
                start_layer=start_layer,
                skip_embedding=skip_embedding,
                positions_reach_blocks=positions_reach_blocks,
            )

    def _warn_gated_skipped(self, api: str, names: List[str], stacklevel: int = 3) -> None:
        """One warning per sweep for filter-matched gated-off names."""
        if names:
            warnings.warn(
                f"{api}: skipped {len(names)} gated-off hook name(s) "
                f"that would never fire: {names}. Call the relevant "
                "set_use_*(True) setter first to enable them.",
                stacklevel=stacklevel,
            )

    def add_hook(
        self,
        name: Union[str, Callable[[str], bool]],
        hook_fn: Any,
        dir: Literal["fwd", "bwd"] = "fwd",
        is_permanent: bool = False,
        level: Optional[int] = None,
        prepend: bool = False,
    ) -> None:
        """Add a hook to a specific component or to all components matching a filter.

        Args:
            name: Either a string hook point name (e.g. "blocks.0.attn.hook_q")
                or a callable filter ``(str) -> bool`` that is applied to every
                hook point name; the hook is added to each point where the filter
                returns True.
            hook_fn: The hook function ``(activation, hook) -> activation | None``.
            dir: Hook direction, ``"fwd"`` or ``"bwd"``.
            is_permanent: If True the hook survives ``reset_hooks()`` calls.
            level: Context level to tag the hook with; ``reset_hooks(level=...)`` removes only
                the hooks tagged with that level.
            prepend: If True the hook runs before those already on the hook point.
        """
        if callable(name) and not isinstance(name, str):
            hook_dict = self.hook_dict
            seen_hooks: set = set()
            gated_names_skipped: List[str] = []
            for hook_name, hook_point in hook_dict.items():
                if name(hook_name):
                    hook_id = id(hook_point)
                    if hook_id in seen_hooks:
                        continue
                    seen_hooks.add(hook_id)
                    # A filter is a sweep, not a targeted request, so a gated-off
                    # match is skipped rather than raised on — but silently
                    # attaching here would leave a dead hook that never fires,
                    # which is the failure this warns about.
                    if self._gated_hook_reason(hook_point.name or hook_name) is not None:
                        gated_names_skipped.append(hook_name)
                        continue
                    self._add_fn_to_hook_point(
                        hook_point, hook_name, hook_fn, dir, is_permanent, level, prepend
                    )
            self._warn_gated_skipped("add_hook", gated_names_skipped)
            return

        # Explicit-name attaches raise on gated-off points inside
        # check_hooks_to_add (via _add_fn_to_hook_point) — every path below
        # funnels through it.
        # Fast path: canonical registry names skip the alias-map build (hook_dict +
        # map construction cost ~ms on large models; add_hook is often called per layer).
        registry_hp = self._hook_registry.get(name)
        if registry_hp is not None:
            self._check_hook_fireable(name)
            self._add_fn_to_hook_point(
                registry_hp, name, hook_fn, dir, is_permanent, level, prepend
            )
            return
        # Same alias resolution run_with_hooks uses, so HT-style names work here too.
        canonical = build_alias_to_canonical_map(self.hook_dict).get(name, name)
        if canonical != name:
            self._check_hook_fireable(name, canonical)
        else:
            self._check_hook_fireable(name)
        registry_hp = self._hook_registry.get(canonical)
        if registry_hp is not None:
            self._add_fn_to_hook_point(
                registry_hp, canonical, hook_fn, dir, is_permanent, level, prepend
            )
            return

        component: Any = self
        parts = name.split(".")
        for part in parts[:-1]:
            if hasattr(component, part):
                component = getattr(component, part)
            else:
                raise AttributeError(f"Component path '{'.'.join(parts[:-1])}' not found")
        hook_name = parts[-1]
        if hasattr(component, hook_name):
            hook_point = getattr(component, hook_name)
            if isinstance(hook_point, HookPoint):
                self._add_fn_to_hook_point(
                    hook_point, name, hook_fn, dir, is_permanent, level, prepend
                )
            else:
                raise AttributeError(
                    f"'{hook_name}' is not a hook point. Found object of type: {type(hook_point)} with value: {hook_point}"
                )
        else:
            raise AttributeError(f"Hook point '{hook_name}' not found on component")

    def add_perma_hook(
        self,
        name: Union[str, Callable[[str], bool]],
        hook_fn: Callable,
        dir: Literal["fwd", "bwd"] = "fwd",
    ) -> None:
        """Add a permanent hook that survives ``reset_hooks()`` calls.

        Convenience wrapper for ``add_hook(..., is_permanent=True)``. To remove,
        call ``reset_hooks(including_permanent=True)`` or remove from the
        underlying ``HookPoint`` directly.
        """
        self.add_hook(name, hook_fn, dir=dir, is_permanent=True)

    def hook_points(self) -> Iterable[HookPoint]:
        """All :class:`HookPoint` instances (registry is canonical and complete)."""
        return self._hook_registry.values()

    def clear_contexts(self) -> None:
        """Clear the stored ``ctx`` on every hook point."""
        for hp in self._hook_registry.values():
            hp.clear_context()

    def remove_all_hook_fns(
        self,
        direction: Literal["fwd", "bwd", "both"] = "both",
        including_permanent: bool = False,
        level: Optional[int] = None,
    ) -> None:
        """Remove hook functions from every hook point."""
        for hp in self._hook_registry.values():
            hp.remove_hooks(direction, including_permanent=including_permanent, level=level)

    def reset_hooks(
        self,
        clear_contexts: bool = True,
        direction: Literal["fwd", "bwd", "both"] = "both",
        including_permanent: bool = False,
        level: Optional[int] = None,
    ) -> None:
        """Remove hooks from every hook point; mirrors ``HookedRootModule.reset_hooks``.

        The hook registry is canonical and complete (every component's HookPoint
        is registered), so a single pass covers the whole model.

        Args:
            clear_contexts: Also clear each hook point's stored ``ctx``.
            direction: Which direction(s) to remove — ``"fwd"``, ``"bwd"``, or ``"both"``.
            including_permanent: If True, also remove hooks added via ``add_perma_hook``.
            level: If set, only remove hooks registered at this context level.
        """
        if clear_contexts:
            self.clear_contexts()
        self.remove_all_hook_fns(direction, including_permanent=including_permanent, level=level)

    @staticmethod
    def _normalize_names_filter(
        names_filter: Optional[Union[str, List[str], Callable[[str], bool]]],
    ) -> Callable[[str], bool]:
        """Turn None / str / list / callable into a name predicate."""
        if names_filter is None:
            return lambda name: True
        if isinstance(names_filter, str):
            return lambda name: name == names_filter
        if isinstance(names_filter, list):
            return lambda name: name in names_filter
        if callable(names_filter):
            return names_filter
        raise ValueError("names_filter must be None, a string, a list of strings, or a callable")

    @staticmethod
    def _pos_slice_dim(
        name: str, hook_point: Any = None, ndim: Optional[int] = None
    ) -> Optional[int]:
        """Position axis of a hook's activation in its batched layout, or None if it has none.

        Position is dim 1 for most bridge activations (resid ``[b, p, d]``, per-head
        ``[b, p, h, d]``, token ids ``[b, p]``) and -2 for attention patterns/scores
        (``[b, h, q_pos, k_pos]``). Hooks fired on another layout, such as a
        post-reshape qk-norm (``[b, h, p, d]``) or a Mamba conv input
        (``[b, channels, p]``), declare their axis via ``HookPoint.pos_dim``.
        A 2-D activation on a ``HookPoint.tokens_flattened`` hook (MoE routing,
        ``[batch * pos, n_experts]``) has no separate position axis.
        """
        if ndim == 2 and getattr(hook_point, "tokens_flattened", False):
            return None
        pos_dim = getattr(hook_point, "pos_dim", None)
        if pos_dim is not None:
            return pos_dim
        return -2 if name.endswith(("hook_pattern", "hook_attn_scores")) else 1

    def get_caching_hooks(
        self,
        names_filter: Optional[Union[str, List[str], Callable[[str], bool]]] = None,
        incl_bwd: bool = False,
        device: Any = None,
        remove_batch_dim: bool = False,
        cache: Optional[dict] = None,
        pos_slice: Optional[Union[Slice, SliceInput]] = None,
    ) -> Tuple[dict, list, list]:
        """Build caching hooks without adding them. Mirrors ``HookedRootModule.get_caching_hooks``.

        ``remove_batch_dim`` drops a leading dimension of size 1 and leaves any other tensor as
        it is, so a batch larger than 1 keeps its batch dimension instead of losing examples.
        The check is per tensor, so a broadcast activation with a size-1 leading dimension
        (e.g. rotary ``hook_cos``/``hook_sin``) is squeezed even when the batch is larger.
        Unlike ``run_with_cache``, which raises for a batch larger than 1, a hook sees one tensor
        at a time and cannot tell a batch dimension from a flattened ``[batch * pos, ...]`` one.
        Hooks that run under ``run_with_hooks(remove_batch_dim=True)`` already receive tensors
        without a batch dimension, so set the flag on only one of the two.

        Returns ``(cache, fwd_hooks, bwd_hooks)`` where each hook is a
        ``(name, hook_fn)`` pair suitable for ``hooks()`` / ``run_with_hooks``.
        Activations are keyed by the HookPoint's canonical name, and also by any
        alias spelling that ``names_filter`` matched. This is broader than
        ``run_with_cache`` for callable filters: one that matches only an alias
        yields both the canonical and alias keys here, while ``run_with_cache``
        stores only the alias. Backward hooks append ``"_grad"``. ``bwd_hooks``
        is empty unless ``incl_bwd``.
        """
        if cache is None:
            cache = {}
        pos_slice_obj = Slice.unwrap(pos_slice)
        filter_fn = self._normalize_names_filter(names_filter)

        def save_hook(
            tensor: Any, hook: Any, is_backward: bool = False, alias_names: Tuple[str, ...] = ()
        ) -> None:
            assert hook.name is not None
            suffix = "_grad" if is_backward else ""
            stored = tensor.detach().to(device)
            # Slice before dropping the batch dim: _pos_slice_dim indexes the
            # batched layout, so the order must match run_with_cache.
            if pos_slice_obj is not None and stored.dim() >= 2:
                pos_dim = self._pos_slice_dim(hook.name, hook, stored.dim())
                if pos_dim is not None:
                    stored = pos_slice_obj.apply(stored, dim=pos_dim)
            if remove_batch_dim:
                stored = drop_batch_dim(stored)
            for key in (hook.name, *alias_names):
                cache[key + suffix] = stored

        # One hook point can be reachable under several names (canonical + aliases).
        # Gather every name the filter matched so the cache has an entry under the
        # spelling the caller asked for, not just the canonical one.
        matched: Dict[int, Tuple[str, HookPoint, List[str]]] = {}
        for name, hook_point in self.hook_dict.items():
            if not filter_fn(name):
                continue
            entry = matched.setdefault(id(hook_point), (name, hook_point, []))
            if name != hook_point.name:
                entry[2].append(name)

        fwd_hooks: list = []
        bwd_hooks: list = []
        for name, hook_point, alias_names in matched.values():
            # The default sweep must not emit gated-off points: they never
            # fire (empty cache entries at best), and feeding them to
            # hooks()/run_with_hooks — the advertised composition — would
            # raise. An explicit filter keeps them so downstream can warn.
            if names_filter is None and self._gated_hook_reason(hook_point.name or name):
                continue
            # The unfiltered sweep matches every alias too; keep it canonical-only.
            extra_names = () if names_filter is None else tuple(alias_names)
            fwd_hooks.append(
                (
                    name,
                    _mark_caching_hook(
                        partial(save_hook, is_backward=False, alias_names=extra_names)
                    ),
                )
            )
            if incl_bwd:
                bwd_hooks.append(
                    (name, partial(save_hook, is_backward=True, alias_names=extra_names))
                )
        return cache, fwd_hooks, bwd_hooks

    def add_caching_hooks(
        self,
        names_filter: Optional[Union[str, List[str], Callable[[str], bool]]] = None,
        incl_bwd: bool = False,
        device: Any = None,
        remove_batch_dim: bool = False,
        cache: Optional[dict] = None,
    ) -> dict:
        """Attach caching hooks to the model (does not run it). Returns the cache dict.

        Mirrors ``HookedRootModule.add_caching_hooks``. The hooks persist until
        ``reset_hooks()``. ``remove_batch_dim`` behaves as in :meth:`get_caching_hooks`: a leading
        dimension of size 1 is dropped and a larger batch keeps its batch dimension.
        """
        cache, fwd_hooks, bwd_hooks = self.get_caching_hooks(
            names_filter,
            incl_bwd=incl_bwd,
            device=device,
            remove_batch_dim=remove_batch_dim,
            cache=cache,
        )

        # Gated-off hook points never fire, so caching them is a no-op; skip
        # them rather than trip add_hook's explicit-name guard. Warn only when
        # the caller EXPLICITLY asked for them (run_with_cache's rule: the
        # default filter matches everything and must not read as a request).
        def _point_reason(name: str):
            hp = self.hook_dict.get(name)
            return self._gated_hook_reason(hp.name or name if hp is not None else name)

        gated_skipped = []
        for name, hook_fn in fwd_hooks:
            if _point_reason(name) is None:
                self.add_hook(name, hook_fn, dir="fwd")
            else:
                gated_skipped.append(name)
        for name, hook_fn in bwd_hooks:
            if _point_reason(name) is None:
                self.add_hook(name, hook_fn, dir="bwd")
            elif name not in gated_skipped:
                gated_skipped.append(name)
        if names_filter is not None:
            self._warn_gated_skipped("add_caching_hooks", gated_skipped)
        return cache

    def cache_all(
        self,
        cache: Optional[dict],
        incl_bwd: bool = False,
        device: Any = None,
        remove_batch_dim: bool = False,
    ) -> None:
        """Deprecated: cache every activation. Use ``run_with_cache`` / ``add_caching_hooks``."""
        warnings.warn(
            "cache_all is deprecated; use run_with_cache or add_caching_hooks.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.add_caching_hooks(
            names_filter=None,
            cache=cache,
            incl_bwd=incl_bwd,
            device=device,
            remove_batch_dim=remove_batch_dim,
        )

    def cache_some(
        self,
        cache: Optional[dict],
        names: Callable[[str], bool],
        incl_bwd: bool = False,
        device: Any = None,
        remove_batch_dim: bool = False,
    ) -> None:
        """Deprecated: cache activations matching ``names``. Use ``run_with_cache``."""
        warnings.warn(
            "cache_some is deprecated; use run_with_cache or add_caching_hooks.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.add_caching_hooks(
            names_filter=names,
            cache=cache,
            incl_bwd=incl_bwd,
            device=device,
            remove_batch_dim=remove_batch_dim,
        )

    def _has_registered_blocks(self) -> bool:
        """Whether a ``blocks`` stack is registered as a submodule on this bridge.

        Checks ``_modules`` directly rather than ``hasattr``: ``__getattr__`` falls
        through to the wrapped HF model, so ``hasattr(self, "blocks")`` can be True
        for a model that merely exposes its own ``.blocks`` attribute.
        """
        modules = self.__dict__.get("_modules") or {}
        return "blocks" in modules

    def _registered_block_count(self) -> Optional[int]:
        """Length of the registered ``blocks`` stack, or None when there is none."""
        if not self._has_registered_blocks():
            return None
        return len(self.__dict__["_modules"]["blocks"])

    @staticmethod
    def _resolve_stop_at_layer(stop_at_layer: int, n_blocks: int) -> int:
        """Map ``stop_at_layer`` to ``[0, n_blocks]``, with ``n_blocks`` past the last block.

        Any other value would run to completion and return logits as if it had stopped.
        """
        resolved = n_blocks + stop_at_layer if stop_at_layer < 0 else stop_at_layer
        if not 0 <= resolved <= n_blocks:
            raise ValueError(
                f"stop_at_layer={stop_at_layer} out of range [{-n_blocks}, {n_blocks}]."
            )
        return resolved

    @staticmethod
    def _remove_temporary_hook(
        hook_point: HookPoint, direction: Literal["fwd", "bwd"], handle: LensHandle
    ) -> None:
        """Remove an invocation's handle, not retained hooks at a reused lexical level."""
        if handle.is_permanent:
            return
        handle.hook.remove()
        handles = hook_point.fwd_hooks if direction == "fwd" else hook_point.bwd_hooks
        handles[:] = [existing for existing in handles if existing is not handle]

    def hooks(
        self,
        fwd_hooks: List = [],
        bwd_hooks: List = [],
        reset_hooks_end: bool = True,
        clear_contexts: bool = False,
    ) -> Any:
        """Context manager for temporarily adding hooks.

        ``reset_hooks_end`` removes the hooks this context added when it exits —
        hooks the caller attached beforehand are left alone either way;
        ``clear_contexts`` also wipes the touched hook points' ``ctx``.

        Example:
            with model.hooks(fwd_hooks=[("hook_embed", my_hook)]):
                output = model("Hello world")
        """

        @contextmanager
        def _hooks_context() -> Iterator["BridgeCore"]:
            added_hooks: List[Tuple[HookPoint, Literal["fwd", "bwd"], LensHandle]] = []
            context_level = getattr(self, "context_level", 0) + 1
            self.context_level = context_level
            tracker = _FiredHookTracker()

            def add_hook_to_point(
                hook_point: HookPoint,
                hook_fn: Callable,
                name: str,
                dir: Literal["fwd", "bwd"] = "fwd",
                label: Optional[str] = None,
            ) -> None:
                self.check_hooks_to_add(hook_point, name, hook_fn, dir=dir)
                if dir == "fwd":
                    hook_fn = tracker.track(label or name, name, hook_fn)
                if self.compatibility_mode and name != hook_point.name:
                    alias_names_list: list = []
                    if hook_point.name is not None:
                        alias_names_list.append(hook_point.name)
                    alias_names_list.append(name)
                    handle = hook_point.add_hook(
                        hook_fn,
                        dir=dir,
                        level=context_level,
                        alias_names=alias_names_list,
                    )
                else:
                    handle = hook_point.add_hook(hook_fn, dir=dir, level=context_level)
                added_hooks.append((hook_point, dir, handle))

            def apply_hooks(hook_list: List[Tuple[Any, Callable]], is_fwd: bool) -> None:
                direction: Literal["fwd", "bwd"] = "fwd" if is_fwd else "bwd"
                hook_dict = self.hook_dict
                aliases = build_alias_to_canonical_map(hook_dict)
                for position, (hook_name_or_filter, hook_fn) in enumerate(hook_list):
                    if isinstance(hook_name_or_filter, str):
                        actual_hook_name, hook_point = self._resolve_hook_point(
                            hook_name_or_filter, aliases, hook_dict
                        )
                        add_hook_to_point(
                            hook_point, hook_fn, actual_hook_name, direction, hook_name_or_filter
                        )
                    else:
                        # A filter's matches share one label, so it is dead only if none fired.
                        filter_label = f"<name filter #{position}>"
                        seen_hooks = set()
                        gated_skipped: List[str] = []
                        for n, hook_point in hook_dict.items():
                            if hook_name_or_filter(n):
                                hook_id = id(hook_point)
                                if hook_id in seen_hooks:
                                    continue
                                seen_hooks.add(hook_id)
                                if self._gated_hook_reason(hook_point.name or n) is not None:
                                    gated_skipped.append(n)
                                    continue
                                hook_name_to_use = hook_point.name if hook_point.name else n
                                add_hook_to_point(
                                    hook_point, hook_fn, hook_name_to_use, direction, filter_label
                                )
                        self._warn_gated_skipped("hooks", gated_skipped, stacklevel=4)

            completed = False
            try:
                apply_hooks(fwd_hooks, True)
                apply_hooks(bwd_hooks, False)
                self._open_hook_trackers().append(tracker)
                yield self
                completed = True
            finally:
                if tracker in self._open_hook_trackers():
                    self._open_hook_trackers().remove(tracker)
                try:
                    for hook_point, direction, handle in added_hooks:
                        if reset_hooks_end:
                            self._remove_temporary_hook(hook_point, direction, handle)
                        if clear_contexts:
                            hook_point.clear_context()
                finally:
                    self.context_level -= 1
            # Past the finally: a body that raised did not finish its run, so it is not judged.
            if completed:
                tracker.warn("hooks", stacklevel=4)

        return _hooks_context()

    # ---- high-level execution: run_with_hooks ----

    @_gc_paused
    def run_with_hooks(
        self,
        input: Any,
        fwd_hooks: List[Tuple[Union[str, Callable], Callable]] = [],
        bwd_hooks: List[Tuple[Union[str, Callable], Callable]] = [],
        reset_hooks_end: bool = True,
        clear_contexts: bool = False,
        return_type: Optional[str] = "logits",
        stop_at_layer: Optional[int] = None,
        start_at_layer: Optional[int] = None,
        remove_batch_dim: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Run the model with specified forward and backward hooks.

        ``stop_at_layer`` raises :class:`StopAtLayerException` to stop early
        (KV cache cleaned up on stop). ``start_at_layer`` treats ``input`` as the
        residual entering block ``k`` (see :meth:`forward`); hooks on blocks below
        ``k`` are skipped to match HookedTransformer. ``remove_batch_dim``
        squeezes/unsqueezes the leading dim around each hook callback whenever
        that tensor's leading dim is 1 — a per-tensor rule, so broadcast
        activations such as rotary ``hook_cos``/``hook_sin`` lose their size-1
        leading dim even at batch > 1.
        ``reset_hooks_end`` removes the hooks this call added when it finishes —
        hooks the caller attached beforehand are left alone either way;
        ``clear_contexts`` also wipes the touched hook points' ``ctx``.
        """
        _validate_execution_kwargs(kwargs, "run_with_hooks")
        added_hooks: List[Tuple[HookPoint, Literal["fwd", "bwd"], LensHandle]] = []
        tracker = _FiredHookTracker()
        n_blocks = self._registered_block_count()
        effective_stop_layer = None
        if stop_at_layer is not None and n_blocks is not None:
            effective_stop_layer = self._resolve_stop_at_layer(stop_at_layer, n_blocks)
        effective_start_layer = None
        if start_at_layer is not None and n_blocks is not None:
            effective_start_layer = (
                n_blocks + start_at_layer if start_at_layer < 0 else start_at_layer
            )

        def add_hook_to_point(
            hook_point: HookPoint,
            hook_fn: Callable,
            name: str,
            dir: Literal["fwd", "bwd"] = "fwd",
            label: Optional[str] = None,
        ) -> None:
            if effective_start_layer is not None and self._is_embedding_stage_hook(name):
                return
            if name.startswith("blocks."):
                try:
                    layer_num: Optional[int] = int(name.split(".")[1])
                except (IndexError, ValueError):
                    layer_num = None
                if layer_num is not None:
                    if effective_stop_layer is not None and layer_num >= effective_stop_layer:
                        return
                    if effective_start_layer is not None and layer_num < effective_start_layer:
                        return
            self.check_hooks_to_add(hook_point, name, hook_fn, dir=dir)
            if dir == "fwd":
                hook_fn = tracker.track(label or name, name, hook_fn)
            if self.compatibility_mode and name != hook_point.name:
                alias_names_list: list = []
                if hook_point.name is not None:
                    alias_names_list.append(hook_point.name)
                alias_names_list.append(name)
                handle = hook_point.add_hook(
                    hook_fn,
                    dir=dir,
                    level=context_level,
                    alias_names=alias_names_list,
                )
            else:
                handle = hook_point.add_hook(hook_fn, dir=dir, level=context_level)
            added_hooks.append((hook_point, dir, handle))

        def apply_hooks(
            hook_list: List[Tuple[Union[str, Callable], Callable]], is_fwd: bool
        ) -> None:
            direction: Literal["fwd", "bwd"] = "fwd" if is_fwd else "bwd"
            hook_dict = self.hook_dict
            aliases = build_alias_to_canonical_map(hook_dict)
            for position, (hook_name_or_filter, hook_fn) in enumerate(hook_list):
                if remove_batch_dim:
                    original_hook_fn = hook_fn

                    # Default arg captures hook_fn by value (avoids closure issue)
                    def wrapped_hook_fn(tensor, hook, _orig_fn=original_hook_fn):
                        if tensor.shape[0] == 1:
                            tensor_no_batch = tensor.squeeze(0)
                            result = _orig_fn(tensor_no_batch, hook)
                            if result is not None and result.dim() == tensor_no_batch.dim():
                                result = result.unsqueeze(0)
                            return result
                        else:
                            return _orig_fn(tensor, hook)

                    if getattr(original_hook_fn, "_is_caching_hook", False):
                        _mark_caching_hook(wrapped_hook_fn)
                    hook_fn = wrapped_hook_fn
                if isinstance(hook_name_or_filter, str):
                    # Resolve BEFORE gating: an aliased HT name may point at an
                    # always-firing override, which must not be refused. The
                    # message still names the caller's spelling.
                    actual_hook_name, hook_point = self._resolve_hook_point(
                        hook_name_or_filter, aliases, hook_dict
                    )
                    reason = self._gated_hook_reason(hook_point.name or actual_hook_name)
                    if reason is not None:
                        raise ValueError(
                            f"Cannot add hook {hook_name_or_filter} because {reason} is False. "
                            f"Call set_{reason}(True) first."
                        )
                    add_hook_to_point(
                        hook_point, hook_fn, actual_hook_name, direction, hook_name_or_filter
                    )
                else:
                    # A filter's matches share one label, so it is dead only if none fired.
                    filter_label = f"<name filter #{position}>"
                    seen_hooks: set = set()
                    gated_skipped: List[str] = []
                    for n, hook_point in hook_dict.items():
                        if hook_name_or_filter(n):
                            hook_id = id(hook_point)
                            if hook_id in seen_hooks:
                                continue
                            seen_hooks.add(hook_id)
                            if self._gated_hook_reason(hook_point.name or n) is not None:
                                gated_skipped.append(n)
                                continue
                            hook_name_to_use = hook_point.name if hook_point.name else n
                            add_hook_to_point(
                                hook_point, hook_fn, hook_name_to_use, direction, filter_label
                            )
                    self._warn_gated_skipped("run_with_hooks", gated_skipped, stacklevel=4)

        context_level = getattr(self, "context_level", 0) + 1
        self.context_level = context_level
        completed = False
        try:
            if effective_stop_layer is not None:
                stop_at_layer = effective_stop_layer
            apply_hooks(fwd_hooks, True)
            apply_hooks(bwd_hooks, False)
            if start_at_layer is not None:
                kwargs["start_at_layer"] = start_at_layer
            self._open_hook_trackers().append(tracker)
            try:
                output = self.forward(
                    input, return_type=return_type, stop_at_layer=stop_at_layer, **kwargs
                )
            except StopAtLayerException as e:
                output = e.layer_output
            completed = True
            return output
        finally:
            if tracker in self._open_hook_trackers():
                self._open_hook_trackers().remove(tracker)
            try:
                for hook_point, direction, handle in added_hooks:
                    if reset_hooks_end:
                        self._remove_temporary_hook(hook_point, direction, handle)
                    if clear_contexts:
                        hook_point.clear_context()
            finally:
                self.context_level -= 1
                # A forward that raised did not finish its run, so it is not judged.
                if completed:
                    tracker.warn("run_with_hooks", stacklevel=3)

    # ---- high-level execution: run_with_cache ----

    @overload
    def run_with_cache(
        self,
        input: Union[str, List[str], torch.Tensor],
        return_cache_object: Literal[True] = True,
        remove_batch_dim: bool = False,
        **kwargs,
    ) -> Tuple[Any, ActivationCache]:
        """Run with cache - placeholder implementation."""
        pass

    @overload
    def run_with_cache(
        self,
        input: Union[str, List[str], torch.Tensor],
        return_cache_object: Literal[False],
        remove_batch_dim: bool = False,
        **kwargs,
    ) -> Tuple[Any, Dict[str, torch.Tensor]]:
        """Run with cache - placeholder implementation."""
        pass

    @_gc_paused
    def run_with_cache(
        self,
        input: Union[str, List[str], torch.Tensor],
        return_cache_object: bool = True,
        remove_batch_dim: bool = False,
        names_filter: Optional[Union[str, List[str], Callable[[str], bool]]] = None,
        stop_at_layer: Optional[int] = None,
        start_at_layer: Optional[int] = None,
        pos_slice: Optional[Union[Slice, SliceInput]] = None,
        incl_bwd: bool = False,
        reset_hooks_end: bool = True,
        clear_contexts: bool = False,
        **kwargs,
    ) -> Tuple[Any, Union[ActivationCache, Dict[str, torch.Tensor]]]:
        """Run the model and cache activations. Returns ``(output, cache)``.

        ``stop_at_layer`` raises :class:`StopAtLayerException` to stop early; on an
        architecture with no ``blocks`` stack it raises ``NotImplementedError``, as
        :meth:`forward` does.
        ``start_at_layer`` treats ``input`` as the residual entering block ``k``
        (see :meth:`forward`); blocks below ``k`` are excluded from the cache to
        match HookedTransformer. ``pos_slice`` slices each cached activation along
        its position dimension (dim 1 for resid/per-head/token-id activations; the
        query position ``-2`` for attention patterns/scores; ``HookPoint.pos_dim``
        for hooks fired on another layout). MoE routing and expert activations
        flattened to ``[batch * pos, ...]`` have no position axis and are cached
        whole. ``incl_bwd`` also caches gradients
        under ``"<name>_grad"`` by running ``output.backward()``;
        the caller must request a scalar output (``return_type="loss"``) and the
        model must be on the gradients-capable transformers driver.
        ``reset_hooks_end`` removes the hooks this call added when it finishes —
        hooks the caller attached beforehand are left alone either way;
        ``clear_contexts`` also wipes the touched hook points' ``ctx``. ``device``
        offloads cached activations (matches ``ActivationCache.to``); the model and
        inputs stay where the caller put them.
        To intervene while caching, use ``with model.hooks(fwd_hooks=...)``
        around this call; hook lists passed directly here raise ``TypeError``.
        """
        _validate_execution_kwargs(kwargs, "run_with_cache")
        if incl_bwd and stop_at_layer is not None:
            raise ValueError(
                "incl_bwd=True cannot be combined with stop_at_layer: the run returns the "
                "intermediate activation at that layer, not a scalar to call backward() on."
            )
        if incl_bwd and not torch.is_grad_enabled():
            raise ValueError(
                "incl_bwd=True needs autograd, but gradient tracking is off "
                "(torch.no_grad(), set_grad_enabled(False) or inference mode). "
                "Run the call with gradients enabled."
            )
        pos_slice_obj = Slice.unwrap(pos_slice)
        aliases = build_alias_to_canonical_map(self.hook_dict)

        def create_names_filter_fn(filter_input):
            if filter_input is None:
                return lambda name: True
            elif isinstance(filter_input, str):
                mapped_name = aliases.get(filter_input, None)
                if mapped_name:
                    return lambda name: name == mapped_name or name == filter_input
                else:
                    return lambda name: name == filter_input
            elif isinstance(filter_input, list):
                mapped_list = []
                for item in filter_input:
                    mapped_list.append(item)
                    mapped_name = aliases.get(item, None)
                    if mapped_name:
                        mapped_list.append(mapped_name)
                return lambda name: name in mapped_list
            elif callable(filter_input):
                return filter_input
            else:
                raise ValueError("names_filter must be a string, list of strings, or callable")

        names_filter_fn = create_names_filter_fn(names_filter)
        if isinstance(names_filter, (str, list)):
            requested = [names_filter] if isinstance(names_filter, str) else names_filter
            for name in requested:
                self._check_hook_fireable(name, aliases.get(name, name))
        cache: Dict[str, torch.Tensor] = {}
        hooks: List[Tuple[HookPoint, str]] = []
        visited: set[int] = set()

        # None → no-op .to(None), tensors stay on their current device.
        cache_device = kwargs.pop("device", None)

        def _store(name: str, value: torch.Tensor, hook: Any, suffix: str = "") -> None:
            stored = value.detach().to(cache_device)
            if pos_slice_obj is not None and stored.dim() >= 2:
                # A gradient has its activation's layout, so the axis comes from
                # the unsuffixed name — see _pos_slice_dim.
                pos_dim = self._pos_slice_dim(name, hook, stored.dim())
                if pos_dim is not None:
                    stored = pos_slice_obj.apply(stored, dim=pos_dim)
            cache[name + suffix] = stored

        def make_cache_hook(name: str):
            def cache_hook(tensor: torch.Tensor, *, hook: Any) -> torch.Tensor:
                if tensor is None:
                    cache[name] = None
                elif isinstance(tensor, torch.Tensor):
                    _store(name, tensor, hook)
                elif isinstance(tensor, tuple):
                    if len(tensor) > 0 and isinstance(tensor[0], torch.Tensor):
                        _store(name, tensor[0], hook)
                    else:
                        pass
                else:
                    try:
                        if hasattr(tensor, "detach"):
                            _store(name, tensor, hook)
                    except:
                        pass
                return tensor

            return _mark_caching_hook(cache_hook)

        hook_dict = self.hook_dict
        n_blocks = self._registered_block_count()
        effective_stop_layer = None
        if stop_at_layer is not None:
            # forward owns the guard and the stop; resolving here only bounds the cache.
            kwargs["stop_at_layer"] = stop_at_layer
            if n_blocks is not None:
                effective_stop_layer = self._resolve_stop_at_layer(stop_at_layer, n_blocks)
        effective_start_layer = None
        if start_at_layer is not None and n_blocks is not None:
            effective_start_layer = (
                n_blocks + start_at_layer if start_at_layer < 0 else start_at_layer
            )
        matched_any = False
        for hook_name, hook in hook_dict.items():
            if names_filter_fn(hook_name):
                matched_any = True
                if effective_start_layer is not None and self._is_embedding_stage_hook(hook_name):
                    continue
                if hook_name.startswith("blocks."):
                    try:
                        layer_num = int(hook_name.split(".")[1])
                    except (IndexError, ValueError):
                        layer_num = None
                    if layer_num is not None:
                        # stop/start bound the executed range; blocks outside it
                        # either don't run (stop) or run on discarded input (start),
                        # so their activations must not enter the cache.
                        if effective_stop_layer is not None and layer_num >= effective_stop_layer:
                            continue
                        if effective_start_layer is not None and layer_num < effective_start_layer:
                            continue
                hooks.append((hook, hook_name))
        # Explicit string/list filters matching nothing must not return (logits, {}) silently.
        if not matched_any and names_filter and isinstance(names_filter, (str, list)):
            raise KeyError(
                f"names_filter {names_filter!r} matched no hook points on this model; "
                "check the name against model.hook_dict (this backend may not serve it)."
            )

        def make_grad_cache_hook(name: str):
            def grad_hook(tensor: torch.Tensor, *, hook: Any) -> None:
                if isinstance(tensor, torch.Tensor):
                    _store(name, tensor, hook, suffix="_grad")
                # A non-None return from a backward hook replaces grad_input; stay read-only.
                return None

            return grad_hook

        processed_args = [input]
        # Driver-aware input placement: torch drivers move input_ids to the model's
        # device; remote drivers (no local parameters) leave them as-is.
        target_device = self._input_device()
        if processed_args and isinstance(processed_args[0], str):
            assert self.tokenizer is not None, "Tokenizer must be set to pass string input."
            prepend_bos = kwargs.pop("prepend_bos", None)
            input_ids = self.to_tokens(processed_args[0], prepend_bos=prepend_bos)
            if target_device is not None:
                input_ids = input_ids.to(target_device)
            kwargs["input_ids"] = input_ids
            processed_args = processed_args[1:]
        elif "input" in kwargs and isinstance(kwargs["input"], str):
            assert self.tokenizer is not None, "Tokenizer must be set to pass string input."
            prepend_bos = kwargs.pop("prepend_bos", None)
            input_ids = self.to_tokens(kwargs["input"], prepend_bos=prepend_bos)
            if target_device is not None:
                input_ids = input_ids.to(target_device)
            kwargs["input_ids"] = input_ids
            del kwargs["input"]
        filtered_kwargs = kwargs.copy()
        # ``cache_device`` is honored by ``make_cache_hook`` above (``tensor.detach().to(cache_device)``);
        # the model and inputs stay where the caller put them, matching ``ActivationCache.to``.
        if cache_device is not None and getattr(self.cfg, "n_devices", 1) > 1:
            # Moving a dispatched model to a single device collapses accelerate's
            # split and breaks its routing hooks. The cache will stay spread across
            # the per-layer devices; callers can .to(cache_device) on cache entries
            # after the fact if they need a single-device cache.
            warnings.warn(
                f"run_with_cache(device={cache_device!r}) ignored: model is dispatched "
                f"across {self.cfg.n_devices} devices via device_map. Cached activations "
                "will remain on their per-layer devices.",
                stacklevel=2,
            )
        if start_at_layer is not None:
            filtered_kwargs["start_at_layer"] = start_at_layer
        # Only validate gated hooks when the caller explicitly supplied a
        # names_filter. The default filter matches every hook and must not
        # cause gated hooks to be treated as explicitly requested.
        gated_names_skipped: List[str] = []
        if names_filter is not None:
            kept = []
            for hp, name in hooks:
                if self._gated_hook_reason(hp.name or name) is not None:
                    gated_names_skipped.append(name)
                else:
                    kept.append((hp, name))
            hooks = kept
        if gated_names_skipped:
            warnings.warn(
                f"run_with_cache: skipped {len(gated_names_skipped)} gated-off hook name(s) "
                f"that will never be cached: {gated_names_skipped}. Call the relevant "
                "set_use_*(True) setter first to enable them.",
                stacklevel=2,
            )
        context_level = getattr(self, "context_level", 0) + 1
        self.context_level = context_level
        added_hooks: List[Tuple[HookPoint, Literal["fwd", "bwd"], LensHandle]] = []
        try:
            for hp, name in hooks:
                fwd_handle = hp.add_hook(make_cache_hook(name), level=context_level)
                added_hooks.append((hp, "fwd", fwd_handle))
                if incl_bwd:
                    bwd_handle = hp.add_hook(
                        make_grad_cache_hook(name), dir="bwd", level=context_level
                    )
                    added_hooks.append((hp, "bwd", bwd_handle))
        except Exception:
            try:
                for hp, direction, handle in added_hooks:
                    self._remove_temporary_hook(hp, direction, handle)
            finally:
                self.context_level -= 1
            raise
        try:
            if (
                "output_attentions" not in filtered_kwargs
                and self.adapter.supports_hf_output_attentions
            ):
                # Attention-free remote-code models (e.g. HyenaDNA) reject the
                # kwarg outright; only pass it when the forward actually accepts
                # it. Non-torch drivers expose no local module to introspect —
                # keep the kwarg for them, as before.
                underlying = getattr(self._driver, "underlying_model", None)
                if underlying is None:
                    filtered_kwargs["output_attentions"] = True
                else:
                    fwd_params = inspect.signature(underlying.forward).parameters
                    if "output_attentions" in fwd_params or any(
                        p.kind is inspect.Parameter.VAR_KEYWORD for p in fwd_params.values()
                    ):
                        filtered_kwargs["output_attentions"] = True
            if processed_args:
                output = self.forward(processed_args[0], **filtered_kwargs)
            elif "input_ids" in filtered_kwargs:
                output = self.forward(
                    filtered_kwargs["input_ids"],
                    **{k: v for k, v in filtered_kwargs.items() if k != "input_ids"},
                )
            else:
                output = self.forward(**filtered_kwargs)
            if hasattr(output, "logits"):
                output = output.logits
            if incl_bwd:
                # Gradients land in the cache via the bwd hooks, which the finally below
                # removes, so the backward pass has to happen inside this try.
                if not isinstance(output, torch.Tensor) or output.numel() != 1:
                    shape = tuple(output.shape) if isinstance(output, torch.Tensor) else None
                    raise ValueError(
                        "incl_bwd=True needs a scalar output to call backward() on, got "
                        f"{type(output).__name__}{f' of shape {shape}' if shape else ''}. "
                        'Pass return_type="loss".'
                    )
                if not output.requires_grad:
                    raise ValueError(
                        "incl_bwd=True got an output with no grad_fn — the model's parameters "
                        "have requires_grad=False, so there is nothing to differentiate."
                    )
                output.backward()
        except StopAtLayerException as e:
            output = e.layer_output
        except Exception as e:
            raise e
        finally:
            try:
                for hp, direction, handle in added_hooks:
                    if reset_hooks_end:
                        self._remove_temporary_hook(hp, direction, handle)
                if clear_contexts:
                    for hp, _ in hooks:
                        hp.clear_context()
            finally:
                self.context_level -= 1
        if self.compatibility_mode == True:
            reverse_aliases = {}
            for old_name, new_name in aliases.items():
                if isinstance(new_name, list):
                    for single_new_name in new_name:
                        reverse_aliases[single_new_name] = old_name
                else:
                    reverse_aliases[new_name] = old_name
            # Gradient entries are keyed "<hook_name>_grad", so alias lookups run on the
            # base name and the suffix is re-attached to the aliased key.
            suffixes = ("", "_grad") if incl_bwd else ("",)
            cache_items_to_add = {}
            for cache_name, cached_value in cache.items():
                base_name, suffix = (
                    (cache_name[: -len("_grad")], "_grad")
                    if cache_name.endswith("_grad")
                    else (cache_name, "")
                )
                old_name = reverse_aliases.get(base_name)
                if old_name is not None:
                    cache_items_to_add[old_name + suffix] = cached_value
            cache.update(cache_items_to_add)
            for alias_name, target_name in aliases.items():
                targets = target_name if isinstance(target_name, list) else [target_name]
                for suffix in suffixes:
                    if alias_name + suffix in cache:
                        continue
                    for single_target in targets:
                        if single_target + suffix in cache:
                            cache[alias_name + suffix] = cache[single_target + suffix]
                            break
        # The input states the batch size; inferring it from the cached shapes goes wrong
        # when the filter selects only flattened or position-indexed hooks.
        batch_size = _input_batch_size(
            processed_args[0] if processed_args else None,
            filtered_kwargs.get("input_ids"),
            filtered_kwargs.get("inputs_embeds"),
        )
        if return_cache_object:
            activation_cache = ActivationCache(cache, self, has_batch_dim=True)
            fed = filtered_kwargs.get("input_ids", processed_args[0] if processed_args else None)
            if isinstance(fed, torch.Tensor) and not fed.is_floating_point():
                activation_cache.input_ids = fed
            if remove_batch_dim:
                activation_cache.remove_batch_dim(batch_size=batch_size)
            return (output, activation_cache)
        else:
            if remove_batch_dim:
                # Same batch-size check and squeeze rule as the ActivationCache path.
                tensors = {k: v for k, v in cache.items() if isinstance(v, torch.Tensor)}
                cache.update(
                    ActivationCache(tensors, self)
                    .remove_batch_dim(batch_size=batch_size)
                    .cache_dict
                )
            return (output, cache)
