"""Shared transformers-v5 compatibility helpers for remote-code adapters.

Modeling files loaded via ``trust_remote_code`` were mostly written against
transformers 4.x and break under v5 in recurring ways: the meta-device
load-then-materialise flow re-runs ``_init_weights`` over already-loaded
modules, ``tie_weights`` calls ``.keys()`` on list-form ``_tied_weights_keys``,
``all_tied_weights_keys`` lookups hit broken remote ``__getattr__``s, the
``ROPE_INIT_FUNCTIONS["default"]`` entry the remote code looks up was removed,
module-level imports name ``transformers.utils`` helpers that no longer exist,
and forwards written against the Cache API reject ``use_cache`` without one.
The patch mechanics live here; each adapter's ``prepare_loading`` keeps the
WHY — what its remote code gets wrong and which classes need patching.

These paths only fire on real ``trust_remote_code`` loads (CI-invisible), so
the helpers are unit-tested directly in
``tests/unit/model_bridge/test_remote_code_compat.py``.
"""

import functools
import inspect
import sys
from collections.abc import Iterator
from types import ModuleType
from typing import Any

import torch
import transformers
import transformers.utils.import_utils as hf_import_utils
from packaging import version
from transformers import CONFIG_MAPPING, PreTrainedModel
from transformers.cache_utils import DynamicCache

# Architectures whose prepare_loading force-imports the remote modeling file at
# the caller's pinned revision (code_revision, falling back to the weights
# revision) so the patched module copy is the one from_pretrained executes.
# Kept in sync with the adapter sources by a static scan in
# tests/unit/model_bridge/test_prepare_loading_orchestration.py.
REVISION_FORWARDING_ARCHITECTURES: frozenset[str] = frozenset(
    {
        "BD3LM",
        "BaiChuanForCausalLM",
        "BaichuanForCausalLM",
        "DreamModel",
        "GiddForDiffusionLM",
        "InternLM2ForCausalLM",
        "LLaDA2MoeModelLM",
        "LLaDAModelLM",
        "MiniCPMForCausalLM",
        "OpenELMForCausalLM",
        "OuroForCausalLM",
        "RavenForCausalLM",
        "RWKV7ForCausalLM",
    }
)


def iter_remote_modeling_modules(*name_fragments: str) -> Iterator[ModuleType]:
    """Yield imported modules whose name contains ``modeling`` and any fragment.

    Each checkpoint revision of a remote-code repo imports its own copy of the
    modeling file (distinct ``transformers_modules.*`` entries), so class-level
    patches must be applied to every one. Matching is case-insensitive.
    """
    fragments = tuple(fragment.lower() for fragment in name_fragments)
    for key in list(sys.modules.keys()):
        key_lower = key.lower()
        if "modeling" not in key_lower:
            continue
        if not any(fragment in key_lower for fragment in fragments):
            continue
        module = sys.modules.get(key)
        if module is not None:
            yield module


def force_import_remote_class(model_name: str, dotted_ref: str, **kwargs: Any) -> type | None:
    """Import a remote-code class so its module lands in ``sys.modules`` to patch.

    ``dotted_ref`` is ``"<module_file>.<ClassName>"`` as understood by
    ``get_class_from_dynamic_module``; extra kwargs are forwarded to it.
    Returns the class, or None when the dynamic module is unavailable
    (offline, renamed, not a remote-code repo) — callers treat that as
    "nothing to patch".
    """
    try:
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        cls = get_class_from_dynamic_module(dotted_ref, model_name, **kwargs)
        assert isinstance(cls, type)
        return cls
    except Exception:
        return None


def use_native_config(model_kwargs: dict[str, Any]) -> None:
    """From transformers 5.25, load a remote-code checkpoint with transformers' own class.

    For architectures that transformers has adopted and whose Hub code imports kernel helpers
    that 5.25 removed or restricted (huggingface/transformers#47773). ``trust_remote_code=True``
    gives a config of the Hub's class, whose ``auto_map`` selects the Hub's modeling code. This
    puts the same values into transformers' config class, without the ``auto_map``.
    """
    config = model_kwargs.get("config")
    if config is None or version.parse(transformers.__version__).release < (5, 25):
        return
    values = config.to_dict()
    values.pop("auto_map", None)
    model_kwargs["config"] = CONFIG_MAPPING[config.model_type].from_dict(values)


def patch_init_weights_skip_loaded(cls: type[Any]) -> None:
    """Wrap ``cls._init_weights`` to skip modules already loaded from checkpoint.

    v5's meta-device flow calls ``_init_weights`` on modules that already hold
    checkpoint weights (remote-code modules lack ``_is_hf_initialized``),
    re-randomising them; the wrapper only lets initialisation through for
    modules still on the meta device. Idempotent via the ``_tl_patched``
    sentinel.

    Raises:
        ValueError: for ``transformers.PreTrainedModel`` itself and for classes
            without their own ``_init_weights``. Remote modules re-export the
            HF base under local names, and patching it would disable weight
            init — including HF's rotary-buffer restoration — for every model
            loaded later in the process.
    """
    if getattr(cls, "_tl_patched", False):
        return
    if cls is PreTrainedModel:
        raise ValueError(
            "Refusing to patch transformers.PreTrainedModel itself: that would "
            "disable weight init for every model loaded later in this process. "
            "Pass the remote code's own PreTrainedModel subclass."
        )
    if "_init_weights" not in cls.__dict__:
        raise ValueError(
            f"Refusing to patch {cls.__name__}: it defines no _init_weights of "
            "its own, so the wrap would capture an inherited (possibly HF base) "
            "implementation."
        )

    original_init_weights = cls._init_weights

    def safe_init_weights(self: Any, mod: Any, _original: Any = original_init_weights) -> None:
        # Only initialise modules still on meta device (pre-loading); never
        # re-randomise weights already read from the checkpoint.
        first_param = next(mod.parameters(), None)
        if first_param is not None and first_param.device.type != "meta":
            return
        _original(self, mod)

    cls._init_weights = safe_init_weights
    cls._tl_patched = True


def retie_weights_keys_v5(cls: Any, mapping: dict[str, str]) -> None:
    """Rewrite a 4.x list-form ``_tied_weights_keys`` to the v5 dict form.

    v5's ``tie_weights`` -> ``get_expanded_tied_weights_keys`` calls ``.keys()``
    on the attribute and raises ``AttributeError`` on the legacy list. No-op
    when ``cls`` is None or the attribute is already a dict (or absent).
    """
    if cls is not None and isinstance(getattr(cls, "_tied_weights_keys", None), list):
        cls._tied_weights_keys = mapping


def backfill_is_torch_fx_available() -> None:
    """Restore ``transformers.utils.import_utils.is_torch_fx_available``, removed in v5.

    4.x modeling files import it at module level, so the import itself raises.
    The stand-in reports False, which only skips their optional ``torch.fx.wrap``
    registration. Process-global; a no-op when the name exists.
    """
    if not hasattr(hf_import_utils, "is_torch_fx_available"):
        setattr(hf_import_utils, "is_torch_fx_available", lambda: False)


def create_dynamic_cache_when_missing(cls: type[Any]) -> None:
    """Make ``cls.forward`` build a ``DynamicCache`` when caching is on but none was passed.

    Native v5 models create the cache lazily; some remote code instead raises on
    ``use_cache=True`` without a ``Cache`` object — which is every plain forward
    whose config defaults ``use_cache`` on, and the first step of cached
    generation. ``use_cache`` resolves against ``self.config`` as the forward
    does. Idempotent via the ``_tl_cache_patched`` sentinel.
    """
    if cls.__dict__.get("_tl_cache_patched", False):
        return
    original_forward = cls.forward
    signature = inspect.signature(original_forward)

    @functools.wraps(original_forward)
    def forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        bound = signature.bind_partial(self, *args, **kwargs)
        use_cache = bound.arguments.get("use_cache")
        if use_cache is None:
            use_cache = getattr(self.config, "use_cache", False)
        if use_cache and bound.arguments.get("past_key_values") is None:
            bound.arguments["past_key_values"] = DynamicCache(config=self.config)
        return original_forward(*bound.args, **bound.kwargs)

    setattr(cls, "forward", forward)
    setattr(cls, "_tl_cache_patched", True)


def _is_default_rope_scaling(rope_scaling: Any) -> bool:
    if not isinstance(rope_scaling, dict):
        return False
    return rope_scaling.get("rope_type", rope_scaling.get("type")) == "default"


def hide_default_rope_scaling_from_init_rope(cls: type[Any]) -> None:
    """Make ``cls._init_rope`` see ``rope_scaling=None`` when v5 normalized it to the default.

    v5 rewrites a checkpoint's ``rope_scaling: null`` into
    ``{"rope_type": "default", "rope_theta": ...}``. Remote ``_init_rope`` methods
    that only test ``rope_scaling is None`` then index a ``"type"``/``"factor"``
    key the default dict lacks. The patch hides that dict for the duration of
    the call, so the remote code builds its unscaled rotary embedding from
    ``rope_theta``, and restores it afterwards. Idempotent via ``_tl_rope_patched``.
    """
    if cls.__dict__.get("_tl_rope_patched", False):
        return
    original_init_rope = cls._init_rope

    @functools.wraps(original_init_rope)
    def _init_rope(self: Any) -> Any:
        rope_scaling = getattr(self.config, "rope_scaling", None)
        if not _is_default_rope_scaling(rope_scaling):
            return original_init_rope(self)
        self.config.rope_scaling = None
        try:
            return original_init_rope(self)
        finally:
            self.config.rope_scaling = rope_scaling

    setattr(cls, "_init_rope", _init_rope)
    setattr(cls, "_tl_rope_patched", True)


def disable_tied_weights_lookup(cls: type[Any]) -> None:
    """Give ``cls`` an empty ``all_tied_weights_keys``.

    Some remote ``__getattr__`` implementations fail to delegate v5's
    ``all_tied_weights_keys`` lookup back to ``PreTrainedModel`` and raise;
    the affected checkpoints are untied anyway.
    """
    setattr(cls, "all_tied_weights_keys", {})


def accept_tie_weights_kwargs(cls: type[Any]) -> None:
    """Let a 4.x zero-argument ``tie_weights`` override take v5's keyword arguments.

    v5's loader calls ``tie_weights(missing_keys=..., recompute_mapping=...)``; a
    remote override declared as ``tie_weights(self)`` raises TypeError there. The
    override ties by its own config check, so the extra arguments are dropped.
    Idempotent via the ``_tl_tie_weights_patched`` sentinel.
    """
    if cls.__dict__.get("_tl_tie_weights_patched", False):
        return
    original_tie_weights = getattr(cls, "tie_weights", None)
    if original_tie_weights is None or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in inspect.signature(original_tie_weights).parameters.values()
    ):
        return

    @functools.wraps(original_tie_weights)
    def tie_weights(self: Any, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        return original_tie_weights(self)

    setattr(cls, "tie_weights", tie_weights)
    setattr(cls, "_tl_tie_weights_patched", True)


def compute_default_rope_inv_freq(
    config: Any = None,
    device: Any = None,
    seq_len: Any = None,
    **rope_kwargs: Any,
) -> tuple[torch.Tensor, float]:
    """transformers-v4 ``_compute_default_rope_parameters``, removed in v5.

    Standard (unscaled) RoPE inverse frequencies with the v4 call contract the
    remote code targets — ``(config, device) -> (inv_freq, attention_scaling)``
    — plus v4's kwargs-only fallback (``base``/``dim`` passed directly).
    Registered per remote modeling module, never in the shared
    ``ROPE_INIT_FUNCTIONS`` (see ``restore_default_rope_init``).
    """
    if config is not None:
        base = config.rope_theta
        partial_rotary_factor = getattr(config, "partial_rotary_factor", None) or 1.0
        head_dim = getattr(config, "head_dim", None) or (
            config.hidden_size // config.num_attention_heads
        )
        dim = int(head_dim * partial_rotary_factor)
    else:
        base = rope_kwargs["base"]
        dim = rope_kwargs["dim"]
    inv_freq = 1.0 / (
        base
        ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
    )
    return inv_freq, 1.0


def restore_default_rope_init(
    model_name: str,
    dotted_ref: str,
    rotary_class_name: str,
    revision: str | None = None,
) -> None:
    """Restore v4's ``ROPE_INIT_FUNCTIONS["default"]`` for one remote-code model.

    ``dotted_ref`` (``"<modeling_file>.<ClassName>"``) is force-imported at the
    caller's ``revision`` (each revision is its own module copy); every
    loaded copy of that modeling file gets its module-level
    ``ROPE_INIT_FUNCTIONS`` rebound to a copy with "default" restored, and its
    ``rotary_class_name`` gets ``compute_default_rope_parameters`` for v5's
    ``_init_weights``. The shared transformers dict must stay untouched: from
    transformers 5.17, ``_init_weights`` lets its entries override every
    native model's own ``compute_default_rope_parameters``.
    """
    if force_import_remote_class(model_name, dotted_ref, revision=revision) is None:
        return
    for module in iter_remote_modeling_modules(dotted_ref.rsplit(".", 1)[0]):
        rope_functions = getattr(module, "ROPE_INIT_FUNCTIONS", None)
        if rope_functions is not None and "default" not in rope_functions:
            setattr(
                module,
                "ROPE_INIT_FUNCTIONS",
                {**rope_functions, "default": compute_default_rope_inv_freq},
            )
        rope_class = getattr(module, rotary_class_name, None)
        if rope_class is not None and not hasattr(rope_class, "compute_default_rope_parameters"):
            rope_class.compute_default_rope_parameters = staticmethod(compute_default_rope_inv_freq)
