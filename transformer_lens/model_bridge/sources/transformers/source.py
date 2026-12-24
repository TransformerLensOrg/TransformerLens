"""``boot`` — load a model via HuggingFace ``transformers`` and wrap it in a TransformerBridge."""
from __future__ import annotations

import contextlib
import copy
import logging
import warnings
from typing import Any

import torch
from transformers import (
    AutoConfig,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)
from transformers.utils.output_capturing import maybe_install_capturing_hooks

# Module import (not a name import): architecture_adapter_factory imports model_bridge,
# which imports this module, so its names may not be defined yet at this point.
from transformer_lens.factories import architecture_adapter_factory
from transformer_lens.model_bridge.bridge import TransformerBridge
from transformer_lens.model_bridge.generalized_components.attention import (
    needs_hf_attentions,
)
from transformer_lens.model_bridge.sources._bridge_builder import (
    build_bridge_config_from_hf,
    configure_tokenizer,
    skip_tokenizer_for_modality,
)
from transformer_lens.model_bridge.sources._hf_format import (
    determine_architecture_from_hf_config,
)
from transformer_lens.model_bridge.sources.tl_legacy import TL_LEGACY_MODEL_NAMES
from transformer_lens.model_bridge.sources.tl_legacy import boot as _boot_tl_legacy
from transformer_lens.tools.model_registry.registry_io import resolve_model_alias
from transformer_lens.utilities import get_device
from transformer_lens.utilities.attn_implementation import force_eager_attention
from transformer_lens.utilities.multi_gpu import (
    MIXED_OFFLOAD_GPU_ERROR,
    count_unique_devices,
    find_embedding_device,
    find_misplaced_modules,
    first_parameter_device,
    is_mixed_offload_gpu,
    maybe_cast_floating_buffers,
    maybe_cast_floating_params,
    model_floating_dtype,
    place_on_device,
    report_device,
    resolve_device_map,
)

from .helpers import (
    _resolve_checkpoint_to_revision,
    get_hf_model_class_for_architecture,
    load_modality_processor,
)

# Suppress transformers warnings that go to stderr; otherwise notebook tests fail
# on unexpected stderr output.
warnings.filterwarnings("ignore", message=".*generation flags.*not valid.*")
logging.getLogger("transformers").setLevel(logging.ERROR)


def _route_to_tl_legacy(
    model_name: str,
    *,
    device: str | torch.device | None,
    dtype: torch.dtype | None,
    tokenizer: PreTrainedTokenizerBase | None,
    checkpoint_index: int | None,
    checkpoint_value: int | None,
    unsupported: dict[str, Any],
) -> TransformerBridge:
    """Load a legacy TransformerLens-format repo via ``boot_tl_legacy``.

    These repos have no HF ``model_type``, so ``AutoConfig`` can't read them.
    Options ``boot_tl_legacy`` can't honor raise rather than being dropped.
    """
    passed = sorted(name for name, value in unsupported.items() if value is not None)
    if passed:
        raise ValueError(
            f"{model_name!r} is a legacy TransformerLens-format repo, loaded with "
            f"TransformerBridge.boot_tl_legacy, which doesn't support: {', '.join(passed)}. "
            "Remove these arguments or call boot_tl_legacy directly."
        )
    logging.warning(
        f"{model_name!r} is a legacy TransformerLens-format repo, so boot_transformers is "
        "loading it with TransformerBridge.boot_tl_legacy. Call "
        f"TransformerBridge.boot_tl_legacy({model_name!r}) directly to avoid this warning."
    )
    return _boot_tl_legacy(
        model_name,
        checkpoint_index=checkpoint_index,
        checkpoint_value=checkpoint_value,
        device=device,
        # boot_transformers' None means float32 for a fresh load, as here.
        dtype=dtype if dtype is not None else torch.float32,
        tokenizer=tokenizer,
    )


def boot(
    model_name: str,
    hf_config_overrides: dict | None = None,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
    tokenizer: PreTrainedTokenizerBase | None = None,
    load_weights: bool = True,
    trust_remote_code: bool = False,
    model_class: Any | None = None,
    hf_model: Any | None = None,
    n_ctx: int | None = None,
    revision: str | None = None,
    code_revision: str | None = None,
    checkpoint_index: int | None = None,
    checkpoint_value: int | None = None,
    # Multi-device placement (accelerate-dispatched). Mutually exclusive with device.
    device_map: str | dict[str, str | int] | None = None,
    n_devices: int | None = None,
    max_memory: dict[str | int, str | int] | None = None,
    offload_folder: str | None = None,
) -> TransformerBridge:
    """Boot a model from HuggingFace (exposed as ``TransformerBridge.boot_transformers``).

    Returns raw HF weights by default — logits/activations match HF, *not*
    legacy ``HookedTransformer`` (which folds LayerNorm + centers weights).
    Call ``enable_compatibility_mode()`` on the result for HookedTransformer-
    equivalent numerics. Generation, argmax, and CE loss are unaffected.

    Attention implementation is forced to ``"eager"`` so hooks can capture scores
    and patterns. For an apples-to-apples HF comparison, load the HF model with
    ``attn_implementation="eager"`` too; comparing against the default ``"sdpa"``
    shows ~1e-3 fp32 drift from kernel-level op reordering, not a bridge bug.

    Args:
        model_name: The name of the model to load. The known legacy TransformerLens-format
            repos (``TL_LEGACY_MODEL_NAMES``: e.g. ``NeelNanda/GELU_1L512W_C4_Code``) and their
            aliases are loaded with ``boot_tl_legacy`` instead, with a warning. Other repos in
            those namespaces load as ordinary HF models. Only ``device``, ``dtype``,
            ``tokenizer`` and the checkpoint arguments apply to them; HF loading options
            (``device_map``, ``revision``, ``load_weights=False``, ...) raise. Passing
            ``hf_model`` skips this routing.
        hf_config_overrides: Optional overrides applied to the HuggingFace config before model load.
        device: The device to use. If None, will be determined automatically. Mutually exclusive
            with ``device_map``. An explicit device moves a pre-loaded ``hf_model`` unless a
            ``device_map`` or quantizer owns its placement.
        dtype: The dtype to load or cast the model to. ``None`` means float32 for a fresh
            load and, for a pre-loaded ``hf_model``, the dtype it already has. After boot,
            ``cfg.dtype`` reports the parameters' actual dtype.
        tokenizer: Optional pre-initialized tokenizer to use; if not provided one will be created.
        load_weights: If False, build the model with ``from_config`` instead of loading the
            checkpoint: real parameters with the architecture's random initialisation, moved to
            ``device``, built in ``dtype`` and in evaluation mode, as with loaded weights.
            ``device_map`` is not applied; the parameters stay on torch's default device.
        model_class: Optional HuggingFace model class to use instead of the default auto-detected
            class. When the class name matches a key in SUPPORTED_ARCHITECTURES, the corresponding
            adapter is selected automatically (e.g., BertForNextSentencePrediction).
        hf_model: Optional pre-loaded HuggingFace model to use instead of loading one. Useful for
            models loaded with custom configurations (e.g., quantization via BitsAndBytesConfig).
            When provided, load_weights is ignored; an explicit ``dtype`` is applied to its
            floating parameters (quantized models excepted) and an explicit ``device`` moves it
            unless a device_map or quantizer owns its placement, in which case the request must
            match. Without ``device=`` the bridge reads ``cfg.device`` from the model's weights.
        device_map: HuggingFace-style device map (``"auto"``, ``"balanced"``, dict, etc.) for
            dispatched inference. Explicit maps may include CPU and disk targets; meta targets
            are still rejected when ``load_weights=True`` (meta has no real data to offload from,
            unlike disk/cpu). Mixed CPU/disk + GPU maps are rejected too, not because they're
            known to be broken but because CPU/disk offload has only been verified on CPU-only
            hardware — no GPU to mix in. ``bridge.enable_compatibility_mode()`` (with weight
            processing, i.e. not ``no_processing=True``) is unsupported on a CPU/disk-offloaded
            bridge and raises immediately rather than mid-fold; the default (non-compat-mode)
            forward pass, ``run_with_cache``, and hooks all work normally under offload. Mutually
            exclusive with ``device``.
        n_devices: Convenience: split the model across this many CUDA devices (translated to a
            ``max_memory`` dict internally). Requires CUDA with at least this many visible devices.
        max_memory: Optional per-device memory budget for HF's dispatcher.
        offload_folder: Directory for disk-offloaded weight shards when ``device_map`` includes
            a ``"disk"`` target. Defaults to a temporary directory (HF's own default) if omitted.
        n_ctx: Optional context length override. The bridge normally uses the model's documented
            max context from the HF config. Setting this writes to whichever HF field the model
            uses (n_positions / max_position_embeddings / etc.), so callers don't need to know
            the field name. If larger than the model's default, a warning is emitted — quality
            may degrade past the trained length for rotary models.
        revision: Optional HF revision string (branch, tag, or commit). Forwarded to
            config, model, and tokenizer loading.
            Mutually exclusive with ``checkpoint_index`` and ``checkpoint_value``.
        code_revision: Optional HF revision string pinning the ``trust_remote_code``
            modeling file separately from the weights (HF's own ``code_revision``).
            Forwarded alongside ``revision`` to config and model loading and to the
            adapters' remote-code patching; weights and tokenizer keep ``revision``.
        checkpoint_index: Index into the available training checkpoints for the model family.
            Convenience over ``revision`` for checkpointed models like EleutherAI/pythia* and
            stanford-crfm/*. Resolved to a revision string via the known per-family naming
            conventions (``step{value}`` for Pythia, ``checkpoint-{value}`` for stanford-crfm).
        checkpoint_value: Training step or token count of the desired checkpoint. Alternative to
            ``checkpoint_index``; must be one of the labels returned by ``get_checkpoint_labels``.

    Returns:
        The bridge to the loaded model.
    """
    official_name = resolve_model_alias(model_name)
    if official_name is not None:
        logging.warning(
            f"DEPRECATED: You are using a deprecated, model_name alias '{model_name}'. TransformerLens will now load the official transformers model name, '{official_name}' instead.\n Please update your code to use the official name by changing model_name from '{model_name}' to '{official_name}'.\nSince TransformerLens v3, all model names should be the official transformers model names.\nThe aliases may be removed in a future version of TransformerLens, so please do the update now."
        )
        model_name = official_name
    # A pre-loaded hf_model is HF-format by construction, whatever its repo name.
    if hf_model is None and model_name in TL_LEGACY_MODEL_NAMES:
        return _route_to_tl_legacy(
            model_name,
            device=device,
            dtype=dtype,
            tokenizer=tokenizer,
            checkpoint_index=checkpoint_index,
            checkpoint_value=checkpoint_value,
            unsupported={
                "hf_config_overrides": hf_config_overrides,
                "load_weights": None if load_weights else False,
                "model_class": model_class,
                "n_ctx": n_ctx,
                "revision": revision,
                "code_revision": code_revision,
                "device_map": device_map,
                "n_devices": n_devices,
                "max_memory": max_memory,
                "offload_folder": offload_folder,
            },
        )
    if checkpoint_index is not None or checkpoint_value is not None:
        if revision is not None:
            raise ValueError(
                "Specify either revision= or checkpoint_index/checkpoint_value, not both."
            )
        revision = _resolve_checkpoint_to_revision(model_name, checkpoint_index, checkpoint_value)
    # Pass HF token for gated model access (e.g. meta-llama/*)
    from transformer_lens.utilities.hf_utils import (
        autoconfig_with_remote_post_init_compat,
        autotokenizer_with_special_token_compat,
        get_hf_token,
    )

    _hf_token = get_hf_token()
    preloaded = hf_model is not None
    if hf_model is not None:
        # Reuse the pre-loaded model's config to avoid a Hub call when model_name
        # is a Hub repo ID but the model is already loaded locally.
        hf_config = copy.deepcopy(hf_model.config)
    else:
        # Compat wrapper: 4.x-era remote-code configs (OpenELM) define an
        # argless __post_init__ that 5.x's dataclass machinery calls with the
        # class's own fields as kwargs — unloadable without the shim.
        hf_config = autoconfig_with_remote_post_init_compat(
            model_name,
            auto_config=AutoConfig,
            output_attentions=True,
            trust_remote_code=trust_remote_code,
            token=_hf_token,
            revision=revision,
            code_revision=code_revision,
        )
    _n_ctx_field: str | None = None
    if n_ctx is not None:
        if n_ctx <= 0:
            raise ValueError(f"n_ctx must be a positive integer, got n_ctx={n_ctx}.")
        # Resolve n_ctx to whichever HF config field this model uses. Mirrors the order in
        # map_default_transformer_lens_config so the TL config derivation picks up the override.
        for _field in (
            "n_positions",
            "max_position_embeddings",
            "max_context_length",
            "max_length",
            "seq_length",
            "max_sequence_length",
        ):
            if hasattr(hf_config, _field):
                _n_ctx_field = _field
                break
        if _n_ctx_field is None:
            raise ValueError(
                f"Cannot apply n_ctx={n_ctx}: no recognized context-length field on "
                f"HF config for {model_name}. Use hf_config_overrides instead."
            )
        _default_n_ctx = getattr(hf_config, _n_ctx_field)
        if _default_n_ctx is not None and n_ctx > _default_n_ctx:
            logging.warning(
                "Setting n_ctx=%d which is larger than the model's default "
                "context length of %d. The model was not trained on sequences "
                "this long and may produce unreliable results (especially for "
                "rotary models without RoPE scaling).",
                n_ctx,
                _default_n_ctx,
            )
        # Warn if the caller also set the same field via hf_config_overrides — explicit n_ctx wins.
        if hf_config_overrides and _n_ctx_field in hf_config_overrides:
            _conflicting_value = hf_config_overrides[_n_ctx_field]
            if _conflicting_value != n_ctx:
                logging.warning(
                    "Both n_ctx=%d and hf_config_overrides['%s']=%s were provided. "
                    "The explicit n_ctx takes precedence.",
                    n_ctx,
                    _n_ctx_field,
                    _conflicting_value,
                )
        hf_config_overrides = dict(hf_config_overrides or {})
        hf_config_overrides[_n_ctx_field] = n_ctx
    if hf_config_overrides:
        hf_config.__dict__.update(hf_config_overrides)
    architecture = determine_architecture_from_hf_config(hf_config)
    # None means "as loaded": float32 for a fresh load, while a pre-loaded model keeps its
    # own dtype, which cfg.dtype reads back after construction.
    requested_dtype = dtype
    if dtype is None:
        dtype = torch.float32
    bridge_config = build_bridge_config_from_hf(hf_config, architecture, model_name, dtype)
    bridge_config.trust_remote_code = trust_remote_code
    adapter = architecture_adapter_factory.ArchitectureAdapterFactory.select_architecture_adapter(
        bridge_config
    )
    # Pre-loaded models carry their own weight placement (possibly set by the caller via
    # device_map). Passing device_map / n_devices / max_memory alongside hf_model= is ambiguous
    # and would silently be ignored, so fail loudly.
    if hf_model is not None and (
        device_map is not None or n_devices is not None or max_memory is not None
    ):
        raise ValueError(
            "device_map / n_devices / max_memory are only supported when the bridge loads "
            "the HF model itself. When passing hf_model=..., apply device_map via "
            "AutoModel.from_pretrained before handing the model to the bridge."
        )
    # Stateful/SSM (Mamba) models keep a per-layer recurrent cache that must live on that
    # layer's device. The bridge allocates the stateful cache on a single cfg.device, so
    # cross-device splits would silently misplace the cache. Blocked until v2.
    if (n_devices is not None and n_devices > 1) or device_map is not None:
        if getattr(bridge_config, "is_stateful", False):
            raise ValueError(
                "Multi-device splits are not yet supported for stateful (SSM / Mamba) "
                "architectures: the stateful cache allocation is single-device. "
                "Load on one device, or wait for v2 support."
            )
    # Resolve device_map before defaulting `device` — the two are mutually exclusive and the
    # resolver raises on conflict. If n_devices>1 is passed it's translated into a device_map +
    # max_memory pair here so downstream code only needs to check the resolved values.
    resolved_device_map, resolved_max_memory = resolve_device_map(
        n_devices, device_map, device, max_memory
    )
    if resolved_device_map is None:
        # Without device= a pre-loaded hf_model keeps its placement, read back below.
        if device is None and hf_model is None:
            device = get_device()
        adapter.cfg.device = None if device is None else str(device)
    else:
        # cfg.device set from hf_device_map after the model is loaded; provisionally None.
        adapter.cfg.device = None
    if model_class is None:
        model_class = get_hf_model_class_for_architecture(architecture)
    # Ensure pad_token_id exists (v5 raises AttributeError if missing).
    if not hasattr(hf_config, "pad_token_id") or "pad_token_id" not in hf_config.__dict__:
        fallback_pad = getattr(hf_config, "eos_token_id", None)
        # eos_token_id can be a list (Gemma3 uses [1, 106]); take the first.
        if isinstance(fallback_pad, list):
            fallback_pad = fallback_pad[0] if fallback_pad else None
        hf_config.pad_token_id = fallback_pad
    model_kwargs = {"config": hf_config, "torch_dtype": dtype}
    if _hf_token:
        model_kwargs["token"] = _hf_token
    if trust_remote_code:
        model_kwargs["trust_remote_code"] = True
    if revision is not None:
        model_kwargs["revision"] = revision
    if code_revision is not None:
        model_kwargs["code_revision"] = code_revision
    if resolved_device_map is not None:
        model_kwargs["device_map"] = resolved_device_map
    if resolved_max_memory is not None:
        model_kwargs["max_memory"] = resolved_max_memory
    if offload_folder is not None:
        model_kwargs["offload_folder"] = offload_folder
    if hasattr(adapter.cfg, "attn_implementation") and adapter.cfg.attn_implementation is not None:
        model_kwargs["attn_implementation"] = adapter.cfg.attn_implementation
    else:
        # Eager is required for output_attentions hooks.
        model_kwargs["attn_implementation"] = "eager"
    adapter.prepare_loading(model_name, model_kwargs)
    # Meta device_map targets crash at boot when loading weights
    # (NotImplementedError in HF tie_weights, KeyError in Accelerate offload hooks).
    # Only accepted with load_weights=False (config inspection; map not applied).
    if load_weights and isinstance(resolved_device_map, dict):
        _meta_targets = [
            k
            for k, v in resolved_device_map.items()
            if isinstance(v, str) and v.strip().lower() == "meta"
        ]
        if _meta_targets:
            raise ValueError(
                f"device_map contains meta target(s): {_meta_targets}. "
                "Meta device_map values crash at boot when loading weights. "
                "Set load_weights=False for config inspection only "
                "(the map is not applied; parameters load on CPU via from_config)."
            )
    no_weights_device: str | torch.device | None = None
    if hf_model is not None:
        # The attention implementation is chosen at runtime, so switching it in place is safe
        # on a pre-loaded model. Without it, transformers' default sdpa returns
        # attn_weights=None and hook_pattern / hook_attn_scores silently never fire. An
        # explicit adapter or user choice wins, matching the load path above.
        if getattr(adapter.cfg, "attn_implementation", None) is None:
            force_eager_attention(hf_model)
        # Only an explicit dtype casts; the default means "as loaded". The helpers skip
        # quantized models, whose dtype is the quantizer's to choose. Parameters and
        # buffers are cast before the move, so the device receives the narrower dtype and a
        # float64 buffer, which MPS cannot hold, is never sent there.
        if requested_dtype is not None:
            maybe_cast_floating_params(hf_model, requested_dtype)
            maybe_cast_floating_buffers(hf_model, requested_dtype)
        # An explicit device moves the model unless a device_map or quantizer owns its
        # placement, where a conflicting request is an error rather than a recorded lie.
        if device is not None:
            adapter.cfg.device = place_on_device(hf_model, device)
    elif not load_weights:
        from_config_kwargs = {}
        if trust_remote_code:
            from_config_kwargs["trust_remote_code"] = True
        # adapter.prepare_loading may have replaced model_kwargs["config"] (e.g. Qwen3.5
        # text-only extraction); honor that here so the no-weights path uses the
        # same config the load-weights path would.
        prepared_config = model_kwargs.get("config", hf_config)
        # Build in the requested dtype, as from_pretrained does on the weights path, so
        # buffers created at init (e.g. XGLM's sinusoidal table) follow it too
        init_kwargs = {"dtype": dtype, "attn_implementation": model_kwargs["attn_implementation"]}
        with contextlib.redirect_stdout(None):
            if isinstance(model_class, type) and issubclass(model_class, PreTrainedModel):
                # A concrete class has no from_config; _from_config is what the Auto one calls.
                hf_model = model_class._from_config(prepared_config, **init_kwargs)
            else:
                hf_model = model_class.from_config(
                    prepared_config, **init_kwargs, **from_config_kwargs
                )
        # Match the weights path: from_pretrained returns an eval-mode model, from_config doesn't
        hf_model.eval()
        maybe_cast_floating_params(hf_model, dtype)
        # Moved once the bridge is built: splitting fused QKV at boot reads the weight values,
        # which a meta-device model doesn't have. The model is built on torch's default
        # device, which need not be the CPU. device_map stays unapplied.
        if resolved_device_map is None and device is not None:
            built_on = first_parameter_device(hf_model) or torch.get_default_device()
            if built_on != torch.device(device):
                no_weights_device = device
    else:
        # Only Auto classes resolve remote code, so only they accept code_revision;
        # a concrete PreTrainedModel subclass rejects it with a TypeError. The pin
        # already did its work in AutoConfig and prepare_loading above.
        if isinstance(model_class, type) and issubclass(model_class, PreTrainedModel):
            model_kwargs.pop("code_revision", None)
        try:
            hf_model = model_class.from_pretrained(model_name, **model_kwargs)
        except RuntimeError as e:
            # HF refuses to load when positional-weight shapes don't match. If the user
            # requested an n_ctx that conflicts with the saved weights (common for
            # learned-pos-embed models like GPT-2), re-raise with a clearer message.
            if n_ctx is not None and "ignore_mismatched_sizes" in str(e):
                raise RuntimeError(
                    f"Failed to load {model_name} with n_ctx={n_ctx}: the pretrained "
                    f"weights' positional-embedding shape does not match the requested "
                    f"context length. This affects models with learned positional "
                    f"embeddings (e.g. GPT-2, OPT). Options: (1) use the model's "
                    f"default n_ctx, (2) pass load_weights=False if you only need "
                    f"config inspection, or (3) choose a rotary-embedding model "
                    f"(e.g. Llama, Mistral) which supports n_ctx changes without "
                    f"weight mismatch."
                ) from e
            raise
        # Skip explicit .to(device) when accelerate has placed weights via device_map.
        if resolved_device_map is None and device is not None:
            hf_model = hf_model.to(device)
        # Cast params to dtype; preserve float32 buffers (e.g. RotaryEmbedding.inv_freq).
        # Use module-level alignment so Accelerate can temporarily materialize offloaded
        # parameters before we touch them.
        # Skip dtype normalization entirely when the model has an active quantizer.
        # from_pretrained settled the load dtype above, and on a quantized checkpoint
        # that is the quantizer's effective dtype rather than necessarily the requested
        # one (HfQuantizer.update_dtype lets AWQ, fbgemm-FP8 and FP-Quant override it;
        # AWQ keys off CUDA/XPU being available at all, not off placement).
        # Re-casting would overwrite those choices along with quantizer-owned storage,
        # whose width is the quantizer's to choose (FP8 *or* float32 scales).
        maybe_cast_floating_params(hf_model, dtype)
    # transformers installs its output-capturing hooks on the first forward that records
    # outputs, under a threading.Lock that torch.compile can't trace. Booting by name sets
    # output_attentions, so that first forward would break the compiled graph; installing
    # the hooks up front avoids it. They do nothing unless outputs are being recorded.
    maybe_install_capturing_hooks(hf_model)
    # Derive cfg.device / cfg.n_devices from hf_device_map when present. Covers fresh loads
    # with a resolved device_map AND pre-loaded models with caller-dispatched device_map="auto".
    hf_device_map_post = getattr(hf_model, "hf_device_map", None)
    if hf_device_map_post:
        # All-CPU placement, and disk offload, are supported (GeneralizedComponent.__call__
        # wraps forward in Accelerate's align_module_device, so wrapped components reading
        # raw params directly still see materialized data). meta remains rejected here: it
        # has no real data to materialize even under offload/dispatch, unlike disk/cpu.
        offload_values = {str(v).lower() for v in hf_device_map_post.values() if isinstance(v, str)}
        unsupported = offload_values & {"meta"}
        if unsupported:
            raise ValueError(
                f"hf_device_map contains unsupported offload targets: {sorted(unsupported)}. "
                "TransformerBridge currently supports CPU and disk device_map targets."
            )
        if is_mixed_offload_gpu(hf_device_map_post.values()):
            raise ValueError(f"Realized hf_device_map is unsupported: {MIXED_OFFLOAD_GPU_ERROR}")
        if (
            "cpu" in offload_values
            and device_map is None
            and n_devices is not None
            and n_devices > 1
        ):
            raise ValueError(
                "hf_device_map contains CPU targets. n_devices is GPU-only; pass device_map "
                "explicitly for CPU placement."
            )
        misplaced = find_misplaced_modules(hf_model)
        if misplaced:
            details = "; ".join(
                f"{name!r} mapped to {mapped} but loaded on {actual}"
                for name, mapped, actual in misplaced
            )
            raise ValueError(
                f"device_map entries were not honored: {details}. This usually means the "
                "map splits tied parameters (e.g. GPT-2's wte/lm_head share one tensor) "
                "across devices — accelerate places a tied parameter once, leaving a module "
                "executing on a device its weights aren't on, which crashes mid-forward. "
                "Map tied modules to the same device."
            )
    embedding_device = find_embedding_device(hf_model)
    if embedding_device is not None:
        adapter.cfg.device = str(embedding_device)
        adapter.cfg.n_devices = count_unique_devices(hf_model)
    elif adapter.cfg.device is None:
        # Nothing placed the model here (a pre-loaded one without device=, or a no-weights
        # build whose device_map is not applied): read its placement back.
        adapter.cfg.device = report_device(hf_model, None)
    # cfg.dtype reports what the parameters are, not what was asked for: a quantizer may
    # override the request.
    actual_dtype = model_floating_dtype(hf_model)
    if actual_dtype is not None:
        if requested_dtype is not None and actual_dtype != requested_dtype:
            logging.warning(
                "dtype=%s was requested but the model's parameters are %s after load; "
                "cfg.dtype reports %s.",
                requested_dtype,
                actual_dtype,
                actual_dtype,
            )
        adapter.cfg.dtype = actual_dtype
    # Verify the n_ctx override actually took effect on the loaded model. If HF's config class
    # silently dropped or normalized the value, warn so the user isn't misled.
    if n_ctx is not None and _n_ctx_field is not None and hf_model is not None:
        _actual = getattr(hf_model.config, _n_ctx_field, None)
        if _actual != n_ctx:
            logging.warning(
                "n_ctx=%d was requested but hf_model.config.%s=%s after load. "
                "The override may not have taken effect; the model may not "
                "accept sequences longer than %s.",
                n_ctx,
                _n_ctx_field,
                _actual,
                _actual,
            )
    adapter.prepare_model(hf_model)
    if tokenizer is not None:
        tokenizer = configure_tokenizer(tokenizer, adapter.cfg)
    elif not skip_tokenizer_for_modality(adapter.cfg):
        token_arg = get_hf_token()
        use_fast = getattr(adapter.cfg, "use_fast", True)
        # Some adapters override tokenizer source (e.g. OpenELM has no tokenizer of its own).
        tokenizer_source = model_name
        if hasattr(adapter.cfg, "tokenizer_name") and adapter.cfg.tokenizer_name is not None:
            tokenizer_source = adapter.cfg.tokenizer_name
        # Encoder-decoder models like T5 don't have a BOS token and raise on add_bos_token=True.
        try:
            base_tokenizer = autotokenizer_with_special_token_compat(
                tokenizer_source,
                auto_tokenizer=AutoTokenizer,
                add_bos_token=True,
                use_fast=use_fast,
                token=token_arg,
                trust_remote_code=trust_remote_code,
                revision=revision,
            )
        except ValueError:
            base_tokenizer = AutoTokenizer.from_pretrained(
                tokenizer_source,
                use_fast=use_fast,
                token=token_arg,
                trust_remote_code=trust_remote_code,
                revision=revision,
            )
        tokenizer = configure_tokenizer(base_tokenizer, adapter.cfg)
    from transformer_lens.model_bridge.sources.transformers_driver import (
        TransformersDriver,
    )

    driver = TransformersDriver(hf_model, adapter, tokenizer)
    bridge = TransformerBridge(hf_model, adapter, tokenizer, driver=driver)
    # The config was loaded with output_attentions on, before the bridge could say if it needs them.
    asked_for_attentions = preloaded or (hf_config_overrides or {}).get("output_attentions")
    if not asked_for_attentions and not needs_hf_attentions(hf_model):
        hf_model.config.output_attentions = False
    if no_weights_device is not None:
        bridge.to(no_weights_device, print_details=False)
    load_modality_processor(bridge, adapter.cfg, model_name, trust_remote_code, _hf_token)
    # Mirror the legacy loader: record which training checkpoint this is, so
    # checkpoint sweeps (e.g. induction-head formation) can read it back.
    if checkpoint_index is not None or checkpoint_value is not None:
        from transformer_lens.tools.model_registry.checkpoints import (
            get_checkpoint_labels,
        )

        labels, _label_kind = get_checkpoint_labels(model_name)
        if checkpoint_value is not None:
            resolved_value = checkpoint_value
        else:
            assert checkpoint_index is not None  # narrowed by the enclosing if
            resolved_value = labels[checkpoint_index]
        bridge.cfg.checkpoint_value = resolved_value  # type: ignore[attr-defined]
        bridge.cfg.checkpoint_index = labels.index(resolved_value)  # type: ignore[attr-defined]
    return bridge
