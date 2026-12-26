"""Loader-agnostic helpers for building a TransformerBridge around a pre-loaded model."""
from __future__ import annotations

import copy
import logging
from typing import Any, Callable, Optional

import torch
from torch import nn

from transformer_lens.config import TransformerBridgeConfig

# Module import (not a name import): architecture_adapter_factory imports model_bridge,
# which imports this module, so its names may not be defined yet at this point.
from transformer_lens.factories import architecture_adapter_factory
from transformer_lens.model_bridge.architecture_adapter import ArchitectureAdapter
from transformer_lens.model_bridge.bridge import TransformerBridge
from transformer_lens.model_bridge.sources._hf_format import (
    get_effective_text_config,
    map_default_transformer_lens_config,
    setup_tokenizer,
)
from transformer_lens.utilities.heterogeneous_config import (
    het_safe_view,
    per_layer_attr_names,
    safe_config_get,
)
from transformer_lens.utilities.multi_gpu import (
    maybe_cast_floating_buffers,
    maybe_cast_floating_params,
    model_floating_dtype,
    place_on_device,
    report_device,
)

# Architecture-agnostic; do not extend per-architecture.
_HF_PASSTHROUGH_ATTRS = [
    # OPT
    "is_gated_act",
    # LongT5
    "encoder_attention_type",
    "word_embed_proj_dim",
    "do_layer_norm_before",
    # BART
    "encoder_layers",
    "decoder_layers",
    "encoder_attention_heads",
    "decoder_attention_heads",
    "encoder_ffn_dim",
    "decoder_ffn_dim",
    # Marian
    "scale_embedding",
    # HuBERT / Wav2Vec2 (pre-LN or post-LN)
    "do_stable_layer_norm",
    # Granite
    "position_embedding_type",
    "logits_scaling",
    "residual_multiplier",
    "embedding_multiplier",
    # Falcon
    "parallel_attn",
    "multi_query",
    "new_decoder_architecture",
    "alibi",
    "num_ln_in_parallel_attn",
    # GPTNeoX
    "use_parallel_residual",
    # Mamba (SSM config)
    "state_size",
    "conv_kernel",
    "expand",
    "time_step_rank",
    "intermediate_size",
    # Mamba-2 (additional SSM config)
    "n_groups",
    "chunk_size",
    # Falcon-H1 (parallel attn + Mamba-2 hybrid SSM config)
    "mamba_d_ssm",
    "mamba_n_heads",
    "mamba_d_head",
    "mamba_d_state",
    "mamba_n_groups",
    "mamba_d_conv",
    "mamba_chunk_size",
    "lm_head_multiplier",
    "attention_out_multiplier",
    "ssm_out_multiplier",
    "mlp_multipliers",
    # Multimodal
    "vision_config",
    # DINOv2 (FFN width and SwiGLU variant)
    "mlp_ratio",
    "use_swiglu_ffn",
    # Cohere
    "logit_scale",
    "rope_parameters",
    # HRM-Text
    "H_cycles",
    "L_cycles",
    "L_bp_cycles",
    "embedding_scale",
    "prefix_lm",
    "num_layers_per_stack",
    "sliding_window_pattern",
    "_sliding_window_pattern",
    # LFM2 (dense FFN width auto-adjust)
    "block_auto_adjust_ff_dim",
    "block_ffn_dim_multiplier",
    "block_multiple_of",
    # LFM3 (optional sandwich norms / per-head attention gate)
    "use_sandwich_norm",
    "use_attention_gate",
    # Local-attention window (AGENTS.md "Config-attr propagation")
    "sliding_window",
    # Hybrid/MoE architectures
    "layer_types",
    "moe_intermediate_size",
    "shared_expert_intermediate_size",
    "norm_eps",
    "attention_bias",
    "lm_head_bias",
    "router_jitter_noise",
    "input_jitter_noise",
    "eos_token_id",
    # LLaDA remote-code model contract and tokenizer metadata
    "block_type",
    "block_group_size",
    "rope",
    "rope_full_precision",
    "attention_layer_norm",
    "include_bias",
    "include_qkv_bias",
    "scale_logits",
    "input_emb_norm",
    "layer_norm_type",
    "embedding_size",
    "mask_token_id",
    "pad_token_id",
    "bos_token_id",
    # BD3LM
    "model_length",
    "block_size",
    "cond_dim",
    "adaln",
    "cross_attn",
    # Zamba2 (Mamba-2 + shared-attention hybrid)
    "mamba_expand",
    "mamba_ngroups",
    "num_mem_blocks",
    "layers_block_type",
    "use_shared_attention_adapter",
    # Jamba (attention + Mamba-1 hybrid; MoE schedule knobs)
    "mamba_dt_rank",
    "attn_layer_period",
    "attn_layer_offset",
    "expert_layer_period",
    "expert_layer_offset",
    # Ouro (LoopLM)
    "total_ut_steps",
    "early_exit_threshold",
    # DeepSeek V4 (mHC + compressed attention)
    "compress_rates",
    "compress_rope_theta",
    "hc_mult",
    "hc_sinkhorn_iters",
    "hc_eps",
    "mlp_layer_types",
    "swiglu_limit",
    "o_groups",
    "o_lora_rank",
    "index_n_heads",
    "index_head_dim",
    "index_topk",
    "q_lora_rank",
    # Raven / Huginn (depth-recurrent)
    "mean_recurrence",
    "mean_backprop_depth",
    "n_layers_in_prelude",
    "n_layers_in_recurrent_block",
    "n_layers_in_coda",
    "injection_type",
    "qk_bias",
    # Muse Glimmer
    "output_multiplier",
    # MiniCPM (muP scaling)
    "scale_emb",
    "scale_depth",
    "dim_model_base",
    # RWKV-7 (attention-free recurrent, generalized delta-rule time-mixing).
    # head_dim is intentionally omitted: it is a read-only alias of d_head on
    # TransformerBridgeConfig, so a passthrough setattr would raise.
    "num_heads",
    "value_dim",
    "decay_low_rank_dim",
    "gate_low_rank_dim",
    "a_low_rank_dim",
    "v_low_rank_dim",
    "norm_first",
    "norm_bias",
    "fuse_norm",
    "attn_mode",
    "hidden_act",
]


def build_bridge_config_from_hf(
    hf_config: Any,
    architecture: str,
    model_name: str,
    dtype: torch.dtype,
) -> TransformerBridgeConfig:
    """Translate an HF config into a :class:`TransformerBridgeConfig`."""
    tl_config = map_default_transformer_lens_config(hf_config)
    config_dict = dict(tl_config.__dict__)
    # HF's attribute_map can remap num_experts to an architecture-specific field
    # (num_local_experts, moe_num_experts, n_routed_experts); restore the TL name.
    if "num_experts" not in config_dict and getattr(tl_config, "num_experts", None) is not None:
        config_dict["num_experts"] = tl_config.num_experts
    bridge_config = TransformerBridgeConfig.from_dict(config_dict)
    bridge_config.architecture = architecture
    bridge_config.model_name = model_name
    bridge_config.dtype = dtype

    effective_config = get_effective_text_config(hf_config)
    # Per-layer-registered attrs would raise on global access (transformers>=5.15).
    _het_attrs = per_layer_attr_names(effective_config) | per_layer_attr_names(hf_config)
    for attr in _HF_PASSTHROUGH_ATTRS:
        if attr in _het_attrs:
            continue
        val = getattr(effective_config, attr, None)
        if val is None and effective_config is not hf_config:
            val = getattr(hf_config, attr, None)
        if val is not None:
            setattr(bridge_config, attr, val)

    # Gemma2: HF softcap field names differ from TL's. Read through the het
    # view: a per-layer-registered field raises (not AttributeError) on raw
    # getattr, so the default would not save us.
    effective_config = het_safe_view(effective_config)
    final_logit_softcapping = getattr(effective_config, "final_logit_softcapping", None)
    if final_logit_softcapping is not None:
        bridge_config.output_logits_soft_cap = float(final_logit_softcapping)
    logits_soft_cap = getattr(effective_config, "logits_soft_cap", None)
    if logits_soft_cap is not None:
        bridge_config.output_logits_soft_cap = float(logits_soft_cap)
    attn_logit_softcapping = getattr(effective_config, "attn_logit_softcapping", None)
    if attn_logit_softcapping is not None:
        bridge_config.attn_scores_soft_cap = float(attn_logit_softcapping)

    # Nested encoder sub-configs (T5Gemma family): n_heads/n_key_value_heads are
    # decoder-effective, so expose encoder head counts for per-side conversions.
    # T5Gemma2 nests them one level deeper (encoder.text_config).
    encoder_subconfig = safe_config_get(hf_config, "encoder")
    if encoder_subconfig is not None:
        encoder_subconfig = het_safe_view(encoder_subconfig)
    if encoder_subconfig is not None and not hasattr(encoder_subconfig, "num_attention_heads"):
        encoder_subconfig = safe_config_get(encoder_subconfig, "text_config")
        if encoder_subconfig is not None:
            encoder_subconfig = het_safe_view(encoder_subconfig)
    if encoder_subconfig is not None:
        enc_heads = getattr(encoder_subconfig, "num_attention_heads", None)
        if enc_heads is not None:
            bridge_config.encoder_attention_heads = enc_heads
        enc_kv = getattr(encoder_subconfig, "num_key_value_heads", None)
        if enc_kv is not None:
            bridge_config.encoder_key_value_heads = enc_kv

    return bridge_config


def detect_tokenizer_bos_eos(tokenizer: Any) -> tuple[bool, bool]:
    """Detect whether the tokenizer prepends BOS and/or appends EOS."""
    # Non-empty test string — "" is unreliable with token aliasing.
    encoded_test = tokenizer.encode("a")
    # CLS counts: BERT-style tokenizers prepend [CLS], which the legacy stack
    # treats as the BOS-like token; comparing only against bos_token_id (a
    # fallback string on such tokenizers) concludes False and desyncs the stacks.
    leading_special_ids = {
        token_id
        for token_id in (tokenizer.bos_token_id, getattr(tokenizer, "cls_token_id", None))
        if token_id is not None
    }
    prepends_bos = len(encoded_test) > 1 and encoded_test[0] in leading_special_ids
    appends_eos = (
        len(encoded_test) > 1
        and tokenizer.eos_token_id is not None
        and encoded_test[-1] == tokenizer.eos_token_id
    )
    return prepends_bos, appends_eos


def skip_tokenizer_for_modality(cfg: Any) -> bool:
    """True when a source must not auto-load a text tokenizer: audio/vision models use
    feature extractors or image processors, not text tokenizers (their repos ship none).
    Audio seq2seq models (Whisper) are the exception: their decoder emits text tokens."""
    if getattr(cfg, "is_audio_seq2seq", False):
        return False
    return bool(getattr(cfg, "is_audio_model", False) or getattr(cfg, "is_visual_model", False))


def configure_tokenizer(tokenizer: Any, cfg: Any) -> Any:
    """Shared boot step: normalize the tokenizer and record its BOS/EOS behavior on cfg.

    Every source must run this — skipping it leaves the dataclass default
    ``tokenizer_prepends_bos=True``, which position-shifts every activation on
    non-BOS-prepending tokenizers (Qwen family)."""
    tokenizer = setup_tokenizer(
        tokenizer, default_padding_side=getattr(cfg, "default_padding_side", None)
    )
    cfg.tokenizer_prepends_bos, cfg.tokenizer_appends_eos = detect_tokenizer_bos_eos(tokenizer)
    return tokenizer


def build_bridge_from_module(
    model: nn.Module,
    architecture: str,
    *,
    hf_config: Optional[Any] = None,
    tl_config: Optional[TransformerBridgeConfig] = None,
    tokenizer: Optional[Any] = None,
    dtype: Optional[torch.dtype] = None,
    device: Optional[Any] = None,
    model_name: str = "external",
    post_adapter_hook: Optional[Callable[[ArchitectureAdapter], None]] = None,
) -> TransformerBridge:
    """Build a :class:`TransformerBridge` around a pre-loaded model.

    The bridge moves the supplied model only when ``device`` is given and casts it only
    when ``dtype`` is given, but it does modify it in place: bridge components replace
    its submodules, and ``adapter.prepare_model`` may switch it to eager attention or
    patch forwards and buffers.

    Args:
        model: Any ``nn.Module`` whose submodule tree matches the adapter's
            expected dot-paths for ``architecture``.
        architecture: Architecture identifier registered in the
            ``ArchitectureAdapterFactory`` (e.g. ``"LlamaForCausalLM"``,
            ``"TransformerLensNative"``).
        hf_config: Optional HF-style config; translated via
            :func:`build_bridge_config_from_hf`. Mutually exclusive with ``tl_config``.
        tl_config: Optional pre-built :class:`TransformerBridgeConfig`; bypasses
            HF translation. Mutually exclusive with ``hf_config``.
        tokenizer: Optional tokenizer. If supplied, passes through
            ``setup_tokenizer`` and detects BOS/EOS behavior.
        dtype: Applied to the model's floating parameters, and to its floating buffers
            as a fresh load in that dtype would give them, when given (quantized
            models excepted); ``None`` keeps the model's dtypes. Either way
            ``cfg.dtype`` reports the parameters' actual dtype.
        device: Applied to the model when given, unless a device_map or quantizer
            owns its placement (then the request must match it); ``None`` leaves the
            model where it is. Either way ``cfg.device`` reports where the
            parameters are.
        model_name: Recorded on ``cfg.model_name``.
        post_adapter_hook: Optional callback invoked after adapter selection and
            before :meth:`adapter.prepare_model`. Source-specific overlays mutate
            ``component_mapping`` here.

    Returns:
        A :class:`TransformerBridge` wrapping the supplied model.
    """
    if hf_config is None and tl_config is None:
        raise ValueError(
            "build_bridge_from_module requires exactly one of hf_config or "
            "tl_config — the bridge needs config fields (d_model, n_heads, "
            "n_layers, ...) that can't be inferred from the model alone."
        )
    if hf_config is not None and tl_config is not None:
        raise ValueError(
            "build_bridge_from_module got both hf_config and tl_config; supply "
            "exactly one. hf_config triggers HF→bridge translation; tl_config "
            "bypasses it."
        )

    # An explicit dtype is applied through the helper that leaves quantized models alone;
    # cfg.dtype then reports what the parameters are, so it cannot lie about a bf16 model
    # or about a request the helper declined.
    if dtype is not None:
        maybe_cast_floating_params(model, dtype)
        maybe_cast_floating_buffers(model, dtype)
    actual_dtype = model_floating_dtype(model)
    if actual_dtype is None:
        actual_dtype = dtype if dtype is not None else torch.float32
    elif dtype is not None and actual_dtype != dtype:
        logging.warning(
            "dtype=%s was requested but the model's parameters are %s; cfg.dtype reports %s.",
            dtype,
            actual_dtype,
            actual_dtype,
        )
    dtype = actual_dtype

    if tl_config is not None:
        # Defensive copy so adapter-init mutations (normalization_type, device,
        # ...) don't leak between bridges built from the same config.
        bridge_config = copy.deepcopy(tl_config)
        bridge_config.architecture = architecture
        # Explicit kwarg wins over whatever tl_config carries; default only fills a gap.
        if model_name != "external" or not getattr(bridge_config, "model_name", None):
            bridge_config.model_name = model_name
        bridge_config.dtype = dtype
        # HuBERT / Wav2Vec2 adapters pick pre-LN or post-LN from this field as they are built.
        if not hasattr(bridge_config, "do_stable_layer_norm"):
            stable = getattr(getattr(model, "config", None), "do_stable_layer_norm", None)
            if stable is not None:
                setattr(bridge_config, "do_stable_layer_norm", stable)
    else:
        bridge_config = build_bridge_config_from_hf(hf_config, architecture, model_name, dtype)

    adapter = architecture_adapter_factory.ArchitectureAdapterFactory.select_architecture_adapter(
        bridge_config
    )

    if post_adapter_hook is not None:
        post_adapter_hook(adapter)

    # An explicit device moves the model unless a device_map or quantizer owns its
    # placement; cfg.device then reports where the parameters are, not what was asked.
    adapter.cfg.device = (
        place_on_device(model, device) if device is not None else report_device(model, None)
    )

    adapter.prepare_model(model)

    if tokenizer is not None:
        tokenizer = configure_tokenizer(tokenizer, adapter.cfg)

    from transformer_lens.model_bridge.sources.transformers_driver import (
        TransformersDriver,
    )

    driver = TransformersDriver(model, adapter, tokenizer)
    return TransformerBridge(model, adapter, tokenizer, driver=driver)
