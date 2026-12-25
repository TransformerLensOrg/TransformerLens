"""Attention bridge component.

This module contains the bridge component for attention layers.
"""
import inspect
import logging
import warnings
from typing import Any, Dict, Optional, Tuple

import einops
import torch
from torch.nn.modules import module as module_hooks
from transformers.pytorch_utils import Conv1D

logger = logging.getLogger(__name__)

from transformer_lens.conversion_utils.conversion_steps.attention_auto_conversion import (
    AttentionAutoConversion,
)
from transformer_lens.conversion_utils.conversion_steps.base_tensor_conversion import (
    BaseTensorConversion,
)
from transformer_lens.hook_points import HookPoint
from transformer_lens.model_bridge.generalized_components.base import (
    GeneralizedComponent,
)
from transformer_lens.utilities.hf_utils import get_rotary_pct_from_config
from transformer_lens.utilities.quantization import require_readable_weight


class PerLayerGeometryError(ValueError):
    """A weight accessor refused a head split on per-layer attention geometry.

    Dedicated type so callers with a raw-weight fallback (the centering
    benchmark) catch exactly this and nothing else — a generic ValueError
    catch would silently mask unrelated accessor regressions.
    """


class AttentionBridge(GeneralizedComponent):
    """Bridge component for attention layers.

    This component handles the conversion between Hugging Face attention layers
    and TransformerLens attention components.
    """

    hook_aliases = {
        "hook_q": "q.hook_out",
        "hook_k": "k.hook_out",
        "hook_v": "v.hook_out",
        "hook_z": "o.hook_in",
    }

    # Override to False on variants without a pre-LN fork (e.g. MLA); skips
    # the split-qkv HookPoints and the BlockBridge pre-ln1 capture.
    supports_split_qkv_fork: bool = True
    # Reconstructed variants can opt in independently of Q/K/V input forks.
    supports_attn_result: bool = False
    # A [batch, 1, 1, kv] 4D mask is normally a complete caller mask (HF applies
    # it as given); set True where the wrapped HF module passes padding only and
    # leaves causality to the attention module (GPT-1).
    broadcast_mask_is_padding_only: bool = False
    # True where forward computes attention itself, so pattern/score hook edits take effect.
    # The default treats the bridge as delegating, which errs toward refusing to patch them.
    computes_attention_itself: bool = False
    # True where forward rotates Q/K itself and fires hook_rot_q / hook_rot_k. A bridge that
    # delegates to HF's attention cannot, and a HookPoint no forward reaches ignores its hooks.
    fires_rotary_hooks: bool = False
    # Whether forward fires hook_hidden_states; it is registered only where it does.
    fires_hidden_states_hook: bool = False
    property_aliases = {
        "W_Q": "q.weight",
        "W_K": "k.weight",
        "W_V": "v.weight",
        "W_O": "o.weight",
        "b_Q": "q.bias",
        "b_K": "k.bias",
        "b_V": "v.bias",
        "b_O": "o.bias",
    }

    def __init__(
        self,
        name: Optional[str],
        config: Any,
        submodules: Optional[Dict[str, GeneralizedComponent]] = None,
        conversion_rule: Optional[BaseTensorConversion] = None,
        pattern_conversion_rule: Optional[BaseTensorConversion] = None,
        maintain_native_attention: bool = False,
        requires_position_embeddings: bool = False,
        requires_attention_mask: bool = False,
        attention_mask_4d: bool = False,
        requires_relative_position_bias: bool = False,
        reconstructs_attn_scores: bool = False,
        is_cross_attention: bool = False,
        is_causal: bool = True,
        optional: bool = False,
        fused_qkv: bool = False,
    ):
        """Initialize the attention bridge.

        Args:
            name: The name of this component, or None when projections live on the parent
            config: Model configuration (required for auto-conversion detection)
            submodules: Dictionary of submodules to register (e.g., q_proj, k_proj, etc.)
            conversion_rule: Optional conversion rule. If None, AttentionAutoConversion will be used
            pattern_conversion_rule: Optional conversion rule for attention patterns. If None,
                                   uses AttentionPatternConversion to ensure [n_heads, pos, pos] shape
            maintain_native_attention: If True, preserve the original HF attention implementation
                                      without wrapping. Use for models with custom attention
                                      (e.g., attention sinks, specialized RoPE). Defaults to False.
            requires_position_embeddings: If True, this attention requires position_embeddings argument
                                        (e.g., Gemma-3 with dual RoPE). Defaults to False.
            requires_attention_mask: If True, this attention requires attention_mask argument
                                    (e.g., GPTNeoX/Pythia). Defaults to False.
            attention_mask_4d: If True, generate 4D attention_mask [batch, 1, tgt_len, src_len]
                             instead of 2D [batch, seq_len]. Required for OPT. Defaults to False.
            requires_relative_position_bias: T5/mT5-style relative attention; supplies a
                zero ``position_bias`` so HF's forward skips its ``cache_position[-1]`` fallback.
            reconstructs_attn_scores: Fire hook_attn_scores on scores computed from the Q and K
                projections. Set it only where HF's eager attention softmaxes
                ``(q * scaling) @ k^T`` plus masks (OPT, XGLM, GPT-Neo). Elsewhere a bridge
                that runs HF's attention fires the hook on the weights HF returns.
            is_cross_attention: Encoder-decoder cross-attention; supplies ``key_value_states``.
            is_causal: If True, apply a causal (lower-triangular) mask when reconstructing
                attention. Set False for bidirectional encoders (e.g. T5Gemma's encoder).
        """
        if conversion_rule is None:
            conversion_rule = AttentionAutoConversion(config)
        super().__init__(
            name,
            config=config,
            submodules=submodules or {},
            conversion_rule=conversion_rule,
            optional=optional,
        )
        if fused_qkv:
            # A combined QKV projection has no q/k/v submodules for the class
            # aliases to resolve against; leaving them in place produces dead
            # aliases and resolution-audit noise (raven Wqkv, OpenELM qkv_proj).
            self.hook_aliases = {
                key: value
                for key, value in type(self).hook_aliases.items()
                if key not in {"hook_q", "hook_k", "hook_v"}
            }
        self.hook_attn_scores = HookPoint()
        self.hook_pattern = HookPoint()
        if self.fires_hidden_states_hook:
            self.hook_hidden_states = HookPoint()
            self.hook_hidden_states.hook_conversion = conversion_rule
        # Per-head attention output, pre-sum across heads.
        # Shape [batch, pos, n_heads, d_model] when fired. Gated at fire time
        # by cfg.use_attn_result; the HookPoint exists unconditionally so
        # run_with_cache key lookups never miss.
        self.hook_result = HookPoint()
        # Pre-ln1 fork hooks ([B, S, H, D]) gated by use_split_qkv_input /
        # use_attn_in; fall back to post-ln1 if BlockBridge can't wire ln1. See #1317.
        if self.supports_split_qkv_fork:
            self.hook_attn_in = HookPoint()
            self.hook_q_input = HookPoint()
            self.hook_k_input = HookPoint()
            self.hook_v_input = HookPoint()
        self._captured_pre_ln_residual: Optional[torch.Tensor] = None
        self._ln1_module: Optional[torch.nn.Module] = None
        if (
            self.fires_rotary_hooks
            and hasattr(config, "positional_embedding_type")
            and config.positional_embedding_type == "rotary"
        ):
            self.hook_rot_k = HookPoint()
            self.hook_rot_q = HookPoint()
        if pattern_conversion_rule is not None:
            self.hook_pattern.hook_conversion = pattern_conversion_rule
        self._hf_forward_wrapped = False
        self.maintain_native_attention = maintain_native_attention
        self.requires_position_embeddings = requires_position_embeddings
        self.requires_attention_mask = requires_attention_mask
        self.attention_mask_4d = attention_mask_4d
        self.requires_relative_position_bias = requires_relative_position_bias
        self.reconstructs_attn_scores = reconstructs_attn_scores
        self.is_cross_attention = is_cross_attention
        self.is_causal = is_causal
        self._layer_idx: Optional[int] = None

    def set_original_component(self, original_component: torch.nn.Module) -> None:
        """Set original component and capture layer index for KV caching."""
        super().set_original_component(original_component)
        layer_idx_raw = getattr(original_component, "layer_idx", None)
        if layer_idx_raw is not None:
            self._layer_idx = int(layer_idx_raw)

    def _apply_ln1_per_head(self, x: torch.Tensor) -> torch.Tensor:
        """Apply ln1 to [B, S, H, D] with H folded into the batch. Identity if ln1 unwired.

        Routes through the raw HF norm to avoid refiring ln1's internal hooks
        per-head — deliberate divergence from legacy's *Pre sub-hook firing.
        """
        if self._ln1_module is None:
            return x
        b, s, h, d = x.shape
        return self._ln1_module(x.reshape(b * s * h, d)).reshape(b, s, h, d)

    def _fork_and_norm_per_head(
        self, source: torch.Tensor, hook: HookPoint, n_heads: int
    ) -> torch.Tensor:
        """Repeat residual to [B, S, H, D], fire ``hook``, re-LN iff source is pre-LN."""
        forked = einops.repeat(source, "b s d -> b s h d", h=n_heads).contiguous()
        forked = hook(forked)
        if self._captured_pre_ln_residual is not None:
            forked = self._apply_ln1_per_head(forked)
        return forked

    def _fork_source(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """The residual the Q/K/V fork copies: the block's pre-ln1 capture when wired."""
        # #1317: fork pre-LN when available so hook patches match legacy.
        captured = self._captured_pre_ln_residual
        if captured is None:
            return hidden_states
        hooked = bool(self.hook_in._forward_pre_hooks) or any(
            not getattr(callback, "_is_caching_hook", False)
            for callback in self.hook_in._forward_hooks.values()
        )
        if hooked:
            split = bool(getattr(self.config, "use_split_qkv_input", False))
            flag = "use_split_qkv_input" if split else "use_attn_in"
            fork_hooks = (
                ("hook_q_input", "hook_k_input", "hook_v_input") if split else ("hook_attn_in",)
            )
            fork_names = [getattr(self, hook).name or hook for hook in fork_hooks]
            warnings.warn(
                f"A hook on {self.hook_in.name or 'attn.hook_in'} has no effect on the output "
                f"while {flag} is on: Q/K/V are forked from the block's residual before ln1, "
                f"so edits at attn.hook_in are bypassed. Hook {' / '.join(fork_names)} instead.",
                UserWarning,
                stacklevel=2,
            )
        return captured

    def setup_hook_compatibility(self) -> None:
        """Setup hook compatibility transformations to match HookedTransformer behavior.

        This sets up hook conversions that ensure Bridge hooks have the same shapes
        as HookedTransformer hooks. This includes reshaping Q/K/V/Z hooks from
        [batch, seq, d_model] to [batch, seq, n_heads, d_head] format.

        This is called during Bridge.__init__ and should always be run.
        Note: This method is idempotent - can be called multiple times safely.
        """
        if self._hf_forward_wrapped:
            return
        if hasattr(self.config, "n_heads"):
            self._setup_qkv_hook_reshaping()
        self._hf_forward_wrapped = True

    def get_random_inputs(
        self,
        batch_size: int = 2,
        seq_len: int = 8,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Dict[str, Any]:
        """Get random inputs for testing this attention component.

        Generates appropriate inputs based on the attention's requirements
        (position_embeddings, attention_mask, etc.).

        Args:
            batch_size: Batch size for the test inputs
            seq_len: Sequence length for the test inputs
            device: Device to create tensors on (defaults to CPU)
            dtype: Dtype for generated tensors (defaults to float32)

        Returns:
            Dictionary of keyword arguments to pass to forward()
        """
        if device is None:
            device = torch.device("cpu")
        if dtype is None:
            dtype = torch.float32
        d_model = self.config.d_model if self.config and hasattr(self.config, "d_model") else 768
        inputs: Dict[str, Any] = {
            "hidden_states": torch.randn(batch_size, seq_len, d_model, device=device, dtype=dtype)
        }
        if self.requires_position_embeddings:
            if self.config:
                if hasattr(self.config, "d_head"):
                    d_head = self.config.d_head
                elif hasattr(self.config, "head_dim"):
                    d_head = self.config.head_dim
                else:
                    d_head = 64
            else:
                d_head = 64
            rotary_pct = get_rotary_pct_from_config(self.config)
            rotary_ndims = int(rotary_pct * d_head)
            cos = torch.ones(1, seq_len, rotary_ndims, device=device, dtype=dtype)
            sin = torch.zeros(1, seq_len, rotary_ndims, device=device, dtype=dtype)
            inputs["position_embeddings"] = (cos, sin)
        # For models with internal rotary embeddings (e.g., GPT-J), the HF attention
        # forward expects position_ids to index into embed_positions. Models using
        # requires_position_embeddings get (cos, sin) tuples instead.
        if (
            self.config
            and hasattr(self.config, "positional_embedding_type")
            and self.config.positional_embedding_type == "rotary"
            and not self.requires_position_embeddings
        ):
            inputs["position_ids"] = (
                torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
            )
        if self.requires_attention_mask:
            if self.attention_mask_4d:
                # Generate 4D attention mask [batch, 1, tgt_len, src_len] for models like OPT
                inputs["attention_mask"] = torch.ones(
                    batch_size, 1, seq_len, seq_len, device=device
                )
            else:
                # Generate 2D attention mask [batch, seq_len] for most models
                inputs["attention_mask"] = torch.ones(batch_size, seq_len, device=device)
        if self.requires_relative_position_bias:
            # Zero bias short-circuits HF's None-cache_position fallback in T5Attention.
            n_heads = self.config.n_heads if self.config and hasattr(self.config, "n_heads") else 1
            inputs["position_bias"] = torch.zeros(
                1, n_heads, seq_len, seq_len, device=device, dtype=dtype
            )
        if self.is_cross_attention:
            inputs["key_value_states"] = torch.randn(
                batch_size, seq_len, d_model, device=device, dtype=dtype
            )
        return inputs

    def _setup_qkv_hook_reshaping(self) -> None:
        """Setup hook reshaping for Q/K/V/Z to match HookedTransformer shapes.

        Reshapes hooks from [batch, seq, d_model] to [batch, seq, n_heads, d_head] format.
        For models with Grouped Query Attention (GQA), K and V use n_kv_heads instead of n_heads.

        Sets up conversions for:
        - q.hook_out (aliased as hook_q)
        - k.hook_out (aliased as hook_k) - uses n_kv_heads if GQA
        - v.hook_out (aliased as hook_v) - uses n_kv_heads if GQA
        - o.hook_in (aliased as hook_z)
        """

        class ReshapeForAttentionHeads(BaseTensorConversion):
            """Reshape tensors to split attention heads for Q/K/V/Z compatibility."""

            # Marks the [batch, pos, head, d_head] layout so consumers (e.g. run_with_cache's
            # pos_slice) know the position axis is two from the end, not one.
            splits_attention_heads = True

            def __init__(self, n_heads: int, d_head: int):
                super().__init__()
                self.n_heads = n_heads
                self.d_head = d_head

            def handle_conversion(self, input_value, *full_context):
                """Convert from [batch, seq, d_model] to [batch, seq, n_heads, d_head]."""
                if len(input_value.shape) == 3:
                    b, s, d = input_value.shape
                    if d == self.n_heads * self.d_head:
                        return input_value.view(b, s, self.n_heads, self.d_head)
                return input_value

            def revert(self, input_value, *full_context):
                """Revert from [batch, seq, n_heads, d_head] to [batch, seq, d_model]."""
                if len(input_value.shape) == 4:
                    b, s, n_h, d_h = input_value.shape
                    if n_h == self.n_heads and d_h == self.d_head:
                        # reshape (not view) — callers may pass non-contiguous tensors
                        return input_value.reshape(b, s, n_h * d_h)
                return input_value

        if self.config is None:
            raise RuntimeError(f"Config not set for {self.name}")

        # Get n_heads (try n_heads first, then n_head)
        if hasattr(self.config, "n_heads"):
            n_heads = self.config.n_heads
        elif hasattr(self.config, "n_head"):
            n_heads = self.config.n_head
        else:
            # Can't setup reshaping without knowing number of heads
            return

        # Get d_head (try d_head first, then compute from d_model or n_embd)
        if hasattr(self.config, "d_head"):
            d_head = self.config.d_head
        elif hasattr(self.config, "d_model"):
            d_head = self.config.d_model // n_heads
        elif hasattr(self.config, "n_embd"):
            d_head = self.config.n_embd // n_heads
        else:
            # Can't setup reshaping without knowing head dimension
            return
        n_kv_heads = n_heads
        if hasattr(self.config, "n_key_value_heads") and self.config.n_key_value_heads is not None:
            n_kv_heads = self.config.n_key_value_heads

        # Per-layer d_head makes width division ambiguous (gemma4: 2048 = 8x256
        # = 4x512), so dividing by the majority scalar mis-factorizes silently.
        layer_d_head: Optional[int] = d_head
        per_layer_hd = getattr(self.config, "per_layer_head_dim", None)
        if per_layer_hd:
            entry: Any = None
            if self._layer_idx is not None and self._layer_idx < len(per_layer_hd):
                entry = per_layer_hd[self._layer_idx]
            if not (isinstance(entry, int) and entry > 0):
                entry = getattr(self.original_component, "head_dim", None)
            layer_d_head = entry if isinstance(entry, int) and entry > 0 else None

        def conversion_dims(
            proj: Any, cfg_heads: int, width_attr: str = "out_features"
        ) -> Tuple[int, int]:
            """(n_heads, d_head) from the BOUND module width, not the cfg scalars.

            OpenELM/laguna vary head counts per layer; cfg-only dims no-op there,
            flipping hook shapes mid-model. MLA excluded — its o-width is v_head_dim.
            """
            if getattr(self, "_v_head_dim", None):
                return cfg_heads, d_head
            component = getattr(proj, "original_component", None)
            width = getattr(component, width_attr, None)
            if width and layer_d_head and width % layer_d_head == 0:
                return width // layer_d_head, layer_d_head
            return cfg_heads, layer_d_head or d_head

        if hasattr(self, "q") and self.q is not None and hasattr(self.q, "hook_out"):
            q_reshape = ReshapeForAttentionHeads(*conversion_dims(self.q, n_heads))
            self.q.hook_out.hook_conversion = q_reshape
        if hasattr(self, "k") and self.k is not None and hasattr(self.k, "hook_out"):
            k_reshape = ReshapeForAttentionHeads(*conversion_dims(self.k, n_kv_heads))
            self.k.hook_out.hook_conversion = k_reshape
            # Subclasses that de-alias hook_k onto their own HookPoint (K-scaling
            # architectures) need the same conversion, whichever order runs first.
            if "hook_k" not in self.hook_aliases and isinstance(
                getattr(self, "hook_k", None), HookPoint
            ):
                self.hook_k.hook_conversion = k_reshape
        if hasattr(self, "v") and self.v is not None and hasattr(self.v, "hook_out"):
            v_reshape = ReshapeForAttentionHeads(*conversion_dims(self.v, n_kv_heads))
            self.v.hook_out.hook_conversion = v_reshape
        if hasattr(self, "o") and self.o is not None and hasattr(self.o, "hook_in"):
            z_reshape = ReshapeForAttentionHeads(
                *conversion_dims(self.o, n_heads, width_attr="in_features")
            )
            self.o.hook_in.hook_conversion = z_reshape

        class TransposeRotaryHeads(BaseTensorConversion):
            """Transpose rotary hook tensors from HF format to HookedTransformer format."""

            def handle_conversion(self, input_value, *full_context):
                """Convert from [batch, n_heads, seq, d_head] to [batch, seq, n_heads, d_head]."""
                if len(input_value.shape) == 4:
                    return input_value.transpose(1, 2)
                return input_value

            def revert(self, input_value, *full_context):
                """Revert from [batch, seq, n_heads, d_head] to [batch, n_heads, seq, d_head]."""
                if len(input_value.shape) == 4:
                    return input_value.transpose(1, 2)
                return input_value

        if hasattr(self, "hook_rot_q"):
            self.hook_rot_q.hook_conversion = TransposeRotaryHeads()
        if hasattr(self, "hook_rot_k"):
            self.hook_rot_k.hook_conversion = TransposeRotaryHeads()

    @staticmethod
    def _kv_cache_from_kwargs(kwargs: dict[str, Any]) -> Any:
        """Return the KV cache passed to this attention call, or None."""
        # transformers >= 5.24 passes the cache to attention modules as `cache`.
        past_key_values = kwargs.get("cache", None)
        if past_key_values is None:
            past_key_values = kwargs.get("past_key_values", None)
        if past_key_values is None:
            # GPT-NeoX/GPT-J/Bloom/Falcon/MPT/CodeGen/GPTBigCode still name the
            # cache `layer_past`; missing it leaves the cache empty, so every
            # decode step attends to itself alone and generation ignores the prompt.
            past_key_values = kwargs.get("layer_past", None)
        return past_key_values

    def _update_kv_cache(
        self, k: torch.Tensor, v: torch.Tensor, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update KV cache if provided, returning the (possibly extended) K and V.

        Call this after K/V projections and any positional embeddings (e.g. RoPE)
        have been applied, but before computing attention scores. If no cache is
        present in kwargs, K and V are returned unchanged.
        """
        past_key_values = self._kv_cache_from_kwargs(kwargs)
        if past_key_values is None:
            return k, v
        layer_idx = getattr(self, "_layer_idx", None)
        if layer_idx is None:
            logger.warning(
                "%s: past_key_values provided but _layer_idx is None "
                "(HF component missing layer_idx attribute). KV cache update "
                "skipped — cached generation will ignore earlier tokens.",
                self.name,
            )
            return k, v
        # Some architectures (e.g. HRM-Text's recurrent stacks) pass a cycle_offset
        # so each stack invocation writes to a unique cache slot. Non-participating
        # models simply leave it unset.
        cycle_offset = kwargs.get("cycle_offset", 0)
        k, v = past_key_values.update(k, v, layer_idx + cycle_offset)
        return k, v

    def _reshape_qkv_to_heads(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        num_heads: int,
        num_kv_heads: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int]:
        """Reshape Q/K/V from [batch, seq, hidden] or [batch, seq, heads, head_dim]
        to [batch, heads, seq, head_dim]. Returns (q, k, v, batch_size, seq_len, head_dim).

        Args:
            num_kv_heads: If provided and differs from num_heads (GQA), K/V use
                this head count for the 3D reshape path.
        """
        if num_kv_heads is None:
            num_kv_heads = num_heads
        if q.ndim == 3:
            batch_size, seq_len, q_hidden = q.shape
            head_dim: int = q_hidden // num_heads
            q = q.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
            k = k.view(batch_size, seq_len, num_kv_heads, head_dim).transpose(1, 2)
            v = v.view(batch_size, seq_len, num_kv_heads, head_dim).transpose(1, 2)
        elif q.ndim == 4:
            batch_size, seq_len = q.shape[0], q.shape[1]
            head_dim = q.shape[-1]
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
        else:
            raise ValueError(f"Unexpected Q tensor shape: {q.shape}. Expected 3D or 4D.")
        return q, k, v, batch_size, seq_len, head_dim

    def _apply_rotary_hooks(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fire hook_rot_q / hook_rot_k on Q and K right after RoPE, [batch, heads, seq, head_dim].

        For reconstructed attention that applies RoPE itself; the hooks exist only on
        rotary configs.
        """
        if hasattr(self, "hook_rot_q"):
            q = self.hook_rot_q(q)
        if hasattr(self, "hook_rot_k"):
            k = self.hook_rot_k(k)
        return q, k

    def _apply_attn_dropout(self, attn_weights: torch.Tensor) -> torch.Tensor:
        """Apply attention dropout from the original HF component if present."""
        if self.original_component is not None:
            dropout_fn = getattr(self.original_component, "attn_dropout", None)
            if dropout_fn is None:
                dropout_fn = getattr(self.original_component, "attention_dropout", None)
            if dropout_fn is not None and callable(dropout_fn):
                attn_weights = dropout_fn(attn_weights)
        return attn_weights

    def _apply_output_projection(self, attn_output: torch.Tensor) -> torch.Tensor:
        """Apply the output projection (self.o) if present."""
        if hasattr(self, "o") and self.o is not None:
            attn_output = self.o(attn_output)
        return attn_output

    def _softmax_dropout_pattern(
        self,
        attn_scores: torch.Tensor,
        target_dtype: torch.dtype | None = None,
        upcast_to_fp32: bool = False,
    ) -> torch.Tensor:
        """Apply softmax, dropout, and hook_pattern to attention scores.

        Args:
            attn_scores: Raw attention scores [batch, heads, q_seq, kv_seq].
            target_dtype: If set, cast weights to this dtype after softmax.
            upcast_to_fp32: If True, compute softmax in float32 for numerical
                stability, then cast to target_dtype.
        """
        if upcast_to_fp32:
            attn_weights = self._masked_softmax(attn_scores, dtype=torch.float32)
            if target_dtype is not None:
                attn_weights = attn_weights.to(target_dtype)
        else:
            attn_weights = self._masked_softmax(attn_scores)
            if target_dtype is not None:
                attn_weights = attn_weights.to(target_dtype)
        attn_weights = self._scrub_compatibility_pattern_nans(attn_weights)
        attn_weights = self._apply_attn_dropout(attn_weights)
        attn_weights = self.hook_pattern(attn_weights)
        return attn_weights

    def _masked_softmax(
        self, attn_scores: torch.Tensor, dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        """Softmax over keys that zeroes fully masked rows in compatibility mode.

        Compatibility mode masks with -inf, so a query with no visible key (e.g.
        the leading pads of a left-padded row) softmaxes to NaN. Zeroing that NaN
        afterwards only fixes the forward: softmax's backward still multiplies by
        the NaN output and leaks it into Q/K and the residual stream.
        """
        if not self.compatibility_mode:
            return torch.nn.functional.softmax(attn_scores, dim=-1, dtype=dtype)
        fully_masked = torch.isneginf(attn_scores).all(dim=-1, keepdim=True)
        pattern = torch.nn.functional.softmax(
            attn_scores.masked_fill(fully_masked, 0.0), dim=-1, dtype=dtype
        )
        return pattern.masked_fill(fully_masked, 0.0)

    def _scrub_compatibility_pattern_nans(self, pattern: torch.Tensor) -> torch.Tensor:
        """Match HookedTransformer's NaN scrub of the attention pattern."""
        if self.compatibility_mode:
            pattern = torch.where(torch.isnan(pattern), torch.zeros_like(pattern), pattern)
        return pattern

    def _normalize_compatibility_mask_sentinel(self, attention_mask: torch.Tensor) -> torch.Tensor:
        """Normalize additive mask sentinels before dtype conversion or addition."""
        if self.compatibility_mode and attention_mask.is_floating_point():
            attention_mask = attention_mask.masked_fill(
                attention_mask <= torch.finfo(attention_mask.dtype).min, -torch.inf
            )
        return attention_mask

    def _reshape_attn_output(
        self,
        attn_output: torch.Tensor,
        batch_size: int,
        seq_len: int,
        num_heads: int,
        head_dim: int,
    ) -> torch.Tensor:
        """Reshape attention output from [batch, heads, seq, dim] to [batch, seq, hidden]."""
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, num_heads * head_dim)
        return attn_output

    def _apply_reconstruct_attention_mask(
        self,
        attn_scores: torch.Tensor,
        attention_mask: torch.Tensor | None,
        seq_len: int,
        q_seq_len: int | None = None,
    ) -> torch.Tensor:
        """Apply causal and optional attention masking to reconstructed scores.

        4D masks are treated as authoritative, matching HF, which applies a 4D
        mask as given. Lower-rank masks carry no causal structure, so the local
        causal mask is applied before adding them. On subclasses that set
        ``broadcast_mask_is_padding_only``, a 4D mask broadcast over the query
        rows ([batch, 1, 1, kv_seq_len]) is padding only and gets the local
        causal mask too.

        Args:
            attn_scores: Attention scores [batch, heads, q_seq_len, kv_seq_len].
            attention_mask: Optional mask from the caller.
            seq_len: The KV sequence length (total positions including cache).
            q_seq_len: The query sequence length. When using KV cache this is
                shorter than seq_len. Defaults to seq_len when not provided.
        """
        if q_seq_len is None:
            q_seq_len = seq_len
        min_dtype = torch.finfo(attn_scores.dtype).min
        mask_value = -torch.inf if self.compatibility_mode else min_dtype
        use_direct_hf_mask = (
            attention_mask is not None
            and attention_mask.ndim >= 4
            and not (self.broadcast_mask_is_padding_only and attention_mask.shape[-2] == 1)
        )
        # Bidirectional attention (encoders) and cross-attention have no causal
        # structure, so only synthesize the triangular mask for causal self-attention.
        apply_causal = self.is_causal and not self.is_cross_attention
        if not use_direct_hf_mask and apply_causal:
            # Rectangular causal mask: query i attends to KV 0..(offset+i)
            # where offset = kv_seq_len - q_seq_len (cached positions).
            causal_mask = torch.ones(
                q_seq_len, seq_len, device=attn_scores.device, dtype=torch.bool
            )
            causal_mask = torch.tril(causal_mask, diagonal=seq_len - q_seq_len)
            attn_scores = attn_scores.masked_fill(~causal_mask, mask_value)

        if attention_mask is not None:
            if attention_mask.shape[-1] != seq_len:
                attention_mask = attention_mask[..., :seq_len]
            if attention_mask.ndim >= 3 and attention_mask.shape[-2] != q_seq_len:
                # Extra query rows mean a full-sequence mask on a cached decode step,
                # where the live queries are the LAST rows; taking the first hands
                # every step position 0 (Baichuan-13B fuses ALiBi slopes in here).
                attention_mask = attention_mask[..., -q_seq_len:, :]

            if attention_mask.dtype == torch.bool:
                attention_mask = torch.where(
                    attention_mask,
                    torch.zeros((), dtype=attn_scores.dtype, device=attn_scores.device),
                    torch.full((), mask_value, dtype=attn_scores.dtype, device=attn_scores.device),
                )
            else:
                attention_mask = self._normalize_compatibility_mask_sentinel(attention_mask)
                attention_mask = attention_mask.to(dtype=attn_scores.dtype)
            attn_scores = attn_scores + attention_mask

        return attn_scores

    def _get_n_heads(self, use_kv: bool = False) -> int:
        """Resolve the number of attention heads from config.

        Args:
            use_kv: If True, return n_key_value_heads (for GQA) when available.
        """
        assert self.config is not None, "config required to resolve n_heads"
        if use_kv:
            if hasattr(self.config, "n_key_value_heads") and self.config.n_key_value_heads:
                return self.config.n_key_value_heads
        if hasattr(self.config, "n_heads"):
            return self.config.n_heads
        return self.config.n_head

    def _weight_layout_in_out(self, proj: Any) -> Optional[bool]:
        """Whether ``proj``'s wrapped module stores its weight as [in, out].

        Conv1D (GPT-2 style) stores [in_features, out_features]; nn.Linear stores
        [out_features, in_features]. Returns None when the wrapped module is
        neither, so callers can fall back to a shape heuristic.
        """
        component = getattr(proj, "original_component", None)
        if isinstance(component, Conv1D):
            return True
        if isinstance(component, torch.nn.Linear):
            return False
        return None

    def _reshape_weight_to_3d(
        self,
        weight: torch.Tensor,
        n_heads: int,
        pattern: str = "qkv",
        in_out_layout: Optional[bool] = None,
    ) -> torch.Tensor:
        """Reshape a 2D weight to 3D by splitting heads.

        Args:
            weight: 2D weight tensor
            n_heads: Number of heads to split into
            pattern: "qkv" for [n_heads, d_model, d_head], "o" for [n_heads, d_head, d_model]
            in_out_layout: True if the weight is stored [in, out] (Conv1D), False
                for [out, in] (nn.Linear). None falls back to a shape heuristic,
                which cannot distinguish the two when the weight is square.
        """
        if pattern == "o":
            if in_out_layout is None:
                # Heuristic: assumes [in, out] whenever the head split fits dim 0.
                in_out_layout = weight.shape[0] == n_heads * (
                    weight.shape[1] // n_heads
                    if weight.shape[1] % n_heads == 0
                    else weight.shape[0] // n_heads
                )
            mat = weight if in_out_layout else weight.T
            self._check_head_split_width(mat, n_heads)
            return einops.rearrange(
                mat, "(n_heads d_head) d_model -> n_heads d_head d_model", n_heads=n_heads
            )
        # QKV pattern
        if in_out_layout is None:
            in_out_layout = weight.shape[0] % n_heads != 0
        mat = weight.T if in_out_layout else weight
        self._check_head_split_width(mat, n_heads)
        return einops.rearrange(
            mat, "(n_heads d_head) d_model -> n_heads d_model d_head", n_heads=n_heads
        )

    def _check_head_split_width(self, mat: torch.Tensor, n_heads: int) -> None:
        """Refuse a head split whose width disagrees with the model's geometry.

        einops only needs divisibility, so per-layer geometry (gemma4 KV-shared
        layers) would factorize into wrong-shaped heads silently. MLA's
        bind-time ``_v_head_dim`` is a legitimate second width (o_proj).
        """
        d_head = getattr(self.config, "d_head", None)
        if not d_head:
            return
        allowed_dims = {d_head}
        v_head_dim = getattr(self, "_v_head_dim", None)
        if v_head_dim:
            allowed_dims.add(v_head_dim)
        if mat.shape[0] % n_heads == 0 and mat.shape[0] // n_heads in allowed_dims:
            return
        raise PerLayerGeometryError(
            f"Cannot split {tuple(mat.shape)} weight on '{self.name}' into "
            f"{n_heads} heads of d_head in {sorted(allowed_dims)}: this "
            "layer's attention geometry differs from the config-level scalars "
            "(per-layer num_key_value_heads/head_dim, e.g. gemma4 KV-shared "
            "or K==V layers). Read the wrapped module's weight directly for "
            "this layer instead."
        )

    def _project_per_head_qkv(
        self,
        linear_bridge: "GeneralizedComponent",
        input_4d: torch.Tensor,
        n_heads: int,
        d_head: int,
    ) -> torch.Tensor:
        """Per-head Q/K/V projection over a 4D residual fork.

        Plain nn.Linear applied to [batch, pos, H, d_model] broadcasts the
        same weight across heads' copies — which for the split-qkv fork means
        head h's copy sees every head's W rows, not just head h's. This routes
        head h's copy through head h's W slice only via a per-head einsum.

        Fires `linear_bridge.hook_out` on the flat 3D tensor so the hook sees
        the same shape as the default path and downstream code receives a
        consistent 4D `[B, S, H, d_head]` regardless of whether the user's
        hook modified the tensor (which would otherwise trigger the
        `hook_conversion.revert` 4D→3D flatten).
        """
        component = linear_bridge.original_component
        assert component is not None, "LinearBridge.original_component not set"
        weight = require_readable_weight(
            component.weight,
            operation="project per head (use_split_qkv_input / use_attn_in)",
            owner=component,
        )
        bias = component.bias
        # Match Conv1D [in, out] (GPT-2 style) vs nn.Linear [out, in] weight layout.
        if isinstance(component, Conv1D):
            w3d = einops.rearrange(
                weight,
                "d_model (n_heads d_head) -> n_heads d_model d_head",
                n_heads=n_heads,
                d_head=d_head,
            )
        else:
            w3d = einops.rearrange(
                weight,
                "(n_heads d_head) d_model -> n_heads d_model d_head",
                n_heads=n_heads,
                d_head=d_head,
            )
        # Use fused baddbmm/bmm so bias addition stays inside the GEMM accumulator,
        # matching F.linear bit-for-bit in bfloat16/float16 instead of double-rounding.
        b, s, _, d_model = input_4d.shape
        x_bmm = input_4d.permute(2, 0, 1, 3).reshape(n_heads, b * s, d_model)
        w_bmm = w3d.to(dtype=x_bmm.dtype) if w3d.dtype != x_bmm.dtype else w3d
        if isinstance(bias, torch.Tensor):
            b_bmm = (
                bias.to(dtype=x_bmm.dtype)
                .reshape(n_heads, 1, d_head)
                .expand(n_heads, b * s, d_head)
            )
            out = (
                torch.baddbmm(b_bmm, x_bmm, w_bmm)
                .reshape(n_heads, b, s, d_head)
                .permute(1, 2, 0, 3)
            )
        else:
            out = torch.bmm(x_bmm, w_bmm).reshape(n_heads, b, s, d_head).permute(1, 2, 0, 3)
        # Flatten to 3D for hook_out (matches default-path shape); the
        # hook_conversion reshapes to 4D for the user's fwd_hook, then reverts
        # to 3D if the hook returned a modified tensor. Return 4D always.
        out_flat = out.reshape(b, s, n_heads * d_head)
        out_flat = linear_bridge.hook_out(out_flat)
        return out_flat.reshape(b, s, n_heads, d_head)

    def _compute_per_head_result(
        self,
        z_4d: torch.Tensor,
        n_heads: int,
        d_head: int,
    ) -> torch.Tensor:
        """Per-head attention output pre-sum across heads.

        Computes (z[..., h, :] @ W_O_per_head[h]) for each head h, fires
        hook_result on the resulting [batch, pos, n_heads, d_model], then sums
        across heads and adds b_O. Distributive over weight folding
        (`sum_h z_h @ W_O_h + b_O == z_flat @ W_O.T + b_O`), so compat-mode and
        raw-weight paths produce identical logits.
        """
        o = self.o.original_component
        assert o is not None, "LinearBridge.original_component not set"
        weight = require_readable_weight(
            o.weight,
            operation="compute per-head attention result",
            owner=o,
        )
        bias = getattr(o, "bias", None)
        # HF Conv1D (GPT-2, GPT-J, CodeGen) stores weight as [in, out]; nn.Linear
        # stores [out, in]. When W_O is square (d_model == n_heads*d_head, which
        # is the common case), shape alone is ambiguous — dispatch on module
        # type instead.
        if isinstance(o, Conv1D):
            w_per_head = einops.rearrange(
                weight,
                "(n_heads d_head) d_model -> n_heads d_head d_model",
                n_heads=n_heads,
                d_head=d_head,
            )
        else:
            w_per_head = einops.rearrange(
                weight,
                "d_model (n_heads d_head) -> n_heads d_head d_model",
                n_heads=n_heads,
                d_head=d_head,
            )
        scale = getattr(self, "_result_contribution_scale", 1.0)
        low_precision = z_4d.dtype in (torch.float16, torch.bfloat16) and weight.dtype in (
            torch.float16,
            torch.bfloat16,
        )
        if not low_precision:
            per_head = torch.einsum("bshd,hdm->bshm", z_4d, w_per_head)
            if scale == 1.0:
                # Keep callable hook replacements on the original unscaled path.
                per_head = self.hook_result(per_head)
            else:
                per_head = self._hook_scaled_output(per_head, self.hook_result, scale)
            summed = per_head.sum(dim=-2)
            if isinstance(bias, torch.Tensor):
                summed = summed + bias
            # attn.o never runs on this path; fire its output hook so aliases of it still fire.
            return self.o.hook_out(summed)

        # Accumulate per-head matmul, head sum, and bias in fp32 to match F.linear's
        # single rounding while exposing hook_result in the model's half-precision dtype.
        per_head_fp32 = torch.einsum("bshd,hdm->bshm", z_4d.float(), w_per_head.float())
        per_head_low = per_head_fp32.to(z_4d.dtype)
        has_any_hook = bool(
            self.hook_result.has_hooks(dir="both")
            or self.hook_result._forward_hooks
            or self.hook_result._forward_pre_hooks
            or self.hook_result._backward_hooks
            or self.hook_result._backward_pre_hooks
            or module_hooks._global_forward_hooks
            or module_hooks._global_forward_pre_hooks
        )
        if not has_any_hook:
            _ = (
                self.hook_result(per_head_low)
                if scale == 1.0
                else self._hook_scaled_output(per_head_low, self.hook_result, scale)
            )
            effective_fp32 = per_head_fp32
        else:
            # Snapshot before invoking hooks so in-place edits are detected and honored,
            # while untouched elements retain fp32 precision via straight-through selection.
            before = per_head_low.detach().clone()
            hooked = (
                self.hook_result(per_head_low)
                if scale == 1.0
                else self._hook_scaled_output(per_head_low, self.hook_result, scale)
            )
            hooked_fp32 = hooked.float()
            if hooked.shape == before.shape and hooked.device == before.device:
                unchanged = hooked.detach() == before
                if scale not in (0.0, 1.0):
                    unchanged = unchanged | (hooked.detach() == ((before * scale) / scale))
                target_fp32 = torch.where(unchanged, per_head_fp32, hooked_fp32)
            else:
                target_fp32 = hooked_fp32
            effective_fp32 = hooked_fp32 + (target_fp32 - hooked_fp32).detach()
        summed_fp32 = effective_fp32.sum(dim=-2)
        if isinstance(bias, torch.Tensor):
            summed_fp32 = summed_fp32 + bias.float()
        summed = summed_fp32.to(z_4d.dtype)
        # attn.o never runs on this path; fire its output hook so aliases of it still fire.
        return self.o.hook_out(summed)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Simplified forward pass - minimal wrapping around original component.

        This does minimal wrapping: hook_in → delegate to HF → hook_out.
        This ensures we match HuggingFace's exact output without complex intermediate processing.

        Args:
            *args: Input arguments to pass to the original component
            **kwargs: Input keyword arguments to pass to the original component

        Returns:
            The output from the original component, with only input/output hooks applied
        """
        if self.original_component is None:
            raise RuntimeError(
                f"Original component not set for {self.name}. Call set_original_component() first."
            )
        if "query_input" in kwargs:
            hooked = self.hook_in(kwargs["query_input"])
            kwargs["query_input"] = hooked
        elif "hidden_states" in kwargs:
            hooked = self.hook_in(kwargs["hidden_states"])
            kwargs["hidden_states"] = hooked
        elif len(args) > 0 and isinstance(args[0], torch.Tensor):
            hooked = self.hook_in(args[0])
            args = (hooked,) + args[1:]
        # Modules exposing the pattern seam (NativeAttention) run the pattern
        # through hook_pattern INSIDE the computation, so hook edits re-weight
        # the output; post-hoc firing below cannot (see _fire_post_hoc_hook).
        pattern_hooked_inside = self._pattern_hooked_inside()
        if pattern_hooked_inside:
            kwargs["pattern_fn"] = self.hook_pattern
        scores_hooked_inside = bool(getattr(self.original_component, "accepts_scores_fn", False))
        if scores_hooked_inside:
            kwargs["scores_fn"] = self.hook_attn_scores
        # Relative-position-bias modules (T5 family) return position_bias, not
        # attention weights, in output[1]: force the real weights into the
        # output and capture Q/K to reconstruct the pre-softmax scores.
        reroute_position_bias = self.requires_relative_position_bias
        caller_output_attentions = bool(kwargs.get("output_attentions", False))
        # This costs a matmul per layer, so only do it for someone who is looking. Reading
        # fwd_hooks makes torch.compile recompile for a hook added later, see HookPoint.forward.
        scores_hook = self.hook_attn_scores
        reconstruct_scores = self.reconstructs_attn_scores and bool(
            scores_hook.fwd_hooks
            or scores_hook._forward_hooks
            or scores_hook._forward_pre_hooks
            or module_hooks._global_forward_hooks
            or module_hooks._global_forward_pre_hooks
        )
        qk_capture: Dict[str, torch.Tensor] = {}
        capture_qk = reroute_position_bias or reconstruct_scores
        qk_projs = [self._modules.get(k) for k in ("q", "k")] if capture_qk else []
        if reroute_position_bias:
            kwargs["output_attentions"] = True
        # The projections record their outputs here (no per-call hook registration, which breaks torch.compile).
        for key, proj in zip(("q", "k"), qk_projs):
            if proj is not None:
                object.__setattr__(proj, "_capture_output_into", (qk_capture, key))
        # try/finally so the captured tensor (and its autograd graph) is
        # released even if original_component raises.
        try:
            output = self.original_component(*args, **kwargs)
        finally:
            self._captured_pre_ln_residual = None
            for proj in qk_projs:
                if proj is not None:
                    object.__setattr__(proj, "_capture_output_into", None)
        if isinstance(output, tuple) and len(output) >= 2:
            # output[0] is attention output
            # output[1] may be attention weights (pattern) or position_bias (T5)
            # Additional elements may include position_bias, attention weights, etc.
            attn_output = self.hook_out(output[0])
            if reroute_position_bias:
                output = (attn_output,) + self._fire_position_bias_module_hooks(
                    output[1:], qk_capture, caller_output_attentions
                )
            else:
                second_element = output[1]
                # Fire hook_pattern if the second element is attention weights (4D tensor)
                if isinstance(second_element, torch.Tensor) and second_element.dim() == 4:
                    # This looks like attention weights [batch, heads, seq, seq]
                    if not pattern_hooked_inside:
                        second_element = self._fire_post_hoc_hook(
                            self.hook_pattern, second_element, "hook_pattern"
                        )
                    if self.reconstructs_attn_scores:
                        scores = (
                            self._reconstruct_attn_scores(qk_capture, output[1].shape, kwargs)
                            if reconstruct_scores
                            else None
                        )
                        if scores is not None:
                            self._fire_post_hoc_hook(scores_hook, scores, "hook_attn_scores")
                    elif not scores_hooked_inside:
                        # HF returns post-softmax weights and keeps the scores to itself.
                        self._fire_post_hoc_hook(scores_hook, second_element, "hook_attn_scores")
                output = (attn_output, second_element) + output[2:]
        elif isinstance(output, tuple) and len(output) == 1:
            output = (self.hook_out(output[0]),)
        else:
            output = self.hook_out(output)
        return output

    def _reconstruct_attn_scores(
        self, qk_capture: Dict[str, torch.Tensor], weights_shape: torch.Size, kwargs: Dict[str, Any]
    ) -> Optional[torch.Tensor]:
        """Reconstruct the tensor HF softmaxed: ``(q * scaling) @ k^T`` plus masks.

        None when the full K is out of reach (a quantized cache keeps no plain keys), since
        firing nothing beats firing a tensor that is not the scores.
        """
        q, k = qk_capture.get("q"), qk_capture.get("k")
        if q is None or k is None:
            return None
        batch, n_heads, q_len, kv_len = weights_shape
        q = q.view(batch, q_len, n_heads, -1).transpose(1, 2)
        k = k.view(batch, -1, n_heads, q.shape[-1]).transpose(1, 2)
        if k.shape[-2] != kv_len:
            # A decode step projects only the new tokens; HF has just added them to the cache.
            cache = self._kv_cache_from_kwargs(kwargs)
            if cache is None:
                return None
            layer_idx = self._layer_idx
            if layer_idx is None:
                layer_idx = getattr(self.original_component, "layer_id")  # GPT-Neo
            k = cache.layers[layer_idx].keys
            if k.dim() != 4 or k.shape[-2] != kv_len:
                return None
            k = k.to(q.device)  # an offloaded cache has moved it already
        # GPT-Neo masks with its own buffer, which holds each layer's local window, in float32.
        window = getattr(self.original_component, "bias", None)
        if window is not None:
            q, k = q.float(), k.float()
        scores = torch.matmul(
            q * getattr(self.original_component, "scaling", 1.0), k.transpose(-1, -2)
        )
        masked = -torch.inf if self.compatibility_mode else torch.finfo(scores.dtype).min
        if window is not None:
            visible = window[:, :, kv_len - q_len : kv_len, :kv_len]
            scores = scores.masked_fill(~visible, masked)
        attention_mask = kwargs.get("attention_mask")
        if attention_mask is not None:
            scores = scores + self._normalize_compatibility_mask_sentinel(attention_mask)
        return scores

    def _fire_position_bias_module_hooks(
        self,
        rest: Tuple[Any, ...],
        qk_capture: Dict[str, torch.Tensor],
        caller_output_attentions: bool,
    ) -> Tuple[Any, ...]:
        """Fire pattern/scores hooks for a module whose output[1] is position_bias.

        ``rest`` is the wrapped module's output after the attention output:
        (position_bias, attn_weights?) with the weights present because forward
        forced ``output_attentions``. The forced element is stripped again
        unless the caller asked for it, so upstream tuple indexing (the HF
        stack reads fixed positions) stays intact. The bias itself gets no
        hooks: it is a broadcast [1, heads, q, k] additive term, not a pattern.
        """
        position_bias = rest[0]
        weights = rest[1] if len(rest) >= 2 else None
        if not (isinstance(weights, torch.Tensor) and weights.dim() == 4):
            return rest
        scores = self._reconstruct_bias_scores(qk_capture, position_bias, weights)
        if scores is not None:
            self._fire_post_hoc_hook(self.hook_attn_scores, scores, "hook_attn_scores")
        weights = self._fire_post_hoc_hook(self.hook_pattern, weights, "hook_pattern")
        if caller_output_attentions or not self._output_attentions_is_optional():
            return (position_bias, weights) + rest[2:]
        return (position_bias,) + rest[2:]

    def _output_attentions_is_optional(self) -> bool:
        """Whether the wrapped module only returns weights when asked to.

        Transformers >= 5.15 T5 attention always returns three values, which callers unpack.
        """
        if self.original_component is None:
            return True
        try:
            params = inspect.signature(self.original_component.forward).parameters
        except (TypeError, ValueError):
            return True
        return "output_attentions" in params

    def _reconstruct_bias_scores(
        self,
        qk_capture: Dict[str, torch.Tensor],
        position_bias: Any,
        attn_weights: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Rebuild pre-softmax scores as q @ k^T + position_bias.

        T5-family attention applies no 1/sqrt(d) scaling, and the returned bias
        already folds in the attention mask, so this reproduces the exact tensor
        HF softmaxed. Returns None when Q or K was not captured this forward
        (e.g. cross-attention K served from an encoder-decoder cache) or the
        captured shapes disagree with the weights (e.g. cached decode steps).
        """
        q = qk_capture.get("q")
        k = qk_capture.get("k")
        if q is None or k is None or q.dim() != 3 or k.dim() != 3:
            return None
        batch, n_heads, q_len, k_len = attn_weights.shape
        if (
            q.shape[0] != batch
            or q.shape[1] != q_len
            or k.shape[0] != batch
            or k.shape[1] != k_len
            or q.shape[2] != k.shape[2]
            or q.shape[2] % n_heads != 0
        ):
            return None
        q4 = q.view(batch, q_len, n_heads, -1).transpose(1, 2)
        k4 = k.view(batch, k_len, n_heads, -1).transpose(1, 2)
        scores = torch.matmul(q4, k4.transpose(3, 2))
        if isinstance(position_bias, torch.Tensor):
            scores = scores + position_bias
        return scores

    def _pattern_hooked_inside(self) -> bool:
        """Whether the wrapped module applies ``hook_pattern`` before its value matmul."""
        return bool(getattr(self.original_component, "accepts_pattern_fn", False))

    def hook_fires_post_hoc(self, hook_label: str) -> bool:
        """Whether ``hook_label`` fires on a tensor the wrapped module has already consumed."""
        if hook_label not in ("hook_pattern", "hook_attn_scores") or self.computes_attention_itself:
            return False
        return hook_label == "hook_attn_scores" or not self._pattern_hooked_inside()

    def _fire_post_hoc_hook(
        self, hook: HookPoint, tensor: torch.Tensor, hook_label: str
    ) -> torch.Tensor:
        """Fire a hook on a tensor the wrapped HF module already consumed.

        An edit returned from such a hook cannot flow back into the attention
        output, so it earns a warning instead of silently doing nothing.
        Read-only hooks (e.g. caching) return the tensor unchanged and stay
        silent.
        """
        if not (
            hook._forward_pre_hooks
            or module_hooks._global_forward_hooks
            or module_hooks._global_forward_pre_hooks
        ) and all(
            getattr(callback, "_is_caching_hook", False)
            for callback in hook._forward_hooks.values()
        ):
            return hook(tensor)
        # Snapshot only unknown callbacks: inference tensors have no mutation counter,
        # and an in-place edit also changes every alias used for comparison.
        original = tensor.detach().clone()
        result = hook(tensor)
        if isinstance(result, torch.Tensor):
            try:
                unchanged = result.shape == original.shape and (
                    torch.equal(result, original)
                    or torch.allclose(result, original, rtol=0, atol=0, equal_nan=True)
                )
            except RuntimeError:
                unchanged = False
            if not unchanged:
                warnings.warn(
                    f"A hook on {self.name or type(self).__name__}.{hook_label} returned a "
                    "modified tensor, but this attention delegates its computation to the "
                    "wrapped HF module, which has already consumed the original values. The "
                    "edit is discarded and does not affect the model's output.",
                    UserWarning,
                    stacklevel=2,
                )
        return result

    @property
    def W_Q(self) -> torch.Tensor:
        """Get W_Q in 3D format [n_heads, d_model, d_head].

        Gated query projections retain their live query-and-gate parameter;
        this analysis view selects the query rows interleaved within each head.
        """
        weight = require_readable_weight(
            self.q.weight, operation=f"read W_Q from {self.name}", owner=self.q
        )
        if weight.ndim == 2 and self.config is not None:
            n_heads = self._get_n_heads()
            in_out_layout = self._weight_layout_in_out(self.q)
            if getattr(self.config, "gated_q_proj", False):
                d_head = int(self.config.d_head)
                gated_width = n_heads * d_head * 2
                if in_out_layout is True:
                    output_first_weight = weight.T
                elif in_out_layout is False or weight.shape[0] == gated_width:
                    output_first_weight = weight
                elif weight.shape[1] == gated_width:
                    output_first_weight = weight.T
                else:
                    output_first_weight = None

                if output_first_weight is not None and output_first_weight.shape[0] == gated_width:
                    # Preserve the live query-gate projection; W_Q is an analysis-only query view.
                    per_head_weight = output_first_weight.reshape(n_heads, d_head * 2, -1)
                    return per_head_weight[:, :d_head, :].transpose(-1, -2)

            return self._reshape_weight_to_3d(weight, n_heads, in_out_layout=in_out_layout)
        return weight

    @property
    def W_K(self) -> torch.Tensor:
        """Get W_K in 3D format [n_heads, d_model, d_head] (uses n_kv_heads for GQA)."""
        weight = require_readable_weight(
            self.k.weight, operation=f"read W_K from {self.name}", owner=self.k
        )
        if weight.ndim == 2 and self.config is not None:
            return self._reshape_weight_to_3d(
                weight,
                self._get_n_heads(use_kv=True),
                in_out_layout=self._weight_layout_in_out(self.k),
            )
        return weight

    @property
    def W_V(self) -> torch.Tensor:
        """Get W_V in 3D format [n_heads, d_model, d_head] (uses n_kv_heads for GQA)."""
        weight = require_readable_weight(
            self.v.weight, operation=f"read W_V from {self.name}", owner=self.v
        )
        if weight.ndim == 2 and self.config is not None:
            return self._reshape_weight_to_3d(
                weight,
                self._get_n_heads(use_kv=True),
                in_out_layout=self._weight_layout_in_out(self.v),
            )
        return weight

    @property
    def W_O(self) -> torch.Tensor:
        """Get W_O in 3D format [n_heads, d_head, d_model]."""
        weight = require_readable_weight(
            self.o.weight, operation=f"read W_O from {self.name}", owner=self.o
        )
        if weight.ndim == 2 and self.config is not None:
            return self._reshape_weight_to_3d(
                weight,
                self._get_n_heads(),
                pattern="o",
                in_out_layout=self._weight_layout_in_out(self.o),
            )
        return weight

    def _reshape_bias(
        self, bias: Optional[torch.Tensor], use_kv: bool = False
    ) -> Optional[torch.Tensor]:
        """Reshape 1D bias to [n_heads, d_head]."""
        if bias is not None and bias.ndim == 1 and self.config is not None:
            n_heads = self._get_n_heads(use_kv=use_kv)
            return einops.rearrange(bias, "(n_heads d_head) -> n_heads d_head", n_heads=n_heads)
        return bias

    @property
    def b_Q(self) -> Optional[torch.Tensor]:
        """Get b_Q in 2D format [n_heads, d_head]."""
        return self._reshape_bias(self.q.bias)

    @property
    def b_K(self) -> Optional[torch.Tensor]:
        """Get b_K in 2D format [n_heads, d_head] (uses n_kv_heads for GQA)."""
        return self._reshape_bias(self.k.bias, use_kv=True)

    @property
    def b_V(self) -> Optional[torch.Tensor]:
        """Get b_V in 2D format [n_heads, d_head] (uses n_kv_heads for GQA)."""
        return self._reshape_bias(self.v.bias, use_kv=True)

    @property
    def b_O(self) -> Optional[torch.Tensor]:
        """Get b_O bias from linear bridge."""
        return self.o.bias
