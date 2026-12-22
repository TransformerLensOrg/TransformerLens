"""Joint QKV attention bridge component.

This module contains the bridge component for attention layers that use a fused qkv matrix.
"""
import copy
from typing import Any, Callable, Dict, Optional

import einops
import torch

from transformer_lens.conversion_utils.conversion_steps.base_tensor_conversion import (
    BaseTensorConversion,
)
from transformer_lens.model_bridge.generalized_components.attention import (
    AttentionBridge,
)
from transformer_lens.model_bridge.generalized_components.base import (
    GeneralizedComponent,
    align_offloaded_subtree,
)
from transformer_lens.model_bridge.generalized_components.linear import LinearBridge
from transformer_lens.utilities.quantization import require_readable_weight


class JointQKVAttentionBridge(AttentionBridge):
    """Joint QKV attention bridge that wraps a joint qkv linear layer.

    This component wraps attention layers that use a fused qkv matrix such that
    the individual activations from the separated q, k, and v matrices are hooked and accessible.
    """

    supports_attn_result: bool = True
    computes_attention_itself: bool = True
    fires_hidden_states_hook: bool = True

    # property_aliases inherited from AttentionBridge (W_Q, W_K, W_V, W_O, b_Q, b_K, b_V, b_O)

    def __init__(
        self,
        name: str,
        config: Any,
        split_qkv_matrix: Optional[Callable] = None,
        submodules: Optional[Dict[str, GeneralizedComponent]] = None,
        qkv_conversion_rule: Optional[BaseTensorConversion] = None,
        attn_conversion_rule: Optional[BaseTensorConversion] = None,
        pattern_conversion_rule: Optional[BaseTensorConversion] = None,
        requires_position_embeddings: bool = False,
        requires_attention_mask: bool = False,
    ):
        """Initialize the Joint QKV attention bridge.

        Args:
            name: The name of this component
            config: Model configuration (required for auto-conversion detection)
            split_qkv_matrix: Optional function to split the qkv matrix into q, k, and v linear transformations.
                            If None, uses the default implementation that splits a combined c_attn weight/bias.
            submodules: Dictionary of submodules to register (e.g., q_proj, k_proj, etc.)
            qkv_conversion_rule: Optional conversion rule for the individual q, k, and v matrices to convert their output shapes to HookedTransformer format. If None, uses default RearrangeTensorConversion
            attn_conversion_rule: Optional conversion rule. Passed to parent AttentionBridge. If None, AttentionAutoConversion will be used
            pattern_conversion_rule: Optional conversion rule for attention patterns. If None,
                                   uses AttentionPatternConversion to ensure [n_heads, pos, pos] shape
            requires_position_embeddings: Whether this attention requires position_embeddings as input
            requires_attention_mask: Whether this attention requires attention_mask as input
        """
        super().__init__(
            name,
            config,
            submodules=submodules,
            conversion_rule=attn_conversion_rule,
            pattern_conversion_rule=pattern_conversion_rule,
            requires_position_embeddings=requires_position_embeddings,
            requires_attention_mask=requires_attention_mask,
        )
        self.split_qkv_matrix = (
            split_qkv_matrix if split_qkv_matrix is not None else self._default_split_qkv_matrix
        )
        if qkv_conversion_rule is not None:
            self.qkv_conversion_rule = qkv_conversion_rule
        else:
            self.qkv_conversion_rule = self._create_qkv_conversion_rule()
        self.q = LinearBridge(name="q")
        self.k = LinearBridge(name="k")
        self.v = LinearBridge(name="v")
        for submodule_name, submodule in (submodules or {}).items():
            if not hasattr(self, submodule_name):
                setattr(self, submodule_name, submodule)
        self.submodules["q"] = self.q
        self.submodules["k"] = self.k
        self.submodules["v"] = self.v
        qkv = self.submodules.get("qkv")
        if qkv is not None:
            # Only split_qkv_matrix reads the fused projection, at boot; the forward
            # runs the split q/k/v, so the fused projection's hooks could never fire.
            for hook_name in ("hook_in", "hook_out"):
                if hook_name in qkv._modules:
                    delattr(qkv, hook_name)
                qkv._hook_registry.pop(hook_name, None)
        self.q.hook_out.hook_conversion = self.qkv_conversion_rule
        self.k.hook_out.hook_conversion = self.qkv_conversion_rule
        self.v.hook_out.hook_conversion = self.qkv_conversion_rule

        # Register q, k, v LinearBridges in real_components for weight distribution
        # This allows set_processed_weights to distribute weights to these submodules
        self.real_components["q"] = ("q", self.q)
        self.real_components["k"] = ("k", self.k)
        self.real_components["v"] = ("v", self.v)
        if hasattr(self, "o"):
            self.real_components["o"] = ("o", self.o)

        self._reference_model: Optional[Any] = None

        # Exclude stale qkv combined weights from state_dict after splitting.
        self._register_state_dict_hook(JointQKVAttentionBridge._filter_qkv_state_dict)
        self.register_load_state_dict_pre_hook(
            JointQKVAttentionBridge._restore_filtered_qkv_state_dict
        )

    def __deepcopy__(self, memo):
        """Share split_qkv_matrix across clones instead of copying.

        split_qkv_matrix may be a bound method of the architecture adapter,
        which transitively references the full HF model. Without this override,
        deepcopy duplicates the entire model per block (~1GB x N_layers).
        """
        saved_split_fn = self.split_qkv_matrix
        saved_config = self.config

        self.split_qkv_matrix = None  # type: ignore[assignment]
        self.config = None
        try:
            # Remove override from defining class (not subclass) to avoid recursion.
            owner = JointQKVAttentionBridge
            override = owner.__dict__["__deepcopy__"]
            del owner.__deepcopy__
            try:
                clone = copy.deepcopy(self, memo)
            finally:
                owner.__deepcopy__ = override  # type: ignore[method-assign]
        finally:
            self.split_qkv_matrix = saved_split_fn
            self.config = saved_config

        clone.split_qkv_matrix = saved_split_fn
        clone.config = self._resolve_cloned_config(saved_config, memo)
        return clone

    @staticmethod
    def _resolve_cloned_config(config: Any, memo: Dict[int, Any]) -> Any:
        """Pick the config a clone reads: the shared live one, or the cloning bridge's own.

        Block replication deepcopies a block template while no Bridge owns the config
        yet, and those clones must keep sharing the live one so every layer stays on a
        single object. But a whole-bridge deepcopy gives the clone its own cfg, and an
        attention still pointing at the original's config makes the clone's
        ``use_attn_result`` rewire the ORIGINAL's forward -- a pristine control model
        corrupted with no error. The owning Bridge sitting in ``memo`` is what tells the
        two cases apart; copying through ``memo`` then hands back the very object that
        Bridge clone adopts as its cfg instead of forking a third one.
        """
        if config is None:
            return None
        bridge_ref = getattr(config, "_bridge_ref", None)
        live_bridge = bridge_ref() if bridge_ref is not None else None
        if live_bridge is None or id(live_bridge) not in memo:
            return config
        return copy.deepcopy(config, memo)

    def split_projection(self) -> Optional[torch.nn.Module]:
        """The joint q/k/v projection, replaced by the separate q, k and v."""
        return self.submodules.get("qkv")

    @staticmethod
    def _filter_qkv_state_dict(
        module: torch.nn.Module,
        state_dict: Dict[str, Any],
        prefix: str,
        local_metadata: Dict[str, Any],
    ) -> None:
        """State dict hook that removes stale combined QKV entries."""
        qkv_prefix = prefix + "qkv."
        keys_to_remove = [k for k in state_dict if k.startswith(qkv_prefix)]
        for k in keys_to_remove:
            del state_dict[k]

    @staticmethod
    def _restore_filtered_qkv_state_dict(
        module: torch.nn.Module,
        state_dict: Dict[str, Any],
        prefix: str,
        local_metadata: Dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        """Insert current combined weights only to satisfy strict key matching.

        Production checkpoints restore authoritative values through the unfiltered
        Hugging Face ``_original_component`` path.
        """
        del local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        qkv = module._modules.get("qkv")
        if qkv is None:
            return
        for key, value in qkv.state_dict(prefix=f"{prefix}qkv.").items():
            state_dict.setdefault(key, value)

    def _create_qkv_conversion_rule(self) -> BaseTensorConversion:
        """Create the appropriate conversion rule for the individual q, k, and v matrices.

        Returns:
            BaseTensorConversion for individual q, k, and v matrices
        """
        assert self.config is not None

        class ConditionalRearrangeConversion(BaseTensorConversion):
            def __init__(self, n_heads: int):
                super().__init__()
                self.n_heads = n_heads
                self.pattern = (
                    "batch seq (num_attention_heads d_head) -> batch seq num_attention_heads d_head"
                )

            def handle_conversion(self, input_value: torch.Tensor, *full_context) -> torch.Tensor:
                if input_value.ndim == 4:
                    return input_value
                elif input_value.ndim == 3:
                    return einops.rearrange(
                        input_value, self.pattern, num_attention_heads=self.n_heads
                    )
                else:
                    raise ValueError(
                        f"Expected 3D or 4D tensor, got {input_value.ndim}D with shape {input_value.shape}"
                    )

            def revert(self, input_value: torch.Tensor, *full_context) -> torch.Tensor:
                if input_value.ndim == 3:
                    return input_value
                elif input_value.ndim == 4:
                    return einops.rearrange(
                        input_value,
                        "batch seq num_attention_heads d_head -> batch seq (num_attention_heads d_head)",
                        num_attention_heads=self.n_heads,
                    )
                else:
                    raise ValueError(
                        f"Expected 3D or 4D tensor, got {input_value.ndim}D with shape {input_value.shape}"
                    )

        return ConditionalRearrangeConversion(self.config.n_heads)

    def _default_split_qkv_matrix(
        self, original_attention_component: Any
    ) -> tuple[torch.nn.Module, torch.nn.Module, torch.nn.Module]:
        """Default implementation to split the QKV matrix into separate linear transformations.

        This uses the 'qkv' submodule defined in component_mapping to find the combined QKV weights.
        Assumes combined QKV weights in the format [d_model, 3 * d_model] for weights
        and [3 * n_head * d_head] for bias.

        Args:
            original_attention_component: The original attention layer component
        Returns:
            Tuple of nn.Linear modules for Q, K, and V transformations
        """
        assert self.config is not None
        assert original_attention_component is not None

        # Get the combined QKV component using the 'qkv' submodule name
        if "qkv" not in self.submodules:
            raise ValueError(
                "No 'qkv' submodule found in JointQKVAttentionBridge. "
                "Please define a 'qkv' submodule or provide a custom split_qkv_matrix function."
            )

        # Get the actual qkv component name from the bridge
        qkv_bridge = self.submodules["qkv"]
        qkv_name = qkv_bridge.name

        # Ensure qkv_name is not None
        if qkv_name is None:
            raise ValueError(
                "qkv bridge name is None. " "Please provide a custom split_qkv_matrix function."
            )

        # Navigate to the component using the name
        if not hasattr(original_attention_component, qkv_name):
            raise ValueError(
                f"Cannot find '{qkv_name}' in attention component. "
                f"Available attributes: {dir(original_attention_component)}. "
                f"Please provide a custom split_qkv_matrix function."
            )

        qkv_component = getattr(original_attention_component, qkv_name)

        # Before the tensor_split/nn.Parameter below: int8 and uint8 would die
        # there with an opaque "Only Tensors of floating point ... can require
        # gradients", and float8 would split SILENTLY into scale-less pieces.
        qkv_weights = require_readable_weight(
            qkv_component.weight,
            operation="split a fused QKV projection at boot",
            owner=qkv_component,
        )

        # Original qkv_weights shape: [d_model, 3 * d_model]
        # Split into three equal parts along dimension 1 to get Q, K, V weights
        q_weight, k_weight, v_weight = torch.tensor_split(qkv_weights, 3, dim=1)

        # Handle bias if it exists
        has_bias = hasattr(qkv_component, "bias") and qkv_component.bias is not None
        q_bias: torch.Tensor | None
        k_bias: torch.Tensor | None
        v_bias: torch.Tensor | None
        if has_bias:
            qkv_bias = qkv_component.bias
            assert isinstance(qkv_bias, torch.Tensor)

            # Original qkv_bias shape: [3 * n_head * d_head]
            # Reshape to [3, n_head * d_head] to split by Q, K, V
            qkv_bias = qkv_bias.reshape(3, self.config.n_heads * self.config.d_head)
            q_bias, k_bias, v_bias = qkv_bias[0, :], qkv_bias[1, :], qkv_bias[2, :]
        else:
            q_bias = k_bias = v_bias = None

        # Create plain nn.Linear modules that output 3D tensors [batch, seq, d_model]
        q_linear = torch.nn.Linear(q_weight.shape[0], q_weight.shape[1], bias=has_bias)
        q_linear.weight = torch.nn.Parameter(q_weight.T)
        if has_bias and q_bias is not None:
            q_linear.bias = torch.nn.Parameter(q_bias)

        k_linear = torch.nn.Linear(k_weight.shape[0], k_weight.shape[1], bias=has_bias)
        k_linear.weight = torch.nn.Parameter(k_weight.T)
        if has_bias and k_bias is not None:
            k_linear.bias = torch.nn.Parameter(k_bias)

        v_linear = torch.nn.Linear(v_weight.shape[0], v_weight.shape[1], bias=has_bias)
        v_linear.weight = torch.nn.Parameter(v_weight.T)
        if has_bias and v_bias is not None:
            v_linear.bias = torch.nn.Parameter(v_bias)

        return q_linear, k_linear, v_linear

    def set_original_component(self, original_component: torch.nn.Module) -> None:
        """Set the original component that this bridge wraps and initialize LinearBridges for q, k, v, and o transformations.

        Args:
            original_component: The original attention layer to wrap
        """
        super().set_original_component(original_component)

        # Capture HF-specific attention flags for faithful reconstruction
        self._reorder_and_upcast_attn = getattr(
            original_component, "reorder_and_upcast_attn", False
        )

        # split_qkv_matrix reads original_component's raw weight/bias once, here,
        # to build independent q/k/v slices - not a live view, so under Accelerate
        # offload this needs the real (not meta) data materialized for this one
        # read. The resulting slices are real, standalone tensors that stay valid
        # afterward regardless of what Accelerate later does to original_component
        # (unlike whatever reads original_component itself on every forward call,
        # e.g. GeneralizedComponent.__call__ / LinearBridge for "o"/c_proj, split
        # q/k/v specifically stay permanently resident rather than re-offloading
        # after each forward - a deliberate, small, documented memory trade-off
        # for combined-qkv architectures).
        with align_offloaded_subtree(original_component):
            q_transformation, k_transformation, v_transformation = self.split_qkv_matrix(
                original_component
            )
        self.q.set_original_component(q_transformation)
        self.k.set_original_component(k_transformation)
        self.v.set_original_component(v_transformation)
        if hasattr(self, "o") and hasattr(original_component, "c_proj"):
            self.o.set_original_component(original_component.c_proj)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Forward pass through the qkv linear transformation with hooks.

        Args:
            *args: Input arguments, where the first argument should be the input tensor
            **kwargs: Additional keyword arguments

        Returns:
            Output tensor after qkv linear transformation
        """
        hooked_input = self._apply_attention_input_hook(*args, **kwargs)
        if self._is_split_qkv_fork_active():
            q_output, k_output, v_output = self._split_forward_qkv(hooked_input)
        else:
            q_output = self.q(hooked_input)
            k_output = self.k(hooked_input)
            v_output = self.v(hooked_input)
        output = self._reconstruct_attention(q_output, k_output, v_output, **kwargs)
        output = self._process_output(output)
        return output

    def _is_split_qkv_fork_active(self) -> bool:
        cfg = self.config
        if cfg is None or not getattr(cfg, "n_heads", 0):
            return False
        return bool(
            getattr(cfg, "use_split_qkv_input", False) or getattr(cfg, "use_attn_in", False)
        )

    def _split_forward_qkv(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fork the residual into independent Q/K/V copies, apply per-head projection.

        After `split_qkv_matrix` runs in `set_original_component`, q/k/v are
        separate `nn.Linear` modules whose weights partition the output dim by
        head (output row h*d_head + i ↔ head h, dim i). Plain nn.Linear applied
        to a 4D [B, S, H, d_model] copy would broadcast the full weight over
        every head's copy and then we'd keep only the diagonal — n_heads× extra
        compute. The per-head einsum in `_project_per_head_qkv` slices W per
        head directly, producing the same 4D [B, S, H, d_head] result that
        `_reconstruct_attention` expects.
        """
        cfg = self.config
        assert cfg is not None, "config required for split QKV fork"
        n_heads = int(cfg.n_heads)
        n_kv_heads = int(getattr(cfg, "n_key_value_heads", None) or n_heads)
        d_head = int(getattr(cfg, "d_head", 0) or (int(cfg.d_model) // n_heads))
        use_split = bool(getattr(cfg, "use_split_qkv_input", False))
        source = self._fork_source(hidden_states)
        if use_split:
            q_in = self._fork_and_norm_per_head(source, self.hook_q_input, n_heads)
            k_in = self._fork_and_norm_per_head(source, self.hook_k_input, n_kv_heads)
            v_in = self._fork_and_norm_per_head(source, self.hook_v_input, n_kv_heads)
        else:
            attn_in = self._fork_and_norm_per_head(source, self.hook_attn_in, n_heads)
            q_in = attn_in
            if n_kv_heads != n_heads:
                k_in = attn_in[..., :n_kv_heads, :].contiguous()
                v_in = attn_in[..., :n_kv_heads, :].contiguous()
            else:
                k_in = v_in = attn_in
        q_4d = self._project_per_head_qkv(self.q, q_in, n_heads, d_head)
        k_4d = self._project_per_head_qkv(self.k, k_in, n_kv_heads, d_head)
        v_4d = self._project_per_head_qkv(self.v, v_in, n_kv_heads, d_head)
        return q_4d, k_4d, v_4d

    def _process_output(self, output: Any) -> Any:
        """Process the output from _reconstruct_attention.

        This override skips the duplicate hook_pattern call since
        _reconstruct_attention already applies both hook_attn_scores
        and hook_pattern correctly.

        Args:
            output: Output tuple from _reconstruct_attention (attn_output, attn_weights)

        Returns:
            Processed output with hook_out applied
        """
        if isinstance(output, tuple) and len(output) > 0 and isinstance(output[0], torch.Tensor):
            processed_output = list(output)
            processed_output[0] = self.hook_hidden_states(output[0])
            output = tuple(processed_output)
        if isinstance(output, torch.Tensor):
            output = self.hook_out(output)
        elif isinstance(output, tuple) and len(output) > 0:
            processed_tuple = list(output)
            if isinstance(output[0], torch.Tensor):
                processed_tuple[0] = self.hook_out(output[0])
            if len(processed_tuple) == 1:
                return processed_tuple[0]
            output = tuple(processed_tuple)
        return output

    def _apply_attention_input_hook(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Apply attention input hook to the input tensor.

        This method extracts the input tensor from args/kwargs and applies the attention
        input hook in the same way as the super class.

        Args:
            *args: Input arguments, where the first argument should be the input tensor
            **kwargs: Additional keyword arguments that might contain input

        Returns:
            Input tensor with attention input hook applied

        Raises:
            ValueError: If no input tensor is found in args or kwargs
        """
        input_tensor = None
        if "query_input" in kwargs:
            input_tensor = kwargs["query_input"]
        elif "hidden_states" in kwargs:
            input_tensor = kwargs["hidden_states"]
        elif len(args) > 0 and isinstance(args[0], torch.Tensor):
            input_tensor = args[0]
        else:
            raise ValueError("No input tensor found in args or kwargs")
        return self.hook_in(input_tensor)

    def _reconstruct_attention(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs
    ) -> tuple:
        """Manual attention reconstruction used by the bridge after splitting fused QKV projections."""
        assert self.original_component is not None
        assert self.config is not None
        num_heads = self.config.n_heads
        num_kv_heads = getattr(self.config, "n_key_value_heads", None) or num_heads

        q, k, v, batch_size, seq_len, head_dim = self._reshape_qkv_to_heads(
            q, k, v, num_heads, num_kv_heads
        )

        # KV cache: extend K/V with cached positions.
        k, v = self._update_kv_cache(k, v, **kwargs)

        # GQA/MQA: expand K/V heads to match Q heads
        if num_kv_heads != num_heads:
            n_rep = num_heads // num_kv_heads
            k = k.repeat_interleave(n_rep, dim=1)
            v = v.repeat_interleave(n_rep, dim=1)

        # Attention scale: 1/sqrt(d_head) with optional inverse-layer scaling
        scale = head_dim ** (-0.5)
        if (
            hasattr(self.config, "scale_attn_by_inverse_layer_idx")
            and self.config.scale_attn_by_inverse_layer_idx
            and self._layer_idx is not None
        ):
            scale /= float(self._layer_idx + 1)

        # When reorder_and_upcast_attn is True, HF computes attention in float32.
        reorder_and_upcast = getattr(self, "_reorder_and_upcast_attn", False)
        if reorder_and_upcast:
            q_scores = q.to(torch.float32)
            k_scores = k.to(torch.float32)
        else:
            q_scores = q
            k_scores = k

        kv_seq_len = k.shape[-2]  # Includes cached positions
        attn_scores = torch.matmul(q_scores, k_scores.transpose(-2, -1)) * scale
        attention_mask = kwargs.get("attention_mask", None)
        attn_scores = self._apply_reconstruct_attention_mask(
            attn_scores=attn_scores,
            attention_mask=attention_mask,
            seq_len=kv_seq_len,
            q_seq_len=seq_len,
        )

        attn_scores = self.hook_attn_scores(attn_scores)

        attn_weights = self._softmax_dropout_pattern(
            attn_scores,
            target_dtype=v.dtype if reorder_and_upcast else None,
        )
        attn_output = torch.matmul(attn_weights, v)
        attn_output = self._reshape_attn_output(
            attn_output, batch_size, seq_len, num_heads, head_dim
        )
        if (
            bool(getattr(self.config, "use_attn_result", False))
            and hasattr(self, "o")
            and self.o.original_component is not None
        ):
            # Per-head output pre-sum. Fire hook_z on the pre-projection flat
            # tensor first so patches at hook_z propagate into the per-head
            # computation, matching how the default path's `self.o(...)` call
            # fires o.hook_in before the linear.
            attn_output = self.o.hook_in(attn_output)
            z_4d = attn_output.view(batch_size, seq_len, num_heads, head_dim)
            attn_output = self._compute_per_head_result(z_4d, num_heads, head_dim)
        else:
            attn_output = self._apply_output_projection(attn_output)
        return (attn_output, attn_weights)
