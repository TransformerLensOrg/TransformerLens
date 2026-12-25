"""
Weight Processing Functions for Transformer Models.

This module contains all the weight processing functions extracted from HookedTransformer,
organized into a single ProcessWeights class with static methods. These functions are used
to modify transformer model weights for better interpretability and analysis.
"""
import re
from typing import Any, Dict, Optional, Union, cast, overload

import einops
import torch

import transformer_lens.utilities as utils
from transformer_lens.config.transformer_lens_config import TransformerLensConfig
from transformer_lens.conversion_utils.conversion_steps.chain_tensor_conversion import (
    ChainTensorConversion,
)
from transformer_lens.conversion_utils.conversion_steps.transpose_tensor_conversion import (
    TransposeTensorConversion,
)
from transformer_lens.conversion_utils.param_processing_conversion import (
    ParamProcessingConversion,
)
from transformer_lens.FactoredMatrix import FactoredMatrix
from transformer_lens.model_bridge.architecture_adapter import (
    ArchitectureAdapter,
    ResidualLayout,
)
from transformer_lens.utilities import filter_dict_by_prefix
from transformer_lens.utilities.architectures import POST_NORM_ARCHITECTURES


class ProcessWeights:
    """
    A collection of static methods for processing transformer model weights.

    These methods are extracted from HookedTransformer and provide various weight
    transformations for improved model interpretability:
    - LayerNorm folding: Merges LayerNorm parameters into subsequent linear layers
    - Weight centering: Centers weights that write to the residual stream
    - Unembed centering: Centers unembedding weights (translation invariant)
    - Value bias folding: Consolidates value biases into output biases
    - Attention matrix refactoring: Experimental QK/OV matrix factorization

    When an architecture adapter is provided, the methods will translate TransformerLens
    parameter names to the target format (e.g., HuggingFace) for processing.
    """

    @staticmethod
    def _get_param_key(tl_key: str, adapter=None) -> str:
        """Convert legacy TL key format (W_Q, b_Q) to component-based format (q.weight, q.bias).

        Args:
            tl_key: TransformerLens format parameter key (e.g., "blocks.0.attn.W_Q")
            adapter: Architecture adapter for translating paths

        Returns:
            The component-based key (e.g., "blocks.0.attn.q.weight")
        """
        if adapter is None:
            return tl_key

        return ProcessWeights._prepare_component_path(tl_key)

    @staticmethod
    def _prepare_component_path(tl_key: str) -> str:
        """Map a TransformerLens key to bridge-style component path.

        Converts TransformerLens weight names (like "W_Q", "b_in") to bridge-style
        paths (like "q.weight", "in.bias"). The full path is assembled before being
        passed to the architecture adapter for translation.

        Args:
            tl_key: TransformerLens key like "blocks.0.attn.W_Q"

        Returns:
            Full path like "blocks.0.attn.q.weight"
        """
        suffix_map: Dict[str, str] = {
            "W_Q": "q.weight",
            "_W_Q": "q.weight",
            "b_Q": "q.bias",
            "_b_Q": "q.bias",
            "W_K": "k.weight",
            "_W_K": "k.weight",
            "b_K": "k.bias",
            "_b_K": "k.bias",
            "W_V": "v.weight",
            "_W_V": "v.weight",
            "b_V": "v.bias",
            "_b_V": "v.bias",
            "W_O": "o.weight",
            "b_O": "o.bias",
            "W_in": "in.weight",
            "b_in": "in.bias",
            "W_gate": "gate.weight",
            "b_gate": "gate.bias",
            "W_out": "out.weight",
            "b_out": "out.bias",
            "W_E": "weight",
            "b_E": "bias",
            "W_pos": "weight",
            "b_pos": "bias",
            "W_U": "weight",
            "b_U": "bias",
            "w": "weight",
            "b": "bias",
            "weight": "weight",
            "bias": "bias",
        }
        if "." not in tl_key:
            return tl_key
        base_path, suffix = tl_key.rsplit(".", 1)
        if suffix in suffix_map:
            replacement = suffix_map[suffix]
            return f"{base_path}.{replacement}"
        return tl_key

    @staticmethod
    def _resolve_state_dict_key(
        state_dict: Dict[str, torch.Tensor],
        key: str,
        layer: Optional[int] = None,
    ) -> str:
        """Resolve a bridge-style key to the actual key in the state_dict.

        Some architectures (e.g., BD3LM's symbolic attention) store parameters
        with HF-style prefixes instead of bridge-style prefixes. This method
        handles the key resolution by falling back to a suffix search.

        Args:
            state_dict: Model state dictionary
            key: The expected key (e.g., "blocks.0.mlp.in.weight")
            layer: Optional layer index for layer-specific searches

        Returns:
            The actual key found in state_dict, or the original key if no match
        """
        if key in state_dict:
            return key

        # Extract the component path after "blocks.{i}."
        import re

        match = re.match(r"blocks\.(\d+)\.(.*)", key)
        if match:
            layer_idx = match.group(1)
            component_suffix = match.group(2)
            # Search for keys ending with the component suffix that include the layer index
            for sd_key in state_dict:
                if sd_key.endswith(f".{component_suffix}") and f".{layer_idx}." in sd_key:
                    return sd_key

        # Mixed MoE/dense adapters (Llama4, Laguna, LLaDA2-MoE) put a non-MoE
        # layer's gated MLP in the MoE slot under dense_gate/dense_in/dense_out
        # so it coexists with the router/experts. When the standard block-level
        # mlp.{gate,in,out} key is absent, fall back to that dense_ variant.
        # Fails closed: the standard resolution above already ran (so a real
        # mlp.gate router is never shadowed), the match is anchored to a block's
        # top-level MLP (not any nested `.mlp.`), and the dense key is returned
        # only if it exists — models without the convention are untouched.
        proj_match = re.match(r"(blocks\.\d+\.mlp\.)(in|gate|out)(\..+)$", key)
        if proj_match:
            dense_key = f"{proj_match.group(1)}dense_{proj_match.group(2)}{proj_match.group(3)}"
            if dense_key in state_dict:
                return dense_key
            dm = re.match(r"blocks\.(\d+)\.(.*)", dense_key)
            if dm:
                for sd_key in state_dict:
                    if sd_key.endswith(f".{dm.group(2)}") and f".{dm.group(1)}." in sd_key:
                        return sd_key

        return key

    @staticmethod
    def _safe_get_tensor(
        state_dict: Dict[str, torch.Tensor],
        tl_key: str,
        adapter=None,
        default: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Safely get a tensor from state_dict, handling optional parameters.

        This is the recommended way to access parameters that may not exist in all architectures
        (e.g., biases in Qwen2/LLaMA/Gemma). Returns None if the parameter doesn't exist,
        rather than raising a KeyError.

        Args:
            state_dict: Model state dictionary
            tl_key: TransformerLens format parameter key (e.g., "blocks.0.attn.b_Q")
            adapter: Optional architecture adapter for key translation
            default: Optional default value to return if key not found (defaults to None)

        Returns:
            The tensor if found, otherwise the default value (None if not specified)

        Examples:
            # Get optional bias (may be None for Qwen2/LLaMA)
            b_Q = ProcessWeights._safe_get_tensor(state_dict, "blocks.0.attn.b_Q", adapter)

            # Get required weight (will be None if missing, can check explicitly)
            W_Q = ProcessWeights._safe_get_tensor(state_dict, "blocks.0.attn.W_Q", adapter)
            if W_Q is None:
                raise ValueError("Required weight W_Q not found")
        """
        actual_key = ProcessWeights._get_param_key(tl_key, adapter)
        return state_dict.get(actual_key, default)

    @staticmethod
    def fold_layer_norm_bias_single(
        w_tensor: torch.Tensor, b_tensor: torch.Tensor, ln_bias: torch.Tensor
    ) -> torch.Tensor:
        """Fold LayerNorm bias into a single attention bias.

        Args:
            w_tensor: Weight tensor [n_heads, d_model, d_head]
            b_tensor: Bias tensor [n_heads, d_head]
            ln_bias: LayerNorm bias [d_model]

        Returns:
            New bias tensor with folded LayerNorm bias
        """
        return b_tensor + (w_tensor * ln_bias[None, :, None]).sum(-2)

    @staticmethod
    def fold_layer_norm_weight_single(
        w_tensor: torch.Tensor, ln_weight: torch.Tensor
    ) -> torch.Tensor:
        """Fold LayerNorm weight into a single attention weight.

        Args:
            w_tensor: Weight tensor [n_heads, d_model, d_head]
            ln_weight: LayerNorm weight [d_model]

        Returns:
            New weight tensor with folded LayerNorm weight
        """
        return w_tensor * ln_weight[None, :, None]

    @staticmethod
    def center_weight_single(w_tensor: torch.Tensor) -> torch.Tensor:
        """Center a single attention weight by subtracting the mean.

        Args:
            w_tensor: Weight tensor [n_heads, d_model, d_head]

        Returns:
            Centered weight tensor
        """
        return w_tensor - einops.reduce(
            w_tensor, "head_index d_model d_head -> head_index 1 d_head", "mean"
        )

    @staticmethod
    def fold_layer_norm_biases(
        wq_tensor: torch.Tensor,
        wk_tensor: torch.Tensor,
        wv_tensor: torch.Tensor,
        bq_tensor: Optional[torch.Tensor],
        bk_tensor: Optional[torch.Tensor],
        bv_tensor: Optional[torch.Tensor],
        ln_bias: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fold LayerNorm bias into attention biases.

        When QKV biases don't exist (e.g., GPT-Neo), creates zero-initialized biases
        to absorb the LN bias contribution, similar to how MLP folding handles missing biases.

        Args:
            wq_tensor, wk_tensor, wv_tensor: Weight tensors [n_heads, d_model, d_head]
            bq_tensor, bk_tensor, bv_tensor: Bias tensors [n_heads, d_head] or None if no bias
            ln_bias: LayerNorm bias [d_model]

        Returns:
            Tuple of (new_bq, new_bk, new_bv) with folded biases (always non-None)
        """

        def _zero_bias(w: torch.Tensor) -> torch.Tensor:
            return torch.zeros(w.shape[0], w.shape[2], dtype=w.dtype, device=w.device)

        new_bq = ProcessWeights.fold_layer_norm_bias_single(
            wq_tensor, bq_tensor if bq_tensor is not None else _zero_bias(wq_tensor), ln_bias
        )
        new_bk = ProcessWeights.fold_layer_norm_bias_single(
            wk_tensor, bk_tensor if bk_tensor is not None else _zero_bias(wk_tensor), ln_bias
        )
        new_bv = ProcessWeights.fold_layer_norm_bias_single(
            wv_tensor, bv_tensor if bv_tensor is not None else _zero_bias(wv_tensor), ln_bias
        )
        return (new_bq, new_bk, new_bv)

    @staticmethod
    def fold_layer_norm_weights(
        wq_tensor: torch.Tensor,
        wk_tensor: torch.Tensor,
        wv_tensor: torch.Tensor,
        ln_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fold LayerNorm weight into attention weights.

        Args:
            wq_tensor, wk_tensor, wv_tensor: Weight tensors [n_heads, d_model, d_head]
            ln_weight: LayerNorm weight [d_model]

        Returns:
            Tuple of (new_wq, new_wk, new_wv) with folded weights
        """
        new_wq = ProcessWeights.fold_layer_norm_weight_single(wq_tensor, ln_weight)
        new_wk = ProcessWeights.fold_layer_norm_weight_single(wk_tensor, ln_weight)
        new_wv = ProcessWeights.fold_layer_norm_weight_single(wv_tensor, ln_weight)
        return (new_wq, new_wk, new_wv)

    @staticmethod
    def center_attention_weights(
        wq_tensor: torch.Tensor, wk_tensor: torch.Tensor, wv_tensor: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Center attention weights by subtracting the mean.

        Args:
            wq_tensor, wk_tensor, wv_tensor: Weight tensors [n_heads, d_model, d_head]

        Returns:
            Tuple of (centered_wq, centered_wk, centered_wv)
        """
        centered_wq = ProcessWeights.center_weight_single(wq_tensor)
        centered_wk = ProcessWeights.center_weight_single(wk_tensor)
        centered_wv = ProcessWeights.center_weight_single(wv_tensor)
        return (centered_wq, centered_wk, centered_wv)

    @staticmethod
    def extract_attention_tensors_for_folding(
        state_dict: Dict[str, torch.Tensor], cfg, layer: int, adapter
    ) -> Dict[str, Union[torch.Tensor, None, Dict[str, str]]]:
        """Extract attention tensors in TransformerLens format for layer norm folding.

        Args:
            state_dict: The state dictionary containing tensors
            cfg: Model configuration object
            layer: Layer index
            adapter: Optional architecture adapter for parameter key translation

        Returns:
            Dictionary with keys: 'wq', 'wk', 'wv', 'bq', 'bk', 'bv', 'ln1_b', 'ln1_w'
            All tensors are in TransformerLens format for consistent processing
        """
        b_Q_key = ProcessWeights._get_param_key(f"blocks.{layer}.attn.b_Q", adapter)
        W_Q_key = ProcessWeights._get_param_key(f"blocks.{layer}.attn.W_Q", adapter)
        b_K_key = ProcessWeights._get_param_key(f"blocks.{layer}.attn.b_K", adapter)
        W_K_key = ProcessWeights._get_param_key(f"blocks.{layer}.attn.W_K", adapter)
        b_V_key = ProcessWeights._get_param_key(f"blocks.{layer}.attn.b_V", adapter)
        W_V_key = ProcessWeights._get_param_key(f"blocks.{layer}.attn.W_V", adapter)
        ln1_b_key = ProcessWeights._get_param_key(f"blocks.{layer}.ln1.b", adapter)
        ln1_w_key = ProcessWeights._get_param_key(f"blocks.{layer}.ln1.w", adapter)

        # For GQA models, Q, K and V weights may use underscore prefix (_W_Q, _W_K, _W_V)
        # Check if standard keys exist, otherwise update to use underscore-prefixed versions
        if W_Q_key not in state_dict:
            W_Q_key = W_Q_key.replace(".W_Q", "._W_Q")
        if W_K_key not in state_dict:
            W_K_key = W_K_key.replace(".W_K", "._W_K")
        if W_V_key not in state_dict:
            W_V_key = W_V_key.replace(".W_V", "._W_V")
        if b_Q_key not in state_dict:
            b_Q_key = b_Q_key.replace(".b_Q", "._b_Q")
        if b_K_key not in state_dict:
            b_K_key = b_K_key.replace(".b_K", "._b_K")
        if b_V_key not in state_dict:
            b_V_key = b_V_key.replace(".b_V", "._b_V")

        wq_tensor: Optional[torch.Tensor] = state_dict.get(W_Q_key)
        wk_tensor: Optional[torch.Tensor] = state_dict.get(W_K_key)
        wv_tensor: Optional[torch.Tensor] = state_dict.get(W_V_key)
        bq_tensor: Optional[torch.Tensor] = state_dict.get(b_Q_key)
        bk_tensor: Optional[torch.Tensor] = state_dict.get(b_K_key)
        bv_tensor: Optional[torch.Tensor] = state_dict.get(b_V_key)
        ln1_b = state_dict.get(ln1_b_key, None)
        ln1_w = state_dict.get(ln1_w_key, None)
        if adapter:
            wq_tensor = ProcessWeights.convert_tensor_to_tl_format(
                W_Q_key, state_dict, wq_tensor, cfg, adapter, layer
            )
            wk_tensor = ProcessWeights.convert_tensor_to_tl_format(
                W_K_key, state_dict, wk_tensor, cfg, adapter, layer
            )
            wv_tensor = ProcessWeights.convert_tensor_to_tl_format(
                W_V_key, state_dict, wv_tensor, cfg, adapter, layer
            )
            bq_tensor = ProcessWeights.convert_tensor_to_tl_format(
                b_Q_key, state_dict, bq_tensor, cfg, adapter, layer
            )
            bk_tensor = ProcessWeights.convert_tensor_to_tl_format(
                b_K_key, state_dict, bk_tensor, cfg, adapter, layer
            )
            bv_tensor = ProcessWeights.convert_tensor_to_tl_format(
                b_V_key, state_dict, bv_tensor, cfg, adapter, layer
            )

            # Auto-reshape 1D biases for 3D weights (e.g., OPT)
            bq_tensor = ProcessWeights._reshape_bias_per_head(bq_tensor, wq_tensor)
            bk_tensor = ProcessWeights._reshape_bias_per_head(bk_tensor, wk_tensor)
            bv_tensor = ProcessWeights._reshape_bias_per_head(bv_tensor, wv_tensor)

        return {
            "wq": wq_tensor,
            "wk": wk_tensor,
            "wv": wv_tensor,
            "bq": bq_tensor,
            "bk": bk_tensor,
            "bv": bv_tensor,
            "ln1_b": ln1_b,
            "ln1_w": ln1_w,
            "keys": {
                "W_Q": W_Q_key,
                "W_K": W_K_key,
                "W_V": W_V_key,
                "b_Q": b_Q_key,
                "b_K": b_K_key,
                "b_V": b_V_key,
                "ln1_b": ln1_b_key,
                "ln1_w": ln1_w_key,
            },
        }

    @staticmethod
    def _fold_short_conv_layer_norm(
        state_dict: Dict[str, torch.Tensor],
        cfg,
        layer: int,
        fold_biases: bool,
        adapter,
        ln1_w: torch.Tensor,
        ln1_b: Optional[torch.Tensor],
        keys: Dict[str, str],
    ) -> bool:
        """Fold ln1 into a short-conv mixer's in-projection. Returns whether it folded.

        Hybrid stacks (LFM2) interleave attention layers with short-conv layers that
        have no q_proj, so the attention path skips them and their gain would survive
        into an otherwise-folded model — one basis per layer type. The in-projection
        is the mixer's only reader of the norm output (the conv and the gates consume
        its outputs), so scaling its input columns is exact despite the mixer being
        quadratic in that projection.
        """
        w_key = ProcessWeights._get_param_key(f"blocks.{layer}.conv.W_in", adapter)
        conv_W_in = state_dict.get(w_key)
        if conv_W_in is None:
            return False

        rmsnorm_uses_offset = getattr(cfg, "rmsnorm_uses_offset", False)
        effective_ln1_w = (1.0 + ln1_w) if rmsnorm_uses_offset else ln1_w
        if conv_W_in.shape[-1] == effective_ln1_w.shape[0]:
            ln1_w_broadcast = effective_ln1_w[None, :]
            sum_dim = -1
        elif conv_W_in.shape[0] == effective_ln1_w.shape[0]:
            ln1_w_broadcast = effective_ln1_w[:, None]
            sum_dim = -2
        else:
            return False

        b_key = ProcessWeights._get_param_key(f"blocks.{layer}.conv.b_in", adapter)
        if fold_biases and ln1_b is not None:
            # Absorbing the shift needs somewhere to put it; fabricating a bias the
            # mixer does not have would not survive distribution to the component.
            if b_key not in state_dict:
                return False
            ln1_b_broadcast = ln1_b[None, :] if sum_dim == -1 else ln1_b[:, None]
            state_dict[b_key] = state_dict[b_key] + (conv_W_in * ln1_b_broadcast).sum(sum_dim)
            state_dict[keys["ln1_b"]] = torch.zeros_like(ln1_b)

        state_dict[w_key] = conv_W_in * ln1_w_broadcast
        state_dict[keys["ln1_w"]] = (
            torch.zeros_like(ln1_w) if rmsnorm_uses_offset else torch.ones_like(ln1_w)
        )
        return True

    @staticmethod
    def _fold_layer(
        state_dict: Dict[str, torch.Tensor],
        cfg,
        layer_idx: int,
        fold_biases: bool,
        center_weights: bool,
        adapter,
        gqa: str,
    ) -> Dict[str, torch.Tensor]:
        """Fold LayerNorm for a single layer.

        Args:
            state_dict: The state dictionary to process (modified in place)
            cfg: Model configuration object
            layer_idx: The layer index to process
            fold_biases: Whether to fold LayerNorm biases
            center_weights: Whether to center weights after folding
            adapter: Optional architecture adapter for parameter key translation
            gqa: GQA prefix string (empty or "_")
        """
        layer = layer_idx
        tensors = ProcessWeights.extract_attention_tensors_for_folding(
            state_dict, cfg, layer, adapter
        )
        wq_tensor = tensors["wq"]
        wk_tensor = tensors["wk"]
        wv_tensor = tensors["wv"]
        bq_tensor = tensors["bq"]
        bk_tensor = tensors["bk"]
        bv_tensor = tensors["bv"]
        ln1_b = tensors["ln1_b"]
        ln1_w = tensors["ln1_w"]
        keys = tensors["keys"]

        # Fold LN into QKV (skip if combined QKV, e.g., OpenELM)
        if wq_tensor is not None:
            assert isinstance(wq_tensor, torch.Tensor)
            assert isinstance(keys, dict)
            if wk_tensor is not None:
                assert isinstance(wk_tensor, torch.Tensor)
            if wv_tensor is not None:
                assert isinstance(wv_tensor, torch.Tensor)
            if bq_tensor is not None:
                assert isinstance(bq_tensor, torch.Tensor)
            if bk_tensor is not None:
                assert isinstance(bk_tensor, torch.Tensor)
            if bv_tensor is not None:
                assert isinstance(bv_tensor, torch.Tensor)
            # RMS norm (Gemma): ln1_b may be None, only ln1_w required
            if ln1_w is not None:
                assert isinstance(ln1_w, torch.Tensor)
                # Fold biases if present (RMS norm has none; missing QKV biases get zeros)
                if fold_biases and ln1_b is not None:
                    assert isinstance(ln1_b, torch.Tensor)
                    assert wq_tensor is not None
                    assert wk_tensor is not None
                    assert wv_tensor is not None
                    bq_tensor, bk_tensor, bv_tensor = ProcessWeights.fold_layer_norm_biases(
                        wq_tensor, wk_tensor, wv_tensor, bq_tensor, bk_tensor, bv_tensor, ln1_b
                    )
                    if keys["ln1_b"] in state_dict:
                        state_dict[keys["ln1_b"]] = torch.zeros_like(ln1_b)
                    alternate_b_key = (
                        keys["ln1_b"].replace("ln_1", "ln1")
                        if "ln_1" in keys["ln1_b"]
                        else keys["ln1_b"].replace("ln1", "ln_1")
                    )
                    if alternate_b_key != keys["ln1_b"] and alternate_b_key in state_dict:
                        state_dict[alternate_b_key] = torch.zeros_like(ln1_b)
                # Fold ln1_w; use (1+w) for rmsnorm_uses_offset (Gemma), then set to identity
                rmsnorm_uses_offset = getattr(cfg, "rmsnorm_uses_offset", False)
                effective_ln1_w = (1.0 + ln1_w) if rmsnorm_uses_offset else ln1_w
                if wk_tensor is not None and wv_tensor is not None:
                    wq_tensor, wk_tensor, wv_tensor = ProcessWeights.fold_layer_norm_weights(
                        wq_tensor, wk_tensor, wv_tensor, effective_ln1_w
                    )
                # Set ln1.w to identity: ones (standard) or zeros (rmsnorm_uses_offset)
                identity_val = (
                    torch.zeros_like(ln1_w) if rmsnorm_uses_offset else torch.ones_like(ln1_w)
                )
                if keys["ln1_w"] in state_dict:
                    state_dict[keys["ln1_w"]] = identity_val
                alternate_w_key = (
                    keys["ln1_w"].replace("ln_1", "ln1")
                    if "ln_1" in keys["ln1_w"]
                    else keys["ln1_w"].replace("ln1", "ln_1")
                )
                if alternate_w_key != keys["ln1_w"] and alternate_w_key in state_dict:
                    state_dict[alternate_w_key] = identity_val
            if center_weights and wk_tensor is not None and (wv_tensor is not None):
                wq_tensor, wk_tensor, wv_tensor = ProcessWeights.center_attention_weights(
                    wq_tensor, wk_tensor, wv_tensor
                )
            state_dict = ProcessWeights._store_processed_attention_tensors(
                state_dict,
                keys,
                wq_tensor,
                wk_tensor,
                wv_tensor,
                bq_tensor,
                bk_tensor,
                bv_tensor,
                adapter,
                cfg,
                layer,
            )
        elif ln1_w is not None:
            assert isinstance(ln1_w, torch.Tensor)
            assert ln1_b is None or isinstance(ln1_b, torch.Tensor)
            assert isinstance(keys, dict)
            ProcessWeights._fold_short_conv_layer_norm(
                state_dict, cfg, layer, fold_biases, adapter, ln1_w, ln1_b, keys
            )

        # ln1_post.w (Gemma 2/3): keep original; independent post-attention normalization

        # Fold MLP LN: shared ln1 (Phi-2, GPT-J) or separate ln2 (Pythia)
        if getattr(cfg, "parallel_attn_mlp", False) and ln1_w is not None:
            # Check if a separate ln2 exists for this layer
            ln2_check_key = ProcessWeights._resolve_state_dict_key(
                state_dict,
                ProcessWeights._get_param_key(f"blocks.{layer_idx}.ln2.w", adapter),
                layer_idx,
            )
            if ln2_check_key in state_dict:
                # Separate ln2 (e.g., GPT-NeoX/Pythia) — fold ln2 → MLP normally
                state_dict = ProcessWeights._fold_mlp_layer_norm(
                    state_dict, cfg, layer, fold_biases, center_weights, adapter
                )
            else:
                # Shared ln1 (e.g., Phi-2, GPT-J) — fold ln1 → MLP via override
                assert isinstance(ln1_w, torch.Tensor)
                assert ln1_b is None or isinstance(ln1_b, torch.Tensor)
                state_dict = ProcessWeights._fold_mlp_layer_norm(
                    state_dict,
                    cfg,
                    layer,
                    fold_biases,
                    center_weights,
                    adapter,
                    override_ln_w=ln1_w,
                    override_ln_b=ln1_b,
                )
        else:
            state_dict = ProcessWeights._fold_mlp_layer_norm(
                state_dict, cfg, layer, fold_biases, center_weights, adapter
            )

        return state_dict

    @staticmethod
    def _fold_mlp_layer_norm(
        state_dict: Dict[str, torch.Tensor],
        cfg,
        layer: int,
        fold_biases: bool,
        center_weights: bool,
        adapter,
        override_ln_w: Optional[torch.Tensor] = None,
        override_ln_b: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Fold LayerNorm into MLP layer.

        Args:
            state_dict: The state dictionary to process (modified in place)
            cfg: Model configuration object
            layer: The layer index to process
            fold_biases: Whether to fold LayerNorm biases
            center_weights: Whether to center weights after folding
            adapter: Optional architecture adapter for parameter key translation
            override_ln_w: Override LN weight tensor. Used for parallel architectures
                where MLP reads from ln1 (same as attention) instead of a separate ln2.
            override_ln_b: Override LN bias tensor. Used with override_ln_w.
        """
        if getattr(cfg, "attn_only", False):
            return state_dict

        mlp_b_in_key = ProcessWeights._resolve_state_dict_key(
            state_dict, ProcessWeights._get_param_key(f"blocks.{layer}.mlp.b_in", adapter), layer
        )
        mlp_W_in_key = ProcessWeights._resolve_state_dict_key(
            state_dict, ProcessWeights._get_param_key(f"blocks.{layer}.mlp.W_in", adapter), layer
        )
        mlp_W_gate_key = (
            ProcessWeights._resolve_state_dict_key(
                state_dict,
                ProcessWeights._get_param_key(f"blocks.{layer}.mlp.W_gate", adapter),
                layer,
            )
            if getattr(cfg, "gated_mlp", False)
            else None
        )
        mlp_b_gate_key = (
            ProcessWeights._resolve_state_dict_key(
                state_dict,
                ProcessWeights._get_param_key(f"blocks.{layer}.mlp.b_gate", adapter),
                layer,
            )
            if getattr(cfg, "gated_mlp", False)
            else None
        )

        # For parallel architectures, ln1 values are passed via override params.
        # Otherwise, look up ln2 from the state dict.
        ln2_w: Optional[torch.Tensor]
        ln2_b: Optional[torch.Tensor]
        if override_ln_w is not None:
            ln2_w = override_ln_w
            ln2_b = override_ln_b
            ln2_w_key = None  # No state dict key to zero out (already done by attention folding)
            ln2_b_key = None
            has_ln = True
        else:
            ln2_b_key = ProcessWeights._resolve_state_dict_key(
                state_dict, ProcessWeights._get_param_key(f"blocks.{layer}.ln2.b", adapter), layer
            )
            ln2_w_key = ProcessWeights._resolve_state_dict_key(
                state_dict, ProcessWeights._get_param_key(f"blocks.{layer}.ln2.w", adapter), layer
            )
            has_ln = ln2_w_key in state_dict
            ln2_w = state_dict.get(ln2_w_key) if has_ln else None
            ln2_b = state_dict.get(ln2_b_key) if has_ln else None

        # CRITICAL FIX: For RMS norm (Gemma), ln2_b doesn't exist. Only require ln2_w!
        if has_ln and ln2_w is not None:
            # MoE layers: fold ln2 into router gate and each expert's W_in/W_gate
            if getattr(cfg, "num_experts", None) is not None and cfg.num_experts > 0:
                # Every expert reads ln2's output, so folding into only some of them
                # would change the model — collect them all before touching anything.
                expert_keys = [
                    key
                    for e in range(cfg.num_experts)
                    for suffix in ("W_in.weight", "W_gate.weight")
                    for key in (
                        ProcessWeights._resolve_state_dict_key(
                            state_dict, f"blocks.{layer}.mlp.experts.{e}.{suffix}", layer
                        ),
                    )
                    if key in state_dict
                ]
                if expert_keys:
                    if ln2_b is not None:
                        # Folding the gain without folding ln2_b into router/expert biases
                        # would change the layer's output.
                        return state_dict
                    rmsnorm_uses_offset = getattr(cfg, "rmsnorm_uses_offset", False)
                    acc_dtype = torch.float64 if ln2_w.dtype == torch.float64 else torch.float32
                    effective_ln2_w = (
                        (1.0 + ln2_w.to(acc_dtype)) if rmsnorm_uses_offset else ln2_w.to(acc_dtype)
                    )
                    router_key = ProcessWeights._resolve_state_dict_key(
                        state_dict, f"blocks.{layer}.mlp.W_gate.weight", layer
                    )
                    target_keys = ([router_key] if router_key in state_dict else []) + expert_keys
                    for key in target_keys:
                        weight = state_dict[key]
                        mul_dtype = (
                            torch.float64
                            if (
                                weight.dtype == torch.float64
                                or effective_ln2_w.dtype == torch.float64
                            )
                            else torch.float32
                        )
                        state_dict[key] = (
                            weight.to(mul_dtype)
                            * effective_ln2_w.to(dtype=mul_dtype, device=weight.device)[None, :]
                        ).to(dtype=weight.dtype)
                    if ln2_w_key is not None:
                        identity_ln2 = (
                            torch.zeros_like(ln2_w)
                            if rmsnorm_uses_offset
                            else torch.ones_like(ln2_w)
                        )
                        state_dict[ln2_w_key] = identity_ln2
                        alternate_ln2_w_key = (
                            ln2_w_key.replace("ln_2", "ln2")
                            if "ln_2" in ln2_w_key
                            else ln2_w_key.replace("ln2", "ln_2")
                        )
                        if alternate_ln2_w_key != ln2_w_key and alternate_ln2_w_key in state_dict:
                            state_dict[alternate_ln2_w_key] = identity_ln2.clone()
                    return state_dict

                # A dense layer of an interleaved stack (Llama4, Laguna, LLaDA2-MoE,
                # LFM2-MoE) parks its gated MLP under dense_in/dense_gate and has no
                # experts of its own, so it folds exactly like a non-MoE layer. Anything
                # else here is a sparse layer whose expert weights this state dict does
                # not carry — leave its ln2 alone rather than fold half the readers.
                if not mlp_W_in_key.endswith(".mlp.dense_in.weight"):
                    return state_dict

            mlp_W_in = ProcessWeights.convert_tensor_to_tl_format(
                mlp_W_in_key, state_dict, state_dict.get(mlp_W_in_key), cfg, adapter, layer
            )
            assert mlp_W_in is not None, f"MLP W_in not found at key {mlp_W_in_key}"
            # rmsnorm_uses_offset: effective scale is (1+w), identity is 0.0
            rmsnorm_uses_offset = getattr(cfg, "rmsnorm_uses_offset", False)
            effective_ln2_w = (1.0 + ln2_w) if rmsnorm_uses_offset else ln2_w
            model_axis = ProcessWeights._mlp_model_axis(
                mlp_W_in_key, mlp_W_in, effective_ln2_w.shape[0], adapter, reads_residual=True
            )
            if model_axis == 1:
                ln2_w_broadcast = effective_ln2_w[None, :]
                sum_dim = -1
                if ln2_b is not None:
                    ln2_b_broadcast = ln2_b[None, :]
            elif model_axis == 0:
                ln2_w_broadcast = effective_ln2_w[:, None]
                sum_dim = -2
                if ln2_b is not None:
                    ln2_b_broadcast = ln2_b[:, None]
            else:
                raise ValueError(
                    f"Cannot broadcast MLP weight {mlp_W_in.shape} with layer norm weight {effective_ln2_w.shape}"
                )
            # Only fold biases if they exist (LayerNorm). RMS norm has no biases.
            if fold_biases and ln2_b is not None:
                mlp_b_in = ProcessWeights.convert_tensor_to_tl_format(
                    mlp_b_in_key, state_dict, state_dict.get(mlp_b_in_key), cfg, adapter, layer
                )
                ln2_b_folded = (mlp_W_in * ln2_b_broadcast).sum(sum_dim)
                if mlp_b_in is not None:
                    new_mlp_b_in = mlp_b_in + ln2_b_folded
                else:
                    # MLP has no bias — create one from the folded LN bias
                    new_mlp_b_in = ln2_b_folded
                state_dict[mlp_b_in_key] = ProcessWeights.convert_tensor_to_hf_format(
                    mlp_b_in_key, new_mlp_b_in, cfg, adapter, layer
                )
                # Set ln2.b to zero (skip for parallel override — ln1 already zeroed)
                if ln2_b_key is not None:
                    state_dict[ln2_b_key] = torch.zeros_like(ln2_b)
                    alternate_ln2_b_key = (
                        ln2_b_key.replace("ln_2", "ln2")
                        if "ln_2" in ln2_b_key
                        else ln2_b_key.replace("ln2", "ln_2")
                    )
                    if alternate_ln2_b_key != ln2_b_key and alternate_ln2_b_key in state_dict:
                        state_dict[alternate_ln2_b_key] = torch.zeros_like(ln2_b)
            new_mlp_W_in = mlp_W_in * ln2_w_broadcast
            state_dict[mlp_W_in_key] = ProcessWeights.convert_tensor_to_hf_format(
                mlp_W_in_key, new_mlp_W_in, cfg, adapter, layer
            )
            if getattr(cfg, "gated_mlp", False) and mlp_W_gate_key is not None:
                mlp_W_gate = ProcessWeights.convert_tensor_to_tl_format(
                    mlp_W_gate_key, state_dict, state_dict.get(mlp_W_gate_key), cfg, adapter, layer
                )
                # Combined gate+up (OpenELM): no separate gate, already folded above
                if mlp_W_gate is not None:
                    new_mlp_W_gate = mlp_W_gate * ln2_w_broadcast
                    state_dict[mlp_W_gate_key] = ProcessWeights.convert_tensor_to_hf_format(
                        mlp_W_gate_key, new_mlp_W_gate, cfg, adapter, layer
                    )
                    # Also fold ln2 bias into gate bias (mirrors the in-proj bias folding above)
                    if fold_biases and ln2_b is not None and mlp_b_gate_key is not None:
                        mlp_b_gate = ProcessWeights.convert_tensor_to_tl_format(
                            mlp_b_gate_key,
                            state_dict,
                            state_dict.get(mlp_b_gate_key),
                            cfg,
                            adapter,
                            layer,
                        )
                        ln2_b_gate_folded = (mlp_W_gate * ln2_b_broadcast).sum(sum_dim)
                        if mlp_b_gate is not None:
                            new_mlp_b_gate = mlp_b_gate + ln2_b_gate_folded
                        else:
                            new_mlp_b_gate = ln2_b_gate_folded
                        state_dict[mlp_b_gate_key] = ProcessWeights.convert_tensor_to_hf_format(
                            mlp_b_gate_key, new_mlp_b_gate, cfg, adapter, layer
                        )
            # After folding, set ln2.w to identity (skip for parallel override —
            # ln1 was already set to identity by the attention folding code).
            if ln2_w_key is not None:
                identity_ln2 = (
                    torch.zeros_like(ln2_w) if rmsnorm_uses_offset else torch.ones_like(ln2_w)
                )
                state_dict[ln2_w_key] = identity_ln2
                alternate_ln2_w_key = (
                    ln2_w_key.replace("ln_2", "ln2")
                    if "ln_2" in ln2_w_key
                    else ln2_w_key.replace("ln2", "ln_2")
                )
                if alternate_ln2_w_key != ln2_w_key and alternate_ln2_w_key in state_dict:
                    state_dict[alternate_ln2_w_key] = identity_ln2
        if center_weights and mlp_W_in_key in state_dict:
            mlp_W_in_centered = ProcessWeights.convert_tensor_to_tl_format(
                mlp_W_in_key, state_dict, state_dict.get(mlp_W_in_key), cfg, adapter, layer
            )
            assert mlp_W_in_centered is not None, f"MLP W_in not found at key {mlp_W_in_key}"
            # Center along d_model: TL [d_model, d_mlp] or HF [d_mlp, d_model]
            d_model = cfg.d_model if cfg is not None else None
            model_axis = ProcessWeights._mlp_model_axis(
                mlp_W_in_key, mlp_W_in_centered, d_model, adapter, reads_residual=True
            )
            if model_axis == 0:
                # TL format [d_model, d_mlp]
                mlp_W_in_centered = mlp_W_in_centered - mlp_W_in_centered.mean(0, keepdim=True)
            elif model_axis == 1:
                # HF format [d_mlp, d_model]
                mlp_W_in_centered = mlp_W_in_centered - mlp_W_in_centered.mean(-1, keepdim=True)
            else:
                # Fallback: assume TL format
                mlp_W_in_centered = mlp_W_in_centered - mlp_W_in_centered.mean(0, keepdim=True)
            state_dict[mlp_W_in_key] = ProcessWeights.convert_tensor_to_hf_format(
                mlp_W_in_key, mlp_W_in_centered, cfg, adapter, layer
            )
        if getattr(cfg, "act_fn", None) is not None and cfg.act_fn.startswith("solu"):
            mlp_b_out_key = ProcessWeights._get_param_key(f"blocks.{layer}.mlp.b_out", adapter)
            mlp_W_out_key = ProcessWeights._get_param_key(f"blocks.{layer}.mlp.W_out", adapter)
            mlp_ln_b_key = ProcessWeights._get_param_key(f"blocks.{layer}.mlp.ln.b", adapter)
            mlp_ln_w_key = ProcessWeights._get_param_key(f"blocks.{layer}.mlp.ln.w", adapter)

            mlp_b_out = ProcessWeights.convert_tensor_to_tl_format(
                mlp_b_out_key, state_dict, state_dict.get(mlp_b_out_key), cfg, adapter, layer
            )
            mlp_W_out = ProcessWeights.convert_tensor_to_tl_format(
                mlp_W_out_key, state_dict, state_dict.get(mlp_W_out_key), cfg, adapter, layer
            )
            mlp_ln_b = state_dict.get(mlp_ln_b_key)
            mlp_ln_w = state_dict.get(mlp_ln_w_key)
            assert mlp_b_out is not None, f"MLP b_out not found at key {mlp_b_out_key}"
            assert mlp_W_out is not None, f"MLP W_out not found at key {mlp_W_out_key}"
            assert mlp_ln_b is not None, f"MLP ln.b not found at key {mlp_ln_b_key}"
            assert mlp_ln_w is not None, f"MLP ln.w not found at key {mlp_ln_w_key}"

            # TL keys hold W_out as [d_mlp, d_model]; nn.Linear bridges hold [d_model, d_mlp].
            # The fold and the centering must use the same neuron axis, so resolve it once.
            d_mlp = mlp_ln_w.shape[0]
            if mlp_W_out.shape[0] == d_mlp and mlp_W_out.shape[-1] != d_mlp:
                neuron_dim = 0
            elif mlp_W_out.shape[-1] == d_mlp and mlp_W_out.shape[0] != d_mlp:
                neuron_dim = -1
            else:
                raise ValueError(
                    f"Cannot resolve the neuron axis of MLP W_out {tuple(mlp_W_out.shape)} "
                    f"against the mid-MLP LayerNorm (d_mlp={d_mlp}) at layer {layer}."
                )
            ln_shape = (-1, 1) if neuron_dim == 0 else (1, -1)

            if fold_biases:
                new_mlp_b_out = mlp_b_out + (mlp_W_out * mlp_ln_b.reshape(ln_shape)).sum(neuron_dim)
                state_dict[mlp_b_out_key] = ProcessWeights.convert_tensor_to_hf_format(
                    mlp_b_out_key, new_mlp_b_out, cfg, adapter, layer
                )
                if mlp_ln_b_key in state_dict:
                    state_dict[mlp_ln_b_key] = torch.zeros_like(mlp_ln_b)

            new_mlp_W_out = mlp_W_out * mlp_ln_w.reshape(ln_shape)

            if center_weights:
                # The folded mid-MLP LayerNorm emits activations that are mean-zero across
                # neurons, so a per-row constant along that axis never reaches the output.
                new_mlp_W_out = new_mlp_W_out - new_mlp_W_out.mean(neuron_dim, keepdim=True)

            state_dict[mlp_W_out_key] = ProcessWeights.convert_tensor_to_hf_format(
                mlp_W_out_key, new_mlp_W_out, cfg, adapter, layer
            )

            if mlp_ln_w_key in state_dict:
                state_dict[mlp_ln_w_key] = torch.ones_like(mlp_ln_w)

        # ln2_post.w (Gemma 2/3): keep original; independent post-MLP normalization

        return state_dict

    @staticmethod
    def _store_processed_attention_tensors(
        state_dict: Dict[str, torch.Tensor],
        keys: Dict[str, str],
        wq_tensor: Optional[torch.Tensor],
        wk_tensor: Optional[torch.Tensor],
        wv_tensor: Optional[torch.Tensor],
        bq_tensor: Optional[torch.Tensor],
        bk_tensor: Optional[torch.Tensor],
        bv_tensor: Optional[torch.Tensor],
        adapter,
        cfg,
        layer: int,
    ) -> Dict[str, torch.Tensor]:
        """Store processed attention tensors back to state dict in appropriate format.

        Args:
            state_dict: The state dictionary to update (modified in place)
            keys: Dictionary mapping tensor names to state dict keys
            wq_tensor, wk_tensor, wv_tensor: Processed attention weight tensors
            bq_tensor, bk_tensor, bv_tensor: Processed attention bias tensors
            adapter: Optional architecture adapter for parameter key translation
            cfg: Model configuration object
            layer: The layer index
        """
        if wq_tensor is None:
            return state_dict
        wq_key = keys["W_Q"]
        wk_key = keys["W_K"]
        wv_key = keys["W_V"]
        bq_key = keys["b_Q"]
        bk_key = keys["b_K"]
        bv_key = keys["b_V"]

        # Store processed tensors directly in 3D format (set_processed_weights will flatten to 2D)
        if wq_tensor is None or wk_tensor is None or wv_tensor is None:
            raise ValueError(f"Required attention weights missing for layer {layer}")
        state_dict[wq_key] = ProcessWeights.convert_tensor_to_hf_format(
            wq_key, wq_tensor, cfg, adapter, layer_idx=layer
        )
        state_dict[wk_key] = ProcessWeights.convert_tensor_to_hf_format(
            wk_key, wk_tensor, cfg, adapter, layer_idx=layer
        )
        state_dict[wv_key] = ProcessWeights.convert_tensor_to_hf_format(
            wv_key, wv_tensor, cfg, adapter, layer_idx=layer
        )
        if bq_tensor is not None:
            state_dict[bq_key] = ProcessWeights.convert_tensor_to_hf_format(
                bq_key, bq_tensor, cfg, adapter, layer_idx=layer
            )
        if bk_tensor is not None:
            state_dict[bk_key] = ProcessWeights.convert_tensor_to_hf_format(
                bk_key, bk_tensor, cfg, adapter, layer_idx=layer
            )
        if bv_tensor is not None:
            state_dict[bv_key] = ProcessWeights.convert_tensor_to_hf_format(
                bv_key, bv_tensor, cfg, adapter, layer_idx=layer
            )

        return state_dict

    @staticmethod
    def _unembed_model_axis(weight: torch.Tensor, d_model: Optional[int], adapter=None) -> int:
        """Resolve the hidden axis after conversion, including square readouts."""
        if adapter is not None:
            conversions = getattr(adapter, "weight_processing_conversions", None) or {}
            conversion = conversions.get("unembed.weight", conversions.get("unembed"))
            if ProcessWeights._conversion_transposes(conversion):
                # Transposing HF [d_vocab, d_model] yields TL [d_model, d_vocab].
                return 0
        if d_model is not None and weight.shape[0] != weight.shape[1]:
            if weight.shape[0] == d_model:
                return 0
            if weight.shape[1] == d_model:
                return 1
            raise ValueError(f"Unembedding shape {weight.shape} has no d_model={d_model} axis")
        # Without conversion metadata, Bridge weights are HF; adapter-free inputs are TL.
        return 0 if adapter is None else 1

    @staticmethod
    def _conversion_transposes(conversion: Any) -> bool:
        """Whether a weight conversion swaps the two axes of a 2-D weight."""
        if isinstance(conversion, ParamProcessingConversion):
            conversion = conversion.tensor_conversion
        if isinstance(conversion, TransposeTensorConversion):
            return True
        if isinstance(conversion, ChainTensorConversion):
            # Two transposes cancel.
            return (
                sum(ProcessWeights._conversion_transposes(c) for c in conversion.conversions) % 2
                == 1
            )
        return False

    @staticmethod
    def _mlp_model_axis(
        key: str, weight: torch.Tensor, d_model: Optional[int], adapter, reads_residual: bool
    ) -> Optional[int]:
        """d_model axis of a dense MLP weight after conversion, or None; square ones use layout."""
        if d_model is None:
            return None
        if weight.shape[0] != weight.shape[1]:
            if weight.shape[0] == d_model:
                return 0
            if weight.shape[1] == d_model:
                return 1
            return None
        if weight.shape[0] != d_model:
            return None
        tl_axis = 0 if reads_residual else 1
        if adapter is None:
            return tl_axis
        conversions = getattr(adapter, "weight_processing_conversions", None) or {}
        placeholder = re.sub(r"blocks\.(\d+)\.", "blocks.{i}.", key)
        conversion = conversions.get(
            placeholder, conversions.get(placeholder.removesuffix(".weight"))
        )
        if ProcessWeights._conversion_transposes(conversion):
            return tl_axis
        if key in getattr(adapter, "_in_out_weight_keys", ()):
            return tl_axis
        return 1 - tl_axis

    @staticmethod
    def _fold_unembed_layer_norm(
        state_dict: Dict[str, torch.Tensor], cfg, fold_biases: bool, center_weights: bool, adapter
    ) -> Dict[str, torch.Tensor]:
        """Fold LayerNorm into unembedding layer.

        Args:
            state_dict: The state dictionary to process (modified in place)
            cfg: Model configuration object
            fold_biases: Whether to fold LayerNorm biases
            center_weights: Whether to center weights after folding
            adapter: Optional architecture adapter for parameter key translation
        """
        unembed_b_U_key = ProcessWeights._get_param_key("unembed.b_U", adapter)
        unembed_W_U_key = ProcessWeights._get_param_key("unembed.W_U", adapter)
        ln_final_b_key = ProcessWeights._get_param_key("ln_final.b", adapter)
        ln_final_w_key = ProcessWeights._get_param_key("ln_final.w", adapter)

        # Skip layer norm folding if ln_final doesn't exist
        # (e.g., encoder-decoder models like T5 have encoder_ln_final/decoder_ln_final instead)
        if ln_final_w_key not in state_dict:
            return state_dict

        has_unembed_bias = unembed_b_U_key in state_dict
        unembed_weight = ProcessWeights.convert_tensor_to_tl_format(
            unembed_W_U_key, state_dict, state_dict.get(unembed_W_U_key), cfg, adapter, None
        )
        ln_weight = state_dict[ln_final_w_key]
        assert unembed_weight is not None, f"Unembed weight not found at key {unembed_W_U_key}"
        # rmsnorm_uses_offset: effective scale is (1+w), identity is 0.0
        rmsnorm_uses_offset = getattr(cfg, "rmsnorm_uses_offset", False)
        effective_ln_weight = (1.0 + ln_weight) if rmsnorm_uses_offset else ln_weight
        if len(unembed_weight.shape) == 2 and len(ln_weight.shape) == 1:
            model_axis = ProcessWeights._unembed_model_axis(unembed_weight, len(ln_weight), adapter)
            if model_axis == 0:
                new_unembed_weight = unembed_weight * effective_ln_weight[:, None]
            else:
                new_unembed_weight = unembed_weight * effective_ln_weight[None, :]
        else:
            raise ValueError(
                f"Unexpected tensor shapes: unembedding {unembed_weight.shape}, layer norm {ln_weight.shape}"
            )
        state_dict[unembed_W_U_key] = ProcessWeights.convert_tensor_to_hf_format(
            unembed_W_U_key, new_unembed_weight, cfg, adapter, None
        )
        # Set ln_final.w to identity: zeros (rmsnorm_uses_offset) or ones (standard)
        identity_val = (
            torch.zeros_like(ln_weight) if rmsnorm_uses_offset else torch.ones_like(ln_weight)
        )
        if ln_final_w_key in state_dict:
            state_dict[ln_final_w_key] = identity_val
        alternate_final_w_key = (
            ln_final_w_key.replace("ln_f", "ln_final")
            if "ln_f" in ln_final_w_key
            else ln_final_w_key.replace("ln_final", "ln_f")
        )
        if alternate_final_w_key != ln_final_w_key and alternate_final_w_key in state_dict:
            state_dict[alternate_final_w_key] = identity_val
        # RMSNorm outputs are not zero-mean, so centering would change predictions.
        if center_weights and not getattr(cfg, "final_rms", False):
            unembed_weight_centered = ProcessWeights.convert_tensor_to_tl_format(
                unembed_W_U_key, state_dict, state_dict.get(unembed_W_U_key), cfg, adapter, None
            )
            assert (
                unembed_weight_centered is not None
            ), f"Unembed weight not found at key {unembed_W_U_key}"
            if len(unembed_weight_centered.shape) == 2:
                model_axis = ProcessWeights._unembed_model_axis(
                    unembed_weight_centered, len(ln_weight), adapter
                )
                unembed_weight_centered = unembed_weight_centered - unembed_weight_centered.mean(
                    model_axis, keepdim=True
                )
                state_dict[unembed_W_U_key] = ProcessWeights.convert_tensor_to_hf_format(
                    unembed_W_U_key, unembed_weight_centered, cfg, adapter, None
                )
            else:
                raise ValueError(
                    f"Unexpected unembedding weight shape: {unembed_weight_centered.shape}"
                )

        return state_dict

    @staticmethod
    def _fold_final_rms_bias(
        state_dict: Dict[str, torch.Tensor], cfg, fold_biases: bool, adapter
    ) -> Dict[str, torch.Tensor]:
        """Fold final RMS bias into unembedding (separate from regular unembed folding).

        Args:
            state_dict: The state dictionary to process (modified in place)
            cfg: Model configuration object
            fold_biases: Whether to fold LayerNorm biases
            adapter: Optional architecture adapter for parameter key translation
        """
        unembed_b_U_key = ProcessWeights._get_param_key("unembed.b_U", adapter)
        unembed_W_U_key = ProcessWeights._get_param_key("unembed.W_U", adapter)
        ln_final_b_key = ProcessWeights._get_param_key("ln_final.b", adapter)
        has_unembed_bias = unembed_b_U_key in state_dict
        has_ln_final_bias = ln_final_b_key in state_dict
        if (
            not getattr(cfg, "final_rms", False)
            and fold_biases
            and has_unembed_bias
            and has_ln_final_bias
        ):
            unembed_weight = ProcessWeights.convert_tensor_to_tl_format(
                unembed_W_U_key, state_dict, state_dict.get(unembed_W_U_key), cfg, adapter, None
            )
            ln_bias = state_dict[ln_final_b_key]
            assert unembed_weight is not None, f"Unembed weight not found at key {unembed_W_U_key}"
            if len(unembed_weight.shape) == 2 and len(ln_bias.shape) == 1:
                model_axis = ProcessWeights._unembed_model_axis(
                    unembed_weight, len(ln_bias), adapter
                )
                if model_axis == 0:
                    bias_contribution = (unembed_weight * ln_bias[:, None]).sum(dim=-2)
                else:
                    bias_contribution = (unembed_weight * ln_bias[None, :]).sum(dim=-1)
            else:
                raise ValueError(
                    f"Unexpected tensor shapes: unembedding {unembed_weight.shape}, layer norm bias {ln_bias.shape}"
                )
            unembed_b_U = ProcessWeights.convert_tensor_to_tl_format(
                unembed_b_U_key, state_dict, state_dict.get(unembed_b_U_key), cfg, adapter, None
            )
            assert unembed_b_U is not None, f"Unembed bias not found at key {unembed_b_U_key}"
            new_unembed_b_U = unembed_b_U + bias_contribution
            state_dict[unembed_b_U_key] = ProcessWeights.convert_tensor_to_hf_format(
                unembed_b_U_key, new_unembed_b_U, cfg, adapter, None
            )
            if ln_final_b_key in state_dict:
                state_dict[ln_final_b_key] = torch.zeros_like(ln_bias)
            alternate_final_b_key = (
                ln_final_b_key.replace("ln_f", "ln_final")
                if "ln_f" in ln_final_b_key
                else ln_final_b_key.replace("ln_final", "ln_f")
            )
            if alternate_final_b_key != ln_final_b_key and alternate_final_b_key in state_dict:
                state_dict[alternate_final_b_key] = torch.zeros_like(ln_bias)

        return state_dict

    @staticmethod
    def fold_layer_norm(
        state_dict: Dict[str, torch.Tensor],
        cfg,
        fold_biases: bool = True,
        center_weights: bool = True,
        adapter=None,
    ) -> Dict[str, torch.Tensor]:
        """Fold Layer Norm. Can also be used to fold RMS Norm, when fold_biases and center_weights are set to False.

        Takes in a state dict from a pretrained model, formatted to be consistent with
        HookedTransformer but with LayerNorm weights and biases. Folds these into the neighbouring
        weights. See further_comments.md for more details.

        Args:
            state_dict (Dict[str, torch.Tensor]): State dict of pretrained model.
            cfg: Model configuration object with n_layers, n_key_value_heads, etc.
            fold_biases (bool): Enables folding of LN biases. Should be disabled when RMS Norm is used.
            center_weights (bool): Enables the centering of weights after folding in LN. Should be disabled when RMS Norm is used.
            adapter: Optional architecture adapter for parameter key translation.

        Returns:
            Dict[str, torch.Tensor]: Modified state dict with LayerNorm folded into linear layers.
        """
        # Make a deep copy to avoid modifying the original
        state_dict = {
            k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in state_dict.items()
        }
        gqa = "" if getattr(cfg, "n_key_value_heads", None) is None else "_"
        for l in range(cfg.n_layers):
            state_dict = ProcessWeights._fold_layer(
                state_dict, cfg, l, fold_biases, center_weights, adapter, gqa
            )
        state_dict = ProcessWeights._fold_final_rms_bias(state_dict, cfg, fold_biases, adapter)
        state_dict = ProcessWeights._fold_unembed_layer_norm(
            state_dict, cfg, fold_biases, center_weights, adapter
        )
        return state_dict

    @staticmethod
    def fold_final_layer_norm(
        state_dict: Dict[str, torch.Tensor], cfg, adapter=None
    ) -> Dict[str, torch.Tensor]:
        """Fold ``ln_final`` into the unembedding and leave every block norm as it is.

        For architectures whose block norms cannot be folded (post-norm blocks, joint
        projections) but whose ``ln_final`` is read only by the unembedding.
        """
        is_layer_norm = getattr(cfg, "normalization_type", "LN") in ["LN", "LNPre"]
        state_dict = dict(state_dict)
        state_dict = ProcessWeights._fold_final_rms_bias(state_dict, cfg, is_layer_norm, adapter)
        return ProcessWeights._fold_unembed_layer_norm(
            state_dict, cfg, is_layer_norm, is_layer_norm, adapter
        )

    @staticmethod
    def fold_layer_norm_with_layout(
        state_dict: Dict[str, torch.Tensor], layout: ResidualLayout, center_weights: bool = True
    ) -> Dict[str, torch.Tensor]:
        """Fold each norm into the linears ``layout.norm_readers`` lists for it.

        A reader computes ``W(γ ⊙ x̂ + β) + b = (W diag γ) x̂ + (b + Wβ)``, so γ and β move
        into the reader and the norm keeps only the normalization (γ = 1, β = 0); a
        bias-free reader gets a created bias. For LayerNorm, x̂ has zero mean, so the
        reader's weights are also centered over their input axis (``center_weights``).
        """
        state_dict = dict(state_dict)
        for norm, readers in layout.norm_readers.items():
            gamma = state_dict[f"{norm}.weight"]
            beta = state_dict.get(f"{norm}.bias")
            for reader in readers:
                weight = state_dict[f"{reader}.weight"]
                if beta is not None:
                    # Dropping Wβ on a bias-free key would keep logits but offset hook_k.
                    bias_key = f"{reader}.bias"
                    state_dict[bias_key] = state_dict.get(bias_key, 0) + weight @ beta
                weight = weight * gamma
                if center_weights:
                    weight = weight - weight.mean(dim=1, keepdim=True)
                state_dict[f"{reader}.weight"] = weight
            state_dict[f"{norm}.weight"] = torch.ones_like(gamma)
            if beta is not None:
                state_dict[f"{norm}.bias"] = torch.zeros_like(beta)
        return state_dict

    @staticmethod
    def center_writing_weights_with_layout(
        state_dict: Dict[str, torch.Tensor], layout: ResidualLayout
    ) -> Dict[str, torch.Tensor]:
        """Center every write ``layout`` lists over d_model. The streams are read only
        through LayerNorms, which remove the mean, so the output is unchanged."""
        state_dict = dict(state_dict)
        for writer in layout.residual_writers:
            weight = state_dict[f"{writer}.weight"]
            state_dict[f"{writer}.weight"] = weight - weight.mean(dim=0, keepdim=True)
            bias_key = f"{writer}.bias"
            if bias_key in state_dict:
                state_dict[bias_key] = state_dict[bias_key] - state_dict[bias_key].mean()
        for table in layout.embedding_writers:
            weight = state_dict[f"{table}.weight"]
            state_dict[f"{table}.weight"] = weight - weight.mean(dim=1, keepdim=True)
        return state_dict

    @staticmethod
    def fold_value_biases_with_layout(
        state_dict: Dict[str, torch.Tensor], layout: ResidualLayout, center_outputs: bool = False
    ) -> Dict[str, torch.Tensor]:
        """Move each attention's value bias into its output bias. Attention weights sum
        to 1, so the value bias reaches the output unchanged, as ``W_O b_V``."""
        state_dict = dict(state_dict)
        for value, output in layout.value_output_pairs:
            value_bias = state_dict.get(f"{value}.bias")
            if value_bias is None:
                continue
            output_bias_key = f"{output}.bias"
            if output_bias_key not in state_dict:
                raise ValueError(f"{output} has no bias to receive the value bias of {value}.")
            output_bias = state_dict[output_bias_key] + state_dict[f"{output}.weight"] @ value_bias
            if center_outputs:
                output_bias = output_bias - output_bias.mean()
            state_dict[output_bias_key] = output_bias
            state_dict[f"{value}.bias"] = torch.zeros_like(value_bias)
        return state_dict

    @staticmethod
    def center_writing_weights(
        state_dict: Dict[str, torch.Tensor], cfg, adapter=None
    ) -> Dict[str, torch.Tensor]:
        """Center Writing Weights.

        Centers the weights of the model that write to the residual stream - W_out, W_E, W_pos and
        W_out. This is done by subtracting the mean of the weights from the weights themselves. This
        is done in-place. See fold_layer_norm for more details.

        Args:
            state_dict (Dict[str, torch.Tensor]): State dict of the model.
            cfg: Model configuration object.
            adapter: Optional architecture adapter for parameter key translation.

        Returns:
            Dict[str, torch.Tensor]: Modified state dict with centered writing weights.
        """
        # Post-norm models leave the first attention's input un-normed, so centering
        # the embedding would shift a residual stream nothing re-normalizes.
        architecture = getattr(cfg, "original_architecture", None)
        if architecture in POST_NORM_ARCHITECTURES:
            print(f"Not centering embedding weights for {architecture}")
        else:
            # Make a deep copy to avoid modifying the original
            embed_W_E_key = ProcessWeights._get_param_key("embed.W_E", adapter)
            try:
                pos_embed_W_pos_key = (
                    ProcessWeights._get_param_key("pos_embed.W_pos", adapter)
                    if getattr(cfg, "positional_embedding_type", "standard")
                    not in ("rotary", "alibi", "none")
                    else None
                )
            except ValueError:
                pos_embed_W_pos_key = None
            if embed_W_E_key not in state_dict:
                raise KeyError(
                    f"Expected embedding key '{embed_W_E_key}' not found in state_dict. Available keys: {list(state_dict.keys())[:10]}..."
                )
            embed_W_E = ProcessWeights.convert_tensor_to_tl_format(
                embed_W_E_key, state_dict, state_dict.get(embed_W_E_key), cfg, adapter, None
            )
            assert embed_W_E is not None, f"Embedding not found at key {embed_W_E_key}"
            embed_W_E = embed_W_E - embed_W_E.mean(-1, keepdim=True)
            state_dict[embed_W_E_key] = ProcessWeights.convert_tensor_to_hf_format(
                embed_W_E_key, embed_W_E, cfg, adapter, None
            )

            if (
                getattr(cfg, "positional_embedding_type", "standard")
                not in ("rotary", "alibi", "none")
                and pos_embed_W_pos_key is not None
            ):
                if pos_embed_W_pos_key not in state_dict:
                    raise KeyError(
                        f"Expected positional embedding key '{pos_embed_W_pos_key}' not found in state_dict. Available keys: {list(state_dict.keys())[:10]}..."
                    )
                pos_embed_W_pos = ProcessWeights.convert_tensor_to_tl_format(
                    pos_embed_W_pos_key,
                    state_dict,
                    state_dict.get(pos_embed_W_pos_key),
                    cfg,
                    adapter,
                    None,
                )
                assert (
                    pos_embed_W_pos is not None
                ), f"Positional embedding not found at key {pos_embed_W_pos_key}"
                pos_embed_W_pos = pos_embed_W_pos - pos_embed_W_pos.mean(-1, keepdim=True)
                state_dict[pos_embed_W_pos_key] = ProcessWeights.convert_tensor_to_hf_format(
                    pos_embed_W_pos_key, pos_embed_W_pos, cfg, adapter, None
                )
        for l in range(cfg.n_layers):
            attn_W_O_key = ProcessWeights._get_param_key(f"blocks.{l}.attn.W_O", adapter)
            attn_b_O_key = ProcessWeights._get_param_key(f"blocks.{l}.attn.b_O", adapter)
            try:
                mlp_W_out_key = ProcessWeights._resolve_state_dict_key(
                    state_dict, ProcessWeights._get_param_key(f"blocks.{l}.mlp.W_out", adapter), l
                )
                mlp_b_out_key = ProcessWeights._resolve_state_dict_key(
                    state_dict, ProcessWeights._get_param_key(f"blocks.{l}.mlp.b_out", adapter), l
                )
            except ValueError:
                mlp_W_out_key = None
                mlp_b_out_key = None
            if attn_W_O_key in state_dict:
                attn_W_O = ProcessWeights.convert_tensor_to_tl_format(
                    attn_W_O_key, state_dict, state_dict.get(attn_W_O_key), cfg, adapter, l
                )
                assert attn_W_O is not None, f"Attention W_O not found at key {attn_W_O_key}"
                attn_W_O = attn_W_O - attn_W_O.mean(-1, keepdim=True)
                state_dict[attn_W_O_key] = ProcessWeights.convert_tensor_to_hf_format(
                    attn_W_O_key, attn_W_O, cfg, adapter, l
                )
                if attn_b_O_key in state_dict:
                    attn_b_O = ProcessWeights.convert_tensor_to_tl_format(
                        attn_b_O_key, state_dict, state_dict.get(attn_b_O_key), cfg, adapter, l
                    )
                    assert attn_b_O is not None, f"Attention b_O not found at key {attn_b_O_key}"
                    attn_b_O = attn_b_O - attn_b_O.mean()
                    state_dict[attn_b_O_key] = ProcessWeights.convert_tensor_to_hf_format(
                        attn_b_O_key, attn_b_O, cfg, adapter, l
                    )
            if not getattr(cfg, "attn_only", False):
                is_moe = getattr(cfg, "num_experts", None) is not None and cfg.num_experts > 0
                if is_moe:
                    num_experts = cfg.num_experts
                    for e in range(num_experts):
                        expert_W_out_key = None
                        expert_b_out_key = None
                        expert_W_out_patterns = [
                            f"blocks.{l}.mlp.experts.{e}.W_out",
                            f"blocks.{l}.mlp.experts.{e}.W_out.weight",
                        ]
                        for pattern in expert_W_out_patterns:
                            if pattern in state_dict:
                                expert_W_out_key = pattern
                                break
                        if expert_W_out_key is None and adapter:
                            try:
                                candidate = ProcessWeights._get_param_key(
                                    f"blocks.{l}.mlp.experts.{e}.W_out", adapter
                                )
                                expert_W_out_key = ProcessWeights._resolve_state_dict_key(
                                    state_dict, candidate, l
                                )
                            except ValueError:
                                pass
                        if expert_W_out_key and expert_W_out_key in state_dict:
                            expert_W_out = ProcessWeights.convert_tensor_to_tl_format(
                                expert_W_out_key,
                                state_dict,
                                state_dict.get(expert_W_out_key),
                                cfg,
                                adapter,
                                l,
                            )
                            assert (
                                expert_W_out is not None
                            ), f"Expert W_out not found at key {expert_W_out_key}"
                            expert_W_out = expert_W_out - expert_W_out.mean(-1, keepdim=True)
                            state_dict[
                                expert_W_out_key
                            ] = ProcessWeights.convert_tensor_to_hf_format(
                                expert_W_out_key, expert_W_out, cfg, adapter, l
                            )
                        expert_b_out_patterns = [
                            f"blocks.{l}.mlp.experts.{e}.b_out",
                            f"blocks.{l}.mlp.experts.{e}.b_out.bias",
                        ]
                        for pattern in expert_b_out_patterns:
                            if pattern in state_dict:
                                expert_b_out_key = pattern
                                break
                        if expert_b_out_key is None and adapter:
                            try:
                                candidate = ProcessWeights._get_param_key(
                                    f"blocks.{l}.mlp.experts.{e}.b_out", adapter
                                )
                                expert_b_out_key = ProcessWeights._resolve_state_dict_key(
                                    state_dict, candidate, l
                                )
                            except ValueError:
                                pass
                        if expert_b_out_key and expert_b_out_key in state_dict:
                            expert_b_out = ProcessWeights.convert_tensor_to_tl_format(
                                expert_b_out_key,
                                state_dict,
                                state_dict.get(expert_b_out_key),
                                cfg,
                                adapter,
                                l,
                            )
                            assert (
                                expert_b_out is not None
                            ), f"Expert b_out not found at key {expert_b_out_key}"
                            expert_b_out = expert_b_out - expert_b_out.mean()
                            state_dict[
                                expert_b_out_key
                            ] = ProcessWeights.convert_tensor_to_hf_format(
                                expert_b_out_key, expert_b_out, cfg, adapter, l
                            )
                elif mlp_W_out_key is not None and mlp_W_out_key in state_dict:
                    mlp_W_out = ProcessWeights.convert_tensor_to_tl_format(
                        mlp_W_out_key, state_dict, state_dict.get(mlp_W_out_key), cfg, adapter, l
                    )
                    assert mlp_W_out is not None, f"MLP W_out not found at key {mlp_W_out_key}"
                    # Center along d_model dimension. In TL format W_out is [d_mlp, d_model]
                    # so d_model is dim=-1. But bridge adapters may keep HF format
                    # [d_model, d_mlp] where d_model is dim=0. Detect via cfg.d_model.
                    model_axis = ProcessWeights._mlp_model_axis(
                        mlp_W_out_key, mlp_W_out, cfg.d_model, adapter, reads_residual=False
                    )
                    if model_axis == 1:
                        mlp_W_out = mlp_W_out - mlp_W_out.mean(-1, keepdim=True)
                    elif model_axis == 0:
                        mlp_W_out = mlp_W_out - mlp_W_out.mean(0, keepdim=True)
                    else:
                        mlp_W_out = mlp_W_out - mlp_W_out.mean(-1, keepdim=True)
                    state_dict[mlp_W_out_key] = ProcessWeights.convert_tensor_to_hf_format(
                        mlp_W_out_key, mlp_W_out, cfg, adapter, l
                    )
                    if mlp_b_out_key is not None and mlp_b_out_key in state_dict:
                        mlp_b_out = ProcessWeights.convert_tensor_to_tl_format(
                            mlp_b_out_key,
                            state_dict,
                            state_dict.get(mlp_b_out_key),
                            cfg,
                            adapter,
                            l,
                        )
                        assert mlp_b_out is not None, f"MLP b_out not found at key {mlp_b_out_key}"
                        mlp_b_out = mlp_b_out - mlp_b_out.mean()
                        state_dict[mlp_b_out_key] = ProcessWeights.convert_tensor_to_hf_format(
                            mlp_b_out_key, mlp_b_out, cfg, adapter, l
                        )
        return state_dict

    @staticmethod
    def center_unembed(
        state_dict: Dict[str, torch.Tensor], cfg=None, adapter=None
    ) -> Dict[str, torch.Tensor]:
        """Center the unembedding weights W_U.

        This is done by subtracting the mean of the weights from the weights themselves. This is
        done in-place. As softmax is translation invariant, this changes the logits but not the log
        probs, and makes the model logits (slightly) more interpretable - when trying to understand
        how components contribute to the logits, we'll be less misled by components that just add
        something to every logit.

        Args:
            state_dict (Dict[str, torch.Tensor]): State dict of the model.
            cfg: Model configuration (used to identify the hidden axis for legacy layouts).
            adapter: Optional architecture adapter for parameter key translation.

        Returns:
            Dict[str, torch.Tensor]: Modified state dict with centered unembedding weights.
        """
        # Make a deep copy to avoid modifying the original
        state_dict = {
            k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in state_dict.items()
        }
        unembed_W_U_key = ProcessWeights._get_param_key("unembed.W_U", adapter)
        unembed_b_U_key = ProcessWeights._get_param_key("unembed.b_U", adapter)
        if unembed_W_U_key not in state_dict:
            raise KeyError(
                f"Expected unembedding weight key '{unembed_W_U_key}' not found in state_dict. Available keys: {list(state_dict.keys())[:10]}..."
            )
        W_U = ProcessWeights.convert_tensor_to_tl_format(
            unembed_W_U_key, state_dict, state_dict.get(unembed_W_U_key), None, adapter, None
        )
        assert W_U is not None, f"Unembed weight not found at key {unembed_W_U_key}"

        model_axis = ProcessWeights._unembed_model_axis(W_U, getattr(cfg, "d_model", None), adapter)
        vocab_dim = 1 - model_axis
        W_U = W_U - W_U.mean(vocab_dim, keepdim=True)
        state_dict[unembed_W_U_key] = ProcessWeights.convert_tensor_to_hf_format(
            unembed_W_U_key, W_U, None, adapter, None
        )
        if unembed_b_U_key in state_dict:
            unembed_b_U = ProcessWeights.convert_tensor_to_tl_format(
                unembed_b_U_key, state_dict, state_dict.get(unembed_b_U_key), None, adapter, None
            )
            assert unembed_b_U is not None, f"Unembed bias not found at key {unembed_b_U_key}"
            unembed_b_U = unembed_b_U - unembed_b_U.mean()
            state_dict[unembed_b_U_key] = ProcessWeights.convert_tensor_to_hf_format(
                unembed_b_U_key, unembed_b_U, None, adapter, None
            )
        return state_dict

    @staticmethod
    def fold_value_biases(
        state_dict: Dict[str, torch.Tensor], cfg, adapter=None
    ) -> Dict[str, torch.Tensor]:
        """Fold the value biases into the output bias.

        Because attention patterns add up to 1, the value biases always have a constant effect on a
        head's output. Further, as the outputs of each head in a layer add together, each head's
        value bias has a constant effect on the *layer's* output, which can make it harder to
        interpret the effect of any given head, and it doesn't matter which head a bias is
        associated with. We can factor this all into a single output bias to the layer, and make it
        easier to interpret the head's output. Formally, we take b_O_new = b_O_original +
        sum_head(b_V_head @ W_O_head).

        Args:
            state_dict (Dict[str, torch.Tensor]): State dict of the model.
            cfg: Model configuration object.
            adapter: Optional architecture adapter for parameter key translation.

        Returns:
            Dict[str, torch.Tensor]: Modified state dict with value biases folded into output bias.
        """
        # Make a deep copy to avoid modifying the original
        state_dict = {
            k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in state_dict.items()
        }
        layer = 0
        for layer in range(cfg.n_layers):
            split_v_bias_key = f"blocks.{layer}.attn.v.bias"
            if split_v_bias_key in state_dict:
                b_V_key = split_v_bias_key
                W_O_key = ProcessWeights._get_param_key(f"blocks.{layer}.attn.W_O", adapter)
                b_O_key = ProcessWeights._get_param_key(f"blocks.{layer}.attn.b_O", adapter)
            else:
                if getattr(cfg, "n_key_value_heads", None) is None:
                    b_V_key = ProcessWeights._get_param_key(f"blocks.{layer}.attn.b_V", adapter)
                else:
                    b_V_key = ProcessWeights._get_param_key(f"blocks.{layer}.attn._b_V", adapter)
                W_O_key = ProcessWeights._get_param_key(f"blocks.{layer}.attn.W_O", adapter)
                b_O_key = ProcessWeights._get_param_key(f"blocks.{layer}.attn.b_O", adapter)
            if b_V_key in state_dict:
                b_V = ProcessWeights.convert_tensor_to_tl_format(
                    b_V_key, state_dict, state_dict.get(b_V_key), cfg, adapter, layer
                )
                assert b_V is not None, f"Value bias not found at key {b_V_key}"
                if b_V.numel() == 0:
                    continue
                W_O = ProcessWeights.convert_tensor_to_tl_format(
                    W_O_key, state_dict, state_dict.get(W_O_key), cfg, adapter, layer
                )
                assert W_O is not None, f"Attention W_O not found at key {W_O_key}"
                if b_O_key not in state_dict:
                    # Create zero b_O to absorb the folded value bias
                    b_O_original = torch.zeros(cfg.d_model, dtype=b_V.dtype, device=b_V.device)
                    state_dict[b_O_key] = b_O_original
                else:
                    b_O_original_maybe = ProcessWeights.convert_tensor_to_tl_format(
                        b_O_key, state_dict, state_dict.get(b_O_key), cfg, adapter, layer
                    )
                    assert (
                        b_O_original_maybe is not None
                    ), f"Attention b_O not found at key {b_O_key}"
                    b_O_original = b_O_original_maybe
                # Align W_O / b_O to b_V's device.
                if W_O.device != b_V.device:
                    W_O = W_O.to(b_V.device)
                if b_O_original.device != b_V.device:
                    b_O_original = b_O_original.to(b_V.device)
                is_split_format = ".attn.v.bias" in b_V_key or ".attn.k.bias" in b_V_key
                if is_split_format and len(b_V.shape) == 1 and (len(W_O.shape) == 2):
                    n_heads = cfg.n_heads
                    d_head = cfg.d_head
                    d_model = cfg.d_model
                    b_V_only = b_V
                    b_V_reshaped = b_V_only.reshape(n_heads, d_head)
                    W_O_reshaped = einops.rearrange(W_O, "(i h) m -> i h m", i=n_heads)
                    folded_b_O = b_O_original + (b_V_reshaped[:, :, None] * W_O_reshaped).sum(
                        [0, 1]
                    )
                    state_dict[b_O_key] = ProcessWeights.convert_tensor_to_hf_format(
                        b_O_key, folded_b_O, cfg, adapter, layer
                    )
                    tl_b_O_key = f"blocks.{layer}.attn.b_O"
                    if tl_b_O_key in state_dict:
                        state_dict[tl_b_O_key] = ProcessWeights.convert_tensor_to_hf_format(
                            tl_b_O_key, folded_b_O, cfg, adapter, layer
                        )
                    state_dict[b_V_key] = ProcessWeights.convert_tensor_to_hf_format(
                        b_V_key, torch.zeros_like(b_V), cfg, adapter, layer
                    )
                elif len(b_V.shape) == 1 and len(W_O.shape) == 2:
                    n_heads = cfg.n_heads
                    d_head = cfg.d_head
                    d_model = cfg.d_model
                    v_bias_start = 2 * n_heads * d_head
                    v_bias_end = 3 * n_heads * d_head
                    b_V_only = b_V[v_bias_start:v_bias_end]
                    if b_V_only.numel() == 0:
                        continue
                    b_V_reshaped = b_V_only.reshape(n_heads, d_head)
                    W_O_reshaped = einops.rearrange(W_O, "(i h) m -> i h m", i=n_heads)
                    folded_b_O = b_O_original + (b_V_reshaped[:, :, None] * W_O_reshaped).sum(
                        [0, 1]
                    )
                    new_b_V = b_V.clone()
                    new_b_V[v_bias_start:v_bias_end] = 0
                    state_dict[b_V_key] = ProcessWeights.convert_tensor_to_hf_format(
                        b_V_key, new_b_V, cfg, adapter, layer
                    )
                elif is_split_format and len(b_V.shape) == 1 and len(W_O.shape) == 3:
                    # Split bias [n_kv_heads * d_head] with W_O already in TL format [n_heads, d_head, d_model]
                    n_heads = cfg.n_heads
                    d_head = cfg.d_head
                    # One row per KV head; repeated across the query heads below.
                    b_V_reshaped = b_V.reshape(-1, d_head)
                    if getattr(cfg, "n_key_value_heads", None) is not None:
                        b_V_reshaped = torch.repeat_interleave(
                            b_V_reshaped, dim=0, repeats=cfg.n_heads // cfg.n_key_value_heads
                        )
                    folded_b_O = b_O_original + (b_V_reshaped[:, :, None] * W_O).sum([0, 1])
                    state_dict[b_V_key] = ProcessWeights.convert_tensor_to_hf_format(
                        b_V_key, torch.zeros_like(b_V), cfg, adapter, layer
                    )
                elif len(b_V.shape) == 2 and len(W_O.shape) == 3:
                    b_V_original_shape = b_V.shape
                    if getattr(cfg, "n_key_value_heads", None) is not None:
                        b_V = torch.repeat_interleave(
                            b_V, dim=0, repeats=cfg.n_heads // cfg.n_key_value_heads
                        )
                    folded_b_O = b_O_original + (b_V[:, :, None] * W_O).sum([0, 1])
                    state_dict[b_V_key] = ProcessWeights.convert_tensor_to_hf_format(
                        b_V_key,
                        torch.zeros(b_V_original_shape, dtype=b_V.dtype, device=b_V.device),
                        cfg,
                        adapter,
                        layer,
                    )
                elif len(b_V.shape) == 2 and len(W_O.shape) == 2:
                    n_heads = cfg.n_heads
                    d_head = cfg.d_head
                    d_model = cfg.d_model
                    b_V_original_shape = b_V.shape

                    # Handle split QKV format where bias might be [1, d_model] or [n_heads, d_head]
                    is_split_format = ".attn.v.bias" in b_V_key or ".attn.k.bias" in b_V_key
                    if is_split_format and b_V.shape[0] == 1 and b_V.shape[1] == n_heads * d_head:
                        # Reshape [1, n_heads * d_head] to [n_heads, d_head]
                        b_V = b_V.reshape(n_heads, d_head)
                    elif b_V.shape != (n_heads, d_head):
                        # If not already [n_heads, d_head], try to reshape
                        if b_V.numel() == n_heads * d_head:
                            b_V = b_V.reshape(n_heads, d_head)

                    if getattr(cfg, "n_key_value_heads", None) is not None:
                        b_V = torch.repeat_interleave(
                            b_V, dim=0, repeats=cfg.n_heads // cfg.n_key_value_heads
                        )

                    W_O_reshaped = einops.rearrange(W_O, "(i h) m -> i h m", i=n_heads)
                    folded_b_O = b_O_original + (b_V[:, :, None] * W_O_reshaped).sum([0, 1])
                    state_dict[b_V_key] = ProcessWeights.convert_tensor_to_hf_format(
                        b_V_key,
                        torch.zeros(b_V_original_shape, dtype=b_V.dtype, device=b_V.device),
                        cfg,
                        adapter,
                        layer,
                    )
                else:
                    raise ValueError(f"Unexpected tensor shapes: b_V {b_V.shape}, W_O {W_O.shape}")
                state_dict[b_O_key] = ProcessWeights.convert_tensor_to_hf_format(
                    b_O_key, folded_b_O, cfg, adapter, layer
                )
        return state_dict

    @staticmethod
    def process_weights(
        state_dict: Dict[str, torch.Tensor],
        cfg,
        fold_ln: bool = True,
        center_writing_weights: bool = True,
        center_unembed: bool = True,
        fold_value_biases: bool = True,
        refactor_factored_attn_matrices: bool = False,
        adapter=None,
    ) -> Dict[str, torch.Tensor]:
        """Apply all weight processing transformations in the correct order.

        This is a convenience function that applies all the weight processing steps
        in the same order as the legacy HookedTransformer load path.

        Args:
            state_dict (Dict[str, torch.Tensor]): State dict of the model.
            cfg: Model configuration object.
            fold_ln (bool): Whether to fold LayerNorm weights into subsequent layers.
            center_writing_weights (bool): Whether to center weights writing to residual stream.
            center_unembed (bool): Whether to center unembedding weights.
            fold_value_biases (bool): Whether to fold value biases into output bias.
            refactor_factored_attn_matrices (bool): Whether to refactor attention matrices.
            adapter: Optional architecture adapter for parameter key translation.

        Returns:
            Dict[str, torch.Tensor]: Fully processed state dict.
        """
        # Upcast to float32 for weight processing to avoid precision loss in
        # reduced-precision dtypes (bfloat16, float16). Operations like LayerNorm
        # folding involve multiplications that accumulate rounding errors when
        # performed in low precision.
        original_dtypes: Dict[str, torch.dtype] = {}
        original_keys = set(state_dict)
        for k, v in state_dict.items():
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                original_dtypes[k] = v.dtype
                # float64 is kept: casting it would round every processed weight to float32.
                if v.dtype != torch.float64:
                    state_dict[k] = v.float()

        # Architectures the decoder-only blocks.{i} walk misses declare their layout.
        layout = adapter.residual_layout() if hasattr(adapter, "residual_layout") else None
        is_layer_norm = getattr(cfg, "normalization_type", "LN") in ["LN", "LNPre"]

        # Skip fold_ln for adapters that don't support it (e.g., post-LN architectures
        # like BERT where LN placement means folding goes into the wrong sublayer).
        if fold_ln and adapter and not getattr(adapter, "supports_fold_ln", True):
            import warnings

            if getattr(adapter, "supports_fold_final_ln", False):
                warnings.warn(
                    f"{type(adapter).__name__} folds only ln_final; block norm weights "
                    "stay unfolded and analyses assuming folded block LN will be off.",
                    UserWarning,
                )
                state_dict = ProcessWeights.fold_final_layer_norm(state_dict, cfg, adapter=adapter)
            else:
                warnings.warn(
                    f"{type(adapter).__name__} does not support fold_ln; norm weights "
                    "stay unfolded and analyses assuming folded LN will be off.",
                    UserWarning,
                )
            fold_ln = False
        unfolded_norms = getattr(adapter, "fold_ln_unfolded_norms", None) if adapter else None
        if fold_ln and unfolded_norms:
            import warnings

            for name, reason in unfolded_norms.items():
                warnings.warn(
                    f"{type(adapter).__name__} does not fold blocks.N.{name}: {reason}. "
                    f"blocks.N.{name} keeps its gain, so its output is not unit-scale "
                    "after processing; the other norms are folded.",
                    UserWarning,
                )
        if fold_ln and layout is not None:
            state_dict = ProcessWeights.fold_layer_norm_with_layout(
                state_dict, layout, center_weights=is_layer_norm
            )
        elif fold_ln:
            if getattr(cfg, "normalization_type", "LN") in ["LN", "LNPre"]:
                state_dict = ProcessWeights.fold_layer_norm(
                    state_dict, cfg, fold_biases=True, center_weights=True, adapter=adapter
                )
            elif getattr(cfg, "normalization_type", "LN") in ["RMS", "RMSPre"]:
                state_dict = ProcessWeights.fold_layer_norm(
                    state_dict, cfg, fold_biases=False, center_weights=False, adapter=adapter
                )
                # Note: Each folding function (_fold_layer for attention, _fold_mlp_layer_norm
                # for MLP) sets its own LN weights to 1.0 after successful folding.
                # We must NOT unconditionally set all LN weights to 1.0 here, because
                # models with combined QKV projections (e.g., OpenELM's qkv_proj) may
                # not be able to fold attention LN — setting ln1.w=1.0 without folding
                # destroys the RMS scaling.
        # Some adapters (e.g., post-LN) don't support center_writing_weights.
        if (
            center_writing_weights
            and adapter
            and not getattr(adapter, "supports_center_writing_weights", True)
        ):
            import warnings

            warnings.warn(
                f"{type(adapter).__name__} does not support center_writing_weights; "
                "writing weights stay uncentered.",
                UserWarning,
            )
            center_writing_weights = False
        should_center_writing_weights = (
            center_writing_weights
            and getattr(cfg, "normalization_type", "LN") in ["LN", "LNPre"]
            and not getattr(cfg, "final_rms", False)
        )
        if should_center_writing_weights and layout is not None:
            state_dict = ProcessWeights.center_writing_weights_with_layout(state_dict, layout)
        elif should_center_writing_weights:
            state_dict = ProcessWeights.center_writing_weights(state_dict, cfg, adapter=adapter)
        if center_unembed:
            state_dict = ProcessWeights.center_unembed(state_dict, cfg=cfg, adapter=adapter)
        # Folding assumes attention rows sum to 1; attention sinks (GPT-OSS) break that.
        if (
            fold_value_biases
            and adapter
            and not getattr(adapter, "supports_fold_value_biases", True)
        ):
            import warnings

            warnings.warn(
                f"{type(adapter).__name__} does not support fold_value_biases; "
                "value biases stay unfolded.",
                UserWarning,
            )
            fold_value_biases = False
        if fold_value_biases and layout is not None:
            state_dict = ProcessWeights.fold_value_biases_with_layout(
                state_dict, layout, center_outputs=should_center_writing_weights
            )
        elif fold_value_biases:
            state_dict = ProcessWeights.fold_value_biases(state_dict, cfg, adapter=adapter)
            if should_center_writing_weights:
                for layer_idx in range(cfg.n_layers):
                    b_O_key = ProcessWeights._get_param_key(f"blocks.{layer_idx}.attn.b_O", adapter)
                    if b_O_key in state_dict:
                        b_O = ProcessWeights.convert_tensor_to_tl_format(
                            b_O_key, state_dict, state_dict.get(b_O_key), cfg, adapter, layer_idx
                        )
                        assert b_O is not None, f"Attention b_O not found at key {b_O_key}"
                        b_O = b_O - b_O.mean()
                        state_dict[b_O_key] = ProcessWeights.convert_tensor_to_hf_format(
                            b_O_key, b_O, cfg, adapter, layer_idx
                        )
        if refactor_factored_attn_matrices and layout is not None and not layout.refactor_attention:
            import warnings

            warnings.warn(
                f"{type(adapter).__name__} does not support refactor_factored_attn_matrices; "
                "attention matrices stay as they are.",
                UserWarning,
            )
        elif refactor_factored_attn_matrices:
            state_dict = ProcessWeights.refactor_factored_attn_matrices(
                state_dict, cfg, adapter=adapter
            )

        # Downcast back to original dtypes; biases created by folding take their weight's dtype
        for k in state_dict.keys() - original_keys:
            weight_dtype = original_dtypes.get(k.removesuffix(".bias") + ".weight")
            if weight_dtype is not None:
                original_dtypes[k] = weight_dtype
        for k, orig_dtype in original_dtypes.items():
            if k in state_dict and isinstance(state_dict[k], torch.Tensor):
                state_dict[k] = state_dict[k].to(orig_dtype)

        return state_dict

    @staticmethod
    def _reshape_bias_per_head(
        bias: Optional[torch.Tensor], weight: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        """Reshape a flat [n_heads * d_head] bias to [n_heads, d_head] to match a 3D weight.

        Any other bias (None, already per-head, or a weight that isn't 3D) is returned as is.
        """
        if bias is not None and weight is not None and weight.dim() == 3 and bias.dim() == 1:
            n_heads, d_head = weight.shape[0], weight.shape[2]
            if bias.shape[0] == n_heads * d_head:
                return bias.reshape(n_heads, d_head)
        return bias

    @staticmethod
    def _per_head_bias(bias: Optional[torch.Tensor], weight: torch.Tensor) -> torch.Tensor:
        """Return ``bias`` as [n_heads, d_head], zeros if the projection has none."""
        if bias is None:
            n_heads, d_head = weight.shape[0], weight.shape[-1]
            return torch.zeros(n_heads, d_head, dtype=weight.dtype, device=weight.device)
        return cast(torch.Tensor, ProcessWeights._reshape_bias_per_head(bias, weight))

    @staticmethod
    def refactor_factored_attn_matrices(
        state_dict: Dict[str, torch.Tensor], cfg, adapter=None
    ) -> Dict[str, torch.Tensor]:
        """Experimental method for managing queries, keys and values.

        As argued in [A Mathematical Framework for Transformer
        Circuits](https://transformer-circuits.pub/2021/framework/index.html), queries, keys and
        values are somewhat arbitrary intermediate terms when computing with the low rank factored
        matrices W_QK = W_Q @ W_K.T and W_OV = W_V @ W_O, and these matrices are the only thing
        determining head behaviour. But there are many ways to find a low rank factorization to a
        given matrix, and hopefully some of these are more interpretable than others! This method is
        one attempt, which makes all of the matrices have orthogonal rows or columns, W_O into a
        rotation and W_Q and W_K having the nth column in each having the same norm. The formula is
        $W_V = U @ S,W_O=Vh.T,W_Q=U@S.sqrt(),W_K=Vh@S.sqrt()$.

        More details:

        If W_OV = U @ S @ Vh.T in its singular value decomposition, (where S is in R^d_head not
        R^d_model, as W_OV is low rank), W_OV = (U @ S) @ (Vh.T) is an equivalent low rank
        factorisation, where rows/columns of each matrix are orthogonal! So setting $W_V=US$ and
        $W_O=Vh.T$ works just as well. I *think* this is a more interpretable setup, because now
        $W_O$ is just a rotation, and doesn't change the norm, so $z$ has the same norm as the
        result of the head.

        For $W_QK = W_Q @ W_K.T$ we use the refactor $W_Q = U @ S.sqrt()$ and $W_K = Vh @ S.sqrt()$,
        which is also equivalent ($S==S.sqrt() @ S.sqrt()$ as $S$ is diagonal). Here we keep the
        matrices as having the same norm, since there's not an obvious asymmetry between the keys
        and queries.

        Biases are more fiddly to deal with. For OV it's pretty easy - we just need (x @ W_V + b_V)
        @ W_O + b_O to be preserved, so we can set b_V' = 0. and b_O' = b_V @ W_O + b_O (note that
        b_V in R^{head_index x d_head} while b_O in R^{d_model}, so we need to sum b_V @ W_O along
        the head_index dimension too).

        For QK it's messy - we need to preserve the bilinear form of (x @ W_Q + b_Q) * (y @ W_K +
        b_K), which is fairly messy. To deal with the biases, we concatenate them to W_Q and W_K to
        simulate a d_model+1 dimensional input (whose final coordinate is always 1), do the SVD
        factorization on this effective matrix, then separate out into final weights and biases.

        Args:
            state_dict (Dict[str, torch.Tensor]): State dict of the model.
            cfg: Model configuration object.
            adapter: Optional architecture adapter for parameter key translation.

        Returns:
            Dict[str, torch.Tensor]: Modified state dict with refactored attention matrices.
        """
        # Make a deep copy to avoid modifying the original
        state_dict = {
            k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in state_dict.items()
        }
        assert (
            getattr(cfg, "positional_embedding_type", "standard") != "rotary"
        ), "You can't refactor the QK circuit when using rotary embeddings (as the QK matrix depends on the position of the query and key)"

        for l in range(cfg.n_layers):
            W_Q_key = ProcessWeights._get_param_key(f"blocks.{l}.attn.W_Q", adapter)
            b_Q_key = ProcessWeights._get_param_key(f"blocks.{l}.attn.b_Q", adapter)
            W_K_key = ProcessWeights._get_param_key(f"blocks.{l}.attn.W_K", adapter)
            b_K_key = ProcessWeights._get_param_key(f"blocks.{l}.attn.b_K", adapter)
            W_V_key = ProcessWeights._get_param_key(f"blocks.{l}.attn.W_V", adapter)
            W_O_key = ProcessWeights._get_param_key(f"blocks.{l}.attn.W_O", adapter)
            b_V_key = ProcessWeights._get_param_key(f"blocks.{l}.attn.b_V", adapter)
            b_O_key = ProcessWeights._get_param_key(f"blocks.{l}.attn.b_O", adapter)

            # Skip hybrid layers without attention (other loops already guard individually)
            if W_Q_key not in state_dict:
                continue
            # If Q is present, K/V/O must be too
            for _required_key in [W_K_key, W_V_key, W_O_key]:
                if _required_key not in state_dict:
                    raise ValueError(
                        f"Inconsistent attention weights at layer {l}: "
                        f"'{W_Q_key}' found but '{_required_key}' missing. "
                        f"All of W_Q, W_K, W_V, W_O must be present together."
                    )

            # W_QK = W_Q @ W_K.T
            # Concatenate biases to make a d_model+1 input dimension
            W_Q = ProcessWeights.convert_tensor_to_tl_format(
                W_Q_key, state_dict, state_dict.get(W_Q_key), cfg, adapter, l
            )
            b_Q = ProcessWeights.convert_tensor_to_tl_format(
                b_Q_key, state_dict, state_dict.get(b_Q_key), cfg, adapter, l
            )
            W_K = ProcessWeights.convert_tensor_to_tl_format(
                W_K_key, state_dict, state_dict.get(W_K_key), cfg, adapter, l
            )
            b_K = ProcessWeights.convert_tensor_to_tl_format(
                b_K_key, state_dict, state_dict.get(b_K_key), cfg, adapter, l
            )
            assert W_Q is not None, f"W_Q not found at key {W_Q_key}"
            assert W_K is not None, f"W_K not found at key {W_K_key}"
            # Only fold_ln creates missing biases and reshapes flat ones, and it may be off.
            b_Q = ProcessWeights._per_head_bias(b_Q, W_Q)
            b_K = ProcessWeights._per_head_bias(b_K, W_K)

            # Adapters without a bias conversion (e.g. OPT, Bloom) keep HF's flat
            # [n_heads * d_head] layout; the refactor works per head.
            if b_Q.ndim == 1:
                b_Q = b_Q.reshape(W_Q.shape[0], W_Q.shape[2])
            if b_K.ndim == 1:
                b_K = b_K.reshape(W_K.shape[0], W_K.shape[2])

            W_Q_eff = torch.cat([W_Q, b_Q[:, None, :]], dim=1)
            W_K_eff = torch.cat([W_K, b_K[:, None, :]], dim=1)

            W_Q_eff_even, W_K_eff_even_T = (
                FactoredMatrix(W_Q_eff, W_K_eff.transpose(-1, -2)).make_even().pair
            )
            W_K_eff_even = W_K_eff_even_T.transpose(-1, -2)

            state_dict[W_Q_key] = ProcessWeights.convert_tensor_to_hf_format(
                W_Q_key, W_Q_eff_even[:, :-1, :], cfg, adapter, l
            )
            state_dict[b_Q_key] = ProcessWeights.convert_tensor_to_hf_format(
                b_Q_key, W_Q_eff_even[:, -1, :], cfg, adapter, l
            )
            state_dict[W_K_key] = ProcessWeights.convert_tensor_to_hf_format(
                W_K_key, W_K_eff_even[:, :-1, :], cfg, adapter, l
            )
            state_dict[b_K_key] = ProcessWeights.convert_tensor_to_hf_format(
                b_K_key, W_K_eff_even[:, -1, :], cfg, adapter, l
            )

            # W_OV = W_V @ W_O
            W_V = ProcessWeights.convert_tensor_to_tl_format(
                W_V_key, state_dict, state_dict.get(W_V_key), cfg, adapter, l
            )
            W_O = ProcessWeights.convert_tensor_to_tl_format(
                W_O_key, state_dict, state_dict.get(W_O_key), cfg, adapter, l
            )

            # Factors the bias to be consistent.
            b_V = ProcessWeights.convert_tensor_to_tl_format(
                b_V_key, state_dict, state_dict.get(b_V_key), cfg, adapter, l
            )
            b_O = ProcessWeights.convert_tensor_to_tl_format(
                b_O_key, state_dict, state_dict.get(b_O_key), cfg, adapter, l
            )
            assert W_V is not None, f"W_V not found at key {W_V_key}"
            assert W_O is not None, f"W_O not found at key {W_O_key}"
            b_V = ProcessWeights._per_head_bias(b_V, W_V)
            if b_O is None:
                b_O = torch.zeros(W_O.shape[-1], dtype=W_O.dtype, device=W_O.device)

            b_V_heads = b_V.reshape(W_V.shape[0], W_V.shape[2]) if b_V.ndim == 1 else b_V
            # Add singleton dimension for broadcasting
            b_V_expanded = einops.rearrange(b_V_heads, "head_index d_head -> head_index d_head 1")

            b_V_times_W_O = b_V_expanded * W_O

            # Sum over d_head and head_index dimensions
            b_V_contribution = b_V_times_W_O.sum(1).sum(0)

            effective_bias = b_O + b_V_contribution
            state_dict[b_V_key] = ProcessWeights.convert_tensor_to_hf_format(
                b_V_key, torch.zeros_like(b_V), cfg, adapter, l
            )
            state_dict[b_O_key] = ProcessWeights.convert_tensor_to_hf_format(
                b_O_key, effective_bias, cfg, adapter, l
            )

            # Helper class to efficiently deal with low rank factored matrices.
            W_OV = FactoredMatrix(W_V, W_O)
            U, S, Vh = W_OV.svd()
            state_dict[W_V_key] = ProcessWeights.convert_tensor_to_hf_format(
                W_V_key, U @ S.diag_embed(), cfg, adapter, l
            )
            state_dict[W_O_key] = ProcessWeights.convert_tensor_to_hf_format(
                W_O_key, utils.transpose(Vh), cfg, adapter, l
            )

        return state_dict

    @overload
    @staticmethod
    def convert_tensor_to_tl_format(
        param_name: str,
        model_state_dict: Dict[str, torch.Tensor],
        tensor: torch.Tensor,
        cfg: Optional["TransformerLensConfig"],
        adapter: Optional["ArchitectureAdapter"] = None,
        layer_idx: Optional[int] = None,
    ) -> torch.Tensor:
        ...

    @overload
    @staticmethod
    def convert_tensor_to_tl_format(
        param_name: str,
        model_state_dict: Dict[str, torch.Tensor],
        tensor: None,
        cfg: Optional["TransformerLensConfig"],
        adapter: Optional["ArchitectureAdapter"] = None,
        layer_idx: Optional[int] = None,
    ) -> None:
        ...

    @staticmethod
    def convert_tensor_to_tl_format(
        param_name: str,
        model_state_dict: Dict[str, torch.Tensor],
        tensor: Optional[torch.Tensor],
        cfg: Optional["TransformerLensConfig"],
        adapter: Optional["ArchitectureAdapter"] = None,
        layer_idx: Optional[int] = None,
    ) -> Optional[torch.Tensor]:
        """Convert a tensor from its original format to TransformerLens format.

        Args:
            param_name: The parameter name in TransformerLens format (e.g., "blocks.0.attn.W_Q")
            model_state_dict: The model's state dictionary containing the actual tensors
            tensor: The tensor to convert, or None for optional parameters
            cfg: Model configuration
            adapter: Optional architecture adapter for component retrieval and key translation.
                If None, the tensor is returned unchanged.
            layer_idx: Layer index (required for layer-specific parameters)

        Returns:
            The tensor converted to TransformerLens format, or None if the parameter doesn't exist
            (which is valid for optional parameters like biases in models that don't use them).
            If adapter is None, returns the tensor unchanged.
        """
        # If no adapter provided, return tensor unchanged (handle None gracefully)
        if adapter is None:
            return tensor

        if (
            hasattr(adapter, "weight_processing_conversions")
            and adapter.weight_processing_conversions is not None
        ):
            # Create placeholder param name by replacing layer index with {i}
            placeholder_param_name = param_name
            if "blocks." in param_name:
                placeholder_param_name = re.sub(r"blocks\.(\d+)\.", "blocks.{i}.", param_name)

            # Check if we have a conversion for this parameter.
            # Try exact match first, then strip .weight suffix for adapters
            # that define conversions without the suffix (e.g. Pythia's "blocks.{i}.attn.q").
            # NOTE: Only strip .weight, NOT .bias — stripping .bias would incorrectly
            # match bias keys against weight conversions (e.g. "blocks.{i}.attn.q.bias"
            # would match the weight conversion for "blocks.{i}.attn.q").
            matched_key = None
            if placeholder_param_name in adapter.weight_processing_conversions:
                matched_key = placeholder_param_name
            elif placeholder_param_name.endswith(".weight"):
                stripped = placeholder_param_name[: -len(".weight")]
                if stripped in adapter.weight_processing_conversions:
                    matched_key = stripped

            if matched_key is not None:
                param_conversion = adapter.weight_processing_conversions[matched_key]

                # Handle both ParamProcessingConversion objects and legacy string mappings
                if isinstance(param_conversion, str):
                    # Legacy string mapping - just return the tensor as-is
                    # (string mappings are handled elsewhere in the architecture adapter)
                    return tensor
                else:
                    # Skip conversion for optional parameters that don't exist (e.g. biases)
                    if tensor is None and param_name not in model_state_dict:
                        return None
                    # Try ParamProcessingConversion.convert() first (uses source_key
                    # to fetch from state dict — needed for split conversions like
                    # GPT-2's QKV). If source_key resolves to a missing key and we
                    # already have the tensor, fall back to applying the tensor
                    # conversion directly (needed for adapters like GPT-Neo whose
                    # source_key references HF keys not in the bridge state dict).
                    if (
                        hasattr(param_conversion, "source_key")
                        and param_conversion.source_key is not None
                    ):
                        resolved_key = param_conversion._resolve_key(
                            param_name, param_conversion.source_key
                        )
                        if resolved_key not in model_state_dict and tensor is not None:
                            # Source key not in state dict — the tensor is already in
                            # bridge format (e.g. already split from combined QKV).
                            # If the conversion is a ChainTensorConversion that includes
                            # a SplitTensorConversion, skip the split step since
                            # it was already applied during bridge construction.
                            from transformer_lens.conversion_utils.conversion_steps.chain_tensor_conversion import (
                                ChainTensorConversion,
                            )
                            from transformer_lens.conversion_utils.conversion_steps.split_tensor_conversion import (
                                SplitTensorConversion,
                            )

                            tc = param_conversion.tensor_conversion
                            if isinstance(tc, ChainTensorConversion):
                                non_split = [
                                    c
                                    for c in tc.conversions
                                    if not isinstance(c, SplitTensorConversion)
                                ]
                                if len(non_split) < len(tc.conversions):
                                    # Apply only the non-split conversions
                                    result = tensor
                                    for conv in non_split:
                                        result = conv.handle_conversion(result, model_state_dict)
                                    return result
                            return tc.convert(tensor, model_state_dict)
                    return param_conversion.convert(model_state_dict, param_name)
            else:
                # No conversion defined, return tensor as-is (may be None for optional params)
                return tensor
        else:
            # No conversions defined, return tensor as-is (may be None for optional params)
            return tensor

    @overload
    @staticmethod
    def convert_tensor_to_hf_format(
        param_name: str,
        tensor: torch.Tensor,
        cfg: Optional["TransformerLensConfig"],
        adapter: Optional["ArchitectureAdapter"] = None,
        layer_idx: Optional[int] = None,
    ) -> torch.Tensor:
        ...

    @overload
    @staticmethod
    def convert_tensor_to_hf_format(
        param_name: str,
        tensor: None,
        cfg: Optional["TransformerLensConfig"],
        adapter: Optional["ArchitectureAdapter"] = None,
        layer_idx: Optional[int] = None,
    ) -> None:
        ...

    @staticmethod
    def convert_tensor_to_hf_format(
        param_name: str,
        tensor: Optional[torch.Tensor],
        cfg: Optional["TransformerLensConfig"],
        adapter: Optional["ArchitectureAdapter"] = None,
        layer_idx: Optional[int] = None,
    ) -> Optional[torch.Tensor]:
        """Convert a tensor from TransformerLens format back to its original format.

        Args:
            param_name: The parameter name in TransformerLens format (e.g., "blocks.0.attn.W_Q")
            tensor: The tensor to convert (in TransformerLens format), or None if parameter is optional
            cfg: Model configuration
            adapter: Optional architecture adapter for component retrieval and key translation.
                If None, the tensor is returned unchanged.
            layer_idx: Layer index (required for layer-specific parameters)

        Returns:
            The tensor converted back to original format, or None if tensor was None.
            If adapter is None, returns the tensor unchanged.
        """
        # Handle None tensors (optional parameters)
        if tensor is None:
            return None

        # If no adapter provided, return tensor unchanged
        if adapter is None:
            return tensor

        if (
            hasattr(adapter, "weight_processing_conversions")
            and adapter.weight_processing_conversions is not None
        ):
            # Create placeholder param name by replacing layer index with {i}
            placeholder_param_name = param_name
            if "blocks." in param_name:
                placeholder_param_name = re.sub(r"blocks\.(\d+)\.", "blocks.{i}.", param_name)

            # Check if we have a conversion for this parameter.
            # Try exact match first, then strip .weight suffix (not .bias — see convert_tensor_to_tl_format).
            matched_key = None
            if placeholder_param_name in adapter.weight_processing_conversions:
                matched_key = placeholder_param_name
            elif placeholder_param_name.endswith(".weight"):
                stripped = placeholder_param_name[: -len(".weight")]
                if stripped in adapter.weight_processing_conversions:
                    matched_key = stripped

            if matched_key is not None:
                param_conversion = adapter.weight_processing_conversions[matched_key]

                # Handle both ParamProcessingConversion objects and legacy string mappings
                if isinstance(param_conversion, str):
                    # Legacy string mapping - just return the tensor as-is
                    return tensor
                else:
                    # Revert the conversion. For ChainTensorConversions that include
                    # SplitTensorConversion, skip the split revert step (which is a
                    # no-op anyway) to match the forward conversion path.
                    from transformer_lens.conversion_utils.conversion_steps.chain_tensor_conversion import (
                        ChainTensorConversion,
                    )
                    from transformer_lens.conversion_utils.conversion_steps.split_tensor_conversion import (
                        SplitTensorConversion,
                    )

                    tc = param_conversion.tensor_conversion
                    if isinstance(tc, ChainTensorConversion):
                        non_split = [
                            c for c in tc.conversions if not isinstance(c, SplitTensorConversion)
                        ]
                        if len(non_split) < len(tc.conversions):
                            # Revert only the non-split conversions in reverse order
                            result = tensor
                            for conv in reversed(non_split):
                                result = conv.revert(result)
                            return result
                    return param_conversion.revert(tensor)
            else:
                return tensor
        else:
            return tensor

    @staticmethod
    def distribute_weights_to_components(
        state_dict: Dict[str, torch.Tensor],
        component_mapping: Dict[str, Any],
        verbose: bool = False,
    ) -> None:
        """Distribute processed weights from state_dict to generalized components.

        This function loops through the component_mapping and extracts relevant weights
        for each component using filter_dict_by_prefix, then calls set_processed_weights
        on each component. For list components (like blocks), it determines the number
        of items and distributes weights to each indexed component.

        Args:
            state_dict: Dictionary of processed weights in MODERN TransformerLens format
                (e.g., blocks.0.attn.q.weight, not transformer.h.0.attn.q.weight)
            component_mapping: Dictionary (real_components) mapping TL keys to tuples of
                (remote_path, component_instance), where component_instance can be either
                a single component or a list of components
            verbose: If True, print detailed information about weight distribution

        Example:
            For a real_components mapping like:
            {
                "embed": ("transformer.wte", <EmbeddingBridge instance>),
                "blocks": ("transformer.h", [<BlockBridge 0>, <BlockBridge 1>, ...]),
                "unembed": ("lm_head", <UnembeddingBridge instance>)
            }

            With modern TL keys in state_dict like "embed.weight", "blocks.0.attn.q.weight":
            1. Extract weights starting with "embed" and pass to embed component
            2. For blocks, extract all "blocks.*" weights, determine the number of blocks,
               then for each block index, extract weights for that specific block
            3. Extract "unembed" weights and pass to unembed component
        """
        if verbose:
            print(f"\n{'='*80}")
            print(f"distribute_weights_to_components: Starting weight distribution")
            print(f"State dict has {len(state_dict)} keys")
            print(f"Component mapping has {len(component_mapping)} components")
            print(f"{'='*80}\n")

        for component_name, component_tuple in component_mapping.items():
            # component_mapping is real_components format: (remote_path, instance)
            # instance can be either a single component or a list of components
            if not isinstance(component_tuple, tuple):
                raise ValueError(
                    f"Expected tuple for component '{component_name}' in real_components, "
                    f"but got {type(component_tuple).__name__}: {component_tuple}"
                )
            remote_key, component = component_tuple
            is_list = isinstance(component, list)

            # Use the component_name (TL format) as prefix instead of remote_key (HF format)
            # since state_dict now has modern TL keys
            tl_prefix = component_name

            if verbose:
                print(f"\nProcessing component: {component_name}")
                print(f"  Remote key (HF): {remote_key}")
                print(f"  TL prefix: {tl_prefix}")
                print(f"  Is list: {is_list}")

            if is_list:
                # This is a list component like "blocks"
                # Extract all weights that start with this prefix
                all_list_weights = filter_dict_by_prefix(state_dict, tl_prefix)

                if verbose:
                    print(f"  Found {len(all_list_weights)} weights for list component")
                    print(f"  List has {len(component)} instances")

                # Component is a list of actual instances
                for i, instance in enumerate(component):
                    # Extract weights for this specific index
                    # This will get keys like "0.attn.q.weight" and strip the "0." to get "attn.q.weight"
                    indexed_weights = filter_dict_by_prefix(all_list_weights, str(i))

                    if verbose:
                        print(f"    Instance {i}: Found {len(indexed_weights)} weights")
                        for key in indexed_weights.keys():
                            print(f"      - {key}")

                    # Skip if no weights found for this component (e.g., Q/K/V Linear sub-components
                    # that get their weights from parent JointQKVAttentionBridge)
                    if len(indexed_weights) == 0:
                        if verbose:
                            print(f"    Skipping instance {i} - no weights found")
                        continue

                    instance.set_processed_weights(indexed_weights, verbose=verbose)
            else:
                # This is a single component (not a list)
                component_weights = filter_dict_by_prefix(state_dict, tl_prefix)

                if verbose:
                    print(f"  Found {len(component_weights)} weights for single component")
                    for key in component_weights.keys():
                        print(f"    - {key}")

                # Skip if no weights found for this component
                if len(component_weights) == 0:
                    if verbose:
                        print(f"  Skipping component - no weights found")
                    continue

                component.set_processed_weights(component_weights, verbose=verbose)
