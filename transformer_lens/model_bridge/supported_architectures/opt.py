"""OPT architecture adapter."""

import weakref
from typing import Any, Iterator, Optional

import torch

from transformer_lens.conversion_utils.conversion_steps import RearrangeTensorConversion
from transformer_lens.conversion_utils.conversion_steps.base_tensor_conversion import (
    BaseTensorConversion,
)
from transformer_lens.conversion_utils.param_processing_conversion import (
    ParamProcessingConversion,
)
from transformer_lens.model_bridge.architecture_adapter import ArchitectureAdapter
from transformer_lens.model_bridge.generalized_components import (
    AttentionBridge,
    BlockBridge,
    EmbeddingBridge,
    LinearBridge,
    MLPBridge,
    NormalizationBridge,
    PosEmbedBridge,
    UnembeddingBridge,
)


class _OptAttentionBridge(AttentionBridge):
    """Runs the eager steps of HF's OPTAttention itself, so edits to hook_attn_scores or
    hook_pattern reach the output."""

    computes_attention_itself: bool = True

    def set_original_component(self, original_component: torch.nn.Module) -> None:
        """Set the HF module and replace its forward.

        Running the attention as the module's own forward keeps the forward hooks on it
        firing, which HF records output_attentions with.
        """
        # Under sdpa HF passes a causal decoder no mask and relies on this flag. Set it before
        # wrapping: afterwards the assignment would go to the HF module.
        self.is_causal = getattr(original_component, "is_causal", False)
        super().set_original_component(original_component)
        setattr(original_component, "forward", self._attend)

    def forward(self, hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        attention: Any = self.original_component
        output, pattern = attention(self.hook_in(hidden_states), *args, **kwargs)
        return self.hook_out(output), pattern

    def _attend(
        self,
        hidden_states: torch.Tensor,
        *,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """HF's eager attention, returning the projected output and the pattern."""
        attention: Any = self.original_component
        heads = (*hidden_states.shape[:-1], self._get_n_heads(), -1)
        # HF scales the queries rather than the scores, which rounds differently.
        q = (self.q(hidden_states) * attention.scaling).reshape(heads).transpose(1, 2)
        k = self.k(hidden_states).reshape(heads).transpose(1, 2)
        v = self.v(hidden_states).reshape(heads).transpose(1, 2)
        k, v = self._update_kv_cache(k, v, **kwargs)
        scores = self._mask_scores(torch.matmul(q, k.transpose(2, 3)), attention_mask)
        scores = self.hook_attn_scores(scores)
        pattern = torch.nn.functional.dropout(
            self._softmax(scores), p=attention.dropout, training=attention.training
        )
        pattern = self.hook_pattern(pattern)
        z = torch.matmul(pattern, v).transpose(1, 2).contiguous()
        return self.o(z.reshape(*hidden_states.shape[:-1], -1)), pattern

    def _mask_scores(
        self, scores: torch.Tensor, attention_mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        q_len, kv_len = scores.shape[-2:]
        return self._apply_reconstruct_attention_mask(
            scores, attention_mask, seq_len=kv_len, q_seq_len=q_len
        )

    def _softmax(self, scores: torch.Tensor) -> torch.Tensor:
        return self._masked_softmax(scores, dtype=torch.float32).to(scores.dtype)


# NormalizationBridge fires hook_scale and hook_normalized inside the flattened region too.
_FLATTENED_HOOKS = ("hook_in", "hook_out", "hook_scale", "hook_normalized")


class _UnflattenTokens(BaseTensorConversion):
    """Restore [batch, seq, d] on hooks inside OPT's flattened region.

    OPTDecoderLayer reshapes hidden states to [batch*seq, d] before fc1/fc2
    (and final_layer_norm, if pre-norm) and back only after the residual add,
    so the MLP and ln2 hooks would otherwise fire 2D — silently wrong for
    position-indexed patching, crashing for `b s d` einops. The block stamps
    the live (batch, seq) at each forward entry; runs only while user hooks
    are attached.
    """

    def __init__(self) -> None:
        super().__init__()
        self.batch_seq: tuple[int, int] | None = None
        # Set when handle_conversion unflattens: the view given to the hook and its flat source,
        # held weakly so no activation outlives it.
        self._unflattened: tuple[weakref.ref, weakref.ref] | None = None

    def handle_conversion(self, input_value, *full_context):
        self._unflattened = None
        bs = self.batch_seq
        if (
            bs is not None
            and isinstance(input_value, torch.Tensor)
            and input_value.dim() == 2
            and input_value.shape[0] == bs[0] * bs[1]
        ):
            view = input_value.view(bs[0], bs[1], input_value.shape[-1])
            self._unflattened = (weakref.ref(view), weakref.ref(input_value))
            return view
        return input_value

    def revert(self, input_value, *full_context):
        unflattened, self._unflattened = self._unflattened, None
        if unflattened is None:
            # Nothing was unflattened: post-norm OPT runs final_layer_norm on [batch, seq, d].
            return input_value
        if unflattened[0]() is input_value:
            # Unchanged return: give back the original tensor, since NormalizationBridge
            # counts any other object (even a reshape of the same values) as an edit.
            original = unflattened[1]()
            if original is not None:
                return original
        bs = self.batch_seq
        if (
            bs is not None
            and isinstance(input_value, torch.Tensor)
            and input_value.dim() == 3
            and tuple(input_value.shape[:2]) == bs
        ):
            # reshape (not view) — hooks may return non-contiguous tensors
            return input_value.reshape(-1, input_value.shape[-1])
        return input_value


class _OptBlockBridge(BlockBridge):
    """BlockBridge that stamps (batch, seq) onto the unflatten conversions."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # hook_mlp_in is the block's own HookPoint, fired from a ln2 pre-hook —
        # inside OPT's flattened region, so it needs the conversion too.
        self.hook_mlp_in.hook_conversion = _UnflattenTokens()

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        hidden = args[0] if args else kwargs.get("hidden_states")
        if isinstance(hidden, torch.Tensor) and hidden.dim() == 3:
            batch_seq = (hidden.shape[0], hidden.shape[1])
            for conversion in self._unflatten_conversions():
                conversion.batch_seq = batch_seq
        return super().forward(*args, **kwargs)

    def _unflatten_conversions(self) -> Iterator[_UnflattenTokens]:
        block_conversion = getattr(self.hook_mlp_in, "hook_conversion", None)
        if isinstance(block_conversion, _UnflattenTokens):
            yield block_conversion
        for key in ("mlp", "ln2"):
            component = self.submodules.get(key)
            if component is None:
                continue
            members = [component, *getattr(component, "submodules", {}).values()]
            for member in members:
                for hook_name in _FLATTENED_HOOKS:
                    hook_point = getattr(member, hook_name, None)
                    conversion = getattr(hook_point, "hook_conversion", None)
                    if isinstance(conversion, _UnflattenTokens):
                        yield conversion


class OptArchitectureAdapter(ArchitectureAdapter):
    """Architecture adapter for OPT models."""

    @staticmethod
    def _with_unflatten(component: Any) -> Any:
        """Attach _UnflattenTokens to the component's (and submodules') hooks."""
        members = [component, *getattr(component, "submodules", {}).values()]
        for member in members:
            for hook_name in _FLATTENED_HOOKS:
                hook_point = getattr(member, hook_name, None)
                if hook_point is not None and hook_point.hook_conversion is None:
                    hook_point.hook_conversion = _UnflattenTokens()
        return component

    def __init__(self, cfg: Any) -> None:
        """Initialize the OPT architecture adapter."""
        super().__init__(cfg)

        # Set config variables for weight processing
        self.cfg.normalization_type = "LN"
        self.cfg.positional_embedding_type = "standard"
        self.cfg.final_rms = False
        self.cfg.gated_mlp = False
        self.cfg.attn_only = False
        # The bridge computes eager attention itself, so HF must build eager's masks.
        self.cfg.attn_implementation = "eager"

        # OPT models were trained with BOS tokens (inherits default_prepend_bos = True)

        # Post-norm: disable fold_ln and center_writing_weights (pre-norm only).
        is_post_norm = not getattr(self.cfg, "do_layer_norm_before", True)
        if is_post_norm:
            self.supports_fold_ln = False
            self.supports_center_writing_weights = False

        self.weight_processing_conversions = {
            "blocks.{i}.attn.q.weight": ParamProcessingConversion(
                tensor_conversion=RearrangeTensorConversion("(n h) m -> n m h", n=self.cfg.n_heads),
            ),
            "blocks.{i}.attn.k.weight": ParamProcessingConversion(
                tensor_conversion=RearrangeTensorConversion("(n h) m -> n m h", n=self.cfg.n_heads),
            ),
            "blocks.{i}.attn.v.weight": ParamProcessingConversion(
                tensor_conversion=RearrangeTensorConversion("(n h) m -> n m h", n=self.cfg.n_heads),
            ),
            "blocks.{i}.attn.o.weight": ParamProcessingConversion(
                tensor_conversion=RearrangeTensorConversion("m (n h) -> n h m", n=self.cfg.n_heads),
            ),
        }

        # OPT-350m is uniquely the only OPT size where word_embed_proj_dim (512)
        # != hidden_size (1024).  It uses project_in/project_out linear layers
        # instead of a final_layer_norm.  Detect this and conditionally include
        # ln_final only when the model actually has one.
        word_embed_proj_dim = getattr(self.cfg, "word_embed_proj_dim", self.cfg.d_model)
        has_final_layer_norm = word_embed_proj_dim == self.cfg.d_model

        self.component_mapping = {
            "embed": EmbeddingBridge(name="model.decoder.embed_tokens"),
            "pos_embed": PosEmbedBridge(name="model.decoder.embed_positions"),
            "blocks": _OptBlockBridge(
                name="model.decoder.layers",
                # fc2 IS the mlp output (no container fires hook_out). No
                # hook_mlp_in override: pre-norm, the block already provides it.
                hook_alias_overrides={"hook_mlp_out": "mlp.out.hook_out"},
                submodules={
                    "ln1": NormalizationBridge(
                        name="self_attn_layer_norm",
                        config=self.cfg,
                        use_native_layernorm_autograd=True,
                    ),
                    "attn": _OptAttentionBridge(
                        name="self_attn",
                        config=self.cfg,
                        requires_attention_mask=True,  # OPT requires attention_mask
                        attention_mask_4d=True,  # OPT expects 4D mask [batch, 1, tgt_len, src_len]
                        submodules={
                            "q": LinearBridge(name="q_proj"),
                            "k": LinearBridge(name="k_proj"),
                            "v": LinearBridge(name="v_proj"),
                            "o": LinearBridge(name="out_proj"),
                        },
                    ),
                    "ln2": self._with_unflatten(
                        NormalizationBridge(
                            name="final_layer_norm",
                            config=self.cfg,
                            use_native_layernorm_autograd=True,
                        )
                    ),
                    # Containerless fc1/fc2, as BERT. ln2/fc1/fc2 run inside
                    # HF's [batch*seq, d] region — hence the unflatten wrap.
                    "mlp": self._with_unflatten(
                        MLPBridge(
                            name=None,
                            config=self.cfg,
                            submodules={
                                "in": LinearBridge(name="fc1"),
                                "out": LinearBridge(name="fc2"),
                            },
                        )
                    ),
                },
            ),
            "unembed": UnembeddingBridge(name="lm_head"),
        }
        if has_final_layer_norm:
            self.component_mapping["ln_final"] = NormalizationBridge(
                name="model.decoder.final_layer_norm",
                config=self.cfg,
                use_native_layernorm_autograd=True,
            )
        # project_in/project_out bridge word_embed_proj_dim <-> hidden_size.
        if not has_final_layer_norm:
            self.component_mapping["project_in"] = LinearBridge(name="model.decoder.project_in")
            self.component_mapping["project_out"] = LinearBridge(name="model.decoder.project_out")
