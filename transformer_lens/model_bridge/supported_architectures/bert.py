"""BERT architecture adapter.

This module provides the architecture adapter for BERT models.
"""

from typing import Any, Optional

import torch

from transformer_lens.conversion_utils.conversion_steps import RearrangeTensorConversion
from transformer_lens.conversion_utils.param_processing_conversion import (
    ParamProcessingConversion,
)
from transformer_lens.model_bridge.architecture_adapter import ArchitectureAdapter
from transformer_lens.model_bridge.generalized_components import (
    AttentionBridge,
    BertPoolerBridge,
    BlockBridge,
    EmbeddingBridge,
    LinearBridge,
    MLPBridge,
    NormalizationBridge,
    PosEmbedBridge,
    UnembeddingBridge,
)


class _BertAttentionBridge(AttentionBridge):
    """Runs the eager steps of HF's BertSelfAttention itself, so hook_attn_scores holds the
    pre-softmax scores and edits to it or hook_pattern reach the output.

    HF's BertAttention still calls that module, then applies the output projection, dropout
    and residual norm.
    """

    computes_attention_itself: bool = True

    def set_original_component(self, original_component: torch.nn.Module) -> None:
        """Set HF's BertAttention and replace the forward of its self-attention.

        Running the attention as that module's own forward keeps the forward hooks on it
        firing, which HF records output_attentions with.
        """
        super().set_original_component(original_component)
        self_attention: Any = original_component.self
        # True only with config.is_decoder, as in BertLMHeadModel.
        self.is_causal = self_attention.is_causal
        self._layer_idx = self_attention.layer_idx
        self_attention.forward = self._attend

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Any:
        attention: Any = self.original_component
        output, pattern = attention(self.hook_in(hidden_states), attention_mask, **kwargs)
        return self.hook_out(output), pattern

    def _attend(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """HF's eager attention up to the output projection, returning z and the pattern."""
        attention: Any = self.original_component
        heads = (*hidden_states.shape[:-1], -1, attention.self.attention_head_size)
        q = self.q(hidden_states).reshape(heads).transpose(1, 2)
        k = self.k(hidden_states).reshape(heads).transpose(1, 2)
        v = self.v(hidden_states).reshape(heads).transpose(1, 2)
        cache = self._kv_cache_from_kwargs(kwargs)
        # With cross-attention layers HF passes one cache holding both kinds.
        cache = getattr(cache, "self_attention_cache", cache)
        k, v = self._update_kv_cache(k, v, cache=cache)
        scores = torch.matmul(q, k.transpose(2, 3)) * attention.self.scaling
        scores = self._apply_reconstruct_attention_mask(
            scores, attention_mask, seq_len=k.shape[-2], q_seq_len=q.shape[-2]
        )
        scores = self.hook_attn_scores(scores)
        pattern = self._masked_softmax(scores, attention_mask=attention_mask)
        pattern = self.hook_pattern(attention.self.dropout(pattern))
        z = torch.matmul(pattern, v).transpose(1, 2).contiguous()
        return z.reshape(*hidden_states.shape[:-1], -1), pattern


class BertArchitectureAdapter(ArchitectureAdapter):
    """Architecture adapter for BERT models."""

    supports_generation: bool = False

    def __init__(self, cfg: Any) -> None:
        """Initialize the BERT architecture adapter.

        Args:
            cfg: The configuration object.
        """
        super().__init__(cfg)

        # Set config variables for weight processing
        self.cfg.normalization_type = "LN"
        self.cfg.positional_embedding_type = "standard"
        self.cfg.final_rms = False
        self.cfg.gated_mlp = False
        self.cfg.attn_only = False
        # Encoder self-attention sees every position, so right padding must be masked.
        self.cfg.attention_dir = "bidirectional"

        # BERT uses post-LN (LayerNorm after residual, not before sublayer).
        # fold_ln assumes pre-LN (LN before sublayer) and folds ln1 into attention
        # QKV and ln2 into MLP. For post-LN, ln1 output feeds MLP (not attention)
        # and ln2 output feeds next block's attention (not MLP), so folding into
        # the wrong sublayer produces incorrect results.
        self.supports_fold_ln = False

        n_heads = self.cfg.n_heads

        self.weight_processing_conversions = {
            "blocks.{i}.attn.q.weight": ParamProcessingConversion(
                tensor_conversion=RearrangeTensorConversion(
                    "(h d_head) d_model -> h d_model d_head", h=n_heads
                ),
            ),
            "blocks.{i}.attn.k.weight": ParamProcessingConversion(
                tensor_conversion=RearrangeTensorConversion(
                    "(h d_head) d_model -> h d_model d_head", h=n_heads
                ),
            ),
            "blocks.{i}.attn.v.weight": ParamProcessingConversion(
                tensor_conversion=RearrangeTensorConversion(
                    "(h d_head) d_model -> h d_model d_head", h=n_heads
                ),
            ),
            "blocks.{i}.attn.q.bias": ParamProcessingConversion(
                tensor_conversion=RearrangeTensorConversion("(h d_head) -> h d_head", h=n_heads),
            ),
            "blocks.{i}.attn.k.bias": ParamProcessingConversion(
                tensor_conversion=RearrangeTensorConversion("(h d_head) -> h d_head", h=n_heads),
            ),
            "blocks.{i}.attn.v.bias": ParamProcessingConversion(
                tensor_conversion=RearrangeTensorConversion("(h d_head) -> h d_head", h=n_heads),
            ),
            "blocks.{i}.attn.o.weight": ParamProcessingConversion(
                tensor_conversion=RearrangeTensorConversion(
                    "d_model (h d_head) -> h d_head d_model", h=n_heads
                ),
            ),
        }

        # Set up component mapping
        # MLM defaults; prepare_model() adjusts for other task heads (e.g., NSP).
        self.component_mapping = {
            "embed": EmbeddingBridge(name="bert.embeddings.word_embeddings"),
            "token_type_embed": EmbeddingBridge(name="bert.embeddings.token_type_embeddings"),
            "pos_embed": PosEmbedBridge(name="bert.embeddings.position_embeddings"),
            "embed_ln": NormalizationBridge(
                name="bert.embeddings.LayerNorm",
                config=self.cfg,
                use_native_layernorm_autograd=True,
            ),
            "blocks": BlockBridge(
                name="bert.encoder.layer",
                # BERT has no single MLP module (intermediate.dense and output.dense
                # are siblings in BertLayer), so the MLPBridge forward is never called
                # and mlp.hook_out never fires. Redirect hook_mlp_out to the actual
                # MLP output hook (output of the "out" linear layer).
                hook_alias_overrides={
                    "hook_mlp_out": "mlp.out.hook_out",
                    "hook_mlp_in": "mlp.in.hook_in",
                },
                submodules={
                    "ln1": NormalizationBridge(
                        name="attention.output.LayerNorm",
                        config=self.cfg,
                        use_native_layernorm_autograd=True,
                    ),
                    "ln2": NormalizationBridge(
                        name="output.LayerNorm",
                        config=self.cfg,
                        use_native_layernorm_autograd=True,
                    ),
                    "attn": _BertAttentionBridge(
                        name="attention",
                        config=self.cfg,
                        submodules={
                            "q": LinearBridge(name="self.query"),
                            "k": LinearBridge(name="self.key"),
                            "v": LinearBridge(name="self.value"),
                            "o": LinearBridge(name="output.dense"),
                        },
                    ),
                    "mlp": MLPBridge(
                        name=None,
                        config=self.cfg,
                        submodules={
                            "in": LinearBridge(name="intermediate.dense"),
                            "out": LinearBridge(name="output.dense"),
                        },
                    ),
                },
            ),
            "mlm_head": LinearBridge(name="cls.predictions.transform.dense"),
            "unembed": UnembeddingBridge(name="cls.predictions.decoder"),
            "ln_final": NormalizationBridge(
                name="cls.predictions.transform.LayerNorm",
                config=self.cfg,
                use_native_layernorm_autograd=True,
            ),
        }

    def prepare_model(self, hf_model: Any) -> None:
        """Adjust component mapping based on the actual HF model variant.

        BertForMaskedLM has cls.predictions (MLM head).
        BertForNextSentencePrediction has cls.seq_relationship (NSP head)
        and no MLM-specific LayerNorm.
        """
        if getattr(getattr(hf_model, "bert", None), "pooler", None) is not None:
            # Wrap the pooler itself, not its inner Linear: HF applies tanh after
            # the projection, so hook_out here is the pooled [CLS] that
            # HookedEncoder's BertPooler exposes as hook_pooler_out. The dense
            # stays hookable as a submodule for the pre-activation projection.
            self.components["pooler"] = BertPoolerBridge(
                name="bert.pooler",
                submodules={"dense": LinearBridge(name="dense")},
            )

        has_predictions = hasattr(getattr(hf_model, "cls", None), "predictions")
        has_nsp_head = hasattr(getattr(hf_model, "cls", None), "seq_relationship")
        if has_nsp_head and has_predictions:
            self.components["nsp_head"] = LinearBridge(name="cls.seq_relationship")
        elif has_nsp_head:
            # NSP-only model — swap head components.
            self.components["unembed"] = UnembeddingBridge(name="cls.seq_relationship")
            self.components.pop("mlm_head", None)
            self.components.pop("ln_final", None)
