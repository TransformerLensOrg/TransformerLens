"""DINOv2 architecture adapter.

Supports HF `Dinov2Model` and `Dinov2WithRegistersModel` (bare encoders).
"""

from typing import Any, Optional

import torch
import transformers
from packaging import version

from transformer_lens.model_bridge.architecture_adapter import ArchitectureAdapter
from transformer_lens.model_bridge.generalized_components import (
    BlockBridge,
    JointGateUpMLPBridge,
    LinearBridge,
    MLPBridge,
    NormalizationBridge,
    VisionAttentionBridge,
)
from transformer_lens.model_bridge.generalized_components.base import (
    GeneralizedComponent,
)

# transformers 5.18 (huggingface/transformers#46266) flattened Dinov2Attention into
# q_proj/k_proj/v_proj/o_proj and the SwiGLU FFN into gate_proj/up_proj/down_proj.
_FLAT_LAYOUT = version.parse(transformers.__version__).release >= (5, 18)


class _Dinov2BlockBridge(BlockBridge):
    """Before transformers 5.18 Dinov2Encoder passes each layer the hidden states alone and
    expects a bare tensor back, which the tuple-normalizing heuristic would otherwise wrap."""

    @staticmethod
    def _is_standalone_hidden_state_call(args: tuple, kwargs: dict) -> bool:
        return False

    # Read by the cache: the per-channel scales HF applies to the attention and MLP
    # outputs before the residual add, which W_O and W_out leave out.
    @property
    def attn_layer_scale(self) -> torch.Tensor:
        return self.ls1.original_component.lambda1

    @property
    def mlp_layer_scale(self) -> torch.Tensor:
        return self.ls2.original_component.lambda1


class _Dinov2AttentionBridge(VisionAttentionBridge):
    """DINOv2's attention, whose softmax HF leaves in the dtype of the scores."""

    softmax_dtype: Optional[torch.dtype] = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Any:
        output, pattern = super().forward(hidden_states, attention_mask, **kwargs)
        # From transformers 5.18 Dinov2Layer unpacks (output, weights).
        return (output, pattern) if _FLAT_LAYOUT else output

    def _attend(
        self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        output, pattern = super()._attend(hidden_states, attention_mask)
        if not _FLAT_LAYOUT:
            attention: Any = self.original_component
            output = attention.output.dropout(output)
        return output, pattern


class Dinov2ArchitectureAdapter(ArchitectureAdapter):
    """Architecture adapter for DINOv2 vision encoders, with or without registers.

    Pre-LN ViT blocks whose sublayer outputs are scaled per channel (`layer_scale1`,
    `layer_scale2`) before the residual add, so hook_attn_out / hook_mlp_out read the
    scaled outputs and the cache applies the scales to head and neuron results.
    Register tokens, the mask token and position-embedding interpolation all live
    inside the wrapped embeddings module.
    """

    supports_generation: bool = False
    applicable_phases: list[int] = [1]
    # Centering acts before the per-channel layer scale, which moves the removed mean off
    # the all-ones direction LayerNorm ignores.
    supports_center_writing_weights: bool = False

    def __init__(self, cfg: Any) -> None:
        super().__init__(cfg)

        swiglu = bool(getattr(cfg, "use_swiglu_ffn", False))
        self.cfg.is_visual_model = True
        self.cfg.normalization_type = "LN"
        self.cfg.positional_embedding_type = "standard"
        self.cfg.final_rms = False
        self.cfg.gated_mlp = swiglu
        self.cfg.attn_only = False

        d_mlp = int(self.cfg.d_model * getattr(cfg, "mlp_ratio", 4))
        if swiglu:
            # Dinov2SwiGLUFFN hard-codes SiLU, leaving hidden_act unused, and shrinks the width.
            self.cfg.act_fn = "silu"
            setattr(self.cfg, "hidden_act", "silu")
            d_mlp = (int(d_mlp * 2 / 3) + 7) // 8 * 8
        self.cfg.d_mlp = d_mlp

        self.weight_processing_conversions = {
            **self._qkvo_weight_conversions(include_biases=True),
        }

        mlp: MLPBridge
        if swiglu and _FLAT_LAYOUT:
            mlp = self._gated_mlp()
        elif swiglu:
            mlp = JointGateUpMLPBridge(
                name="mlp",
                config=self.cfg,
                fused_attr="weights_in",
                submodules={"out": LinearBridge(name="weights_out")},
            )
        else:
            mlp = MLPBridge(
                name="mlp",
                config=self.cfg,
                submodules={"in": LinearBridge(name="fc1"), "out": LinearBridge(name="fc2")},
            )

        self.component_mapping = {
            "embed": GeneralizedComponent(name="embeddings"),
            "blocks": _Dinov2BlockBridge(
                name="encoder.layer",
                hook_alias_overrides={
                    "hook_attn_out": "ls1.hook_out",
                    "hook_mlp_out": "ls2.hook_out",
                },
                submodules={
                    "ln1": NormalizationBridge(
                        name="norm1", config=self.cfg, use_native_layernorm_autograd=True
                    ),
                    "attn": _Dinov2AttentionBridge(
                        name="attention",
                        config=self.cfg,
                        # Before transformers 5.18 it sits on the nested self-attention.
                        dropout_attr=(
                            "attention_dropout" if _FLAT_LAYOUT else "attention.dropout_prob"
                        ),
                        submodules=(
                            {
                                "q": LinearBridge(name="q_proj"),
                                "k": LinearBridge(name="k_proj"),
                                "v": LinearBridge(name="v_proj"),
                                "o": LinearBridge(name="o_proj"),
                            }
                            if _FLAT_LAYOUT
                            else {
                                "q": LinearBridge(name="attention.query"),
                                "k": LinearBridge(name="attention.key"),
                                "v": LinearBridge(name="attention.value"),
                                "o": LinearBridge(name="output.dense"),
                            }
                        ),
                    ),
                    "ls1": GeneralizedComponent(name="layer_scale1"),
                    "ln2": NormalizationBridge(
                        name="norm2", config=self.cfg, use_native_layernorm_autograd=True
                    ),
                    "mlp": mlp,
                    "ls2": GeneralizedComponent(name="layer_scale2"),
                },
            ),
            "ln_final": NormalizationBridge(
                name="layernorm", config=self.cfg, use_native_layernorm_autograd=True
            ),
        }
