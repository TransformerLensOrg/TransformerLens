"""ViT / DeiT architecture adapter.

Supports HF `ViTModel`, `ViTForImageClassification`, `DeiTModel`,
`DeiTForImageClassification` (single CLS-token classifier head) and
`DeiTForImageClassificationWithTeacher`. Encoder blocks
are structurally near-identical between ViT and DeiT — same field names
(layernorm_before/after, attention.{q,k,v,o}_proj, mlp.{fc1,fc2}) — differing
only in the embeddings module used (DeiT's carries an extra distillation token,
which is invisible to this adapter — see vision_embeddings.py).

`DeiTForImageClassificationWithTeacher` returns the mean of two heads:
`cls_classifier` on the CLS token (mapped as `unembed`) and
`distillation_classifier` on the distillation token (`distillation_unembed`).

ViT/DeiT blocks are pre-LN (LayerNorm applied *before* attention/MLP, residual
added after — same shape as Llama/GPT2), unlike BERT's post-LN. That's why
`supports_fold_ln = True` here where BertArchitectureAdapter sets it False.

NOTE (transformers >= the ViT/DeiT flattening refactor): as of this version of
`modeling_vit.py`, HF removed the separate `ViTEncoder` wrapper — the blocks
now live directly at `<prefix>.layers` on the model, not `<prefix>.encoder.layer`.
Attention was flattened too: `ViTAttention` now owns `q_proj`/`k_proj`/`v_proj`/
`o_proj` directly (no more nested `attention.attention.{query,key,value}` +
`output.dense`). And `ViTLayer` already exposes a flat `.mlp` submodule
(`ViTMLP` with `.fc1`/`.fc2`) instead of the old `intermediate`/`output` split.
Because of this, the old `ViTMLPWrapper` shim, the block-forward tuple-unwrapping
monkey-patch (`ViTLayer.forward` returns a plain tensor now, not a tuple), and
the `hf_model.encoder_layer = hf_model.encoder.layer` aliasing hack are all
gone — the component mapping below points straight at the real attributes.
"""

from typing import Any, Dict

import torch

from transformer_lens.conversion_utils.conversion_steps import RearrangeTensorConversion
from transformer_lens.conversion_utils.param_processing_conversion import (
    ParamProcessingConversion,
)
from transformer_lens.model_bridge.architecture_adapter import (
    ArchitectureAdapter,
    ResidualLayout,
)
from transformer_lens.model_bridge.generalized_components import (
    AttentionBridge,
    BlockBridge,
    LinearBridge,
    MLPBridge,
    NormalizationBridge,
)
from transformer_lens.model_bridge.generalized_components.vision_classifier_head import (
    VisionClassifierHeadBridge,
)
from transformer_lens.model_bridge.generalized_components.vision_embeddings import (
    VisionEmbeddingsBridge,
)


class ViTArchitectureAdapter(ArchitectureAdapter):
    """Architecture adapter for ViT and DeiT vision models."""

    supports_generation: bool = False

    # Vision models have no tokenizer, so of the text phases only Phase 1 (HF
    # parity on pixel input) applies — Phases 2/3 compare text logits/loss and
    # Phase 4 needs text generation. Phase 9 (vision hook/cache
    # tests) is gated by is_visual_model, not this list; _full_and_core_phases()
    # routes "vision" architectures to {1, 9}.
    applicable_phases: list[int] = [1]

    def __init__(self, cfg: Any) -> None:
        super().__init__(cfg)

        self.cfg.is_visual_model = True
        self.cfg.normalization_type = "LN"
        self.cfg.positional_embedding_type = "standard"
        self.cfg.final_rms = False
        self.cfg.gated_mlp = False
        self.cfg.attn_only = False
        self.supports_fold_ln = True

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

        self.component_mapping = self._build_component_mapping(prefix="", with_classifier=False)

    def _build_component_mapping(self, prefix: str, with_classifier: bool) -> Dict[str, Any]:
        p = prefix
        mapping: Dict[str, Any] = {
            "embed": VisionEmbeddingsBridge(name=f"{p}embeddings"),
            "blocks": BlockBridge(
                # HF's ViTModel/DeiTModel no longer wrap blocks in a `.encoder`
                # module — they sit directly on `<prefix>.layers`.
                name=f"{p}layers",
                hook_alias_overrides={
                    "hook_mlp_out": "mlp.out.hook_out",
                    "hook_mlp_in": "mlp.in.hook_in",
                },
                submodules={
                    "ln1": NormalizationBridge(
                        name="layernorm_before",
                        config=self.cfg,
                        use_native_layernorm_autograd=True,
                    ),
                    "ln2": NormalizationBridge(
                        name="layernorm_after",
                        config=self.cfg,
                        use_native_layernorm_autograd=True,
                    ),
                    "attn": AttentionBridge(
                        name="attention",
                        config=self.cfg,
                        submodules={
                            # Submodule paths here are resolved relative to the
                            # already-resolved "attn" bridge module itself
                            # (block.attention). ViTAttention/DeiTAttention now
                            # owns q_proj/k_proj/v_proj/o_proj directly
                            # (flattened, no nested self-attention + separate
                            # output.dense module), so no "attention." prefix.
                            "q": LinearBridge(name="q_proj"),
                            "k": LinearBridge(name="k_proj"),
                            "v": LinearBridge(name="v_proj"),
                            "o": LinearBridge(name="o_proj"),
                        },
                    ),
                    "mlp": MLPBridge(
                        name="mlp",
                        config=self.cfg,
                        submodules={
                            # ViTLayer.mlp is a real ViTMLP module now
                            # (fc1/fc2) — no more intermediate/output split,
                            # so no wrapper shim is needed.
                            "in": LinearBridge(name="fc1"),
                            "out": LinearBridge(name="fc2"),
                        },
                    ),
                },
            ),
            "ln_final": NormalizationBridge(
                name=f"{p}layernorm",
                config=self.cfg,
                use_native_layernorm_autograd=True,
            ),
        }
        if with_classifier:
            mapping["unembed"] = VisionClassifierHeadBridge(name="classifier")
        return mapping

    def prepare_model(self, hf_model: Any) -> None:
        """Detect ViTForImageClassification vs DeiTForImageClassification(WithTeacher)
        vs a bare *Model, and add/omit the classifier heads + prefix accordingly.

        No structural patching of the HF model is needed any more: current
        transformers ViT/DeiT blocks already expose a flat `.mlp` (fc1/fc2) and
        return plain tensors from `forward`, and the blocks live directly on
        `<prefix>.layers` rather than behind a now-removed `.encoder` wrapper.
        This method only has to figure out the right prefix/classifier and
        build the component mapping to point at those real attributes.
        """
        # Check for the wrapper module created by HF's ForImageClassification classes.
        # Bare ViTModel / DeiTModel have components at the root, so prefix must be "".
        if hasattr(hf_model, "deit") and not hasattr(hf_model, "vit"):
            prefix = "deit."
        elif hasattr(hf_model, "vit"):
            prefix = "vit."
        else:
            prefix = ""

        with_classifier = hasattr(hf_model, "classifier")
        self.component_mapping = self._build_component_mapping(
            prefix=prefix, with_classifier=with_classifier
        )
        if hasattr(hf_model, "cls_classifier") and hasattr(hf_model, "distillation_classifier"):
            self.component_mapping["unembed"] = VisionClassifierHeadBridge(name="cls_classifier")
            self.component_mapping["distillation_unembed"] = VisionClassifierHeadBridge(
                name="distillation_classifier"
            )
        if not with_classifier and getattr(hf_model, "pooler", None) is not None:
            self.component_mapping["pooler"] = LinearBridge(name="pooler.dense")

    def preprocess_weights(self, state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Fold ln_final into distillation_unembed and center it over the classes, as
        fold_layer_norm and center_unembed do for unembed, the only head they reach."""
        weight = state_dict.get("distillation_unembed.weight")
        if weight is None:
            return state_dict
        bias = state_dict["distillation_unembed.bias"]
        # At least float32, as process_weights folds.
        dtype = torch.promote_types(weight.dtype, torch.float32)
        new_weight, new_bias = weight.to(dtype), bias.to(dtype)
        if self._fold_ln_requested:
            new_bias = new_bias + new_weight @ state_dict["ln_final.bias"].to(dtype)
            new_weight = new_weight * state_dict["ln_final.weight"].to(dtype)
            # Centered over d_model like unembed: the normalized input has zero mean there.
            new_weight = new_weight - new_weight.mean(dim=-1, keepdim=True)
        if self._center_unembed_requested:
            new_weight = new_weight - new_weight.mean(dim=0, keepdim=True)
            new_bias = new_bias - new_bias.mean()
        state_dict["distillation_unembed.weight"] = new_weight.to(weight.dtype)
        state_dict["distillation_unembed.bias"] = new_bias.to(bias.dtype)
        return state_dict

    def residual_layout(self) -> ResidualLayout:
        """Where weight processing folds and centers; the default walk needs a token table.

        A bare encoder returns ``ln_final``'s output, so there it keeps its gain. Weight
        processing does not see the embeddings module's weights, which no component maps;
        postprocess_weights() centers them.
        """
        norm_readers: Dict[str, list[str]] = {}
        residual_writers: list[str] = []
        value_output_pairs: list[tuple[str, str]] = []
        for i in range(self.cfg.n_layers):
            block = f"blocks.{i}"
            norm_readers[f"{block}.ln1"] = [f"{block}.attn.{p}" for p in "qkv"]
            norm_readers[f"{block}.ln2"] = [f"{block}.mlp.in"]
            residual_writers += [f"{block}.attn.o", f"{block}.mlp.out"]
            value_output_pairs.append((f"{block}.attn.v", f"{block}.attn.o"))
        if "unembed" in self.get_component_mapping():
            norm_readers["ln_final"] = ["unembed"]
        return ResidualLayout(
            norm_readers=norm_readers,
            residual_writers=residual_writers,
            value_output_pairs=value_output_pairs,
            refactor_attention=True,
        )

    def postprocess_weights(self, bridge: Any) -> None:
        """Center the embeddings' writes over d_model, as the blocks' writes are.

        The residual stream is then mean-zero everywhere; every read of it is through
        a LayerNorm, so the output is unchanged.
        """
        if not self._center_writing_weights_requested:
            return
        embeddings = bridge.embed.original_component
        projection = embeddings.patch_embeddings.projection
        writes = [(projection.weight, 0), (projection.bias, 0)]
        for name in ("cls_token", "distillation_token", "mask_token", "position_embeddings"):
            writes.append((getattr(embeddings, name, None), -1))
        with torch.no_grad():
            for param, d_model_dim in writes:
                if param is not None:
                    # At least float32, as process_weights centers.
                    value = param.to(torch.promote_types(param.dtype, torch.float32))
                    param.copy_(value - value.mean(d_model_dim, keepdim=True))
