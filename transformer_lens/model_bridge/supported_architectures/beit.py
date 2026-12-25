"""BEiT architecture adapter.

Supports HF `BeitForImageClassification`, which also loads Microsoft's DiT
document classifiers. BEiT blocks use ViT's module names; three things differ:

- Layer scale: `BeitLayer` multiplies the attention and MLP outputs by the
  per-channel parameters `lambda_1` / `lambda_2` inline, so no module outputs
  what is added to the residual stream. prepare_model() folds them into the
  rows of `o_proj` and `fc2` and sets them to ones, so `hook_attn_out` /
  `hook_mlp_out`, `W_O` and `W_out` carry the real residual contributions.
- Mean pooling (`use_mean_pooling`): `beit.layernorm` is an Identity and the
  final norm is `beit.pooler.layernorm`, applied to the mean of the patch
  tokens, so `ln_final` maps there. Its cached scale is then one per image,
  and `apply_ln` divides every position by its image's scale, so the mean of
  a decomposition's patch positions is what `ln_final` normalizes.
- `BeitEmbeddings.forward` takes no `interpolate_pos_encoding` argument (it
  resizes the position table whenever the grid differs), so the embeddings are
  wrapped as a plain component.

The relative position bias, `[1, n_heads, pos, pos]`, is the output of a
module of its own, added to the attention scores inside HF's attention:
`blocks.{i}.rel_pos_bias.hook_out` holds layer i's, and with
`use_shared_relative_position_bias` the one bias every layer adds is
`rel_pos_bias.hook_out`. A hook that returns another tensor replaces it. The
module's first argument is the patch grid, not a tensor, so its `hook_in`
never fires. `hook_pattern` is taken after the softmax, so it includes the
bias.
"""

from typing import Any, Dict

import torch

from transformer_lens.model_bridge.generalized_components import NormalizationBridge
from transformer_lens.model_bridge.generalized_components.base import (
    GeneralizedComponent,
)
from transformer_lens.model_bridge.supported_architectures.vit import (
    ViTArchitectureAdapter,
)


def _fold_layer_scale(scale: Any, linear: torch.nn.Linear) -> None:
    """Fold a per-channel layer scale into the rows of the linear that feeds it."""
    if not isinstance(scale, torch.nn.Parameter):
        # HF stores the float 1.0 when a checkpoint has no layer scale.
        return
    # Multiply in at least float32, so half-precision weights round once.
    dtype = torch.promote_types(linear.weight.dtype, torch.float32)
    with torch.no_grad():
        factor = scale.to(dtype)
        linear.weight.copy_(linear.weight.to(dtype) * factor[:, None])
        if linear.bias is not None:
            linear.bias.copy_(linear.bias.to(dtype) * factor)
        # Ones keep the state dict's keys and make a second fold a no-op.
        scale.fill_(1.0)


class BeitArchitectureAdapter(ViTArchitectureAdapter):
    """Architecture adapter for BEiT (and DiT) image classifiers."""

    # HF calls the bias module with the patch grid, not with hidden states.
    component_test_skip_suffixes = ("rel_pos_bias",)

    def __init__(self, cfg: Any) -> None:
        super().__init__(cfg)
        self.component_mapping = self._build_beit_mapping(mean_pooling=True)

    def _build_beit_mapping(
        self, mean_pooling: bool, layer_bias: bool = False, shared_bias: bool = False
    ) -> Dict[str, Any]:
        mapping = self._build_component_mapping(prefix="beit.", with_classifier=True)
        mapping["embed"] = GeneralizedComponent(name="beit.embeddings")
        if layer_bias:
            mapping["blocks"].submodules["rel_pos_bias"] = GeneralizedComponent(
                name="relative_position_bias"
            )
        if shared_bias:
            mapping["rel_pos_bias"] = GeneralizedComponent(name="beit.shared_position_bias")
        if mean_pooling:
            mapping["ln_final"] = NormalizationBridge(
                name="beit.pooler.layernorm",
                config=self.cfg,
                use_native_layernorm_autograd=True,
            )
        return mapping

    def prepare_model(self, hf_model: Any) -> None:
        """Fold the layer scale and map the final norm and position biases the model uses."""
        for layer in hf_model.beit.layers:
            _fold_layer_scale(layer.lambda_1, layer.attention.o_proj)
            _fold_layer_scale(layer.lambda_2, layer.mlp.fc2)
        pooler = hf_model.beit.pooler
        mean_pooling = getattr(pooler, "layernorm", None) is not None
        self.component_mapping = self._build_beit_mapping(
            mean_pooling=mean_pooling,
            layer_bias=hf_model.beit.layers[0].relative_position_bias is not None,
            shared_bias=hf_model.beit.shared_position_bias is not None,
        )
