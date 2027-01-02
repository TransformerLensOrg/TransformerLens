"""LiquidAI LFM2 gated short-convolution mixer bridge."""
from typing import Any

from transformer_lens.model_bridge.generalized_components.base import (
    GeneralizedComponent,
)
from transformer_lens.model_bridge.generalized_components.depthwise_conv1d import (
    route_causal_conv1d,
)


class Lfm2ShortConvBridge(GeneralizedComponent):
    """Wrapper around LFM2's double-gated short-convolution mixer.

    Delegates the forward to HF's ``Lfm2ShortConv`` (preserving its fast CUDA /
    slow PyTorch dispatch and cache handling) and hooks the residual-stream
    input/output. Inner in_proj / conv / out_proj are spliced in as submodules,
    so their hooks fire during HF's own forward.

    Decode-step caveat: on stateful generation HF's conv path reads
    ``conv.weight`` directly instead of calling ``self.conv(...)``, so
    ``conv.hook_out`` fires only on prefill — see DepthwiseConv1DBridge.

    Kernel caveat: from transformers 5.15 prefill is routed through the conv bridge on
    both the fast and slow paths, running the torch convolution even where a
    causal-conv1d kernel is installed. Below 5.15 the conv hooks fire only on the
    slow path (no CUDA kernel, or torch dynamo compiling).
    """

    hook_aliases = {
        "hook_in_proj": "in.hook_out",
        "hook_conv": "conv.hook_out",
        "hook_gated": "out.hook_in",
    }

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        # transformers >= 5.15 calls a module-level causal_conv1d_fn with conv's
        # weight; route it through the conv bridge so its hooks fire.
        with route_causal_conv1d(self.original_component, "conv"):
            return super().forward(*args, **kwargs)
