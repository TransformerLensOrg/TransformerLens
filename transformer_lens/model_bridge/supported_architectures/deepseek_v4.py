"""DeepSeek V4 architecture adapter.

DeepSeek V4 replaces V2/V3's MLA path with a hybrid local/compressed attention
stack and keeps ``hc_mult`` residual streams alive between blocks through
manifold-constrained Hyper-Connections (mHC). The adapter delegates those
architecture-specific calculations to Transformers while exposing the modules
that are useful for interpretability: mHC collapse/mix tensors, compressed KV
states and masks, Lightning Indexer selections, attention projections, and MoE
routing/expert outputs.
"""

import warnings
from typing import Any, Dict, Optional

import torch

from transformer_lens.hook_points import HookPoint
from transformer_lens.model_bridge.architecture_adapter import ArchitectureAdapter
from transformer_lens.model_bridge.generalized_components import (
    BlockBridge,
    EmbeddingBridge,
    GatedMLPBridge,
    LinearBridge,
    MoEBridge,
    RMSNormalizationBridge,
    RotaryEmbeddingBridge,
    UnembeddingBridge,
)
from transformer_lens.model_bridge.generalized_components.base import (
    GeneralizedComponent,
)
from transformer_lens.utilities.attn_implementation import force_eager_attention


def _stream_stack_probe(
    component: GeneralizedComponent,
    batch_size: int,
    seq_len: int,
    device: Optional[torch.device],
    dtype: Optional[torch.dtype],
) -> Dict[str, Any]:
    """Random ``[batch, pos, hc_mult, d_model]`` input for a module that reads the mHC stack."""
    module = component.original_component
    hc_mult = int(getattr(module, "hc_mult", 1))
    d_model = int(getattr(component.config, "d_model", 0)) if component.config else 0
    if not d_model:
        # hc_head has no bridge config; its mix weight is [hc_mult, hc_mult * d_model].
        fn = getattr(module, "hc_fn", None)
        d_model = int(fn.shape[-1]) // hc_mult if isinstance(fn, torch.Tensor) else 768
    return {
        "args": (
            torch.randn(
                batch_size,
                seq_len,
                hc_mult,
                d_model,
                device=device or torch.device("cpu"),
                dtype=dtype or torch.float32,
            ),
        )
    }


class DeepseekV4HyperConnectionBridge(GeneralizedComponent):
    """Bridge an mHC module without discarding its three distinct outputs.

    ``hook_in`` sees the full ``[batch, pos, hc_mult, d_model]`` residual stack.
    ``hook_post`` and ``hook_comb`` expose the learned expansion and stream-mix
    weights, while ``hook_out`` exposes the collapsed conventional residual that
    enters attention or the MLP.
    """

    def __init__(
        self,
        name: str,
        config: Optional[Any] = None,
        submodules: Optional[Dict[str, GeneralizedComponent]] = None,
    ) -> None:
        super().__init__(name, config, submodules=submodules or {})
        self.hook_post = HookPoint()
        self.hook_comb = HookPoint()

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Run the native mHC module and hook each returned tensor separately."""
        if self.original_component is None:
            raise RuntimeError(
                f"Original component not set for {self.name}. Call set_original_component() first."
            )

        if args and isinstance(args[0], torch.Tensor):
            args = (self.hook_in(args[0]),) + args[1:]
        elif isinstance(kwargs.get("hidden_streams"), torch.Tensor):
            kwargs["hidden_streams"] = self.hook_in(kwargs["hidden_streams"])

        output = self.original_component(*args, **kwargs)
        if not isinstance(output, tuple) or len(output) != 3:
            raise RuntimeError(
                f"DeepSeek V4 hyper-connection {self.name} returned an unexpected output"
            )

        post, comb, collapsed = output
        return self.hook_post(post), self.hook_comb(comb), self.hook_out(collapsed)

    def get_random_inputs(
        self,
        batch_size: int = 2,
        seq_len: int = 8,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Dict[str, Any]:
        """Random stream-stack input for isolated component testing."""
        return _stream_stack_probe(self, batch_size, seq_len, device, dtype)


class DeepseekV4HyperHeadBridge(GeneralizedComponent):
    """Bridge the final stream collapse that feeds ``ln_final``."""

    def get_random_inputs(
        self,
        batch_size: int = 2,
        seq_len: int = 8,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Dict[str, Any]:
        """Random stream-stack input for isolated component testing."""
        return _stream_stack_probe(self, batch_size, seq_len, device, dtype)


class DeepseekV4MoEBridge(MoEBridge):
    """MoE bridge whose first layers route by token id instead of by hidden state."""

    def get_random_inputs(
        self,
        batch_size: int = 2,
        seq_len: int = 8,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Dict[str, Any]:
        """Random inputs for isolated testing; hash-routed layers also need ``input_ids``."""
        inputs = super().get_random_inputs(batch_size, seq_len, device, dtype)
        gate = getattr(self.original_component, "gate", None)
        table = getattr(gate, "tid2eid", None)
        if not getattr(self.original_component, "is_hash", False) or table is None:
            return inputs
        input_ids = torch.randint(0, int(table.shape[0]), (batch_size, seq_len), device=device)
        return {"hidden_states": inputs["args"][0], "input_ids": input_ids}


class DeepseekV4CompressorBridge(GeneralizedComponent):
    """Bridge CSA/HCA compression and expose compressed KV plus block bias."""

    def __init__(
        self,
        name: str,
        config: Optional[Any] = None,
        submodules: Optional[Dict[str, GeneralizedComponent]] = None,
        optional: bool = False,
    ) -> None:
        super().__init__(
            name,
            config,
            submodules=submodules or {},
            optional=optional,
        )
        self.hook_block_bias = HookPoint()

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Run the native compressor, preserving and hooking both outputs."""
        if self.original_component is None:
            raise RuntimeError(
                f"Original component not set for {self.name}. Call set_original_component() first."
            )

        if args and isinstance(args[0], torch.Tensor):
            args = (self.hook_in(args[0]),) + args[1:]
        elif isinstance(kwargs.get("hidden_states"), torch.Tensor):
            kwargs["hidden_states"] = self.hook_in(kwargs["hidden_states"])

        output = self.original_component(*args, **kwargs)
        if not isinstance(output, tuple) or len(output) != 2:
            raise RuntimeError(f"DeepSeek V4 compressor {self.name} returned an unexpected output")

        compressed_kv, block_bias = output
        compressed_kv = self.hook_out(compressed_kv)
        if isinstance(block_bias, torch.Tensor) and block_bias.dtype == torch.bool:
            # transformers >= 5.26 returns a visibility mask; hook the bias attention builds from it.
            bias = torch.zeros_like(block_bias, dtype=compressed_kv.dtype)
            bias = bias.masked_fill(~block_bias, float("-inf")).unsqueeze(1)
            bias = self.hook_block_bias(bias)
            if not ((bias == 0) | (bias == float("-inf"))).all():
                warnings.warn(
                    f"A hook on {self.hook_block_bias.name} set values other than 0 and -inf, "
                    "but transformers >= 5.26 passes attention a visibility mask instead of this "
                    "bias: entries at 0 stay visible and every other entry is hidden.",
                    UserWarning,
                )
            block_bias = bias.squeeze(1) == 0
        elif isinstance(block_bias, torch.Tensor):
            block_bias = self.hook_block_bias(block_bias)
        return compressed_kv, block_bias


class DeepseekV4BlockBridge(BlockBridge):
    """Block bridge whose input/output hooks carry the full mHC stream stack.

    Standard residual aliases are intentionally omitted: V4's block boundary is
    four-dimensional, and presenting it as a conventional single residual stream
    would make otherwise-valid patching code silently target the wrong tensor.
    The collapsed attention/MLP inputs are available at ``attn_hc.hook_out`` and
    ``mlp_hc.hook_out`` respectively.
    """

    hook_aliases: dict[str, str | list[str]] = {}
    hook_out_is_single_residual_stream: bool = False
    maintain_native_attention: bool = True


def _compressor_bridge(cfg: Any) -> DeepseekV4CompressorBridge:
    """Build the common CSA/HCA compressor mapping, including optional indexer."""
    return DeepseekV4CompressorBridge(
        name="compressor",
        config=cfg,
        optional=True,
        submodules={
            "kv_proj": LinearBridge(name="kv_proj"),
            "gate_proj": LinearBridge(name="gate_proj"),
            "kv_norm": RMSNormalizationBridge(name="kv_norm", config=cfg),
            "rotary_emb": RotaryEmbeddingBridge(name="rotary_emb", config=cfg),
            "indexer": GeneralizedComponent(
                name="indexer",
                optional=True,
                submodules={
                    "kv_proj": LinearBridge(name="kv_proj"),
                    "gate_proj": LinearBridge(name="gate_proj"),
                    "kv_norm": RMSNormalizationBridge(name="kv_norm", config=cfg),
                    "q_b_proj": LinearBridge(name="q_b_proj"),
                    "scorer": GeneralizedComponent(
                        name="scorer",
                        submodules={
                            "weights_proj": LinearBridge(name="weights_proj"),
                        },
                    ),
                    "rotary_emb": RotaryEmbeddingBridge(name="rotary_emb", config=cfg),
                },
            ),
        },
    )


class DeepSeekV4ArchitectureAdapter(ArchitectureAdapter):
    """Adapter for ``DeepseekV4ForCausalLM`` (Flash and Pro variants)."""

    applicable_phases: list[int] = [1, 2, 3, 4]

    def __init__(self, cfg: Any) -> None:
        super().__init__(cfg)

        self.cfg.normalization_type = "RMS"
        self.cfg.uses_rms_norm = True
        self.cfg.final_rms = True
        self.cfg.rmsnorm_uses_offset = False
        self.cfg.positional_embedding_type = "rotary"
        self.cfg.gated_mlp = True
        self.cfg.attn_implementation = "eager"

        # Folding/centering assumes one additive residual stream. Applying either
        # transform to mHC's learned collapse/expand path is not basis preserving.
        self.supports_fold_ln = False
        self.supports_center_writing_weights = False
        self.weight_processing_conversions = {}

        def hyper_connection(name: str) -> DeepseekV4HyperConnectionBridge:
            return DeepseekV4HyperConnectionBridge(
                name=name,
                config=self.cfg,
                submodules={
                    "input_norm": GeneralizedComponent(name="input_norm"),
                },
            )

        attention = GeneralizedComponent(
            name="self_attn",
            submodules={
                "q_a_proj": LinearBridge(name="q_a_proj"),
                "q_a_norm": RMSNormalizationBridge(name="q_a_norm", config=self.cfg),
                "q_b_proj": LinearBridge(name="q_b_proj"),
                "q_b_norm": GeneralizedComponent(name="q_b_norm"),
                "kv_proj": LinearBridge(name="kv_proj"),
                "kv_norm": RMSNormalizationBridge(name="kv_norm", config=self.cfg),
                "compressor": _compressor_bridge(self.cfg),
                "o_a_proj": GeneralizedComponent(name="o_a_proj"),
                "o_b_proj": LinearBridge(name="o_b_proj"),
            },
        )

        mlp = DeepseekV4MoEBridge(
            name="mlp",
            config=self.cfg,
            submodules={
                "gate": GeneralizedComponent(name="gate"),
                "experts": GeneralizedComponent(name="experts"),
                "shared_experts": GatedMLPBridge(
                    name="shared_experts",
                    config=self.cfg,
                    submodules={
                        "gate": LinearBridge(name="gate_proj"),
                        "in": LinearBridge(name="up_proj"),
                        "out": LinearBridge(name="down_proj"),
                    },
                ),
            },
        )

        self.component_mapping = {
            "embed": EmbeddingBridge(name="model.embed_tokens"),
            "rotary_emb": RotaryEmbeddingBridge(name="model.rotary_emb", config=self.cfg),
            "blocks": DeepseekV4BlockBridge(
                name="model.layers",
                config=self.cfg,
                submodules={
                    "attn_hc": hyper_connection("attn_hc"),
                    "ln1": RMSNormalizationBridge(name="input_layernorm", config=self.cfg),
                    "attn": attention,
                    "mlp_hc": hyper_connection("ffn_hc"),
                    "ln2": RMSNormalizationBridge(name="post_attention_layernorm", config=self.cfg),
                    "mlp": mlp,
                },
            ),
            "hc_head": DeepseekV4HyperHeadBridge(
                name="model.hc_head",
                submodules={
                    "input_norm": GeneralizedComponent(name="input_norm"),
                },
            ),
            "ln_final": RMSNormalizationBridge(name="model.norm", config=self.cfg),
            "unembed": UnembeddingBridge(name="lm_head"),
        }

    def prepare_loading(self, model_name: str, model_kwargs: dict) -> None:
        """Force eager attention so the delegated attention path is deterministic."""
        model_kwargs["attn_implementation"] = "eager"

    def prepare_model(self, hf_model: Any) -> None:
        """Force eager attention on a pre-loaded model before installing bridges."""
        force_eager_attention(hf_model, per_layer=True)
