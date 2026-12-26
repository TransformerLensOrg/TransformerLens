"""Architecture adapter base class.

This module contains the base class for architecture adapters that map between different model architectures.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, cast

import torch

from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.conversion_utils.conversion_steps.rearrange_tensor_conversion import (
    RearrangeTensorConversion,
)
from transformer_lens.conversion_utils.param_processing_conversion import (
    ParamProcessingConversion,
)
from transformer_lens.model_bridge.generalized_components.attention import (
    AttentionBridge,
)
from transformer_lens.model_bridge.generalized_components.base import (
    GeneralizedComponent,
)
from transformer_lens.model_bridge.generalized_components.gated_mlp import (
    GatedMLPBridge,
)
from transformer_lens.model_bridge.generalized_components.linear import LinearBridge
from transformer_lens.model_bridge.generalized_components.mlp import MLPBridge
from transformer_lens.model_bridge.generalized_components.position_embeddings_attention import (
    PositionEmbeddingsAttentionBridge,
)
from transformer_lens.model_bridge.types import (
    ComponentMapping,
    RemoteComponent,
    RemoteModel,
    RemotePath,
    TransformerLensPath,
)
from transformer_lens.utilities.activation_functions import apply_softcap
from transformer_lens.utilities.attn_implementation import force_eager_attention


@dataclass(frozen=True)
class ResidualLayout:
    """Where each LayerNorm's output goes and what writes to each residual stream.

    Covers pre-LN architectures the decoder-only ``blocks.{i}`` weight-processing walk
    cannot handle, such as encoder-decoders with cross-attention. Entries are
    state-dict prefixes of components with HF ``nn.Linear`` / ``nn.Embedding``
    layout (``[out, in]`` weights, ``[n, d_model]`` tables).

    Attributes:
        norm_readers: Each LayerNorm prefix mapped to the linears that read its output.
        residual_writers: Linears whose output is added to a residual stream.
        embedding_writers: Embedding tables whose rows are added to a residual stream.
        value_output_pairs: ``(value, output)`` linears of each attention.
        refactor_attention: Whether ``refactor_factored_attn_matrices`` runs. It walks
            ``blocks.{i}.attn.{q,k,v,o}``, so set it only when those are every attention.
    """

    norm_readers: Dict[str, list[str]]
    residual_writers: list[str] = field(default_factory=list)
    embedding_writers: list[str] = field(default_factory=list)
    value_output_pairs: list[tuple[str, str]] = field(default_factory=list)
    refactor_attention: bool = False


class ArchitectureAdapter:
    """Base class for architecture adapters.

    This class provides the interface for adapting between different model architectures.
    It handles both component mapping (for accessing model parts) and weight conversion
    (for initializing weights from one format to another).
    """

    default_cfg: dict[str, Any] = {}

    # verify_models phase applicability. Architectures that cannot participate
    # in specific phases (e.g. SSMs don't have the transformer-shaped hooks/
    # weights the benchmark phases assume) should override. An empty list
    # means "skip verify_models entirely; verification lives in integration
    # tests."
    applicable_phases: list[int] = [1, 2, 3, 4]

    # Whether this architecture supports text generation via generate().
    # Encoder-only models (e.g. BERT, HuBERT) should set this to False.
    supports_generation: bool = True

    # Whether the wrapped forward speaks the HF KV-cache protocol. False for
    # recurrent/convolutional decoders (RWKV's bespoke `state`, HyenaDNA's
    # kwarg-less FFT forward): generation then recomputes the full prefix each
    # step, which is exact but O(n^2).
    supports_kv_cache: bool = True

    # Whether batched generation is sound. False where the wrapped forward
    # ignores attention_mask (RWKV) or rejects it (HyenaDNA), so left-padding
    # would silently corrupt results rather than be masked out.
    supports_batched_generation: bool = True

    # Whether stateful decode steps get the attention mask (HF's Mamba and Mamba-2 drop it).
    stateful_decode_takes_attention_mask: bool = True

    # Whether ALiBi distances come from absolute column indexes rather than the
    # attention mask (MPT), so a masked column before an attended one shifts them.
    alibi_from_column_index: bool = False

    # Name of a native non-autoregressive sampler on the wrapped model, exposed
    # via bridge.diffusion_generate() (e.g. Dream's "diffusion_generate",
    # LLaDA2's/Gidd's "generate"). None means the architecture has none.
    native_sampler: Optional[str] = None

    def native_sampler_kwargs(self, max_new_tokens: int, prompt_len: int) -> Dict[str, Any]:
        """Map a token budget onto the native sampler's own parameter names
        (diffusion samplers each spell the budget differently)."""
        return {"max_new_tokens": max_new_tokens}

    # Runtime gate for enable_compatibility_mode(): set False when the stored-
    # processed-weights forward is known to diverge (e.g. VaultGemma).
    supports_compatibility_mode: bool = True
    # Component paths (by suffix) whose isolated forward cannot run on the
    # component harness's synthesized probes — e.g. fused top-k routers whose
    # forward sorts/scatters. They stay hookable at runtime.
    component_test_skip_suffixes: tuple = ()

    # What the adapter leaves unexposed on purpose: HF module path pattern or hook
    # name -> one-line reason. The adapter coverage check lists each as a declared
    # gap; a declaration explains a gap and never hides it or lifts a failure.
    declared_coverage_gaps: Dict[str, str] = {}

    # Block norms fold_ln leaves holding their gain while it folds the rest: bridge
    # name within a block -> reason. Weight processing warns about each one.
    fold_ln_unfolded_norms: Dict[str, str] = {}

    # With supports_fold_ln = False, whether fold_ln still folds ln_final into the
    # unembedding. Only safe if nothing but the unembedding reads ln_final's output
    # (Ouro and Raven also feed it back into their recurrence).
    supports_fold_final_ln: bool = False

    # Whether each block LayerNorms the whole residual stream after adding to it (post-LN, as in
    # BERT). Every norm rescales all earlier writes, so the stream is not a sum of outputs.
    norms_residual_stream: bool = False

    # Whether run_with_cache should request attention tensors from Hugging Face.
    # Set False when an adapter reconstructs those tensors but the HF wrapper
    # rejects output_attentions=True.
    supports_hf_output_attentions: bool = True

    # Whether Bridge's shifted next-token cross-entropy is meaningful.
    supports_causal_loss: bool = True

    # Keyword the wrapped HF forward takes audio under. Read by the audio seq2seq
    # forward path (cfg.is_audio_seq2seq), e.g. Whisper's log-mel "input_features".
    audio_input_name: str = "input_values"

    # HF-style 4D boolean attention masks keep positions marked True. Override
    # for architectures whose forward path uses True to block attention.
    bool_4d_mask_is_keep: bool = True

    # Optional libraries this adapter needs at load time (e.g. the multimodal group's timm).
    # Checked at construction so a missing one raises a clear error, not a deep HF failure.
    required_libraries: list[str] = []
    # Dependency group that ships required_libraries (named in the error); empty on the base.
    required_libraries_group: str = ""

    def __init__(self, cfg: TransformerBridgeConfig) -> None:
        """Initialize the architecture adapter.

        Args:
            cfg: The configuration object.
        """
        self._check_required_libraries()
        self.cfg = cfg
        self.component_mapping: ComponentMapping | None = None
        self.weight_processing_conversions: Dict[str, ParamProcessingConversion | str] | None = None
        self.uses_split_attention: bool = getattr(cfg, "uses_split_attention", False)
        self._center_unembed_requested: bool = True
        self._fold_ln_requested: bool = True
        self._center_writing_weights_requested: bool = True
        # State-dict keys of weights stored [in, out] (Conv1D), set before weight processing.
        self._in_out_weight_keys: set[str] = set()
        self._merge_default_config()

    def _check_required_libraries(self) -> None:
        """Raise a clear error if an optional library this adapter needs is not installed."""
        import importlib.util

        missing = [lib for lib in self.required_libraries if importlib.util.find_spec(lib) is None]
        if missing:
            joined = ", ".join(missing)
            plural = "y" if len(missing) == 1 else "ies"
            group = self.required_libraries_group
            group_clause = f" from the '{group}' dependency group" if group else ""
            contrib = f" (contributors: `uv sync --group {group}`)" if group else ""
            raise ImportError(
                f"{type(self).__name__} needs the optional {joined} librar{plural}{group_clause}. "
                f"Install with `pip install {' '.join(missing)}`{contrib}."
            )

    def _merge_default_config(self) -> None:
        """Merge default_cfg into cfg for variables that don't exist in cfg."""
        for key, value in self.default_cfg.items():
            if not hasattr(self.cfg, key):
                setattr(self.cfg, key, value)

    def _gated_mlp(
        self,
        name: str = "mlp",
        *,
        gate: str = "gate_proj",
        up: str = "up_proj",
        down: str = "down_proj",
        optional: bool = False,
    ) -> GatedMLPBridge:
        """GatedMLPBridge with the standard gate/in/out LinearBridge submodules
        (up->in, down->out)."""
        return GatedMLPBridge(
            name=name,
            config=self.cfg,
            submodules={
                "gate": LinearBridge(name=gate),
                "in": LinearBridge(name=up),
                "out": LinearBridge(name=down),
            },
            optional=optional,
        )

    @property
    def components(self) -> ComponentMapping:
        """component_mapping, asserted built — for subclasses that extend or edit
        a parent's mapping without per-file None narrowing."""
        assert self.component_mapping is not None, "component_mapping has not been built"
        return self.component_mapping

    def _ungated_mlp(
        self,
        name: str = "mlp",
        *,
        up: str = "up_proj",
        down: str = "down_proj",
        optional: bool = False,
    ) -> MLPBridge:
        """MLPBridge with the standard in/out LinearBridge submodules (up->in, down->out)."""
        return MLPBridge(
            name=name,
            config=self.cfg,
            submodules={
                "in": LinearBridge(name=up),
                "out": LinearBridge(name=down),
            },
            optional=optional,
        )

    # Attention class _qkvo_attention_bridge instantiates; families with bespoke
    # attention (BitNet, EXAONE-4) swap in a subclass.
    _attention_bridge_cls: type[AttentionBridge] = PositionEmbeddingsAttentionBridge

    def _qkvo_attention_bridge(
        self,
        *,
        optional: bool = False,
        extra_submodules: Optional[Dict[str, GeneralizedComponent]] = None,
        requires_attention_mask: Optional[bool] = True,
        requires_position_embeddings: Optional[bool] = True,
    ) -> AttentionBridge:
        """``self_attn`` bridge from ``_attention_bridge_cls`` with the standard
        q/k/v/o LinearBridge submodules. A None flag is omitted from the
        constructor call so the bridge class's own default applies."""
        submodules: Dict[str, GeneralizedComponent] = {
            "q": LinearBridge(name="q_proj"),
            "k": LinearBridge(name="k_proj"),
            "v": LinearBridge(name="v_proj"),
            "o": LinearBridge(name="o_proj"),
        }
        if extra_submodules:
            submodules.update(extra_submodules)
        flags: Dict[str, Any] = {}
        if requires_attention_mask is not None:
            flags["requires_attention_mask"] = requires_attention_mask
        if requires_position_embeddings is not None:
            flags["requires_position_embeddings"] = requires_position_embeddings
        return self._attention_bridge_cls(
            name="self_attn",
            config=self.cfg,
            optional=optional,
            submodules=submodules,
            **flags,
        )

    def _build_attention_bridge(self) -> AttentionBridge:
        """Attention bridge seam; subclasses swap the class or the construction."""
        return self._qkvo_attention_bridge()

    def _canonical_layer_types(self, cfg: Any) -> list[str]:
        """Per-layer mixer-type list, normalized to canonical TL names
        (mamba->linear_attention, attention->full_attention; others pass through)."""
        aliases = {"mamba": "linear_attention", "attention": "full_attention"}
        raw = getattr(cfg, "layers_block_type", None) or getattr(cfg, "layer_types", None) or []
        return [aliases.get(t, t) for t in raw]

    def _extract_vision_dims(self, cfg: Any) -> None:
        """Copy vision-tower dims onto cfg, handling both HF-standard naming
        (num_hidden_layers/num_attention_heads) and Qwen-style (depth/num_heads)."""
        vision_cfg = getattr(cfg, "vision_config", None)
        if vision_cfg is None:
            return
        self.cfg.vision_hidden_size = getattr(vision_cfg, "hidden_size", None)
        self.cfg.vision_num_layers = getattr(
            vision_cfg, "num_hidden_layers", getattr(vision_cfg, "depth", None)
        )
        self.cfg.vision_num_heads = getattr(
            vision_cfg, "num_attention_heads", getattr(vision_cfg, "num_heads", None)
        )

    def _set_rms_rotary_defaults(self, *, final_rms: bool = True, gated: bool = True) -> None:
        """Set the Llama-family config flags: RMS norms, rotary positions, gated MLP
        (final_rms is per-architecture -- Mistral/Mixtral/OLMoE set False; gated=False
        for squared-ReLU/plain-MLP families like Gidd and NanoChat)."""
        self.cfg.normalization_type = "RMS"
        self.cfg.positional_embedding_type = "rotary"
        self.cfg.final_rms = final_rms
        self.cfg.gated_mlp = gated
        self.cfg.attn_only = False
        self.cfg.uses_rms_norm = True

    def apply_output_logits_transform(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply the architecture's declared post-unembedding transform.

        Scales the logits by ``output_logits_scale()``, then applies the shared
        optional Gemma-style soft cap. Adapters with a constant output scale
        override ``output_logits_scale`` rather than this method, so linear
        readouts that use the scale stay in sync with the forward path.
        """
        scale = self.output_logits_scale()
        if scale != 1.0:
            logits = logits * scale
        return apply_softcap(logits, getattr(self.cfg, "output_logits_soft_cap", None))

    def output_logits_scale(self) -> float:
        """Return the constant factor applied to the logits before any soft cap.

        ``apply_output_logits_transform`` multiplies by it, and linear readouts
        such as ``ActivationCache.logit_attrs`` multiply ``W_U`` directions by it
        so their attributions add up to the model's logits. Adapters whose
        architecture scales the logits override this instead of the transform.
        """
        return 1.0

    def validate_output_logits_transform(self) -> None:
        """Validate that the adapter can reproduce its post-unembedding path."""

    def _qkvo_weight_conversions(
        self, n_kv_heads: Optional[int] = None, include_biases: bool = False
    ) -> Dict[str, ParamProcessingConversion]:
        """Standard Q/K/V/O weight rearrangement conversions.

        Most decoder-only models use the same rearrange patterns for attention
        weights. Override only when your model's layout differs.

        Args:
            n_kv_heads: Number of KV heads for GQA. If None, falls back to n_heads.
            include_biases: Also emit Q/K/V bias reshapes. K/V use the kv-head
                count — a hand-rolled n_heads reshape breaks on GQA checkpoints.
        """
        if n_kv_heads is None:
            n_kv_heads = getattr(self.cfg, "n_key_value_heads", None) or self.cfg.n_heads
        conversions = {
            "blocks.{i}.attn.q.weight": ParamProcessingConversion(
                tensor_conversion=RearrangeTensorConversion("(n h) m -> n m h", n=self.cfg.n_heads),
            ),
            "blocks.{i}.attn.k.weight": ParamProcessingConversion(
                tensor_conversion=RearrangeTensorConversion("(n h) m -> n m h", n=n_kv_heads),
            ),
            "blocks.{i}.attn.v.weight": ParamProcessingConversion(
                tensor_conversion=RearrangeTensorConversion("(n h) m -> n m h", n=n_kv_heads),
            ),
            "blocks.{i}.attn.o.weight": ParamProcessingConversion(
                tensor_conversion=RearrangeTensorConversion("m (n h) -> n h m", n=self.cfg.n_heads),
            ),
        }
        if include_biases:
            conversions.update(
                {
                    "blocks.{i}.attn.q.bias": ParamProcessingConversion(
                        tensor_conversion=RearrangeTensorConversion(
                            "(h d_head) -> h d_head", h=self.cfg.n_heads
                        ),
                    ),
                    "blocks.{i}.attn.k.bias": ParamProcessingConversion(
                        tensor_conversion=RearrangeTensorConversion(
                            "(h d_head) -> h d_head", h=n_kv_heads
                        ),
                    ),
                    "blocks.{i}.attn.v.bias": ParamProcessingConversion(
                        tensor_conversion=RearrangeTensorConversion(
                            "(h d_head) -> h d_head", h=n_kv_heads
                        ),
                    ),
                }
            )
        return conversions

    def _reprefix_components(self, old: str, new: str) -> None:
        """Rewrite component names starting with ``old`` to start with ``new``.

        For adapters that reuse a parent mapping under a different module
        nesting (e.g. a multimodal wrapper's ``model.language_model.``).
        """
        assert self.component_mapping is not None
        for component in self.component_mapping.values():
            if component.name and component.name.startswith(old):
                component.name = new + component.name[len(old) :]

    def preprocess_weights(self, state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Apply architecture-specific weight transformations before ProcessWeights.

        This method allows architectures to apply custom transformations to weights
        before standard weight processing (fold_layer_norm, center_writing_weights, etc.).
        For example, Cohere folds ``logit_scale`` into the unembedding here. Gemma's
        ``sqrt(d_model)`` embedding scale is not a fold: HF applies it at runtime, so
        folding it as well would double-scale.

        Args:
            state_dict: The state dictionary, keyed in TransformerLens format. The caller
                passes ``bridge.state_dict()``, so keys have already been renamed by
                ``convert_hf_key_to_tl_key`` — match ``blocks.0.attn.q.weight``, not
                ``model.layers.0.self_attn.q_proj.weight``. An override that matches
                HuggingFace names silently matches nothing.

        Returns:
            The modified state dictionary (default implementation returns unchanged)
        """
        return state_dict

    def residual_layout(self) -> Optional[ResidualLayout]:
        """Explicit norm/residual layout for weight processing, or None to use the
        decoder-only ``blocks.{i}`` walk. Override for architectures that walk misses."""
        return None

    def postprocess_weights(self, bridge: Any) -> None:
        """Apply architecture-specific updates after processed weights are installed.

        Args:
            bridge: The TransformerBridge whose live source components received the weights.
        """

    def get_component_mapping(self) -> ComponentMapping:
        """Get the full component mapping.

        Returns:
            The component mapping dictionary

        Raises:
            ValueError: If the component mapping is not set
        """
        if self.component_mapping is None:
            raise ValueError("component_mapping must be set before calling get_component_mapping")
        return self.component_mapping

    def get_remote_component(self, model: RemoteModel, path: RemotePath) -> RemoteComponent:
        """Get a component from a remote model by its path.

        This method should be overridden by subclasses to provide the logic for
        accessing components in a specific model architecture.

        Args:
            model: The remote model
            path: The path to the component in the remote model's format

        Returns:
            The component (e.g., a PyTorch module)

        Raises:
            AttributeError: If a component in the path doesn't exist
            IndexError: If an invalid index is accessed
            ValueError: If the path is empty or invalid

        Examples:
            Get an embedding component:

            >>> # adapter.get_remote_component(model, "model.embed_tokens")
            >>> # <Embedding>

            Get a transformer block:

            >>> # adapter.get_remote_component(model, "model.layers.0")
            >>> # <TransformerBlock> # type: ignore[index]

            Get a layer norm component:

            >>> # adapter.get_remote_component(model, "model.layers.0.ln1")
            >>> # <LayerNorm>
        """
        current = model
        parent_stack: list[RemoteComponent] = []  # Track parent components for .. navigation

        # Handle ../ pattern by replacing with a marker before splitting
        # This is needed because "../output.dense".split(".") gives ['', '', '/output', 'dense']
        path_with_markers = path.replace("../", "##PARENT##.")

        for part in path_with_markers.split("."):
            # If current is a GeneralizedComponent bridge, unwrap to get the original HF component
            if (
                isinstance(current, GeneralizedComponent)
                and hasattr(current, "original_component")
                and current.original_component is not None
            ):
                current = current.original_component

            if part == "##PARENT##":
                # Navigate to parent component (from ../ syntax)
                if not parent_stack:
                    raise ValueError(f"Cannot navigate above root in path: {path}")
                current = parent_stack.pop()
            elif part == "..":
                # Navigate to parent component (from plain .. syntax)
                if not parent_stack:
                    raise ValueError(f"Cannot navigate above root in path: {path}")
                current = parent_stack.pop()
            elif part.isdigit():
                parent_stack.append(current)
                current = current[int(part)]  # type: ignore[index]
            else:
                parent_stack.append(current)
                current = getattr(current, part)
        return current

    def get_component_from_list_module(
        self, list_module: RemoteComponent, bridge_component: GeneralizedComponent, parts: list[str]
    ) -> RemoteComponent:
        """Get a component from a list module using the bridge component and the transformer lens path.
        Args:
            list_module: The remote list module to get the component from
            bridge_component: The bridge component
            parts: The parts of the transformer lens path to navigate
        Returns:
            The requested component from the list module described by the path
        """
        item_index = parts[1]
        if not item_index.isdigit():
            raise ValueError(f"Expected item index, got {item_index}")
        if not hasattr(list_module, "__getitem__"):
            raise TypeError(f"Component {bridge_component.name} is not indexable")
        indexable_container = cast(Any, list_module)
        item = indexable_container[int(item_index)]
        if len(parts) == 2:
            return item
        else:
            subcomponent_name = parts[2]
            if subcomponent_name in bridge_component.submodules:
                subcomponent_bridge = bridge_component.submodules[subcomponent_name]
                if len(parts) > 3:
                    current_bridge = subcomponent_bridge
                    if subcomponent_bridge.name is None:
                        current = item
                    else:
                        current = self.get_remote_component(item, subcomponent_bridge.name)
                    for i in range(3, len(parts)):
                        deeper_component_name = parts[i]
                        if deeper_component_name.isdigit() and current_bridge.is_list_item:
                            return self.get_component_from_list_module(
                                current, current_bridge, parts[i - 1 :]
                            )
                        if deeper_component_name in current_bridge.submodules:
                            current_bridge = current_bridge.submodules[deeper_component_name]
                            if current_bridge.name is None:
                                pass
                            else:
                                current = self.get_remote_component(current, current_bridge.name)
                        else:
                            raise ValueError(
                                f"Component {deeper_component_name} not found in {'.'.join(parts[:i])} components"
                            )
                    return current
                elif subcomponent_bridge.name is None:
                    return item
                else:
                    return self.get_remote_component(item, subcomponent_bridge.name)
            else:
                raise ValueError(
                    f"Component {subcomponent_name} not found in {parts[0]} components"
                )

    def get_generalized_component(self, path: TransformerLensPath) -> GeneralizedComponent:
        """Get the generalized component (bridge component) for a given TransformerLens path.

        Args:
            path: The TransformerLens path to get the component for

        Returns:
            The generalized component that handles this path

        Raises:
            ValueError: If component_mapping is not set or if the component is not found

        Examples:
            Get the embedding bridge component:

            >>> # adapter.get_generalized_component("embed")
            >>> # <EmbeddingBridge>

            Get the attention bridge component:

            >>> # adapter.get_generalized_component("blocks.0.attn")
            >>> # <AttentionBridge>
        """
        if self.component_mapping is None:
            raise ValueError(
                "component_mapping must be set before calling get_generalized_component"
            )
        component_path, _ = self._preprocess_parameter_path(path)
        parts = component_path.split(".")
        if not parts:
            raise ValueError("Empty path")
        if parts[0] not in self.component_mapping:
            raise ValueError(f"Component {parts[0]} not found in component mapping")
        bridge_component = self.component_mapping[parts[0]]
        if len(parts) == 1:
            return bridge_component
        current_component = bridge_component
        for i in range(1, len(parts)):
            part = parts[i]
            if part.isdigit():
                continue
            if hasattr(current_component, "submodules") and part in current_component.submodules:
                current_component = current_component.submodules[part]
            elif (
                hasattr(current_component, "__class__")
                and "AttentionBridge" in current_component.__class__.__name__
                and (part in ["q", "k", "v", "o"])
            ):
                if "JointQKV" in current_component.__class__.__name__:
                    continue
                elif (
                    hasattr(current_component, "submodules")
                    and part in current_component.submodules
                ):
                    current_component = current_component.submodules[part]
                    continue
            elif (
                hasattr(current_component, "__class__")
                and "MLPBridge" in current_component.__class__.__name__
                and (part in ["in", "out", "gate"])
            ):
                if (
                    hasattr(current_component, "submodules")
                    and part in current_component.submodules
                ):
                    current_component = current_component.submodules[part]
                    continue
                else:
                    continue
            else:
                raise ValueError(f"Component {part} not found in {'.'.join(parts[:i])} components")
        return current_component

    def get_component(self, model: RemoteModel, path: TransformerLensPath) -> RemoteComponent:
        """Get a component from the model using the component_mapping.

        Args:
            model: The model to extract components from
            path: The path of the component to get, as defined in component_mapping

        Returns:
            The requested component from the model

        Raises:
            ValueError: If component_mapping is not set or if the component is not found
            AttributeError: If a component in the path doesn't exist
            IndexError: If an invalid index is accessed

        Examples:
            Get an embedding component:

            >>> # adapter.get_component(model, "embed")
            >>> # <Embedding>

            Get a transformer block:

            >>> # adapter.get_component(model, "blocks.0")
            >>> # <TransformerBlock>

            Get a layer norm component:

            >>> # adapter.get_component(model, "blocks.0.ln1")
            >>> # <LayerNorm>
        """
        if self.component_mapping is None:
            raise ValueError("component_mapping must be set before calling get_component")
        parts = path.split(".")
        if not parts:
            raise ValueError("Empty path")
        if self.component_mapping is None or parts[0] not in self.component_mapping:
            raise ValueError(f"Component {parts[0]} not found in component mapping")
        bridge_component = self.component_mapping[parts[0]]
        if len(parts) == 1:
            if bridge_component.name is None:
                return model
            return self.get_remote_component(model, bridge_component.name)
        if bridge_component.is_list_item and len(parts) >= 2:
            if bridge_component.name is None:
                raise ValueError(f"List component {parts[0]} must have a name")
            list_module = self.get_remote_component(model, bridge_component.name)
            return self.get_component_from_list_module(list_module, bridge_component, parts)
        remote_path = bridge_component.name
        if remote_path is None:
            raise ValueError(f"Component {parts[0]} must have a name for nested paths")
        if len(parts) > 1:
            remote_path = f"{remote_path}.{'.'.join(parts[1:])}"
        return self.get_remote_component(model, remote_path)

    def translate_transformer_lens_path(
        self, path: TransformerLensPath, last_component_only: bool = False
    ) -> RemotePath:
        """Translate a TransformerLens path to a remote model path.

        Args:
            path: The TransformerLens path to translate
            last_component_only: If True, return only the last component of the path

        Returns:
            The corresponding remote model path

        Raises:
            ValueError: If the path is not found in the component mapping
        """
        if self.component_mapping is None:
            raise ValueError(
                "component_mapping must be set before calling translate_transformer_lens_path"
            )
        path, param_suffix = self._preprocess_parameter_path(path)
        parts = path.split(".")
        if not parts:
            raise ValueError("Empty path")
        if parts[0] not in self.component_mapping:
            raise ValueError(f"Component {parts[0]} not found in component mapping")
        bridge_component = self.component_mapping[parts[0]]
        if len(parts) == 1:
            remote_path = bridge_component.name
            if remote_path is None:
                raise ValueError(f"Component {parts[0]} must have a name for path translation")
            if param_suffix:
                remote_path = remote_path + param_suffix
            if last_component_only:
                return remote_path.split(".")[-1]
            return remote_path
        if bridge_component.is_list_item and len(parts) >= 2:
            item_index = parts[1]
            if not item_index.isdigit():
                raise ValueError(f"Expected item index, got {item_index}")
            items_path = bridge_component.name
            if items_path is None:
                raise ValueError(f"List component {parts[0]} must have a name for path translation")
            if len(parts) == 2:
                remote_path = f"{items_path}.{item_index}"
                if param_suffix:
                    remote_path = remote_path + param_suffix
                if last_component_only:
                    return remote_path.split(".")[-1]
                return remote_path
            else:
                subcomponent_name = parts[2]
                if subcomponent_name in bridge_component.submodules:
                    subcomponent_bridge = bridge_component.submodules[subcomponent_name]
                    if len(parts) > 3:
                        current_bridge = subcomponent_bridge
                        remote_path_parts = [items_path, item_index]
                        if subcomponent_bridge.name is not None:
                            remote_path_parts.append(subcomponent_bridge.name)
                        for i in range(3, len(parts)):
                            deeper_component_name = parts[i]
                            if deeper_component_name in current_bridge.submodules:
                                current_bridge = current_bridge.submodules[deeper_component_name]
                                deeper_name = current_bridge.name
                                if deeper_name is not None:
                                    remote_path_parts.append(deeper_name)
                            else:
                                raise ValueError(
                                    f"Component {deeper_component_name} not found in {'.'.join(parts[:i])} components"
                                )
                        remote_path = ".".join(remote_path_parts)
                        if param_suffix:
                            remote_path = remote_path + param_suffix
                        if last_component_only:
                            return remote_path.split(".")[-1]
                        return remote_path
                    else:
                        subcomponent_name_str = subcomponent_bridge.name
                        if subcomponent_name_str is None:
                            raise ValueError(
                                f"Synthetic component {subcomponent_name} has no remote path"
                            )
                        remote_path = f"{items_path}.{item_index}.{subcomponent_name_str}"
                        if param_suffix:
                            remote_path = remote_path + param_suffix
                        if last_component_only:
                            return remote_path.split(".")[-1]
                        return remote_path
                else:
                    raise ValueError(
                        f"Component {subcomponent_name} not found in {parts[0]} components"
                    )
        remote_path = bridge_component.name
        if remote_path is None:
            raise ValueError(f"Component {parts[0]} must have a name for path translation")
        if len(parts) > 1:
            remote_path = f"{remote_path}.{'.'.join(parts[1:])}"
        if param_suffix:
            remote_path = remote_path + param_suffix
        if last_component_only:
            return remote_path.split(".")[-1]
        return remote_path

    def _preprocess_parameter_path(self, path: str) -> tuple[str, str]:
        """Preprocess TransformerLens path to map parameter names to component names.

        Args:
            path: The original TransformerLens path

        Returns:
            Tuple of (preprocessed_path, parameter_suffix)
        """
        param_suffix = ""
        if path.endswith(
            (
                ".W_Q",
                ".W_K",
                ".W_V",
                ".W_O",
                ".W_in",
                ".W_out",
                ".W_gate",
                ".W_E",
                ".W_U",
                ".W_pos",
                ".w",
                "._W_K",
                "._W_V",
            )
        ):
            param_suffix = ".weight"
        elif path.endswith(
            (
                ".b_Q",
                ".b_K",  # type: ignore[assignment]
                ".b_V",
                ".b_O",
                ".b_in",
                ".b_out",
                ".b_gate",
                ".b_E",
                ".b_U",
                ".b_pos",
                ".b",
                "._b_K",
                "._b_V",
            )
        ):
            param_suffix = ".bias"
        if any(
            (
                path.endswith(suffix)
                for suffix in [
                    ".W_Q",
                    ".W_K",
                    ".W_V",
                    ".b_Q",
                    ".b_K",
                    ".b_V",
                    "._W_K",
                    "._W_V",
                    "._b_K",
                    "._b_V",
                ]
            )
        ):
            attn_path_parts = path.split(".")
            if len(attn_path_parts) >= 3 and attn_path_parts[-2] == "attn":
                attn_component_path = ".".join(attn_path_parts[:-1])
                try:
                    if self.component_mapping:
                        current_mapping = self.component_mapping
                        for part in attn_component_path.split("."):
                            if (
                                hasattr(current_mapping, "submodules")
                                and part in current_mapping.submodules
                            ):
                                current_mapping = current_mapping.submodules[part]
                            elif hasattr(current_mapping, "__getitem__"):
                                current_mapping = current_mapping[part]  # type: ignore[assignment]
                        if hasattr(current_mapping, "submodules"):
                            attn_components = list(current_mapping.submodules.keys())
                            path = path.replace(".W_Q", ".q")
                            path = path.replace(".W_K", ".k")
                            path = path.replace(".W_V", ".v")
                            path = path.replace(".b_Q", ".q")
                            path = path.replace(".b_K", ".k")
                            path = path.replace(".b_V", ".v")
                            path = path.replace("._W_K", ".k")
                            path = path.replace("._W_V", ".v")
                            path = path.replace("._b_K", ".k")
                            path = path.replace("._b_V", ".v")
                except Exception:
                    pass
        if any(
            (path.endswith(suffix) for suffix in [".W_Q", ".W_K", ".W_V", ".b_Q", ".b_K", ".b_V"])
        ):
            path = path.replace(".W_Q", ".q")
            path = path.replace(".W_K", ".k")
            path = path.replace(".W_V", ".v")
            path = path.replace(".b_Q", ".q")
            path = path.replace(".b_K", ".k")
            path = path.replace(".b_V", ".v")
        path = path.replace(".W_O", ".o")
        path = path.replace(".b_O", ".o")
        if any(
            (
                path.endswith(suffix)
                for suffix in [".W_in", ".W_out", ".b_in", ".b_out", ".ln.w", ".ln.b"]
            )
        ):
            mlp_path_parts = path.split(".")
            if len(mlp_path_parts) >= 3 and mlp_path_parts[-2] == "mlp":
                mlp_component_path = ".".join(mlp_path_parts[:-1])
                try:
                    if self.component_mapping:
                        current_mapping = self.component_mapping
                        for part in mlp_component_path.split("."):
                            if (
                                hasattr(current_mapping, "submodules")
                                and part in current_mapping.submodules
                            ):
                                current_mapping = current_mapping.submodules[part]
                            elif hasattr(current_mapping, "__getitem__"):
                                current_mapping = current_mapping[part]  # type: ignore[assignment]
                        if hasattr(current_mapping, "submodules"):
                            mlp_components = list(current_mapping.submodules.keys())
                            if "input" in mlp_components and "out" in mlp_components:
                                path = path.replace(".W_in", ".input")
                                path = path.replace(".b_in", ".input")
                                path = path.replace(".W_out", ".out")
                                path = path.replace(".b_out", ".out")
                            elif "in" in mlp_components and "out" in mlp_components:
                                path = path.replace(".W_in", ".in")
                                path = path.replace(".b_in", ".in")
                                path = path.replace(".W_out", ".out")
                                path = path.replace(".b_out", ".out")
                            elif "fc_in" in mlp_components and "fc_out" in mlp_components:
                                path = path.replace(".W_in", ".fc_in")
                                path = path.replace(".b_in", ".fc_in")
                                path = path.replace(".W_out", ".fc_out")
                                path = path.replace(".b_out", ".fc_out")
                            if "ln" in mlp_components:
                                path = path.replace(".ln.w", ".ln")
                                path = path.replace(".ln.b", ".ln")
                except Exception:
                    pass
        if any((path.endswith(suffix) for suffix in [".W_in", ".W_out", ".b_in", ".b_out"])):
            path = path.replace(".W_in", ".in")
            path = path.replace(".b_in", ".in")
            path = path.replace(".W_out", ".out")
            path = path.replace(".b_out", ".out")
        path = path.replace(".W_gate", ".gate")
        path = path.replace(".b_gate", ".gate")
        if not (path.endswith(".weight") or path.endswith(".bias")):
            path = path.replace(".W_E", "")
            path = path.replace(".b_E", "")
            path = path.replace(".W_U", "")
            path = path.replace(".b_U", "")
            path = path.replace(".W_pos", "")
            path = path.replace(".b_pos", "")
            path = path.replace(".w", "")
            path = path.replace(".b", "")
        return (path, param_suffix)

    def convert_hf_key_to_tl_key(self, hf_key: str) -> str:
        """Convert a HuggingFace-style key to TransformerLens format key using component mapping.

        The component mapping keys ARE the TL format names (e.g., "embed", "pos_embed", "blocks").
        The component.name is the HF path (e.g., "transformer.wte").

        Args:
            hf_key: The HuggingFace-style key (e.g., "transformer.wte.weight")

        Returns:
            The TransformerLens format key (e.g., "embed.weight")
        """
        if self.component_mapping is None:
            return hf_key
        for tl_name, component in self.component_mapping.items():
            if tl_name in ("blocks", "L_blocks", "H_blocks"):
                continue
            hf_path = component.name
            if hf_path is not None and hf_key.startswith(hf_path + "."):
                param = hf_key[len(hf_path) + 1 :]
                return f"{tl_name}.{param}"
        for bl_tl_name in ("blocks", "L_blocks", "H_blocks"):
            blocks_component = self.component_mapping.get(bl_tl_name)
            if blocks_component:
                hf_blocks_prefix = blocks_component.name
                if hf_blocks_prefix is not None and hf_key.startswith(hf_blocks_prefix + "."):
                    rest = hf_key[len(hf_blocks_prefix) + 1 :]
                    parts = rest.split(".", 1)
                    if len(parts) >= 2 and parts[0].isdigit():
                        layer_idx = parts[0]
                        subkey = parts[1]
                        if hasattr(blocks_component, "submodules"):
                            for tl_subname, subcomponent in blocks_component.submodules.items():
                                hf_subpath = subcomponent.name
                                if hasattr(subcomponent, "submodules"):
                                    for (
                                        tl_nested_name,
                                        nested_comp,
                                    ) in subcomponent.submodules.items():
                                        if hf_subpath is not None:
                                            hf_nested_path: Optional[
                                                str
                                            ] = f"{hf_subpath}.{nested_comp.name}"
                                        else:
                                            hf_nested_path = nested_comp.name
                                        if hf_nested_path is not None and subkey.startswith(
                                            hf_nested_path + "."
                                        ):
                                            param = subkey[len(hf_nested_path) + 1 :]
                                            return f"{bl_tl_name}.{layer_idx}.{tl_subname}.{tl_nested_name}.{param}"
                                if hf_subpath is not None and subkey.startswith(hf_subpath + "."):
                                    param = subkey[len(hf_subpath) + 1 :]
                                    return f"{bl_tl_name}.{layer_idx}.{tl_subname}.{param}"
                                if hf_subpath is None and subkey.startswith(tl_subname + "."):
                                    param = subkey[len(tl_subname) + 1 :]
                                    return f"{bl_tl_name}.{layer_idx}.{tl_subname}.{param}"
        return hf_key

    def prepare_loading(self, model_name: str, model_kwargs: dict) -> None:
        """Called before HuggingFace model loading to apply architecture-specific patches.

        Override this to patch HF model classes before from_pretrained() is called.
        For example, patching custom model code that is incompatible with transformers v5
        meta device initialization. Overrides that also want the base eager-forcing
        must call super().prepare_loading(...).

        The base implementation forces eager attention on the loading config when
        cfg.attn_implementation == "eager": composite configs (vision towers) don't
        reliably inherit the from_pretrained attn_implementation kwarg.

        Args:
            model_name: The HuggingFace model name/path
            model_kwargs: The kwargs dict that will be passed to from_pretrained()
        """
        if getattr(self.cfg, "attn_implementation", None) == "eager":
            config = model_kwargs.get("config")
            if config is not None and hasattr(config, "_attn_implementation"):
                config._attn_implementation = "eager"

    def prepare_model(self, hf_model: Any) -> None:
        """Called after HuggingFace model loading but before bridge creation.

        Override this to fix up the loaded model (e.g., create synthetic modules,
        re-initialize deferred computations, apply post-load patches). Overrides
        that also want the base eager-forcing must call super().prepare_model(...).

        The base implementation mirrors prepare_loading's eager-forcing onto the
        loaded model's config when cfg.attn_implementation == "eager".

        Args:
            hf_model: The loaded HuggingFace model instance
        """
        if getattr(self.cfg, "attn_implementation", None) == "eager":
            force_eager_attention(hf_model)

    def create_stateful_cache(
        self,
        hf_model: Any,
        batch_size: int,
        device: Any,
        dtype: torch.dtype,
    ) -> Any:
        """Build the HF cache object for a stateful (SSM) generation loop.

        Called by ``TransformerBridge.generate()`` once before the token loop
        when ``cfg.is_stateful`` is True. The returned object is threaded
        through each forward call as ``cache_params=...`` and is expected to
        mutate itself in-place.

        Subclasses for SSM architectures (Mamba, Mamba-2, etc.) must override
        this. The base raises to catch adapters that set ``is_stateful=True``
        without providing a cache implementation.

        Args:
            hf_model: The wrapped HF model (source of ``.config``).
            batch_size: Number of sequences generated in parallel.
            device: Device for cache tensors.
            dtype: Cache tensor dtype (usually the model's param dtype).
        """
        raise NotImplementedError(
            f"{type(self).__name__}.create_stateful_cache is not implemented. "
            "If this adapter represents a stateful model (cfg.is_stateful=True), "
            "it must override create_stateful_cache to return the appropriate "
            "HF cache object."
        )

    # setup_component_testing knobs; adapters override these one-line class
    # attributes instead of re-declaring the standard wiring method.
    _testing_lm_attr: str = "model"
    _testing_eager: Optional[str] = "layers"
    _testing_hybrid: bool = False
    _testing_rotary_attr: str = "rotary_emb"
    _testing_wire_rotary: bool = True

    def setup_component_testing(self, hf_model: Any, bridge_model: Any = None) -> None:
        """Wire model-specific references for component testing (eager-forcing + rotary
        per the ``_testing_*`` attributes); override and call super() for extra needs."""
        self._wire_rotary_for_testing(
            hf_model,
            bridge_model,
            lm_attr=self._testing_lm_attr,
            hybrid=self._testing_hybrid,
            eager=self._testing_eager,
            rotary_attr=self._testing_rotary_attr,
            wire_rotary=self._testing_wire_rotary,
        )

    def _wire_rotary_for_testing(
        self,
        hf_model: Any,
        bridge_model: Any = None,
        *,
        lm_attr: str = "model",
        hybrid: bool = False,
        eager: Optional[str] = "layers",
        rotary_attr: str = "rotary_emb",
        wire_rotary: bool = True,
    ) -> None:
        """Force eager attention and set the model's shared rotary_emb on each attention
        bridge and the template (``wire_rotary=False`` for delegated attention, which has
        no set_rotary_emb; ``hybrid`` tolerates attention-less blocks)."""
        lm = hf_model
        for segment in lm_attr.split("."):
            lm = getattr(lm, segment, None)
            if lm is None:
                break

        if eager is not None:
            # eager == "layers" additionally stamps per-layer self_attn configs.
            force_eager_attention(hf_model, per_layer=(eager == "layers"))

        if not wire_rotary or lm is None or not hasattr(lm, rotary_attr):
            return
        rotary_emb = getattr(lm, rotary_attr)

        # No attn submodule in the blocks template (fully delegated attention,
        # e.g. Zamba2's shared blocks): wiring is inapplicable, not an error.
        blocks_template = (self.component_mapping or {}).get("blocks")
        if blocks_template is not None and "attn" not in getattr(blocks_template, "submodules", {}):
            return

        if bridge_model is not None and hasattr(bridge_model, "blocks"):
            for block in bridge_model.blocks:
                has_attn = ("attn" in block._modules) if hybrid else hasattr(block, "attn")
                if has_attn and hasattr(block.attn, "set_rotary_emb"):
                    block.attn.set_rotary_emb(rotary_emb)

        try:
            template = self.get_generalized_component("blocks.0.attn")
        except (ValueError, AttributeError, KeyError):
            if not hybrid:
                raise
            template = None
        if template is not None and hasattr(template, "set_rotary_emb"):
            template.set_rotary_emb(rotary_emb)
