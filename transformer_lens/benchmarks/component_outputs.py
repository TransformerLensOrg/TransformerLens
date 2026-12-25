"""Comprehensive component benchmarking utility for TransformerBridge.

This module provides utilities to benchmark all standard components in a TransformerBridge
model against their HuggingFace equivalents, ensuring output parity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, cast

import torch
from torch import nn

from transformer_lens.benchmarks.utils import build_modality_input
from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.model_bridge.architecture_adapter import ArchitectureAdapter
from transformer_lens.model_bridge.generalized_components.base import (
    GeneralizedComponent,
)


@dataclass
class ComponentTestResult:
    """Result of testing a single component."""

    component_path: str
    component_type: str
    passed: bool
    max_diff: float
    mean_diff: float
    output_shape: Tuple[int, ...]
    error_message: Optional[str] = None
    percentile_diffs: Optional[Dict[str, float]] = None  # 50th, 90th, 99th percentile diffs

    def get_failure_severity(self) -> str:
        """Categorize the severity of a failure.

        Returns:
            Severity level: "critical", "high", "medium", "low", or "pass"
        """
        if self.passed:
            return "pass"
        if self.error_message:
            return "critical"
        if self.max_diff > 1e-1:
            return "critical"
        elif self.max_diff > 1e-3:
            return "high"
        elif self.max_diff > 1e-4:
            return "medium"
        else:
            return "low"


@dataclass
class BenchmarkReport:
    """Complete benchmark report for all components."""

    model_name: str
    total_components: int
    passed_components: int
    failed_components: int
    component_results: List[ComponentTestResult] = field(default_factory=list)

    @property
    def pass_rate(self) -> float:
        """Calculate the pass rate as a percentage."""
        if self.total_components == 0:
            return 0.0
        return (self.passed_components / self.total_components) * 100

    def print_summary(self, verbose: bool = False) -> None:
        """Print a summary of the benchmark results.

        Args:
            verbose: If True, print details for all components. If False, only print failures.
        """
        print("\n" + "=" * 80)
        print(f"Component Benchmark Report: {self.model_name}")
        print("=" * 80)
        print(f"Total components tested: {self.total_components}")
        print(f"Passed: {self.passed_components} ({self.pass_rate:.1f}%)")
        print(f"Failed: {self.failed_components}")
        print("=" * 80)

        if verbose:
            print("\nAll Component Results:")
            print("-" * 80)
            for result in self.component_results:
                self._print_component_result(result)
        elif self.failed_components > 0:
            print("\nFailed Components:")
            print("-" * 80)
            for result in self.component_results:
                if not result.passed:
                    self._print_component_result(result)

        print("=" * 80 + "\n")

    def _print_component_result(self, result: ComponentTestResult) -> None:
        """Print details of a single component result."""
        status = "✓ PASS" if result.passed else "✗ FAIL"
        severity = result.get_failure_severity()

        # Add severity indicator for failures
        if not result.passed and severity != "critical":
            status = f"{status} [{severity.upper()}]"

        print(f"{status} | {result.component_path}")
        print(f"  Type: {result.component_type}")
        print(f"  Shape: {result.output_shape}")
        print(f"  Max diff: {result.max_diff:.6e}")
        print(f"  Mean diff: {result.mean_diff:.6e}")

        if result.percentile_diffs:
            print(f"  Percentile diffs:")
            for percentile, diff in sorted(result.percentile_diffs.items()):
                print(f"    {percentile}: {diff:.6e}")

        if result.error_message:
            print(f"  Error: {result.error_message}")
        print()

    def get_component_type_summary(self) -> Dict[str, Dict[str, int]]:
        """Get a summary of results grouped by component type.

        Returns:
            Dictionary mapping component types to their pass/fail counts
        """
        summary: Dict[str, Dict[str, int]] = {}

        for result in self.component_results:
            comp_type = result.component_type
            if comp_type not in summary:
                summary[comp_type] = {"passed": 0, "failed": 0, "total": 0}

            summary[comp_type]["total"] += 1
            if result.passed:
                summary[comp_type]["passed"] += 1
            else:
                summary[comp_type]["failed"] += 1

        return summary

    def get_failure_by_severity(self) -> Dict[str, List[ComponentTestResult]]:
        """Group failures by severity level.

        Returns:
            Dictionary mapping severity levels to lists of failed components
        """
        failures: Dict[str, List[ComponentTestResult]] = {
            "critical": [],
            "high": [],
            "medium": [],
            "low": [],
        }

        for result in self.component_results:
            if not result.passed:
                severity = result.get_failure_severity()
                if severity in failures:
                    failures[severity].append(result)

        return failures

    def print_detailed_analysis(self) -> None:
        """Print detailed analysis of benchmark results."""
        print("\n" + "=" * 80)
        print("Detailed Benchmark Analysis")
        print("=" * 80)

        # Component type summary
        print("\nResults by Component Type:")
        print("-" * 80)
        type_summary = self.get_component_type_summary()
        for comp_type, stats in sorted(type_summary.items()):
            pass_rate = (stats["passed"] / stats["total"]) * 100 if stats["total"] > 0 else 0
            print(
                f"{comp_type:30s}: {stats['passed']:3d}/{stats['total']:3d} passed ({pass_rate:5.1f}%)"
            )

        # Failure severity analysis
        if self.failed_components > 0:
            print("\nFailures by Severity:")
            print("-" * 80)
            failures_by_severity = self.get_failure_by_severity()
            for severity in ["critical", "high", "medium", "low"]:
                count = len(failures_by_severity[severity])
                if count > 0:
                    print(f"{severity.upper():10s}: {count} component(s)")
                    for result in failures_by_severity[severity][:3]:  # Show first 3
                        print(f"  - {result.component_path} (max_diff: {result.max_diff:.2e})")
                    if count > 3:
                        print(f"  ... and {count - 3} more")

        print("=" * 80 + "\n")


def _is_ssm_mixer_internal(component_path: str) -> bool:
    """True for a submodule *inside* an SSM/recurrent mixer slot (``.mixer``/``.linear_attn``,
    or Falcon-H1's ``.mamba``, which sits beside ``.attn`` in the same block).

    Such submodules wrap the identical HF module (parity is covered by forward_pass_logits)
    and take SSM-internal shapes, not the ``[b, seq, d_model]`` residual the isolated harness
    feeds — so they are skipped. The mixer node itself (path ending in the slot) is not.
    """
    return any(slot in component_path.split(".")[:-1] for slot in ("mixer", "linear_attn", "mamba"))


class ComponentBenchmarker:
    """Benchmarking utility for testing TransformerBridge components against HuggingFace."""

    def _is_delegated_block(self) -> bool:
        """Return True if the blocks component has maintain_native_attention set."""
        blocks = (
            getattr(self.adapter, "component_mapping", {}).get("blocks")
            if self.adapter is not None
            else None
        )
        return getattr(blocks, "maintain_native_attention", False)

    def __init__(
        self,
        bridge_model: nn.Module,
        hf_model: nn.Module,
        adapter: ArchitectureAdapter,
        cfg: TransformerBridgeConfig,
        atol: float = 1e-4,
        rtol: float = 1e-4,
    ):
        """Initialize the component benchmarker.

        Args:
            bridge_model: The TransformerBridge model
            hf_model: The HuggingFace model
            adapter: The architecture adapter for mapping components
            cfg: The model configuration
            atol: Absolute tolerance for comparing outputs
            rtol: Relative tolerance for comparing outputs
        """
        self.bridge_model = bridge_model
        self.hf_model = hf_model
        self.adapter = adapter
        self.cfg = cfg

        # Reconcile dtypes: upcast both models to the higher-precision dtype.
        self._bridge_was_upcast = False
        self._bridge_original_dtype: Optional[torch.dtype] = None
        try:
            hf_dtype = next(hf_model.parameters()).dtype
        except StopIteration:
            hf_dtype = torch.float32
        try:
            bridge_dtype = next(bridge_model.parameters()).dtype
        except StopIteration:
            bridge_dtype = torch.float32
        if hf_dtype != bridge_dtype:
            # Upcast to the higher-precision dtype
            target = hf_dtype if hf_dtype.itemsize >= bridge_dtype.itemsize else bridge_dtype
            if bridge_dtype != target:
                self._bridge_original_dtype = bridge_dtype
                bridge_model.to(target)
                self._bridge_was_upcast = True
            if hf_dtype != target:
                hf_model.to(target)
        self.test_dtype = hf_dtype if hf_dtype.itemsize >= bridge_dtype.itemsize else bridge_dtype

        # Adjust tolerances based on dtype for reduced precision formats
        model_dtype = getattr(cfg, "dtype", torch.float32)
        if model_dtype == torch.bfloat16:
            # bfloat16 has ~7 bits of precision (3 decimal digits)
            # Use more lenient tolerance
            # Normalization layers (RMSNorm/LayerNorm) can have larger errors due to
            # square roots and divisions, so use 0.3 tolerance
            self.atol = max(atol, 0.3)
            self.rtol = max(rtol, 0.3)
        elif model_dtype == torch.float16:
            # float16 has ~10 bits of precision (3-4 decimal digits)
            self.atol = max(atol, 5e-3)
            self.rtol = max(rtol, 5e-3)
        else:
            # float32 or float64 - use provided tolerances
            self.atol = atol
            self.rtol = rtol

    def benchmark_all_components(
        self,
        test_inputs: Optional[Dict[str, torch.Tensor]] = None,
        skip_components: Optional[List[str]] = None,
    ) -> BenchmarkReport:
        """Benchmark all components in the model.

        Args:
            test_inputs: Optional dictionary of pre-generated test inputs.
                        If None, will generate default inputs.
            skip_components: Optional list of component paths to skip

        Returns:
            BenchmarkReport with results for all tested components
        """
        skip_components = skip_components or []
        # Adapters can exclude subcomponents whose isolated forward cannot run
        # on synthesized probes (e.g. fused top-k routers) by path suffix.
        skip_suffixes = tuple(getattr(self.adapter, "component_test_skip_suffixes", ()))
        component_mapping = self.adapter.get_component_mapping()

        # Generate test inputs if not provided
        if test_inputs is None:
            test_inputs = self._generate_test_inputs()

        results: List[ComponentTestResult] = []

        # Block-type components that need to be tested recursively by layer
        # (they are ModuleLists that don't have direct forward methods). Found by
        # structure as well as by name: Huginn registers prelude / core_block / coda.
        block_components = {"blocks", "encoder_blocks", "decoder_blocks", "L_blocks", "H_blocks"}
        block_components |= {
            name
            for name in component_mapping
            if isinstance(getattr(self.bridge_model, name, None), torch.nn.ModuleList)
        }

        # Test top-level components (embed, pos_embed, ln_final, unembed)
        for comp_name, component in component_mapping.items():
            if comp_name in skip_components or comp_name.endswith(skip_suffixes):
                continue

            if comp_name in block_components:
                # Handle blocks separately - test their subcomponents by layer
                continue

            result = self._test_component(comp_name, component, test_inputs)
            if result is not None:
                results.append(result)

        # Test block components recursively
        for block_type in block_components:
            if block_type in component_mapping and block_type not in skip_components:
                blocks_component = component_mapping[block_type]
                # Derive the length from the actual stack: asymmetric
                # encoder-decoder models (e.g. Blenderbot's 2/12) have
                # per-stack counts that cfg.n_layers cannot represent.
                bound_blocks = getattr(self.bridge_model, block_type)
                n_layers = len(bound_blocks)

                for layer_idx in range(n_layers):
                    # Get the actual block to check which submodules were bound
                    actual_block = getattr(self.bridge_model, block_type)[layer_idx]
                    for subcomp_name, subcomponent in blocks_component.submodules.items():
                        # Skip optional submodules absent on this layer (hybrid architectures)
                        if subcomp_name not in actual_block._modules:
                            continue
                        comp_path = f"{block_type}.{layer_idx}.{subcomp_name}"
                        self._test_component_recursive(
                            comp_path, subcomponent, test_inputs, results, skip_components
                        )

        # Clean up test inputs to free memory
        if test_inputs is not None:
            for key in list(test_inputs.keys()):
                tensor = test_inputs[key]
                if tensor is not None and isinstance(tensor, torch.Tensor):
                    del tensor
            test_inputs.clear()

        # Create report
        passed = sum(1 for r in results if r.passed)
        failed = sum(1 for r in results if not r.passed)

        report = BenchmarkReport(
            model_name=getattr(self.cfg, "model_name", "unknown"),
            total_components=len(results),
            passed_components=passed,
            failed_components=failed,
            component_results=results,
        )

        # Restore bridge to its original dtype if we upcast it
        if self._bridge_was_upcast and self._bridge_original_dtype is not None:
            self.bridge_model.to(self._bridge_original_dtype)

        return report

    def _test_component_recursive(
        self,
        component_path: str,
        component: GeneralizedComponent,
        test_inputs: Dict[str, torch.Tensor],
        results: List[ComponentTestResult],
        skip_components: Optional[List[str]] = None,
    ) -> None:
        """Recursively test a component and all its subcomponents.

        This method tests the given component and then recursively tests all its
        nested subcomponents (e.g., attn.q, attn.k, mlp.gate, etc.).

        Note: We skip testing q/k/v subcomponents when the parent attention module
        uses joint QKV projection (JointQKVAttentionBridge), as these are virtual
        components that don't exist as separate modules in HuggingFace.

        Args:
            component_path: Path to the component (e.g., "blocks.0.attn")
            component: The generalized component bridge
            test_inputs: Dictionary of test inputs
            results: List to append results to
            skip_components: Optional list of component paths to skip
        """
        skip_components = skip_components or []
        path_last = component_path.split(".")[-1]

        # Skip if in skip list
        if component_path in skip_components:
            return

        # Adapter-declared suffix exclusions (isolated forward can't run on
        # synthesized probes, e.g. fused top-k routers).
        skip_suffixes = tuple(getattr(self.adapter, "component_test_skip_suffixes", ()))
        if any(component_path.endswith(suffix) for suffix in skip_suffixes):
            return

        # A component with no hook_in is off the forward path (a fused QKV projection
        # read only to split q/k/v at boot); running it alone would test nothing a user sees.
        if not hasattr(component, "hook_in"):
            return

        # SSM/recurrent mixer internal submodules can't be tested in isolation (see
        # _is_ssm_mixer_internal); the mixer node itself is still tested against HF.
        if _is_ssm_mixer_internal(component_path):
            return

        # Skip MLP components that don't exist as separate modules in HF (name=None)
        # These are virtual components where fc1/fc2 are directly on the layer
        # Component testing doesn't work for these because get_component returns the parent layer
        if "mlp" in component_path and hasattr(component, "name") and component.name is None:
            return

        # Skip MLPs whose forward needs more than a hidden_states probe (BLOOM
        # residual; transformers 5.x fused MoE experts need router indices/weights);
        # full-model forward_pass_logits already covers their parity. Fetch the
        # layer-bound component since the per-block template's original_component is None.
        # Gemma 4 mounts its fused experts on the block (blocks.N.experts), not under mlp.
        if "mlp" in component_path or component_path.split(".")[-1] == "experts":
            import inspect

            try:
                bound = self.adapter.get_component(self.bridge_model, component_path)
                inner = getattr(bound, "original_component", None)
                if inner is not None:
                    required = [
                        p
                        for p in inspect.signature(inner.forward).parameters.values()
                        if p.default is inspect.Parameter.empty
                        and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
                        and p.name != "self"
                    ]
                    # An isolatable MLP needs only hidden_states; more required
                    # positional args means it can't run standalone.
                    if len(required) > 1:
                        return
            except (AttributeError, ValueError, TypeError):
                # Can't resolve/inspect — fall through and let the test run.
                pass

        # Skip attention components that require position embeddings in Phase 3
        # These can't be tested in isolation without full model context for position embeddings
        if (
            "attn" in component_path
            and hasattr(component, "requires_position_embeddings")
            and component.requires_position_embeddings
        ):
            return

        # Skip attention components that use native HF attention (maintain_native_attention=True)
        # These have custom forward signatures (e.g., BLOOM requires residual, alibi, attention_mask)
        # and can't be tested in isolation without full model context
        if (
            "attn" in component_path
            and hasattr(component, "maintain_native_attention")
            and component.maintain_native_attention
        ):
            return

        # Skip attention and PLE submodules when using DelegatedAttentionBlockBridge.
        # These architectures delegate all math to HF; the benchmark can't call the HF
        # attention in isolation (missing position_embeddings, attention_mask, etc.) and
        # PLE submodules receive per-layer inputs at a different dimension than hidden_states.
        _is_delegated = self._is_delegated_block()
        # DeepSeek-V4's attn_hc is a stream mixer that sits before attention, not part of it.
        if _is_delegated and "attn" in component_path and path_last != "attn_hc":
            return
        if _is_delegated and any(
            name in component_path
            for name in (
                "per_layer_input_gate",
                "per_layer_projection",
                "post_per_layer_input_norm",
            )
        ):
            return

        # Skip models whose MLP/attn forward signatures require extra context from the block:
        # - BLOOM: MLP requires residual and alibi bias
        # - T5: requires cache_position for relative position embeddings
        # - MPT: MLP.forward(hidden_states, residual) performs the residual addition internally
        if "attn" in component_path or "mlp" in component_path:
            hf_model_config = getattr(self.hf_model, "config", None)
            if hf_model_config and hasattr(hf_model_config, "model_type"):
                if hf_model_config.model_type in ["bloom", "t5", "mpt"]:
                    return

        # Skip components that require specific shaped inputs from their parent modules
        # These components expect intermediate outputs from their parent attention/MLP
        # modules and can't be tested with generic hidden state inputs
        path_parts = component_path.split(".")
        if len(path_parts) >= 3:  # e.g., "blocks.0.attn.o" or "blocks.0.mlp.out"
            last_part = path_parts[-1]

            # Skip attention output projection (expects concatenated attn output)
            # Skip MLP output projection (expects MLP intermediate activations)
            # — including *_out variants (dense_out on MoE shared/dense paths).
            # Note: q_norm/k_norm are handled specially in _run_component
            if last_part in ["o", "out"] or last_part.endswith("_out"):
                return

            # Skip MLA intermediates (expect compressed-dim inputs, not hidden_states)
            if last_part in [
                "q_a_proj",
                "q_a_layernorm",
                "q_b_proj",
                "kv_a_proj_with_mqa",
                "kv_a_layernorm",
                "kv_b_proj",
            ]:
                return

            # Skip virtual splits from fused projections (no standalone HF equivalent)
            if last_part in ["q", "k", "v", "gate", "in"]:
                parent_path = ".".join(path_parts[:-1])
                try:
                    parent_component = self.adapter.get_component(self.bridge_model, parent_path)
                    if hasattr(parent_component, "submodules"):
                        parent_bridge = cast(GeneralizedComponent, parent_component)
                        subs = parent_bridge.submodules
                        # Joint QKV: q/k/v are splits from fused qkv_proj/c_attn
                        if last_part in ["q", "k", "v"] and ("qkv" in subs or "c_attn" in subs):
                            return
                        # Joint gate+up: gate/in are splits from fused gate_up_proj
                        if last_part in ["gate", "in"] and (
                            "gate_up" in subs
                            or type(parent_bridge).__name__ == "JointGateUpMLPBridge"
                        ):
                            return
                except Exception:
                    pass

        # Skip components not wired on this layer (per-layer or per-config variation).
        # Only report as failure if the HF model has it but the bridge doesn't.
        try:
            self.adapter.get_component(self.bridge_model, component_path)
        except (AttributeError, ValueError):
            parts = component_path.split(".")
            if len(parts) >= 3 and parts[1].isdigit():
                subpath = ".".join([parts[0]] + ["{layer}"] + parts[2:])
                # Per-layer variation: exists on some other layer (e.g., MoE vs dense)
                for probe_layer in range(self.cfg.n_layers):
                    probe_path = subpath.replace("{layer}", str(probe_layer))
                    try:
                        self.adapter.get_component(self.bridge_model, probe_path)
                        return  # Found on another layer — skip this one
                    except (AttributeError, ValueError):
                        continue
                # Per-config absence: HF model also lacks it (e.g., q_lora_rank=None)
                try:
                    self.adapter.get_component(self.hf_model, component_path)
                except (AttributeError, ValueError):
                    return
            # Bridge is missing a component that HF has — likely misconfiguration

        # Test this component
        result = self._test_component(component_path, component, test_inputs)
        if result is not None:
            results.append(result)

        # Recursively test subcomponents
        if hasattr(component, "submodules") and component.submodules:
            for subcomp_name, subcomponent in component.submodules.items():
                sub_path = f"{component_path}.{subcomp_name}"
                self._test_component_recursive(
                    sub_path, subcomponent, test_inputs, results, skip_components
                )

    def _test_component(
        self,
        component_path: str,
        component: GeneralizedComponent,
        test_inputs: Dict[str, torch.Tensor],
    ) -> Optional[ComponentTestResult]:
        """Test a single component.

        Args:
            component_path: Path to the component (e.g., "embed", "blocks.0.attn")
            component: The generalized component bridge
            test_inputs: Dictionary of test inputs

        Returns:
            ComponentTestResult or None if the component cannot be tested
        """
        try:
            # Skip rotary_emb for DelegatedAttentionBlockBridge architectures.
            # Gemma4's RotaryEmbeddingBridge wraps a rotary that returns a set-like
            # structure which the benchmark comparison can't subscript.
            if self._is_delegated_block() and component_path == "rotary_emb":
                return None

            # Get bridge component
            # The adapter returns nn.Module, but for bridge models it's actually GeneralizedComponent
            bridge_component = cast(
                GeneralizedComponent, self.adapter.get_component(self.bridge_model, component_path)
            )

            # Get HuggingFace component
            hf_component = self.adapter.get_component(self.hf_model, component_path)

            # Determine appropriate test input based on component type
            test_input = self._get_test_input_for_component(component_path, test_inputs)
            if test_input is None:
                return None

            # Get input args/kwargs from the Bridge component
            # All bridge components inherit from GeneralizedComponent and have get_dummy_inputs()
            batch, seq_len, _ = test_input.shape
            pos_indices = (
                torch.arange(seq_len, device=test_input.device).unsqueeze(0).expand(batch, -1)
            )

            # For embedding components, generate the embedding input once
            shared_embed_input = None
            if component_path in ("embed", "encoder_embed", "decoder_embed"):
                # Decoder embeddings take token ids even under an audio/vision encoder.
                if component_path != "decoder_embed":
                    shared_embed_input = test_inputs.get("modality_input")
                if shared_embed_input is None:
                    batch, seq_len, _ = test_input.shape
                    shared_embed_input = torch.randint(
                        0, self.cfg.d_vocab, (batch, seq_len), device=test_input.device
                    )

            # Generate shared inputs for attention/MLP/rotary components that have get_random_inputs()
            # This is needed for model-specific inputs like position_embeddings or attention_mask
            shared_inputs = None
            if (
                (
                    "attn" in component_path
                    or "mlp" in component_path
                    or "rotary" in component_path
                    or "conv" in component_path
                    # RecurrentGemma's temporal block needs position_ids beside the residual.
                    or component_path.endswith(".mixer")
                    # DeepSeek-V4's final collapse reads the 4-D stream stack.
                    or component_path == "hc_head"
                )
                and hasattr(bridge_component, "get_random_inputs")
                and callable(getattr(bridge_component, "get_random_inputs"))
            ):
                batch_size, seq_len = test_input.shape[:2]
                # Cast to callable to satisfy mypy - we've already verified it exists and is callable
                get_random_inputs_fn = cast(
                    Callable[..., Dict[str, Any]], bridge_component.get_random_inputs
                )
                shared_inputs = get_random_inputs_fn(
                    batch_size=batch_size,
                    seq_len=seq_len,
                    device=test_input.device,
                    dtype=test_input.dtype,
                )
                if "attn" in component_path:
                    self._add_direct_attention_mask_if_needed(
                        shared_inputs, hf_component, batch_size, seq_len
                    )
                    self._match_cross_attention_kwargs(shared_inputs, hf_component)

                # Override position_embeddings with correct values from HF model's rotary_emb
                # This is needed for models with partial RoPE or non-standard rotary dims
                if (
                    "attn" in component_path
                    and "position_embeddings" in shared_inputs
                    and hasattr(self.hf_model, "model")
                ):
                    rotary_attr = getattr(self.hf_model.model, "rotary_emb", None)
                    if callable(rotary_attr):
                        try:
                            position_ids = (
                                torch.arange(seq_len, device=test_input.device)
                                .unsqueeze(0)
                                .expand(batch_size, -1)
                            )
                            position_embeddings = rotary_attr(test_input, position_ids)
                            shared_inputs["position_embeddings"] = position_embeddings
                        except Exception:
                            # If rotary_emb fails, keep the fallback position_embeddings from get_random_inputs()
                            pass

            # Run through both components with shared inputs (for attention) or standard inputs (for others)
            bridge_output = self._run_component(
                bridge_component, test_input, component_path, shared_embed_input, shared_inputs
            )
            hf_output = self._run_component(
                hf_component, test_input, component_path, shared_embed_input, shared_inputs
            )

            # Extract tensors if outputs are tuples
            # Legacy modules (e.g. GPT-1's Attention) return lists, not tuples.
            bridge_tensor = (
                bridge_output[0] if isinstance(bridge_output, (tuple, list)) else bridge_output
            )
            hf_tensor = hf_output[0] if isinstance(hf_output, (tuple, list)) else hf_output

            # Marian/Bart apply a trained final_logits_bias AFTER lm_head inside the
            # model forward. The bridge folds it into the unembed bias (b_U), so the
            # isolated HF lm_head must add it too for a fair comparison — otherwise
            # the two diverge by exactly the bias (a false failure; the assembled
            # unembed+bias path is already covered by forward_pass_logits).
            if "unembed" in component_path or "lm_head" in component_path:
                flb = getattr(self.hf_model, "final_logits_bias", None)
                if (
                    flb is not None
                    and isinstance(hf_tensor, torch.Tensor)
                    and hf_tensor.shape[-1] == flb.shape[-1]
                ):
                    hf_tensor = hf_tensor + flb.to(hf_tensor.dtype)

            # Ensure both are tensors
            if not isinstance(bridge_tensor, torch.Tensor) or not isinstance(
                hf_tensor, torch.Tensor
            ):
                return ComponentTestResult(
                    component_path=component_path,
                    component_type=type(component).__name__,
                    passed=False,
                    max_diff=float("inf"),
                    mean_diff=float("inf"),
                    output_shape=(),
                    error_message=f"Outputs are not tensors: bridge={type(bridge_tensor)}, hf={type(hf_tensor)}",
                )

            # Compare outputs
            passed, max_diff, mean_diff, percentile_diffs = self._compare_outputs(
                bridge_tensor, hf_tensor
            )

            # Get output shape before deleting tensors
            output_shape = tuple(bridge_tensor.shape)

            # Clean up output tensors immediately to free memory
            del bridge_output, hf_output, bridge_tensor, hf_tensor
            if shared_inputs is not None:
                # Clean up shared inputs
                for key in list(shared_inputs.keys()):
                    val = shared_inputs[key]
                    if val is not None and isinstance(val, torch.Tensor):
                        del val
                    shared_inputs[key] = None
            if shared_embed_input is not None:
                del shared_embed_input

            return ComponentTestResult(
                component_path=component_path,
                component_type=type(component).__name__,
                passed=passed,
                max_diff=max_diff,
                mean_diff=mean_diff,
                output_shape=output_shape,
                percentile_diffs=percentile_diffs,
            )

        except Exception as e:
            return ComponentTestResult(
                component_path=component_path,
                component_type=type(component).__name__,
                passed=False,
                max_diff=float("inf"),
                mean_diff=float("inf"),
                output_shape=(),
                error_message=str(e),
            )

    @staticmethod
    def _add_direct_attention_mask_if_needed(
        shared_inputs: Dict[str, Any],
        hf_component: Any,
        batch_size: int,
        seq_len: int,
    ) -> None:
        """Add a causal mask for direct HF attention calls that need parent context."""
        # An explicit None (MLA probes) still leaves eager HF attention unmasked, i.e.
        # bidirectional, while the bridge synthesizes a causal mask.
        if shared_inputs.get("attention_mask") is not None:
            return
        hidden_states = shared_inputs.get("hidden_states")
        if not isinstance(hidden_states, torch.Tensor):
            return
        if not getattr(hf_component, "is_causal", False):
            return
        if getattr(hf_component, "is_cross_attention", False):
            return

        min_dtype = torch.finfo(hidden_states.dtype).min
        causal_mask = torch.ones(seq_len, seq_len, device=hidden_states.device, dtype=torch.bool)
        causal_mask = torch.tril(causal_mask).view(1, 1, seq_len, seq_len)
        attention_mask = torch.zeros(
            batch_size,
            1,
            seq_len,
            seq_len,
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
        shared_inputs["attention_mask"] = attention_mask.masked_fill(~causal_mask, min_dtype)

    @staticmethod
    def _match_cross_attention_kwargs(shared_inputs: Dict[str, Any], hf_component: Any) -> None:
        """Rename the cross-attention probe to the HF module's own keyword.

        Bart-style modules take an optional ``key_value_states``; T5Gemma's takes a
        required ``encoder_hidden_states`` plus a required ``attention_mask``.
        """
        if "key_value_states" not in shared_inputs:
            return
        import inspect

        try:
            params = inspect.signature(hf_component.forward).parameters
        except (TypeError, ValueError):
            return
        if "key_value_states" in params or "encoder_hidden_states" not in params:
            return
        shared_inputs["encoder_hidden_states"] = shared_inputs.pop("key_value_states")
        mask_param = params.get("attention_mask")
        if (
            mask_param is not None
            and mask_param.default is inspect.Parameter.empty
            and "attention_mask" not in shared_inputs
        ):
            shared_inputs["attention_mask"] = None

    def _run_component(
        self,
        component: nn.Module,
        test_input: torch.Tensor,
        component_path: str,
        shared_embed_input: Optional[torch.Tensor] = None,
        shared_inputs: Optional[dict] = None,
    ) -> Any:
        """Run a component with appropriate arguments.

        Args:
            component: The component to run
            test_input: The test input tensor
            component_path: Path to the component for debugging
            shared_embed_input: Pre-generated input for embedding components (token ids,
                or a spectrogram/pixel tensor for audio and vision models)
            shared_inputs: Pre-generated inputs from get_random_inputs() to use for both bridge and HF components

        Returns:
            The component output
        """
        # q_norm/k_norm expect d_head, not d_model
        if component_path.endswith(".q_norm") or component_path.endswith(".k_norm"):
            # Reshape test_input from (batch, seq, d_model) to (batch, seq, d_head)
            batch, seq, d_model = test_input.shape
            d_head = self.cfg.d_head
            # Use just d_head dimensions as test input
            test_input_reshaped = test_input[..., :d_head]
            return component(test_input_reshaped)

        # Use shared inputs if provided (generated from bridge component's get_random_inputs())
        if shared_inputs is not None:
            # Check if shared_inputs contains positional args
            if "args" in shared_inputs:
                # Call with positional args (e.g., for rotary embeddings)
                return component(*shared_inputs["args"])
            else:
                # Call with keyword args (e.g., for attention)
                try:
                    return component(**shared_inputs)
                except TypeError:
                    # Pre-kwarg-era modules (e.g. GPT-1's Attention) take the
                    # input positionally and reject the hidden_states keyword.
                    hidden = shared_inputs.get("hidden_states")
                    if hidden is None:
                        raise
                    mask = shared_inputs.get("attention_mask")
                    if mask is not None:
                        return component(hidden, attention_mask=mask)
                    return component(hidden)

        # Fallback: Use legacy calling conventions for components without get_random_inputs()
        if "attn" in component_path and "attn" == component_path.split(".")[-1]:
            # Attention components (legacy fallback)
            try:
                # Try TransformerLens-style attention
                return component(
                    query_input=test_input,
                    key_input=test_input,
                    value_input=test_input,
                    past_kv_cache_entry=None,
                    attention_mask=None,
                )
            except TypeError:
                try:
                    # Try HuggingFace-style attention
                    return component(hidden_states=test_input)
                except TypeError:
                    # Try simple call
                    return component(test_input)
        elif component_path in ("embed", "encoder_embed", "decoder_embed"):
            # Token ids for text models; a spectrogram or pixel tensor for audio/vision.
            if shared_embed_input is not None:
                embed_input = shared_embed_input
            else:
                batch, seq_len, _ = test_input.shape
                embed_input = torch.randint(
                    0, self.cfg.d_vocab, (batch, seq_len), device=test_input.device
                )
            return component(embed_input)
        elif component_path == "pos_embed" or "pos_embed" in component_path:
            # Position embedding expects integer position indices
            batch, seq_len, _ = test_input.shape
            # For positional embeddings, we need position indices
            pos_indices = (
                torch.arange(seq_len, device=test_input.device).unsqueeze(0).expand(batch, -1)
            )
            try:
                return component(pos_indices)
            except (TypeError, IndexError):
                # Some pos embeds just return their embeddings directly
                # or may not take inputs
                try:
                    if hasattr(component, "weight") and isinstance(component.weight, torch.Tensor):
                        return component.weight[:seq_len]
                    else:
                        raise AttributeError("Component has no weight attribute")
                except AttributeError:
                    # Skip this component
                    raise ValueError("Cannot test pos_embed - unclear interface")
        elif isinstance(getattr(component, "original_component", component), torch.nn.Embedding):
            # Any other embedding table (BERT's token_type_embed) rejects the
            # float default: embeddings index with integer ids. The HF side is
            # the bare nn.Embedding, the bridge side wraps one. Ids are derived
            # from test_input so both sides index identically.
            embedding_table = getattr(component, "original_component", component)
            assert isinstance(embedding_table, torch.nn.Embedding)  # narrowed by the elif
            num_ids = int(embedding_table.num_embeddings)
            id_input = (test_input.abs().sum(dim=-1) * 1e3).long() % num_ids
            return component(id_input)
        elif component_path == "project_in":
            # project_in expects word_embed_proj_dim, not d_model.
            word_embed_proj_dim = getattr(self.cfg, "word_embed_proj_dim", None)
            if word_embed_proj_dim is not None and word_embed_proj_dim != self.cfg.d_model:
                test_input = test_input[..., :word_embed_proj_dim]
            return component(test_input)
        elif (
            component_path == "unembed"
            or "unembed" in component_path
            or "lm_head" in component_path
        ):
            # Unembed may expect word_embed_proj_dim (e.g., OPT-350m project_out).
            word_embed_proj_dim = getattr(self.cfg, "word_embed_proj_dim", None)
            if (
                word_embed_proj_dim is not None
                and word_embed_proj_dim != self.cfg.d_model
                and test_input.shape[-1] != word_embed_proj_dim
            ):
                test_input = test_input[..., :word_embed_proj_dim]
            return component(test_input)
        else:
            # Standard components (MLP, LayerNorm, etc.)
            test_input = self._fit_probe_to_declared_width(component, test_input)
            try:
                return component(test_input)
            except TypeError:
                # Try with hidden_states kwarg
                return component(hidden_states=test_input)

    @staticmethod
    def _fit_probe_to_declared_width(component: Any, test_input: torch.Tensor) -> torch.Tensor:
        """Resize the probe's last dim to the width the component's first linear declares.

        Conditioning-path projections (BD3LM's ``sigma_map`` and ``adaln_modulation``)
        read a timestep or condition embedding, not the d_model residual. Both sides
        get the same deterministic resize, so the comparison still shares one input.
        """
        module = getattr(component, "original_component", None)
        if module is None:
            module = component
        if isinstance(module, torch.nn.Sequential) and len(module) > 0:
            module = module[0]
        width = getattr(module, "in_features", None)
        current = test_input.shape[-1]
        if not isinstance(width, int) or width == current:
            return test_input
        repeats = -(-width // current)
        return test_input.repeat(*([1] * (test_input.ndim - 1)), repeats)[..., :width]

    def _get_test_input_for_component(
        self, component_path: str, test_inputs: Dict[str, torch.Tensor]
    ) -> Optional[torch.Tensor]:
        """Get the appropriate test input for a component.

        Args:
            component_path: Path to the component
            test_inputs: Dictionary of available test inputs

        Returns:
            The appropriate test input tensor, or None if not applicable
        """
        # Use standard hidden state input for most components
        return test_inputs.get("hidden_states")

    def _generate_test_inputs(self) -> Dict[str, torch.Tensor]:
        """Generate default test inputs for benchmarking.

        Returns:
            Dictionary of test input tensors
        """
        batch_size = 2
        seq_len = 8
        d_model = self.cfg.d_model

        # Use the reconciled dtype from __init__.
        dtype = self.test_dtype
        try:
            device = next(self.hf_model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

        inputs = {
            "hidden_states": torch.randn(batch_size, seq_len, d_model, dtype=dtype, device=device),
        }

        # Vision/audio models have no token vocabulary — d_vocab stays at its -1 sentinel.
        if self.cfg.d_vocab > 0:
            inputs["token_ids"] = torch.randint(
                0, self.cfg.d_vocab, (batch_size, seq_len), device=device
            )

        # Audio/vision embeddings consume a raw spectrogram or pixel tensor, not token ids.
        modality_input = build_modality_input(
            self.bridge_model, batch_size=batch_size, device=device, dtype=dtype
        )
        if modality_input is not None:
            inputs["modality_input"] = modality_input

        return inputs

    def _compare_outputs(
        self, bridge_output: torch.Tensor, hf_output: torch.Tensor
    ) -> Tuple[bool, float, float, Dict[str, float]]:
        """Compare two output tensors.

        Args:
            bridge_output: Output from TransformerBridge component
            hf_output: Output from HuggingFace component

        Returns:
            Tuple of (passed, max_diff, mean_diff, percentile_diffs)
        """
        # Check shapes match
        if bridge_output.shape != hf_output.shape:
            return False, float("inf"), float("inf"), {}

        # Compute differences (upcast to float32 for safety)
        bo = bridge_output.float()
        ho = hf_output.float()
        diff = torch.abs(bo - ho)
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()

        # Compute percentile differences
        flat_diff = diff.flatten()
        percentile_diffs = {
            "50th": torch.quantile(flat_diff, 0.5).item(),
            "90th": torch.quantile(flat_diff, 0.9).item(),
            "99th": torch.quantile(flat_diff, 0.99).item(),
        }

        # Check if within tolerance
        passed = torch.allclose(bo, ho, atol=self.atol, rtol=self.rtol)

        return passed, max_diff, mean_diff, percentile_diffs


def benchmark_model(
    model_name: str,
    device: str = "cpu",
    atol: float = 1e-4,
    rtol: float = 1e-4,
    skip_components: Optional[List[str]] = None,
    verbose: bool = False,
) -> BenchmarkReport:
    """Benchmark all components in a model.

    Args:
        model_name: Name of the HuggingFace model to benchmark
        device: Device to run on
        atol: Absolute tolerance for comparisons
        rtol: Relative tolerance for comparisons
        skip_components: Optional list of component paths to skip
        verbose: If True, print detailed results for all components

    Returns:
        BenchmarkReport with results for all components
    """
    from transformers import AutoModelForCausalLM

    from transformer_lens.model_bridge import TransformerBridge

    # Load models
    print(f"Loading models: {model_name}")
    bridge_model = TransformerBridge.boot_transformers(model_name, device=device)

    # Load HF model with same attn_implementation as bridge model (if specified)
    # This ensures numerical consistency between bridge and HF models
    # transformers 5 otherwise loads a bf16-stored checkpoint in bf16 against the fp32 bridge.
    hf_kwargs: Dict[str, Any] = {"device_map": device, "dtype": torch.float32}
    if (
        hasattr(bridge_model.adapter.cfg, "attn_implementation")
        and bridge_model.adapter.cfg.attn_implementation is not None
    ):
        hf_kwargs["attn_implementation"] = bridge_model.adapter.cfg.attn_implementation

    hf_model = AutoModelForCausalLM.from_pretrained(model_name, **hf_kwargs)

    # Set models to eval mode (disable dropout, etc.)
    bridge_model.eval()
    hf_model.eval()

    # Get adapter
    adapter = bridge_model.adapter

    # Set up component testing (e.g., sync rotary_emb references for Gemma-3)
    # Pass bridge_model so adapter can set up actual bridge instances, not just templates
    adapter.setup_component_testing(hf_model, bridge_model=bridge_model)

    # Create benchmarker
    benchmarker = ComponentBenchmarker(
        bridge_model=bridge_model,
        hf_model=hf_model,
        adapter=adapter,
        cfg=bridge_model.cfg,
        atol=atol,
        rtol=rtol,
    )

    # Run benchmark
    print("Running component benchmark...")
    report = benchmarker.benchmark_all_components(skip_components=skip_components)

    # Print report
    report.print_summary(verbose=verbose)

    return report
