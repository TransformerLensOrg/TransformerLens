"""Utility types and functions for benchmarking."""

import codecs
import functools
import io
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Collection, Dict, Iterator, List, Optional, Union

import torch

# Prefixes used by tiny/random test models that produce degenerate weights and
# should be skipped for certain benchmarks (centering, generation, etc.).
TINY_TEST_MODEL_PATTERNS = (
    "tiny-random",
    "trl-internal-testing/tiny",
    "peft-internal-testing/tiny",
)


def ensure_utf8_stdio() -> None:
    """Switch stdout and stderr to UTF-8 when they use another encoding.

    Benchmark output prints ✓, ⚠ and 🟢. On Windows, output piped or redirected
    to a file uses the ANSI code page (e.g. cp1252), so the first such print
    raises UnicodeEncodeError, and verify_models records a passing model as
    FAILED with that error as its note.
    """
    for stream in (sys.stdout, sys.stderr):
        if not isinstance(stream, io.TextIOWrapper):
            continue
        try:
            if codecs.lookup(stream.encoding).name == "utf-8":
                continue
        except LookupError:
            pass
        stream.reconfigure(encoding="utf-8", errors="backslashreplace")


@contextmanager
def deterministic_rng(seed: int = 42) -> Iterator[None]:
    """Seed sampling locally, leaving the caller's RNG stream untouched.

    Benchmarks that sample need reproducible verdicts, but a bare manual_seed
    rewrites the process-global stream for every benchmark that follows.
    """
    # Sampling draws from the logits' device, so seed CUDA and MPS too; only the
    # generators snapshotted here are seeded, so each one is restored afterwards.
    cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    mps_state = torch.mps.get_rng_state() if torch.backends.mps.is_available() else None
    # fork_rng defaults to the current accelerator since torch 2.13, so name CUDA explicitly.
    with torch.random.fork_rng(devices=cuda_devices, device_type="cuda"):
        try:
            torch.default_generator.manual_seed(seed)
            if cuda_devices:
                torch.cuda.manual_seed_all(seed)
            if mps_state is not None:
                torch.mps.manual_seed(seed)
            yield
        finally:
            if mps_state is not None:
                torch.mps.set_rng_state(mps_state)


# Result name the suite emits when it had to seed a model's forwards.
SEEDED_FORWARD_RESULT = "seeded_forward"


def forward_is_stochastic(run_forward: Callable[[], torch.Tensor], atol: float = 1e-5) -> bool:
    """True when two forwards of the same input disagree."""
    with torch.no_grad():
        first, second = run_forward(), run_forward()
    return not torch.allclose(first, second, atol=atol, rtol=0.0, equal_nan=True)


def pin_forward_noise(model: torch.nn.Module, seed: int = 0) -> Callable[[], None]:
    """Run every forward of ``model`` under one seed; returns a function that undoes it.

    Models that draw random state at inference (Huginn's initial latent) only match
    a reference when both forwards see the same draw. The seed is scoped to the
    forward, so sampling that follows it keeps its own RNG stream.
    """
    inner = model.forward

    @functools.wraps(inner)
    def pinned(*args: Any, **kwargs: Any) -> Any:
        with deterministic_rng(seed):
            return inner(*args, **kwargs)

    # Shadows the class method on this instance only.
    setattr(model, "forward", pinned)

    def undo() -> None:
        if model.__dict__.get("forward") is pinned:
            del model.__dict__["forward"]

    return undo


def is_tiny_test_model(model_name: str) -> bool:
    """Check if a model name belongs to a tiny/random test model."""
    return any(pattern in model_name for pattern in TINY_TEST_MODEL_PATTERNS)


# Hook patterns that bridge models inherently don't have because they use HF's
# native implementation rather than reimplementing attention/MLP internals.
BRIDGE_EXPECTED_MISSING_PATTERNS = [
    "mlp.hook_pre",
    "mlp.hook_post",
    "hook_mlp_in",
    "hook_mlp_out",
    "embed.ln.hook_scale",
    "embed.ln.hook_normalized",
    "attn.hook_q",
    "attn.hook_k",
    "attn.hook_v",
    # cfg-gated attention hooks. These exist unconditionally on the attention
    # bridge (so `run_with_cache` key lookups never KeyError) but only fire
    # when their config flag is on. `benchmark_forward_hooks` runs with
    # defaults (flags=False) so these correctly don't fire during that
    # benchmark — suppressing them here prevents false "didn't fire"
    # failures. The affirmative verification that they DO fire when flags
    # are on lives in `benchmark_gated_hooks_fire`, which toggles each flag
    # and asserts the relevant hooks capture activations.
    "hook_result",
    "hook_attn_in",
    "hook_q_input",
    "hook_k_input",
    "hook_v_input",
    "attn.hook_attn_scores",
    "attn.hook_pattern",
    # MoE per-expert hooks: Bridge uses HF's batched MoE forward pass via MoEBridge,
    # which wraps the entire MoE module. The legacy reference created individual expert
    # modules with per-expert hooks (e.g., blocks.0.mlp.experts.3.hook_pre).
    "mlp.experts.",
    "mlp.hook_experts",
    # Parallel attention+MLP architectures (GPT-J, GPT-NeoX): HF has a single
    # shared layer norm (ln_1), while HT creates a virtual ln2 that shares weights
    # with ln1. The Bridge only wraps the actual HF ln_1, so ln2 hooks don't exist.
    # These patterns only match "missing" hooks when ln2 is absent from the Bridge;
    # for non-parallel architectures, the Bridge HAS ln2 and these won't be missing.
    "ln2.hook_scale",
    "ln2.hook_normalized",
]


def filter_expected_missing_hooks(hook_names: Collection[str]) -> list[str]:
    """Filter out hook names that bridge models are expected to be missing."""
    return [
        h
        for h in hook_names
        if not any(pattern in h for pattern in BRIDGE_EXPECTED_MISSING_PATTERNS)
    ]


_DEFAULT_WAVEFORM_SAMPLES = 16000


def build_modality_input(
    bridge: Any,
    batch_size: int = 1,
    device: Optional[Union[str, torch.device]] = None,
    dtype: Optional[torch.dtype] = None,
) -> Optional[torch.Tensor]:
    """Build a synthetic model input for a non-text bridge, or None for text models.

    Audio and vision models take a raw tensor where text models take token ids, and
    the shape is architecture-specific: spectrogram encoders (AST) need
    ``[batch, max_length, num_mel_bins]`` where waveform encoders (HuBERT, wav2vec2)
    need ``[batch, samples]``, and vision encoders need
    ``[batch, num_channels, image_size, image_size]``. Shapes come from the HF config
    so a checkpoint with non-default dimensions is still handled correctly.
    """
    cfg = getattr(bridge, "cfg", None)
    if cfg is None:
        return None

    hf_config = getattr(getattr(bridge, "original_model", None), "config", None)

    def _from_config(name: str, default: int) -> int:
        value = getattr(hf_config, name, None) if hf_config is not None else None
        if value is None:
            value = getattr(cfg, name, None)
        return int(value) if isinstance(value, int) else default

    if getattr(cfg, "is_visual_model", False):
        if getattr(hf_config, "image_size", None) is None:
            # SigLIP classifiers keep the image geometry in a nested vision config.
            hf_config = getattr(hf_config, "vision_config", None) or hf_config
        image_size = _from_config("image_size", 224)
        num_channels = _from_config("num_channels", 3)
        return torch.randn(
            batch_size, num_channels, image_size, image_size, device=device, dtype=dtype
        )

    if getattr(cfg, "is_audio_seq2seq", False):
        # Whisper-style log-mel window [batch, n_mels, 2 * n_frames]: conv2 has stride 2.
        n_mels = _from_config("num_mel_bins", 80)
        n_frames = _from_config("max_source_positions", 1500)
        return torch.randn(batch_size, n_mels, 2 * n_frames, device=device, dtype=dtype)

    if getattr(cfg, "is_audio_model", False):
        # num_mel_bins is what distinguishes a spectrogram encoder from a waveform one.
        num_mel_bins = getattr(hf_config, "num_mel_bins", None) if hf_config is not None else None
        if num_mel_bins is None:
            return torch.randn(batch_size, _DEFAULT_WAVEFORM_SAMPLES, device=device, dtype=dtype)
        max_length = _from_config("max_length", 1024)
        return torch.randn(batch_size, max_length, int(num_mel_bins), device=device, dtype=dtype)

    return None


def safe_allclose(
    tensor1: torch.Tensor,
    tensor2: torch.Tensor,
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> bool:
    """torch.allclose that handles dtype and device mismatches."""
    if tensor1.device != tensor2.device:
        tensor1 = tensor1.cpu()
        tensor2 = tensor2.cpu()
    if tensor1.dtype != tensor2.dtype:
        tensor1 = tensor1.to(torch.float32)
        tensor2 = tensor2.to(torch.float32)
    return torch.allclose(tensor1, tensor2, atol=atol, rtol=rtol)


class BenchmarkSeverity(Enum):
    """Severity levels for benchmark results."""

    INFO = "info"  # ✅ PASS - Model working perfectly, all checks passed
    WARNING = "warning"  # ⚠️ PASS with notes - Acceptable differences worth noting
    DANGER = "danger"  # ❌ FAIL - Significant mismatches or failures
    ERROR = "error"  # ❌ ERROR - Test crashed or couldn't run
    SKIPPED = "skipped"  # ⏭️ SKIPPED - Test skipped (e.g., no reference model available)


@dataclass
class BenchmarkResult:
    """Result of a benchmark test."""

    name: str
    severity: BenchmarkSeverity
    message: str
    details: Optional[Dict[str, Any]] = None
    passed: bool = True
    phase: Optional[int] = None  # Phase number (1, 2, 3, etc.)

    def __str__(self) -> str:
        """Format result for console output."""
        severity_icons = {
            BenchmarkSeverity.INFO: "🟢",
            BenchmarkSeverity.WARNING: "🟡",
            BenchmarkSeverity.DANGER: "🔴",
            BenchmarkSeverity.ERROR: "❌",
            BenchmarkSeverity.SKIPPED: "⏭️",
        }
        icon = severity_icons[self.severity]

        if self.severity == BenchmarkSeverity.SKIPPED:
            status = "SKIPPED"
        else:
            status = "PASS" if self.passed else "FAIL"

        result = f"{icon} [{status}] {self.name}: {self.message}"

        if self.details:
            detail_lines = []
            for key, value in self.details.items():
                detail_lines.append(f"  {key}: {value}")
            result += "\n" + "\n".join(detail_lines)

        return result

    def print_immediate(self) -> None:
        """Print this result immediately to console."""
        print(str(self))


@dataclass
class PhaseReferenceData:
    """Float32 reference data from Phase 1 for Phase 3 equivalence comparison."""

    hf_logits: Optional[torch.Tensor] = None
    hf_loss: Optional[float] = None
    test_text: Optional[str] = None


def make_capture_hook(storage: dict, name: str):
    """Create a forward hook that captures activations into a dict.

    Handles both raw tensors and tuples (extracts first element).
    """

    def hook_fn(tensor, hook):
        if isinstance(tensor, torch.Tensor):
            storage[name] = tensor.detach().clone()
        elif isinstance(tensor, tuple) and len(tensor) > 0:
            if isinstance(tensor[0], torch.Tensor):
                storage[name] = tensor[0].detach().clone()
        return tensor

    return hook_fn


def make_grad_capture_hook(storage: dict, name: str, return_none: bool = False):
    """Create a backward hook that captures gradients into a dict.

    Args:
        storage: Dict to store captured gradients
        name: Key name for storage
        return_none: If True, return None (for backward hooks that shouldn't modify grads)
    """

    def hook_fn(tensor, hook=None):
        if isinstance(tensor, torch.Tensor):
            storage[name] = tensor.detach().clone()
        elif isinstance(tensor, tuple) and len(tensor) > 0:
            if tensor[0] is not None and isinstance(tensor[0], torch.Tensor):
                storage[name] = tensor[0].detach().clone()
        return None if return_none else tensor

    return hook_fn


def _squeeze_batch_dim(t1: torch.Tensor, t2: torch.Tensor):
    """Handle batch dimension differences (e.g., [seq, dim] vs [1, seq, dim]).

    Returns (t1, t2) with matching shapes, or None if shapes are incompatible.
    """
    if t1.shape == t2.shape:
        return t1, t2
    if t1.ndim == t2.ndim - 1 and t2.shape[0] == 1 and t1.shape == t2.shape[1:]:
        return t1.unsqueeze(0), t2
    if t2.ndim == t1.ndim - 1 and t1.shape[0] == 1 and t2.shape == t1.shape[1:]:
        return t1, t2.unsqueeze(0)
    return None


def compare_activation_dicts(
    dict1: Dict[str, torch.Tensor],
    dict2: Dict[str, torch.Tensor],
    atol: float = 1e-5,
    rtol: float = 0.0,
) -> List[str]:
    """Compare two activation/gradient dicts, returning mismatch descriptions.

    Handles batch-dim squeezing and dtype/device normalization.
    """
    mismatches = []
    common_keys = sorted(set(dict1.keys()) & set(dict2.keys()))
    for key in common_keys:
        t1, t2 = dict1[key], dict2[key]
        squeezed = _squeeze_batch_dim(t1, t2)
        if squeezed is None:
            mismatches.append(f"{key}: Shape mismatch - {t1.shape} vs {t2.shape}")
            continue
        t1, t2 = squeezed
        if not safe_allclose(t1, t2, atol=atol, rtol=rtol):
            b, r = t1.float(), t2.float()
            max_diff = torch.max(torch.abs(b - r)).item()
            mean_diff = torch.mean(torch.abs(b - r)).item()
            mismatches.append(
                f"{key}: Value mismatch - max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}"
            )
    return mismatches


def compare_tensors(
    tensor1: torch.Tensor,
    tensor2: torch.Tensor,
    atol: float = 1e-5,
    rtol: float = 1e-5,
    name: str = "tensors",
) -> BenchmarkResult:
    """Compare two tensors and return a benchmark result.

    Args:
        tensor1: First tensor
        tensor2: Second tensor
        atol: Absolute tolerance
        rtol: Relative tolerance
        name: Name of the comparison

    Returns:
        BenchmarkResult with comparison details
    """
    # Check shapes
    if tensor1.shape != tensor2.shape:
        return BenchmarkResult(
            name=name,
            severity=BenchmarkSeverity.DANGER,
            message=f"Shape mismatch: {tensor1.shape} vs {tensor2.shape}",
            passed=False,
        )

    if tensor1.device != tensor2.device:
        tensor1 = tensor1.cpu()
        tensor2 = tensor2.cpu()

    if tensor1.dtype != tensor2.dtype:
        tensor1 = tensor1.to(torch.float32)
        tensor2 = tensor2.to(torch.float32)

    if torch.allclose(tensor1, tensor2, atol=atol, rtol=rtol):
        return BenchmarkResult(
            name=name,
            severity=BenchmarkSeverity.INFO,
            message="Tensors match within tolerance",
            details={"atol": atol, "rtol": rtol},
        )

    diff = torch.abs(tensor1 - tensor2)
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()
    rel_diff = diff / (torch.abs(tensor1) + 1e-10)
    mean_rel = rel_diff.mean().item()

    return BenchmarkResult(
        name=name,
        severity=BenchmarkSeverity.DANGER,
        message=f"Tensors differ: max_diff={max_diff:.6f}, mean_rel={mean_rel:.6f}",
        details={
            "max_diff": max_diff,
            "mean_diff": mean_diff,
            "mean_rel": mean_rel,
            "atol": atol,
            "rtol": rtol,
        },
        passed=False,
    )


def compare_scalars(
    scalar1: Union[float, int],
    scalar2: Union[float, int],
    atol: float = 1e-5,
    name: str = "scalars",
) -> BenchmarkResult:
    """Compare two scalar values and return a benchmark result.

    Args:
        scalar1: First scalar
        scalar2: Second scalar
        atol: Absolute tolerance
        name: Name of the comparison

    Returns:
        BenchmarkResult with comparison details
    """
    diff = abs(float(scalar1) - float(scalar2))

    if diff < atol:
        return BenchmarkResult(
            name=name,
            severity=BenchmarkSeverity.INFO,
            message=f"Scalars match: {scalar1:.6f} ≈ {scalar2:.6f}",
            details={"diff": diff, "atol": atol},
        )
    else:
        return BenchmarkResult(
            name=name,
            severity=BenchmarkSeverity.DANGER,
            message=f"Scalars differ: {scalar1:.6f} vs {scalar2:.6f}",
            details={"diff": diff, "atol": atol},
            passed=False,
        )


def format_results(results: List[BenchmarkResult]) -> str:
    """Format a list of benchmark results for console output.

    Args:
        results: List of benchmark results

    Returns:
        Formatted string for console output
    """
    output = []
    output.append("=" * 80)
    output.append("BENCHMARK RESULTS")
    output.append("=" * 80)

    # Count by severity
    severity_counts = {
        BenchmarkSeverity.INFO: 0,
        BenchmarkSeverity.WARNING: 0,
        BenchmarkSeverity.DANGER: 0,
        BenchmarkSeverity.ERROR: 0,
        BenchmarkSeverity.SKIPPED: 0,
    }

    passed = 0
    failed = 0
    skipped = 0

    for result in results:
        severity_counts[result.severity] += 1
        if result.severity == BenchmarkSeverity.SKIPPED:
            skipped += 1
        elif result.passed:
            passed += 1
        else:
            failed += 1

    # Summary
    total = len(results)
    run_tests = total - skipped
    output.append(f"\nTotal: {total} tests")
    if skipped > 0:
        output.append(f"Run: {run_tests} tests")
        output.append(f"Skipped: {skipped} tests")
    if run_tests > 0:
        output.append(f"Passed: {passed} ({passed/run_tests*100:.1f}%)")
        output.append(f"Failed: {failed} ({failed/run_tests*100:.1f}%)")
    output.append("")
    output.append(f"🟢 INFO: {severity_counts[BenchmarkSeverity.INFO]}")
    output.append(f"🟡 WARNING: {severity_counts[BenchmarkSeverity.WARNING]}")
    output.append(f"🔴 DANGER: {severity_counts[BenchmarkSeverity.DANGER]}")
    output.append(f"❌ ERROR: {severity_counts[BenchmarkSeverity.ERROR]}")
    if skipped > 0:
        output.append(f"⏭️ SKIPPED: {severity_counts[BenchmarkSeverity.SKIPPED]}")
    output.append("")
    output.append("-" * 80)

    # Individual results
    for result in results:
        output.append(str(result))
        output.append("")

    output.append("=" * 80)

    return "\n".join(output)


def bridge_self_target_loss(bridge, test_text: str):
    """Loss with the tokenized input as explicit labels.

    Seq2seq bridges refuse label-less return_type="loss" (encoder input_ids are
    not decoder targets), so every benchmark loss call routes through here.
    """
    labels = bridge.to_tokens(test_text)
    return bridge(test_text, labels=labels, return_type="loss")
