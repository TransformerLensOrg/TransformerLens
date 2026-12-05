"""Multi-GPU utilities.

Utilities for managing multiple GPU devices and distributing model layers across them.
"""

from __future__ import annotations

import copy
import logging
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple, Union

import torch
from torch import nn

if TYPE_CHECKING:
    from transformer_lens.config.transformer_bridge_config import (
        TransformerBridgeConfig as ConfigType,
    )
    from transformer_lens.config.transformer_lens_config import (
        TransformerLensConfig as BaseConfigType,
    )
else:
    ConfigType = Any
    BaseConfigType = Any

AvailableDeviceMemory = list[tuple[int, int]]
"""
This type is passed around between different CUDA memory operations.
The first entry of each tuple will be the device index.
The second entry will be how much memory is currently available.
"""

MaxMemory = Dict[Union[str, int], Union[str, int]]


def calculate_available_device_cuda_memory(i: int) -> int:
    """Calculates how much memory is available at this moment for the device at the indicated index

    Args:
        i (int): The index we are looking at

    Returns:
        int: How memory is available
    """
    total = torch.cuda.get_device_properties(i).total_memory
    allocated = torch.cuda.memory_allocated(i)
    return total - allocated


def _get_available_cuda_memory_for_device(i: int) -> int:
    """Return a concrete byte budget accepted by Accelerate's ``max_memory``."""
    try:
        free_memory, _ = torch.cuda.mem_get_info(i)
    except (AttributeError, RuntimeError):
        return calculate_available_device_cuda_memory(i)
    return int(free_memory)


def determine_available_memory_for_available_devices(max_devices: int) -> AvailableDeviceMemory:
    """Gets all available CUDA devices with their current memory calculated

    Returns:
        AvailableDeviceMemory: The list of all available devices with memory precalculated
    """
    devices = []
    for i in range(max_devices):
        devices.append((i, calculate_available_device_cuda_memory(i)))

    return devices


def sort_devices_based_on_available_memory(devices: AvailableDeviceMemory) -> AvailableDeviceMemory:
    """Sorts all available devices with devices with the most available memory returned first

    Args:
        devices (AvailableDeviceMemory): All available devices with memory calculated

    Returns:
        AvailableDeviceMemory: The same list of passed through devices sorted with devices with most
        available memory first
    """
    return sorted(devices, key=lambda x: x[1], reverse=True)


def get_best_available_cuda_device(max_devices: Optional[int] = None) -> torch.device:
    """Gets whichever cuda device has the most available amount of memory for use

    Raises:
        EnvironmentError: If there are no available devices, this will error out

    Returns:
        torch.device: The specific device that should be used
    """
    max_devices = max_devices if max_devices is not None else torch.cuda.device_count()
    devices = determine_available_memory_for_available_devices(max_devices)

    if len(devices) <= 0:
        raise EnvironmentError(
            "TransformerLens has been configured to use CUDA, but no available devices are present"
        )

    sorted_devices = sort_devices_based_on_available_memory(devices=devices)

    return torch.device("cuda", sorted_devices[0][0])


def get_best_available_device(
    cfg: ConfigType,
) -> torch.device:
    """Gets the best available device to be used based on the passed in arguments

    Args:
        cfg: The bridge config object containing device configuration

    Returns:
        torch.device: The best available device
    """
    assert cfg.device is not None
    device = torch.device(cfg.device)

    if device.type == "cuda" and cfg.n_devices > 1:
        return get_best_available_cuda_device(cfg.n_devices)
    else:
        return device


def get_device_for_block_index(
    index: int,
    cfg: "BaseConfigType",
    device: Optional[Union[torch.device, str]] = None,
):
    """
    Determine the device for a given layer index based on the model configuration.

    This function assists in distributing model layers across multiple devices. The distribution
    is based on the configuration's number of layers (cfg.n_layers) and devices (cfg.n_devices).


    Args:
        index (int): Model layer index.
        cfg: Model and device configuration.
        device (Optional[Union[torch.device, str]], optional): Initial device used for determining the target device.
            If not provided, the function uses the device specified in the configuration (cfg.device).

    Returns:
        torch.device: The device for the specified layer index.

    Deprecated:
        This function did not take into account a few factors for multi-GPU support. You should now
        use get_best_available_device in order to properly run models on multiple devices.
        This will be removed in 3.0
    """
    assert cfg.device is not None
    if device is None:
        device = cfg.device
    device = torch.device(device)
    if device.type == "cpu":
        return device
    # Multiplying first guarantees the result is in [0, n_devices - 1] and avoids
    # the divide-by-zero when n_layers < n_devices. The naive form
    # `index // (n_layers // n_devices)` floors the divisor and overshoots when
    # n_layers is not a multiple of n_devices (e.g. 62 layers / 8 devices → 8).
    n_devices = getattr(cfg, "n_devices", 1)
    device_index = (device.index or 0) + (index * n_devices) // cfg.n_layers
    return torch.device(device.type, device_index)


def resolve_device_map(
    n_devices: Optional[int],
    device_map: Optional[Union[str, Dict[str, Union[str, int]]]],
    device: Optional[Union[str, torch.device]],
    max_memory: Optional[MaxMemory] = None,
) -> Tuple[Optional[Union[str, Dict[str, Union[str, int]]]], Optional[MaxMemory]]:
    """Resolve ``n_devices`` / ``device_map`` / ``device`` into HF ``from_pretrained`` kwargs.

    Returns ``(device_map, max_memory)`` tuple ready to pass into ``model_kwargs``.

    Semantics:
        - Explicit ``device_map`` wins and is passed through unchanged (user-provided
          ``max_memory`` is passed through too). CPU targets are supported; disk / meta
          offload targets are still rejected because Bridge component wrappers can bypass
          Accelerate's offload hooks during forward passes.
        - ``n_devices=None`` or ``1``: returns ``(None, None)`` — single-device path.
        - ``n_devices > 1``: returns ``("balanced", {0: bytes, ..., n-1: bytes})``.
          ``"balanced"`` is accelerate's string directive for balanced layer dispatch;
          concrete byte budgets cap visibility to exactly ``n_devices`` GPUs.
    """
    if device_map is not None and device is not None:
        raise ValueError("device and device_map are mutually exclusive — pass one.")
    if device_map is not None:
        _validate_device_map_values(device_map)
        return device_map, max_memory
    if n_devices is None or n_devices <= 1:
        return None, max_memory
    if not torch.cuda.is_available():
        raise ValueError(f"n_devices={n_devices} requires CUDA, which is not available.")
    if torch.cuda.device_count() < n_devices:
        raise ValueError(
            f"n_devices={n_devices} but only {torch.cuda.device_count()} CUDA devices present."
        )
    resolved_max_memory: MaxMemory = (
        dict(max_memory)
        if max_memory is not None
        else {i: _get_available_cuda_memory_for_device(i) for i in range(n_devices)}
    )
    return "balanced", resolved_max_memory


def _validate_device_map_values(
    device_map: Union[str, Dict[str, Union[str, int]]],
) -> None:
    """Reject mixed CPU/disk + GPU targets in a user-supplied device_map dict.
    All-CPU and all-disk-or-CPU maps are accepted (GeneralizedComponent.__call__
    wraps forward in Accelerate's align_module_device, so components reading raw
    params directly still see materialized data, verified on CPU-only hardware).
    Meta values are passed through (validated at boot against load_weights)."""
    if isinstance(device_map, str):
        return
    if is_mixed_offload_gpu(device_map.values()):
        raise ValueError(MIXED_OFFLOAD_GPU_ERROR)


# In a mixed map, accelerate OFFLOADS the CPU/disk entries: weights live in a CPU
# state dict or on disk, the modules hold meta placeholders, and an AlignDevicesHook
# on the original module's forward materializes them per-call.
# GeneralizedComponent.__call__ wraps every component call in that same hook, so this
# is likely fine in principle — but it's only been verified on CPU-only hardware (no
# GPU to mix in), so a map that actually puts some weights on a GPU stays rejected
# until that's confirmed. All-CPU, all-disk, or CPU+disk maps are fine — no GPU
# involved, so nothing to leave unverified.
MIXED_OFFLOAD_GPU_ERROR = (
    "device_map mixes CPU/disk offload targets with a GPU target. This is likely fine "
    "(GeneralizedComponent.__call__ materializes offloaded params for every component "
    "call), but has only been verified on CPU-only hardware — no GPU to mix in. Use an "
    "all-GPU map (or n_devices) for multi-GPU, or an all-CPU/all-disk map."
)


def is_mixed_offload_gpu(values: Any) -> bool:
    has_offload = has_gpu = False
    for value in values:
        if isinstance(value, int):
            has_gpu = True
        elif isinstance(value, str):
            v = value.lower()
            if v in ("cpu", "disk"):
                has_offload = True
            elif v.startswith("cuda"):
                has_gpu = True
    return has_offload and has_gpu


def cast_floating_params_to_dtype(model: nn.Module, dtype: torch.dtype) -> None:
    """Cast materialized floating parameters while preserving Accelerate offload hooks.

    Only safe on a model with no active quantizer; go through
    ``maybe_cast_floating_params`` for anything that came out of ``from_pretrained``.

    The one-byte-float skip below is a backstop against the worst corruption, not an
    ownership test. Quantizer-owned scales are float32 as often as FP8: transformers'
    finegrained-FP8 stores ``weight_scale_inv`` as float32 unless the checkpoint asks
    for ue8m0 scales, and fbgemm-FP8 stores its scales as float32 outright. A dtype
    cannot say who owns a tensor.
    See: https://github.com/TransformerLensOrg/TransformerLens/issues/1743
    """
    from accelerate.utils import align_module_device

    for module in model.modules():
        with align_module_device(module):
            for param in module.parameters(recurse=False):
                if not param.is_floating_point() or param.dtype == dtype:
                    continue
                if param.device.type == "meta":
                    continue
                # Backstop, not an ownership test. One-byte floats are the case
                # where a cast is silently unrecoverable, so they are refused even
                # here; wider quantizer-owned scales exist and are NOT caught, which
                # is why callers gate on the model's quantizer instead of on dtype.
                if param.dtype.itemsize < 2:
                    continue
                param.data = param.data.to(dtype=dtype)


def maybe_cast_floating_params(model: nn.Module, dtype: torch.dtype) -> None:
    """Cast floating params to dtype, skipping models with active quantization.

    The skip is whole-model on purpose. ``from_pretrained`` has already settled the
    load dtype by this point, and on a quantized checkpoint that is the quantizer's
    *effective* dtype, not necessarily the requested one: quantizers may override it
    in ``HfQuantizer.update_dtype`` (AWQ downgrades bfloat16 to float16 whenever CUDA
    or XPU is available, whatever the placement; fbgemm-FP8 and FP-Quant force
    bfloat16). Re-casting here would overwrite those
    deliberate choices along with genuinely quantizer-owned storage, and dtype alone
    cannot tell the two apart.

    The gate releases in step with HF: a dequantized load has its
    ``quantization_config`` deleted by ``HfQuantizer.remove_quantization_config``, so
    ``quantization_method`` returns None and normalization resumes.

    See: https://github.com/TransformerLensOrg/TransformerLens/issues/1713
    See: https://github.com/TransformerLensOrg/TransformerLens/issues/1743
    """
    from transformer_lens.utilities.quantization import quantization_method

    if quantization_method(getattr(model, "config", None)) is None:
        cast_floating_params_to_dtype(model, dtype)


def _fresh_buffer_dtypes(model: nn.Module, dtype: torch.dtype) -> Optional[Dict[str, torch.dtype]]:
    """Floating buffer dtypes of a meta-device ``_from_config(dtype=...)`` build, or None."""
    from_config = getattr(type(model), "_from_config", None)
    config = getattr(model, "config", None)
    if from_config is None or config is None:
        return None
    try:
        # _from_config writes the dtype into the config it is given.
        with torch.device("meta"):
            fresh = from_config(copy.deepcopy(config), dtype=dtype, attn_implementation="eager")
    except Exception:
        return None
    return {name: buf.dtype for name, buf in fresh.named_buffers() if buf.is_floating_point()}


def maybe_cast_floating_buffers(model: nn.Module, dtype: torch.dtype) -> None:
    """Cast floating buffers to the dtypes a fresh load in ``dtype`` gives them.

    Which buffers follow the load dtype is each module's own choice (rotary ``inv_freq``,
    CodeGen's sin/cos table and some MoE router biases stay float32; XGLM's sinusoidal
    table and Gemma's ``embed_scale`` follow it), so the targets come from a meta-device
    build of the model's own class. Without one, every floating buffer takes ``dtype``
    except rotary ``inv_freq``, which stays float32. Quantized models are skipped, as in
    ``maybe_cast_floating_params``.
    """
    from transformer_lens.utilities.quantization import quantization_method

    if quantization_method(getattr(model, "config", None)) is not None:
        return
    fresh = _fresh_buffer_dtypes(model, dtype)
    for module_name, module in model.named_modules():
        for name, buf in list(module._buffers.items()):
            if buf is None or not buf.is_floating_point() or buf.device.type == "meta":
                continue
            target = None
            if fresh is not None:
                target = fresh.get(f"{module_name}.{name}" if module_name else name)
            if target is None:
                target = torch.float32 if name.endswith("inv_freq") else dtype
            if buf.dtype != target and buf.dtype.itemsize >= 2:
                module._buffers[name] = buf.to(dtype=target)


def model_floating_dtype(model: Any) -> Optional[torch.dtype]:
    """The dtype of ``model``'s first floating parameter, or None when it has none.

    Quantizer-owned storage is integer-typed and skipped.
    """
    parameters = getattr(model, "parameters", None)
    if not callable(parameters):
        return None
    return next((p.dtype for p in parameters() if p.is_floating_point()), None)


def find_embedding_device(hf_model: Any) -> Optional[torch.device]:
    """Return the device that input tokens should be placed on for a dispatched HF model.

    When a model is loaded with ``device_map``, accelerate populates ``hf_device_map``
    and inserts pre/post-forward hooks that route activations. Input tensors must land on
    the device of whichever module first *consumes* them — the input embedding. Returns
    ``None`` for single-device models (no ``hf_device_map`` set).

    Resolves via ``hf_model.get_input_embeddings()`` rather than dict insertion order to
    cover encoder-decoder / multimodal / audio architectures where the first entry in
    ``hf_device_map`` is not the text-token embedding (e.g. the vision tower on LLaVA).
    """
    hf_device_map = getattr(hf_model, "hf_device_map", None)
    if not hf_device_map:
        return None
    # Preferred: ask the model for its input embedding module and read its device.
    get_input_embeddings = getattr(hf_model, "get_input_embeddings", None)
    if callable(get_input_embeddings):
        try:
            embed_module = get_input_embeddings()
        except (AttributeError, NotImplementedError):
            embed_module = None
        if embed_module is not None:
            try:
                param = next(embed_module.parameters())
                return param.device
            except StopIteration:
                pass
    # Fallback: first entry in hf_device_map. Less reliable but better than nothing.
    first_device = next(iter(hf_device_map.values()))
    if isinstance(first_device, int):
        return torch.device("cuda", first_device)
    return torch.device(first_device)


def _satisfies(requested: torch.device, actual: torch.device) -> bool:
    """Whether ``actual`` is what ``requested`` names; an index-less request fits any index."""
    if requested.type != actual.type:
        return False
    return requested.index is None or actual.index is None or requested.index == actual.index


def first_parameter_device(model: Any) -> Optional[torch.device]:
    """The device of ``model``'s first parameter, or None when it has none."""
    parameters = getattr(model, "parameters", None)
    if not callable(parameters):
        return None
    return next((p.device for p in parameters()), None)


def report_device(model: Any, requested: str | torch.device | None) -> str:
    """The ``cfg.device`` string for a model the bridge did not move.

    Reads the parameters' device and warns when an explicit ``requested`` device is not it.
    """
    actual = first_parameter_device(model)
    if actual is None:
        return "cpu" if requested is None else str(requested)
    if requested is not None and not _satisfies(torch.device(requested), actual):
        logging.warning(
            "device=%s was requested but the model's parameters are on %s; cfg.device reports %s.",
            requested,
            actual,
            actual,
        )
    return str(actual)


def place_on_device(model: nn.Module, device: str | torch.device) -> str:
    """Move ``model`` to ``device`` where the bridge may, returning the ``cfg.device`` string.

    Dispatched (``hf_device_map``) and quantized models keep the placement they were loaded
    with, and that placement is returned: ``device`` must name where their input embedding
    already is, else ``ValueError``. Meta parameters have nothing to move, so the request is
    logged and their device returned.
    """
    from transformer_lens.utilities.quantization import quantization_method

    requested = torch.device(device)
    dispatched = bool(getattr(model, "hf_device_map", None))
    quantized = quantization_method(getattr(model, "config", None)) is not None
    if dispatched or quantized:
        actual = find_embedding_device(model)
        if actual is None:
            actual = first_parameter_device(model)
        if actual is not None and not _satisfies(requested, actual):
            owner = "its device_map" if dispatched else "its quantizer"
            raise ValueError(
                f"device={device} was requested but the model is on {actual}, placed by {owner}; "
                "the bridge does not move dispatched or quantized models. Pass device=None to "
                "read the placement from the model, or move it before handing it over."
            )
        # The matched placement, not the request: an index-less "cuda" also fits cuda:1.
        return str(device if actual is None else actual)
    if any(p.device.type == "meta" for p in model.parameters()):
        return report_device(model, device)
    model.to(device)
    return str(device)


def _names(recorded: Any, actual: torch.device) -> bool:
    """Whether a ``cfg.device`` value sends tokens to ``actual``; no index means index 0."""
    try:
        recorded = torch.device(recorded)
    except (RuntimeError, TypeError):
        # None, or a string torch rejected after to() had already written it to cfg.
        return False
    return recorded.type == actual.type and (recorded.index or 0) == (actual.index or 0)


def sync_cfg_to_parameters(cfg: Any, model: Any) -> None:
    """Make ``cfg.dtype`` and ``cfg.device`` report where a cast or move left ``model``.

    ``cfg.device`` is where input tokens go: a dispatched model's input embedding, else the
    first parameter. A value that already names that device keeps its spelling.
    """
    dtype = model_floating_dtype(model)
    if dtype is not None:
        cfg.dtype = dtype
    device = find_embedding_device(model)
    if device is None:
        device = first_parameter_device(model)
    if device is not None and not _names(getattr(cfg, "device", None), device):
        cfg.device = str(device)


def count_unique_devices(hf_model: Any) -> int:
    """Count the number of unique devices across a dispatched HF model's ``hf_device_map``.

    Returns 1 if the model has no ``hf_device_map`` (single-device load).
    """
    hf_device_map = getattr(hf_model, "hf_device_map", None)
    if not hf_device_map:
        return 1
    return len(set(hf_device_map.values()))


def find_misplaced_modules(hf_model: Any) -> list:
    """``(module_name, mapped, actual)`` for ``hf_device_map`` entries whose loaded
    parameters sit on a different *real* device than the map requested.

    Accelerate places a tied parameter exactly once, so a map that splits a tie group
    (e.g. GPT-2's ``wte``/``lm_head`` share one tensor) is silently dispatched with one
    module's execution device pointing at weights that live elsewhere — the forward then
    crashes deep inside a kernel. Meta parameters are skipped: they mean CPU/disk offload
    (accelerate materializes them per-forward) or a weightless ``from_config`` load, both
    of which are placement-consistent by construction.
    """
    hf_device_map = getattr(hf_model, "hf_device_map", None)
    if not hf_device_map:
        return []
    misplaced = []
    for module_name, target in hf_device_map.items():
        try:
            module = hf_model.get_submodule(module_name) if module_name else hf_model
        except AttributeError:
            continue
        param = next(module.parameters(), None)
        if param is None or param.device.type == "meta":
            continue
        expected = (
            torch.device(f"cuda:{target}") if isinstance(target, int) else torch.device(target)
        )
        actual = param.device
        same_type = actual.type == expected.type
        same_index = expected.index is None or actual.index == expected.index
        if not (same_type and same_index):
            misplaced.append((module_name, str(target), str(actual)))
    return misplaced
