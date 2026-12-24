"""hf_utils.

This module contains utility functions related to HuggingFace
"""

from __future__ import annotations

import errno
import inspect
import json
import logging
import os
import random
import shutil
import stat
import time
from typing import Any, Callable, Dict, TypeVar

import torch
from datasets.arrow_dataset import Dataset
from datasets.iterable_dataset import IterableDataset
from datasets.load import load_dataset
from huggingface_hub import hf_hub_download
from huggingface_hub.constants import HF_HUB_CACHE

CACHE_DIR = HF_HUB_CACHE
logger = logging.getLogger(__name__)

T = TypeVar("T")

_HF_RETRY_MAX_ATTEMPTS = 3
_HF_RETRY_BASE_DELAY_SECONDS = 10.0
_HF_RETRY_MAX_DELAY_SECONDS = 120.0


def _is_hf_rate_limit_error(exc: BaseException) -> bool:
    """Duck-typed check for HTTP 429 — covers HfHubHTTPError, requests.HTTPError, and subclasses."""
    response = getattr(exc, "response", None)
    return response is not None and getattr(response, "status_code", None) == 429


def _retry_after_seconds(exc: BaseException) -> float | None:
    """Parse the Retry-After header from a 429 response, if present and numeric."""
    response = getattr(exc, "response", None)
    if response is None:
        return None
    headers = getattr(response, "headers", None) or {}
    raw = headers.get("Retry-After") if hasattr(headers, "get") else None
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


_TL_RETRY_WRAPPED_ATTR = "_tl_hf_retry_wrapped"


def enable_hf_retry() -> None:
    """Globally wrap transformers ``Auto*.from_pretrained`` with retry-on-429.

    Opt-in via ``TRANSFORMERLENS_HF_RETRY=1`` or by calling this function.
    Idempotent. See :func:`call_hf_with_retry`.
    """
    from transformers import (
        AutoConfig,
        AutoFeatureExtractor,
        AutoModel,
        AutoProcessor,
        AutoTokenizer,
    )

    for cls in (AutoConfig, AutoModel, AutoTokenizer, AutoProcessor, AutoFeatureExtractor):
        original = cls.from_pretrained
        if getattr(original, _TL_RETRY_WRAPPED_ATTR, False):
            continue
        underlying = original.__func__ if hasattr(original, "__func__") else original

        def _wrapped(klass, *args: Any, _orig: Any = underlying, **kwargs: Any) -> Any:
            return call_hf_with_retry(_orig, klass, *args, **kwargs)

        setattr(_wrapped, _TL_RETRY_WRAPPED_ATTR, True)
        cls.from_pretrained = classmethod(_wrapped)  # type: ignore[method-assign,assignment]


def call_hf_with_retry(
    func: Callable[..., T],
    *args: Any,
    max_attempts: int = _HF_RETRY_MAX_ATTEMPTS,
    base_delay: float = _HF_RETRY_BASE_DELAY_SECONDS,
    **kwargs: Any,
) -> T:
    """Retry ``func(*args, **kwargs)`` on HTTP 429, honoring ``Retry-After``.

    Exponential backoff with ±20% jitter, capped at ``_HF_RETRY_MAX_DELAY_SECONDS``.
    Non-429 exceptions propagate immediately.
    """
    for attempt in range(max_attempts):
        try:
            return func(*args, **kwargs)
        except Exception as exc:
            if not _is_hf_rate_limit_error(exc) or attempt == max_attempts - 1:
                raise
            wait = _retry_after_seconds(exc)
            if wait is None:
                wait = min(base_delay * (2**attempt), _HF_RETRY_MAX_DELAY_SECONDS)
                wait *= 0.8 + 0.4 * random.random()
            logger.warning(
                "HuggingFace Hub rate-limited (HTTP 429); retrying in %.1fs (attempt %d/%d)",
                wait,
                attempt + 1,
                max_attempts,
            )
            time.sleep(wait)
    raise RuntimeError("call_hf_with_retry exited loop without returning or raising")


def get_hf_token() -> str | None:
    """Get HuggingFace token from environment. Returns None if not set."""
    return os.environ.get("HF_TOKEN", "") or None


def get_rotary_pct_from_config(config: Any) -> float:
    """Get the rotary percentage from a config object.

    In transformers v5, rotary_pct was moved to rope_parameters['partial_rotary_factor'].
    This function handles both the old and new config formats.

    Args:
        config: Config object (HuggingFace or custom)

    Returns:
        float: The rotary percentage (0.0 to 1.0)
    """
    if config is None:
        return 1.0

    # het view: hasattr does NOT suppress the per-layer-registered raise.
    from transformer_lens.utilities.heterogeneous_config import het_safe_view

    config = het_safe_view(config)

    # Try the old attribute first (transformers v4)
    if hasattr(config, "rotary_pct"):
        return getattr(config, "rotary_pct", 1.0)

    # Try the new rope_parameters format (transformers v5)
    if hasattr(config, "rope_parameters"):
        rope_params = getattr(config, "rope_parameters", None)
        if isinstance(rope_params, dict) and "partial_rotary_factor" in rope_params:
            return rope_params["partial_rotary_factor"]

    # Default to 1.0 (full rotary) if not found
    return 1.0


def get_rotary_base_from_config(config: Any) -> float | None:
    """Get the RoPE base (theta) from a config object, or None if it declares none.

    In transformers v5, rope_theta was moved to rope_parameters['rope_theta'].
    This function handles both the old and new config formats.

    Models with one RoPE per layer type (e.g. Gemma 3) nest a dict per type. The scalar
    is then the full-attention value, which is what transformers v4 called rope_theta.

    Args:
        config: Config object (HuggingFace or custom)

    Returns:
        The RoPE base, or None
    """
    if config is None:
        return None

    # het view: hasattr does NOT suppress the per-layer-registered raise.
    from transformer_lens.utilities.heterogeneous_config import het_safe_view

    config = het_safe_view(config)

    # Try the old attribute first (transformers v4)
    rope_theta = getattr(config, "rope_theta", None)
    if rope_theta is not None:
        return float(rope_theta)

    # Try the new rope_parameters format (transformers v5)
    rope_params = getattr(config, "rope_parameters", None)
    if not isinstance(rope_params, dict):
        return None
    # DeepSeek V4 names its primary RoPE "main" rather than "full_attention".
    for params in (rope_params, rope_params.get("full_attention"), rope_params.get("main")):
        if isinstance(params, dict) and params.get("rope_theta") is not None:
            return float(params["rope_theta"])
    return None


def select_compatible_kwargs(kwargs_dict: Dict[str, Any], callable: Callable) -> Dict[str, Any]:
    """Return a dict with the elements kwargs_dict that are parameters of callable"""
    parameters = inspect.signature(callable).parameters
    return {
        k: v
        for k, v in kwargs_dict.items()
        if k in parameters
        and parameters[k].kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }


def download_file_from_hf(
    repo_name,
    file_name,
    subfolder=".",
    cache_dir=CACHE_DIR,
    force_is_torch=False,
    **kwargs,
):
    """
    Helper function to download files from the HuggingFace Hub, from subfolder/file_name in repo_name, saving locally to cache_dir and returning the loaded file (if a json or Torch object) and the file path otherwise.

    If it's a Torch file without the ".pth" extension, set force_is_torch=True to load it as a Torch object.
    """
    file_path = call_hf_with_retry(
        hf_hub_download,
        repo_id=repo_name,
        filename=file_name,
        subfolder=subfolder,
        cache_dir=cache_dir,
        **select_compatible_kwargs(kwargs, hf_hub_download),
    )

    if file_path.endswith(".pth") or force_is_torch:
        return torch.load(file_path, map_location="cpu", weights_only=False)
    elif file_path.endswith(".json"):
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    else:
        print("File type not supported:", file_path.split(".")[-1])
        return file_path


def clear_huggingface_cache():
    """Delete the HuggingFace cache directory and all its contents.

    Safe to call under parallel test execution (handles concurrent-delete races).
    """

    print("Deleting Hugging Face cache directory and all its contents.")

    if not os.path.exists(CACHE_DIR):
        return

    try:
        # Use a custom error handler that only ignores specific race condition errors
        def handle_remove_readonly(func, path, exc_info):
            """Error handler for Windows readonly files and race conditions."""

            excvalue = exc_info[1]
            # Ignore "directory not empty" errors (race condition - another process deleted contents)
            if isinstance(excvalue, OSError) and excvalue.errno == errno.ENOTEMPTY:
                return
            # Ignore "no such file or directory" errors (race condition - already deleted)
            if isinstance(excvalue, FileNotFoundError):
                return
            if isinstance(excvalue, OSError) and excvalue.errno == errno.ENOENT:
                return
            # For readonly files on Windows, try to make writable and retry
            if os.path.exists(path) and not os.access(path, os.W_OK):
                try:
                    os.chmod(path, stat.S_IWUSR)
                    func(path)
                except (OSError, FileNotFoundError):
                    # File disappeared or became inaccessible - race condition, ignore
                    return
            else:
                raise

        shutil.rmtree(CACHE_DIR, onerror=handle_remove_readonly)
    except FileNotFoundError:
        # Directory was deleted by another process - that's fine
        pass
    except OSError as e:
        # Only ignore "directory not empty" and "no such file" errors (race conditions)
        if e.errno not in (errno.ENOTEMPTY, errno.ENOENT):
            print(f"Warning: Could not fully clear cache: {e}")


def keep_single_column(dataset: Dataset | IterableDataset, col_name: str):
    """
    Acts on a HuggingFace dataset to delete all columns apart from a single column name - useful when we want to tokenize and mix together different strings
    """
    columns = dataset.column_names
    if columns is None:
        # A schema-less IterableDataset (e.g. streamed JSON, from_generator) reports no columns
        # until it is read, and its examples need not share the same keys. select_columns filters
        # each example as it streams. It is only used here because on an arrow dataset it changes
        # the fingerprint, which would invalidate existing tokenization caches.
        return dataset.select_columns([col_name])
    for key in columns:
        if key != col_name:
            dataset = dataset.remove_columns(key)
    return dataset


def get_dataset(dataset_name: str, **kwargs) -> Dataset:
    """
    Returns a small HuggingFace dataset, for easy testing and exploration. Accesses several convenience datasets with 10,000 elements (dealing with the enormous 100GB - 2TB datasets is a lot of effort!). Note that it returns a dataset (ie a dictionary containing all the data), *not* a DataLoader (iterator over the data + some fancy features). But you can easily convert it to a DataLoader.

    Each dataset has a 'text' field, which contains the relevant info, some also have several meta data fields

    Kwargs will be passed to the huggingface dataset loading function, e.g. "data_dir"

    Possible inputs:
    * openwebtext (approx the GPT-2 training data https://huggingface.co/datasets/openwebtext)
    * pile (The Pile, a big mess of tons of diverse data https://pile.eleuther.ai/)
    * c4 (Colossal, Cleaned, Common Crawl - basically openwebtext but bigger https://huggingface.co/datasets/c4)
    * code (Codeparrot Clean, a Python code dataset https://huggingface.co/datasets/codeparrot/codeparrot-clean )
    * c4_code (c4 + code - the 20K data points from c4-10k and code-10k. This is the mix of datasets used to train my interpretability-friendly models, though note that they are *not* in the correct ratio! There's 10K texts for each, but about 22M tokens of code and 5M tokens of C4)
    * wiki (Wikipedia, generated from the 20220301.en split of https://huggingface.co/datasets/wikipedia )
    """
    dataset_aliases = {
        "openwebtext": "stas/openwebtext-10k",
        "owt": "stas/openwebtext-10k",
        "pile": "NeelNanda/pile-10k",
        "c4": "NeelNanda/c4-10k",
        "code": "NeelNanda/code-10k",
        "python": "NeelNanda/code-10k",
        "c4_code": "NeelNanda/c4-code-20k",
        "c4-code": "NeelNanda/c4-code-20k",
        "wiki": "NeelNanda/wiki-10k",
    }
    if dataset_name in dataset_aliases:
        dataset = load_dataset(dataset_aliases[dataset_name], split="train", **kwargs)
    else:
        raise ValueError(f"Dataset {dataset_name} not supported")
    return dataset


def autoconfig_with_remote_post_init_compat(
    model_id: str, auto_config: Any = None, **kwargs: Any
) -> Any:
    """``AutoConfig.from_pretrained`` tolerating 4.x-era remote-code configs.

    Two upstream quirks, each retried once:

    * transformers>=5 delivers non-base fields via ``__post_init__(**extras)``;
      a 4.x-era argless override (OpenELM) crashes on the first kwarg. On exactly
      that TypeError, wrap the class's ``__post_init__``.
    * a repo that pins ``flash_attention_2`` in its config cannot be asked for
      ``output_attentions``. The bridge needs attention outputs and loads the model
      eager regardless, so retry asking for the implementation the loader will use.
    """
    if auto_config is None:
        # Callers with a patchable module-level AutoConfig (boot) pass it in so
        # test seams keep seeing the call; others get the real one.
        from transformers import AutoConfig as auto_config  # noqa: N813

    try:
        return auto_config.from_pretrained(model_id, **kwargs)
    except TypeError as err:
        if "__post_init__() got an unexpected keyword argument" not in str(err):
            raise
        config_class = _resolve_remote_config_class(model_id, **kwargs)
        if config_class is None:
            raise
        make_post_init_kwarg_tolerant(config_class)
        return auto_config.from_pretrained(model_id, **kwargs)
    except _strict_dataclass_error() as err:
        if "output_attentions" not in str(err) or "attn_implementation" in kwargs:
            raise
        return auto_config.from_pretrained(model_id, attn_implementation="eager", **kwargs)


def _strict_dataclass_error() -> type[BaseException]:
    """``StrictDataclassError``, or a placeholder that is never raised."""
    try:
        from huggingface_hub.errors import StrictDataclassError

        return StrictDataclassError
    except ImportError:  # pragma: no cover - depends on huggingface_hub version

        class _Unraisable(Exception):
            pass

        return _Unraisable


def autotokenizer_with_special_token_compat(
    model_id: str, auto_tokenizer: Any = None, **kwargs: Any
) -> Any:
    """``AutoTokenizer.from_pretrained`` tolerating rejected special-token declarations.

    Some repos declare extra special tokens that their ``tokenizer.json`` already
    contains -- the catherinearnett/B-GPT family lists ~1200 ``[XXXXXn]`` tokens --
    and re-adding them raises ``TypeError: argument 'special_tokens': Expected
    Union[...]``. The serialized fast tokenizer is intact and encodes identically,
    so build straight from it and carry the config's token roles across.
    """
    if auto_tokenizer is None:
        from transformers import AutoTokenizer as auto_tokenizer  # noqa: N813

    try:
        return auto_tokenizer.from_pretrained(model_id, **kwargs)
    except TypeError as err:
        if "special_tokens" not in str(err):
            raise
        tokenizer = _fast_tokenizer_from_file(model_id, **kwargs)
        if tokenizer is None:
            raise
        logger.warning(
            "%s declares special tokens its backend rejects; built from tokenizer.json instead",
            model_id,
        )
        return tokenizer


def _fast_tokenizer_from_file(model_id: str, **kwargs: Any) -> Any:
    """Build a fast tokenizer from the repo's ``tokenizer.json``, or None."""
    from transformers import PreTrainedTokenizerFast

    passthrough = {key: kwargs[key] for key in ("token", "revision") if key in kwargs}
    try:
        tokenizer_file = hf_hub_download(model_id, "tokenizer.json", **passthrough)
        config_file = hf_hub_download(model_id, "tokenizer_config.json", **passthrough)
    except Exception:
        return None  # no serialized fast tokenizer: nothing to rebuild from

    with open(config_file, encoding="utf-8") as handle:
        config = json.load(handle)

    # A role may be a bare string or a full AddedToken dict.
    roles = {}
    for role in ("bos_token", "eos_token", "unk_token", "pad_token", "cls_token", "sep_token"):
        value = config.get(role)
        if isinstance(value, dict):
            value = value.get("content")
        if isinstance(value, str):
            roles[role] = value
    if config.get("model_max_length"):
        roles["model_max_length"] = config["model_max_length"]
    # AutoTokenizer sets this from the repo id; downstream code reads it.
    roles["name_or_path"] = model_id
    for key in ("add_bos_token", "add_eos_token"):
        if key in kwargs:
            roles[key] = kwargs[key]

    return PreTrainedTokenizerFast(tokenizer_file=tokenizer_file, **roles)


_TL_NUMERIC_TOWER_ATTR = "_tl_numeric_tower_tolerant"


def enable_hf_numeric_tower() -> None:
    """Let huggingface_hub's strict dataclasses accept an int in a float field.

    The hub validates with a bare ``isinstance``, so a config that writes an
    integral value for a float field -- ``"routed_scaling_factor": 1`` on the
    DeepseekV3 family, and any ``rope_theta: 10000`` -- fails to load, though
    PEP 484 and Python's numeric tower both accept int wherever float is asked
    for. transformers calls ``AutoConfig`` from inside ``AutoTokenizer`` and the
    model loaders, so nothing short of the validator itself covers every path.

    Idempotent, and a no-op if the hub's internals move.
    """
    try:
        from huggingface_hub import dataclasses as hub_dataclasses
    except ImportError:  # pragma: no cover - huggingface_hub is a hard dependency
        return

    original = getattr(hub_dataclasses, "_validate_simple_type", None)
    if original is None or getattr(original, _TL_NUMERIC_TOWER_ATTR, False):
        return

    def tolerant(name: str, value: Any, expected_type: type) -> None:
        # `type(value) is int` on purpose: bool is an int subclass and stays wrong.
        if expected_type is float and type(value) is int:
            return
        original(name, value, expected_type)

    setattr(tolerant, _TL_NUMERIC_TOWER_ATTR, True)
    tolerant.__wrapped__ = original  # type: ignore[attr-defined]
    hub_dataclasses._validate_simple_type = tolerant


def _resolve_remote_config_class(model_id: str, **kwargs: Any) -> Any:
    """The repo's auto_map AutoConfig class, or None if there is none."""
    from transformers.configuration_utils import PretrainedConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    passthrough = {key: kwargs[key] for key in ("token", "revision") if key in kwargs}
    config_dict, _ = PretrainedConfig.get_config_dict(model_id, **passthrough)
    class_ref = (config_dict.get("auto_map") or {}).get("AutoConfig")
    if not class_ref:
        return None
    return get_class_from_dynamic_module(class_ref, model_id, **passthrough)


def make_post_init_kwarg_tolerant(config_class: Any) -> None:
    """Wrap an argless remote ``__post_init__`` to accept 5.x extras.

    Base-first ordering is load-bearing: the base handler setattrs the extras
    (the class's own fields arrive that way under 5.x) and the original body
    derives from them. Idempotent via marker.
    """
    from transformers.configuration_utils import PretrainedConfig

    original = config_class.__post_init__
    if getattr(original, "_tl_kwarg_tolerant", False):
        return

    def tolerant_post_init(self: Any, **extras: Any) -> None:
        PretrainedConfig.__post_init__(self, **extras)
        original(self)

    tolerant_post_init._tl_kwarg_tolerant = True  # type: ignore[attr-defined]
    config_class.__post_init__ = tolerant_post_init
