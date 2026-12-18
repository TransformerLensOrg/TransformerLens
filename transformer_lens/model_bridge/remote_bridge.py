"""Non-torch bridge: vLLM workers, Inspect remote providers."""
from __future__ import annotations

import warnings
from typing import Any, Callable, List, Mapping, Optional, Tuple, Union

import torch

from transformer_lens.hook_points import HookIntrospectionMixin, HookPoint
from transformer_lens.model_bridge.bridge_core import (
    BridgeCore,
    _validate_execution_kwargs,
)
from transformer_lens.model_bridge.driver_protocol import (
    ForwardResult,
    TensorLike,
    to_torch,
    validate_driver,
)


class RemoteBridge(BridgeCore, HookIntrospectionMixin):
    """Bridge for backends with no local ``nn.Module`` (vLLM, Inspect).

    No nn.Module parentage strips the torch-only surface; driver pre-declares
    ``supported_hook_points`` (no model to walk).
    """

    def __init__(
        self,
        adapter: Any,
        tokenizer: Any,
        driver: Any,
    ) -> None:
        if not driver.supported_hook_points:
            raise ValueError(
                "RemoteBridge requires driver.supported_hook_points to be "
                "non-empty: non-torch drivers own the hook namespace because "
                "there is no local model for the bridge to walk."
            )
        BridgeCore.__init__(self, adapter, tokenizer, driver)
        # No local device; tensor.to(None) is a no-op so downstream patterns degrade cleanly.
        self.cfg.device = None
        # HookPoint is nn.Module-backed but RemoteBridge isn't an nn.Module —
        # named_modules() walks don't apply; only registry lookup matters.
        for name in driver.supported_hook_points:
            hp = HookPoint()
            hp.name = name
            self._hook_registry[name] = hp
        self._hook_registry_initialized = True
        validate_driver(self._driver, after_bridge_construction=True)

    @staticmethod
    def boot_vllm(*args: Any, **kwargs: Any) -> "RemoteBridge":
        """Boot a model via vLLM. Returns a RemoteBridge wrapping a VLLMDriver.

        Mirrors ``TransformerBridge.boot_transformers``. Lazy import so
        ``remote_bridge`` itself stays vLLM-agnostic — only callers of this
        method need vLLM installed. See :func:`sources.vllm.boot_vllm` for kwargs.
        """
        from .sources.vllm import boot_vllm as _boot_vllm

        return _boot_vllm(*args, **kwargs)

    @staticmethod
    def boot_inspect(*args: Any, **kwargs: Any) -> "RemoteBridge":
        """Boot a model via an inspect_ai provider. Returns a RemoteBridge wrapping
        an InspectDriver. Lazy import keeps remote_bridge inspect-agnostic. See
        :func:`sources.inspect.boot_inspect` for kwargs."""
        from .sources.inspect import boot_inspect as _boot_inspect

        return _boot_inspect(*args, **kwargs)

    def _scan_existing_hooks(self, module: Any, prefix: str = "") -> None:
        """No-op: registry built from driver declarations in __init__."""

    def forward(
        self,
        input: Any = None,
        *,
        return_type: str | None = "logits",
        loss_per_token: bool = False,
        labels: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Tokenize → driver.forward → replay captures → finalize per return_type.

        Explicit ``labels`` use shifted causal loss; remote encoder-decoder loss
        is unsupported.
        """
        # Drivers drop unknown kwargs, so a misplaced hook/cache option would be a silent no-op.
        _validate_execution_kwargs(kwargs, "forward")
        # Early copy of _finalize_return's gate — fail before the wasted remote forward.
        self._check_loss_supported(return_type)
        self._reject_stop_at_layer(kwargs.pop("stop_at_layer", None))
        self._note_run(None)
        if isinstance(input, str):
            kwargs["input_ids"] = self.to_tokens(input)  # BOS-aware, matches boot_transformers
        elif isinstance(input, list) and any(isinstance(item, str) for item in input):
            # Would otherwise be treated as raw input_ids and crash deep in numpy.
            raise TypeError(
                "RemoteBridge.forward received a list of strings; batched string "
                "input is unsupported here. Pass a single str, or tokenize with "
                "to_tokens() and pass token ids."
            )
        elif input is not None:
            kwargs["input_ids"] = input

        # Only request hooks with a registered handler, so a plain forward(tokens)
        # ships logits alone instead of the full residual decomposition every call.
        if "capture" not in kwargs:
            kwargs["capture"] = tuple(
                name for name, hp in self._hook_registry.items() if hp.fwd_hooks
            )

        result: ForwardResult = self._driver.forward(**kwargs)
        if result.captured:
            self._replay_captures(result.captured)

        logits: Any = result.logits
        if logits is not None and not isinstance(logits, TensorLike):
            return logits  # weird shape — let caller handle
        if logits is not None:
            logits = to_torch(logits)
        if labels is not None:
            if not isinstance(labels, TensorLike):
                raise TypeError(f"labels must be tensor-like, got {type(labels).__name__}")
            labels = to_torch(labels)

        return self._finalize_return(
            return_type,
            logits,
            kwargs.get("input_ids"),
            attention_mask=kwargs.get("attention_mask"),
            labels=labels,
            is_audio_model=getattr(self.cfg, "is_audio_model", False),
            is_visual_model=getattr(self.cfg, "is_visual_model", False),
            loss_per_token=loss_per_token,
        )

    def generate(
        self,
        input: Any = "",
        max_new_tokens: int = 10,
        stop_at_eos: bool = True,
        eos_token_id: Optional[Union[int, List[int]]] = None,
        do_sample: bool = True,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        temperature: float = 1.0,
        prepend_bos: Optional[bool] = None,
        return_type: Optional[str] = "input",
        verbose: bool = True,
        return_cache: bool = False,
        names_filter: Optional[Union[str, List[str], Callable[[str], bool]]] = None,
        intervene: Optional[Mapping[str, Any]] = None,
    ) -> Any:
        """Generate in one driver call, with ``intervene`` specs applied at every step.

        Mirrors ``TransformerBridge.generate`` for one sequence: the same stop set
        (``eos_token_id``, else ``cfg.eos_token_id``, else the tokenizer's), return types and
        ``return_cache``. The driver serves ``max_new_tokens`` and returns the sampled ids in
        ``ForwardResult.new_tokens``. Registered Python hooks raise: remote hooks replay on
        captures, and generation captures nothing.

        Args:
            intervene: Intervention specs as for ``forward``, applied to the prompt and to
                every generated token. The vLLM driver rejects ``pos``-scoped specs when
                ``max_new_tokens > 1``.
            return_cache: Also return the ``ActivationCache`` of one forward over the output
                with the same ``intervene`` specs (``TransformerBridge.generate`` also runs one
                extra forward over its output).
            verbose: Not used (kept for API compatibility).

        The other arguments are as in ``TransformerBridge.generate``. ``do_sample=True`` uses
        the engine's sampler, so sampled tokens are not comparable token by token with
        ``TransformerBridge``'s.
        """
        hooked = sorted(name for name, hp in self._hook_registry.items() if hp.fwd_hooks)
        if hooked:
            raise NotImplementedError(
                f"RemoteBridge.generate cannot fire hooks on {hooked}; pass intervene= specs "
                "to steer, or return_cache=True to read the activations."
            )
        if isinstance(input, list) and len(input) == 1:
            input = input[0]
        if isinstance(input, str):
            tokens = self.to_tokens(input, prepend_bos=prepend_bos, truncate=False)
        elif isinstance(input, TensorLike):
            tokens = to_torch(input).long()
            tokens = tokens.unsqueeze(0) if tokens.ndim == 1 else tokens
        else:
            raise TypeError(f"generate takes a str or token ids; got {type(input).__name__}.")
        if tokens.ndim != 2 or tokens.shape[0] != 1:
            raise NotImplementedError("RemoteBridge.generate supports a single sequence.")
        stop_tokens: Optional[List[int]] = None
        if stop_at_eos:
            # The same stop set TransformerBridge.generate resolves.
            eos = (
                eos_token_id
                if eos_token_id is not None
                else getattr(self.cfg, "eos_token_id", None)
            )
            if eos is None and self.tokenizer is not None:
                eos = self.tokenizer.eos_token_id
            if eos is None:
                raise ValueError(
                    "Pass eos_token_id when stop_at_eos=True and the tokenizer has none."
                )
            stop_tokens = [eos] if isinstance(eos, int) else list(eos)
        result: ForwardResult = self._driver.forward(
            tokens,
            intervene=intervene,
            max_new_tokens=max_new_tokens,
            return_logits=False,
            do_sample=do_sample,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            stop_token_ids=stop_tokens,
        )
        if result.new_tokens is None:
            raise RuntimeError(f"{type(self._driver).__name__} returned no new_tokens.")
        output_tokens = torch.cat([tokens, to_torch(result.new_tokens).to(tokens.dtype)], dim=1)
        if return_type == "input":
            return_type = "str" if isinstance(input, str) else "tokens"
        output: Any = output_tokens
        if return_type == "str":
            assert self.tokenizer is not None, "return_type='str' needs a tokenizer."
            output = self.tokenizer.decode(output_tokens[0], skip_special_tokens=True)
        if not return_cache:
            return output
        # As TransformerBridge.generate: one forward over the output, here with the same specs.
        _, cache = self.run_with_cache(
            output_tokens, names_filter=names_filter, intervene=intervene
        )
        return output, cache

    def run_with_hooks(
        self,
        input: Any,
        fwd_hooks: List[Tuple[Union[str, Callable], Callable]] = [],
        bwd_hooks: List[Tuple[Union[str, Callable], Callable]] = [],
        reset_hooks_end: bool = True,
        clear_contexts: bool = False,
        return_type: Optional[str] = "logits",
        stop_at_layer: Optional[int] = None,
        start_at_layer: Optional[int] = None,
        remove_batch_dim: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Run with hooks. Remote fwd_hooks fire post-forward on captured
        activations (read-only) — they can't alter the computation, so warn; use
        ``intervene=`` specs to mutate. bwd_hooks are unsupported (no backward)."""
        if bwd_hooks:
            raise NotImplementedError(
                "RemoteBridge has no backward pass; bwd_hooks are unsupported."
            )
        self._reject_stop_at_layer(stop_at_layer)
        self._reject_start_at_layer(start_at_layer)
        if fwd_hooks:
            warnings.warn(
                "RemoteBridge fwd_hooks fire on already-captured activations (read-only): "
                "a hook that returns a modified tensor does NOT change the forward "
                "computation or logits — the return is discarded. To intervene on the "
                "computation, pass intervene={hook_name: {'op': ...}} to "
                "forward()/run_with_cache().",
                UserWarning,
                stacklevel=2,
            )
        return super().run_with_hooks(
            input,
            fwd_hooks=fwd_hooks,
            bwd_hooks=bwd_hooks,
            reset_hooks_end=reset_hooks_end,
            clear_contexts=clear_contexts,
            return_type=return_type,
            remove_batch_dim=remove_batch_dim,
            **kwargs,
        )

    @staticmethod
    def _reject_stop_at_layer(stop_at_layer: Any) -> None:
        # BridgeCore's stop hooks need a local `blocks` tree; silently ignoring
        # the kwarg would lie about compute cost.
        if stop_at_layer is not None:
            raise NotImplementedError(
                "RemoteBridge does not support stop_at_layer: the remote engine "
                "always runs the full forward pass."
            )

    @staticmethod
    def _reject_start_at_layer(start_at_layer: Any) -> None:
        # Residual-stream injection needs a local `blocks` tree; the remote engine
        # only runs a full forward from tokens.
        if start_at_layer is not None:
            raise NotImplementedError(
                "RemoteBridge does not support start_at_layer: the remote engine "
                "always runs the full forward pass from tokens."
            )

    def run_with_cache(self, *args: Any, **kwargs: Any) -> Any:
        """Cache via driver captures; stop/start_at_layer and incl_bwd rejected."""
        self._reject_stop_at_layer(kwargs.get("stop_at_layer"))
        self._reject_start_at_layer(kwargs.get("start_at_layer"))
        if kwargs.get("incl_bwd"):
            # Captures come back as detached tensors from the remote engine, so there
            # is no local graph for backward() to walk.
            raise NotImplementedError(
                "RemoteBridge has no backward pass; run_with_cache(incl_bwd=True) is "
                "unsupported."
            )
        return super().run_with_cache(*args, **kwargs)

    def to_tokens(self, input: Any, prepend_bos: bool | None = None, truncate: bool = True) -> Any:
        """Tokenize a string with the same BOS handling as ``TransformerBridge``.

        Mirrors ``cfg.default_prepend_bos`` / ``tokenizer_prepends_bos`` so
        ``boot_inspect(m).run_with_cache("text")`` matches ``boot_transformers(m)``
        on the same string — a bare ``encode`` (no BOS) would silently diverge.
        """
        from transformer_lens import utilities as utils

        assert self.tokenizer is not None, "Tokenizer must be set."
        if prepend_bos is None:
            prepend_bos = getattr(self.cfg, "default_prepend_bos", True)
        tokenizer_prepends_bos = getattr(self.cfg, "tokenizer_prepends_bos", True)
        if prepend_bos and not tokenizer_prepends_bos:
            bos = self.tokenizer.bos_token
            encodes_atomically = (
                bos is not None
                and len(self.tokenizer(bos, add_special_tokens=False)["input_ids"]) == 1
            )
            if encodes_atomically:
                input = utils.get_input_with_manually_prepended_bos(bos, input)
            # else: the fallback BOS is not an atom in this vocab (e.g.
            # '<|endoftext|>' installed on BERT); prepending the string would
            # tokenize to subword garbage, so skip rather than pollute the input.
        if isinstance(input, str):
            input = [input]
        # A single sequence never needs padding; only pad when batching (which also
        # avoids requiring a pad_token on tokenizers that lack one, e.g. raw gpt2).
        tokens = self.tokenizer(
            input,
            return_tensors="pt",
            padding=len(input) > 1,
            truncation=truncate,
            max_length=self.cfg.n_ctx if truncate else None,
        )["input_ids"]
        if not prepend_bos and tokenizer_prepends_bos:
            tokens = utils.get_tokens_with_bos_removed(self.tokenizer, tokens)
        return tokens

    def __enter__(self) -> "RemoteBridge":
        """Use as a context manager so the engine is released on exit:
        ``with RemoteBridge.boot_vllm(...) as bridge: ...``."""
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        # Best-effort safety net for notebooks that drop the bridge without
        # close() — repeated boot_vllm would otherwise OOM. close() is idempotent.
        try:
            self.close()
        except Exception:
            pass
