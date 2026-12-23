"""vLLM Driver: forward dispatches via ``llm.generate``; captures via ``collective_rpc``."""
from __future__ import annotations

import gc
import logging
import threading
import warnings
from typing import Any, Mapping, Optional, Sequence, Union

import torch

from transformer_lens.model_bridge.driver_protocol import (
    ForwardResult,
    Intervention,
    TensorLike,
)
from transformer_lens.model_bridge.sources._driver_base import DriverBase

from .intervention_specs import validate_spec
from .worker_extension import _TL_TENSOR_KEY, decode_tensor, encode_tensor

# vLLM's distributed teardown operates on process-wide globals, so close() may only run
# it when no other VLLMDriver-owned engine is alive (notebook re-binding boots B before
# dropping A; A's __del__ must not destroy the process groups B is using).
_LIVE_DRIVERS = 0
_LIVE_DRIVERS_LOCK = threading.Lock()


class VLLMDriver(DriverBase):
    """Driver wrapping a vLLM ``LLM``; captures via ``collective_rpc``."""

    # vLLM owns the model in a worker — no torch module surface (parameters/state_dict/
    # grads). Named-weight reads ARE served: get_param() returns CPU clones via the
    # tl_get_param RPC (what logit reconstruction and direct-logit-attribution use).
    _supported_features = frozenset({"weight_access"})
    # Full-sequence logits reconstructed host-side (ln_final @ lm_head.weight.T); vLLM's
    # sampler only hands back the final position, so the driver rebuilds the rest.
    provides_sequence_logits = True

    # Post-weight final-norm capture that lm_head consumes — reconstruction reads it.
    _LN_FINAL = "ln_final.hook_normalized"

    def __init__(
        self,
        llm: Any,
        adapter: Any,
        tokenizer: Any,
        overlay: Any,
        hf_config: Any,
        max_num_batched_tokens: int,
        enable_batching: bool = False,
        enable_position_interventions: bool = False,
        tensor_parallel_size: int = 1,
        pipeline_parallel_size: int = 1,
    ) -> None:
        super().__init__(adapter.cfg, tokenizer)
        self._llm = llm
        self._max_num_batched_tokens = max_num_batched_tokens
        self._enable_batching = enable_batching
        # Rank layout: PP stages own disjoint layer (hence hook) subsets; the TP
        # ranks within a stage hold replicas of that stage's post-all-reduce hook
        # points. Reads merge across stages and take the first replica within one;
        # the first capture-bearing forward cross-checks the whole layout
        # (see _verify_rank_layout) and then trusts it.
        self._tp_size = tensor_parallel_size
        self._layout_verified = tensor_parallel_size == 1 and pipeline_parallel_size == 1
        # Position-scoped 'pos' interventions need (max_n, width) affine buffers,
        # allocated at boot only when this is set (see plugin.patched_load_model).
        self._enable_position_interventions = enable_position_interventions
        # Logprobs per forward = real vocab (boot's max_logprobs). d_vocab can be
        # padded larger, which vLLM would reject; the logits tensor stays d_vocab.
        self._n_logprobs = int(getattr(hf_config, "vocab_size", self.bridge_config.d_vocab))
        # Unembedding cache: (weight_fp32, bias_fp32|None, scale, soft_cap) once the probe
        # runs — a per-forward re-fetch clones a d_vocab×d_model tensor to CPU every call.
        self._unembed: tuple[torch.Tensor, torch.Tensor | None, float, float | None] | None = None
        self._unembed_probed = False
        # fp32 guarded final-norm weight and its reciprocal; None after a failed probe.
        self._lnf_denom: torch.Tensor | None = None
        self._lnf_inv_denom: torch.Tensor | None = None
        # fp32 final-norm bias (LayerNorm); None for RMSNorm, which has none.
        self._lnf_bias: torch.Tensor | None = None
        self._lnf_probed = False

        capture_specs = overlay.capture_specs(hf_config)
        self._hook_widths = {name: width for name, (_path, width) in capture_specs.items()}
        self._capture_paths = {name: path for name, (path, _width) in capture_specs.items()}
        self._unembed_paths = tuple(overlay.unembed_paths())
        self.supported_hook_points = frozenset(capture_specs.keys())

        global _LIVE_DRIVERS
        with _LIVE_DRIVERS_LOCK:
            _LIVE_DRIVERS += 1

        n_layers = getattr(hf_config, "num_hidden_layers", 0)
        if not isinstance(n_layers, int) or n_layers <= 0:
            # A raw "{i}" template would land unexpanded in non_fireable_hook_points —
            # a broken config should fail at boot, not surface as a garbled hook name.
            raise ValueError(
                f"VLLMDriver: hf_config.num_hidden_layers={n_layers!r} — expected a "
                "positive int; the config is missing or malformed."
            )
        nonfiring: list[str] = []
        for tmpl in overlay.nonfiring_hooks():
            if "{i}" in tmpl:
                nonfiring.extend(tmpl.replace("{i}", str(i)) for i in range(n_layers))
            else:
                nonfiring.append(tmpl)
        self.non_fireable_hook_points = frozenset(nonfiring)

    def forward(
        self,
        # Wider than the protocol's TensorLike: the batched path documents plain
        # (ragged) list[int] / list[list[int]] prompts, which have no shape/dtype.
        input_ids: Optional[Union[TensorLike, Sequence[Any]]] = None,
        *,
        capture: tuple[str, ...] = (),
        intervene: Mapping[str, Intervention] | None = None,
        max_new_tokens: int = 1,
        return_logits: bool = True,
        **kwargs: Any,
    ) -> ForwardResult:
        if input_ids is None:
            raise ValueError("VLLMDriver requires input_ids")
        max_new_tokens = int(max_new_tokens)
        if max_new_tokens < 1:
            raise ValueError(f"`max_new_tokens` must be greater than 0, but is {max_new_tokens}.")
        intervene_specs = self._validate_interventions(intervene or {})
        if max_new_tokens > 1:
            return self._generate(
                input_ids, intervene_specs, max_new_tokens, capture, return_logits, kwargs
            )
        # vLLM treats pad IDs as content, so send only the mask's real-token span.
        attention_mask = kwargs.pop("attention_mask", None)

        # capture is authoritative — the bridge sends exactly the hooked names, so ()
        # means "capture nothing" and a plain forward(tokens) skips the GPU→CPU copy
        # entirely. (The worker's None-means-all convention is never triggered from here;
        # an empty tuple used to collapse to None and silently copy every buffer.)
        names = list(capture)

        if self._enable_batching:
            return self._forward_batched(
                input_ids, intervene_specs, return_logits, names, attention_mask, kwargs
            )

        ids_list = self._normalize_input_ids(input_ids)
        original_length = len(ids_list)
        start = 0
        if attention_mask is not None:
            mask = torch.as_tensor(attention_mask)
            if mask.ndim == 2 and mask.shape[0] == 1:
                mask = mask[0]
            ids_list, start = self._trim_masked_prompt(ids_list, mask)
            intervene_specs = self._remap_intervention_positions(
                intervene_specs, start, len(ids_list)
            )
        if len(ids_list) > self._max_num_batched_tokens:
            # Worker buffers silently clamp on overflow — fail loud here instead.
            raise ValueError(
                f"Prompt length {len(ids_list)} exceeds max_num_batched_tokens="
                f"{self._max_num_batched_tokens}; raise the boot_vllm kwarg or "
                "shorten the prompt."
            )
        # 'pos'-scoped edits target affine-buffer rows, but the compiled hook only reads
        # rows [0, len(ids_list)); a pos past the prompt length would be a silent no-op.
        self._reject_pos_beyond_seq(intervene_specs, len(ids_list))

        from vllm.inputs import TokensPrompt

        # Push intervention state (possibly empty) before generate — this also
        # resets stale interventions from prior forwards.
        self._llm.collective_rpc(
            "tl_set_interventions", args=self._intervention_args(intervene_specs)
        )
        # Open per-hook capture gates; first-write-wins means a fresh prefill writes and
        # subsequent forwards self-copy. Without this, repeated bridge.forward calls would
        # see the gate closed from the prior call and read stale buffers.
        self._llm.collective_rpc("tl_reset_capture_flags")
        outputs = self._llm.generate(
            prompts=[TokensPrompt(prompt_token_ids=ids_list)],
            sampling_params=self._sampling_params(1, self._sampler_logprobs(return_logits), kwargs),
        )

        n_tokens = len(ids_list)
        read_names = self._read_names(names, return_logits)
        # collective_rpc returns one result per worker; each returns only the hooks
        # it owns (PP shards) with TP replicas within a stage — merge across ranks.
        # Nothing to read (no captures, logits off) → skip the crossing altogether.
        if read_names:
            per_rank_raw = self._llm.collective_rpc(
                "tl_read_captures", args=([n_tokens], read_names)
            )
            if not self._layout_verified:
                self._verify_rank_layout([self._rpc_captures(caps) for caps in per_rank_raw])
                self._layout_verified = True
            # Merge on the wire dicts, decode only the survivors — decoding every TP
            # replica just to discard all but the first is wasted CPU per forward.
            worker_captures = self._rpc_captures(
                self._merge_rank_captures(per_rank_raw, read_names)
            )
        else:
            worker_captures = {}

        logits: torch.Tensor | None = None
        if return_logits:
            recon = self._reconstruct_logits(worker_captures.get(self._LN_FINAL))
            # Fall back to final-position log-probs if the unembedding isn't fetchable.
            logits = (
                recon.unsqueeze(0)
                if recon is not None
                else self._synthesize_logits(outputs[0], n_tokens, self.bridge_config.d_vocab)
            )

        captured = self._expose_captured(
            {name: t.unsqueeze(0) for name, t in worker_captures.items()}, names
        )
        if attention_mask is not None:
            if logits is not None:
                logits = self._restore_masked_positions(
                    logits, [start], [original_length], [n_tokens], float("-inf")
                )
            captured = {
                name: self._restore_masked_positions(t, [start], [original_length], [n_tokens], 0.0)
                for name, t in captured.items()
            }
        return ForwardResult(
            logits=logits,
            captured=captured,
            new_tokens=self._new_tokens(outputs),
            raw_output=outputs[0],
        )

    def _generate(
        self,
        input_ids: Union[TensorLike, Sequence[Any]],
        intervene_specs: dict,
        max_new_tokens: int,
        capture: tuple[str, ...],
        return_logits: bool,
        options: Mapping[str, Any],
    ) -> ForwardResult:
        """Generate in one ``llm.generate``; whole-sequence specs act on every decode step."""
        if capture or return_logits:
            # Decode steps leave the capture buffers holding the prompt (first write wins).
            raise NotImplementedError(
                "VLLMDriver with max_new_tokens > 1 returns new_tokens only: pass capture=() "
                "and return_logits=False, then capture a forward over the generated sequence."
            )
        if any(spec.get("pos") is not None for spec in intervene_specs.values()):
            # A decode forward holds only the new token, so per-position buffers would
            # apply row 0's edit to every generated token.
            raise NotImplementedError(
                "Per-position 'pos' interventions address prompt rows and are not supported "
                "with max_new_tokens > 1; drop 'pos' for an edit at every step."
            )
        ids_list = self._normalize_input_ids(input_ids)
        attention_mask = options.get("attention_mask")
        if attention_mask is not None:
            mask = torch.as_tensor(attention_mask)
            if mask.ndim == 2 and mask.shape[0] == 1:
                mask = mask[0]
            ids_list, _start = self._trim_masked_prompt(ids_list, mask)

        from vllm.inputs import TokensPrompt

        args = self._intervention_args(intervene_specs)
        if self._enable_batching:
            self._llm.collective_rpc("tl_reset_accumulators")
            self._llm.collective_rpc("tl_set_batched_interventions", args=args)
        else:
            self._llm.collective_rpc("tl_set_interventions", args=args)
        outputs = self._llm.generate(
            prompts=[TokensPrompt(prompt_token_ids=ids_list)],
            sampling_params=self._sampling_params(max_new_tokens, None, options),
        )
        if self._enable_batching:
            # The eager hook copies every step's rows to CPU; nothing reads them here.
            self._llm.collective_rpc("tl_reset_accumulators")
        return ForwardResult(new_tokens=self._new_tokens(outputs), raw_output=outputs[0])

    @staticmethod
    def _sampling_params(max_tokens: int, logprobs: int | None, options: Mapping[str, Any]) -> Any:
        """Greedy unless ``options['do_sample']``; ``stop_token_ids`` replaces vLLM's EOS set."""
        from vllm import SamplingParams

        do_sample = bool(options.get("do_sample", False))
        stop = options.get("stop_token_ids")
        return SamplingParams(
            max_tokens=max_tokens,
            temperature=float(options.get("temperature", 1.0)) if do_sample else 0.0,
            top_k=int(options.get("top_k") or 0) if do_sample else 0,
            top_p=float(options.get("top_p") or 1.0) if do_sample else 1.0,
            logprobs=logprobs,
            # A caller's stop set is complete; vLLM would add the generation config's EOS ids.
            ignore_eos="stop_token_ids" in options,
            stop_token_ids=list(stop) if stop else None,
        )

    @staticmethod
    def _new_tokens(outputs: list) -> torch.Tensor:
        """``(batch, n)`` token ids the sampler produced, one row per request."""
        return torch.tensor([list(o.outputs[0].token_ids) for o in outputs], dtype=torch.long)

    def _sampler_logprobs(self, return_logits: bool) -> int | None:
        # Sampler logprobs are the reconstruction fallback only; skipping them avoids
        # marshaling a d_vocab-entry Logprob dict host-side per request.
        return self._n_logprobs if return_logits and self._unembed is None else None

    def _read_names(self, names: list[str], return_logits: bool) -> list[str]:
        # Reconstruction needs ln_final even when uncaptured; skip once probed-unavailable.
        recon_possible = self._unembed is not None or not self._unembed_probed
        if return_logits and recon_possible and self._LN_FINAL not in names:
            return names + [self._LN_FINAL]
        return names

    def _expose_captured(
        self, captured: Mapping[str, torch.Tensor], names: list[str]
    ) -> dict[str, torch.Tensor]:
        """Filter to the caller's requested hooks (dropping any forced ln_final) and
        convert the exposed ln_final to the pre-weight convention its name promises —
        reconstruction consumed the raw post-weight value already."""
        out = {name: t for name, t in captured.items() if name in names}
        if self._LN_FINAL in out:
            out[self._LN_FINAL] = self._unfold_ln_final(out[self._LN_FINAL])
        return out

    def _forward_batched(
        self,
        input_ids: Union[TensorLike, Sequence[Any]],
        intervene_specs: dict,
        return_logits: bool,
        names: list[str],
        attention_mask: Any = None,
        options: Mapping[str, Any] | None = None,
    ) -> ForwardResult:
        """Eager batched path: per-request capture, right-padded to (B, S, W).

        No per-prompt length gate — chunked prefill accumulates long prompts
        across forwards. Interventions are global across the batch. ``names`` is
        authoritative: exactly the hooks to return (empty = none).
        """
        prompts_ids = self._normalize_input_ids_batched(input_ids)
        original_lengths = [len(ids) for ids in prompts_ids]
        starts = [0] * len(prompts_ids)
        if attention_mask is not None:
            mask = torch.as_tensor(attention_mask)
            if mask.dim() == 1:
                mask = mask.unsqueeze(0)
            if mask.dim() != 2:
                raise ValueError("attention_mask must have shape [batch, seq].")
            if mask.shape[0] != len(prompts_ids):
                raise ValueError(
                    f"attention_mask batch dim {mask.shape[0]} != number of prompts "
                    f"{len(prompts_ids)}."
                )
            trimmed = [self._trim_masked_prompt(ids, row) for ids, row in zip(prompts_ids, mask)]
            prompts_ids = [ids for ids, _start in trimmed]
            starts = [start for _ids, start in trimmed]
        prompt_lens = [len(ids) for ids in prompts_ids]

        from vllm.inputs import TokensPrompt

        # Reset accumulators so prior-forward chunks don't leak into the cat.
        self._llm.collective_rpc("tl_reset_accumulators")
        self._llm.collective_rpc(
            "tl_set_batched_interventions", args=self._intervention_args(intervene_specs)
        )

        d_vocab = self.bridge_config.d_vocab
        outputs = self._llm.generate(
            prompts=[TokensPrompt(prompt_token_ids=ids) for ids in prompts_ids],
            sampling_params=self._sampling_params(
                1, self._sampler_logprobs(return_logits), options or {}
            ),
        )

        read_names = self._read_names(names, return_logits)
        # Keyed by req_id (no guaranteed order) — _assemble_padded joins to slot
        # k via outputs[k].request_id, not by position. Empty read → skip both the
        # crossing AND the join (_assemble_padded requires one worker key per request,
        # so it can't run on an empty dict — mirror the single path's empty captured).
        if read_names:
            worker_captures = self._llm.collective_rpc(
                "tl_read_batched_captures", args=(read_names,)
            )[0]
            # Batched runs single-rank today, but coerce anyway — multiproc RPC
            # serializes tensors to lists (see _rpc_tensor).
            worker_captures = {
                req_id: self._rpc_captures(caps) for req_id, caps in worker_captures.items()
            }
            captured = self._assemble_padded(outputs, worker_captures, prompt_lens)
        else:
            captured = {}

        logits: torch.Tensor | None = None
        if return_logits:
            recon = self._reconstruct_logits(
                captured.get(self._LN_FINAL)
            )  # (batch, max_seq, d_vocab)
            if recon is not None:
                # Pad rows reconstruct from zero-filled ln_final into finite garbage
                # (0 @ W = plausible uniform logits) — mask them to the -inf convention
                # the fallback and per-row consumers rely on.
                for k, n in enumerate(prompt_lens):
                    recon[k, n:] = float("-inf")
            logits = (
                recon
                if recon is not None
                else self._synthesize_logits_batched(outputs, prompt_lens, d_vocab)
            )
        captured = self._expose_captured(captured, names)
        if attention_mask is not None:
            if logits is not None:
                logits = self._restore_masked_positions(
                    logits, starts, original_lengths, prompt_lens, float("-inf")
                )
            captured = {
                name: self._restore_masked_positions(t, starts, original_lengths, prompt_lens, 0.0)
                for name, t in captured.items()
            }

        return ForwardResult(
            logits=logits,
            captured=captured,
            new_tokens=self._new_tokens(outputs),
            raw_output=outputs,
        )

    @staticmethod
    def _assemble_padded(
        outputs: list,
        worker_captures: Mapping[str, Mapping[str, torch.Tensor]],
        prompt_lens: list[int],
    ) -> dict[str, torch.Tensor]:
        """Stack per-request captures into right-padded ``(batch, max_seq, width)``.

        Pad is a cache-assembly artifact only: vLLM computes each request
        independently, so real-token activations don't depend on the padding.
        """
        batch = len(outputs)
        max_seq = max(prompt_lens) if prompt_lens else 0
        # Worker keys are engine-internal req_ids ("10-83c3532c"); RequestOutput
        # carries only the public id ("10"). Join exact-or-prefix; the "-" keeps
        # "1" from matching "10-...".
        worker_keys = list(worker_captures.keys())

        def _captures_for(public_rid: str) -> Mapping[str, torch.Tensor]:
            if public_rid in worker_captures:
                return worker_captures[public_rid]
            matches = [k for k in worker_keys if k.startswith(f"{public_rid}-")]
            # Raise, never silently zero-fill the row: a missing or ambiguous join
            # is indistinguishable from a genuine zero activation, which is silent
            # data loss on the collection path.
            if len(matches) != 1:
                raise RuntimeError(
                    f"Cannot join request {public_rid!r} to worker captures: found "
                    f"{len(matches)} key(s) in {worker_keys}. Expected exactly one "
                    f"(exact or '{public_rid}-<hash>')."
                )
            return worker_captures[matches[0]]

        per_slot = [_captures_for(o.request_id) for o in outputs]

        hook_names: set[str] = set()
        for caps in per_slot:
            hook_names |= set(caps.keys())

        assembled: dict[str, torch.Tensor] = {}
        for name in hook_names:
            sample = next(caps[name] for caps in per_slot if name in caps)
            buf = torch.zeros(batch, max_seq, sample.shape[-1], dtype=sample.dtype)
            for k, caps in enumerate(per_slot):
                t = caps.get(name)
                if t is not None:
                    buf[k, : t.shape[0]] = t
            assembled[name] = buf
        return assembled

    @staticmethod
    def _synthesize_logits_batched(
        outputs: list, prompt_lens: list[int], d_vocab: int
    ) -> torch.Tensor:
        """Build ``(batch, max_seq, d_vocab)`` logits; next-token dist at each row's
        ``prompt_lens[k] - 1``, never ``-1`` (a pad position for shorter prompts)."""
        batch = len(outputs)
        max_seq = max(prompt_lens) if prompt_lens else 0
        logits = torch.full((batch, max_seq, d_vocab), float("-inf"), dtype=torch.float16)
        for k, request_output in enumerate(outputs):
            gen = request_output.outputs[0] if request_output.outputs else None
            if gen is None:
                continue
            pos = prompt_lens[k] - 1
            if gen.logprobs:
                for token_id, lp_obj in gen.logprobs[0].items():
                    logits[k, pos, int(token_id)] = float(lp_obj.logprob)
            elif gen.token_ids:
                logits[k, pos, int(gen.token_ids[0])] = 0.0
        return logits

    def get_param(self, dotted_name: str) -> torch.Tensor | None:
        """Fetch a named model tensor (e.g. ``model.norm.weight``) for conversions
        the bridge can't otherwise do (ln_final post→pre-weight; see the overlay).
        Gathered across ranks: replicated params return one copy, vocab-sharded
        weights concatenate, stage-local params (PP) come from whichever rank owns
        them. None if closed or the path resolves nowhere."""
        return self._gather_param(dotted_name)

    @staticmethod
    def _rpc_tensor(value: Any) -> torch.Tensor:
        """Decode a non-None collective_rpc payload back to a tensor.

        Worker methods return the explicit wire format (see
        ``worker_extension.encode_tensor``) because vLLM's multiproc RPC can't
        round-trip raw tensors. Raw tensors still pass through for mocks and any
        legacy in-process payloads; anything else is best-effort coerced."""
        if isinstance(value, torch.Tensor):
            return value
        if isinstance(value, Mapping) and value.get(_TL_TENSOR_KEY):
            return decode_tensor(dict(value))
        return torch.as_tensor(value)

    @classmethod
    def _rpc_captures(cls, captures: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        return {name: cls._rpc_tensor(value) for name, value in captures.items()}

    def _gather_param(self, dotted_name: str, dim: int = 0) -> torch.Tensor | None:
        """Fetch a param across all TP ranks: replicated → rank 0; sharded → concat.

        Vocab-parallel weights (``lm_head.weight``, ``embed_tokens.weight``) hold
        contiguous per-rank slices in rank order, which is also collective_rpc's
        result order — concatenation along ``dim`` reassembles the full tensor
        (vocab padding lands in the tail rows, sliced off by reconstruction).
        """
        if self._llm is None:
            return None
        shards = [
            self._rpc_tensor(s)
            for s in self._llm.collective_rpc("tl_get_param", args=(dotted_name,))
            if s is not None
        ]
        if not shards:
            return None
        if len(shards) == 1:
            return shards[0]
        if all(s.shape == shards[0].shape and torch.equal(s, shards[0]) for s in shards[1:]):
            return shards[0]  # replicated (norm weights, biases on some archs)
        return torch.cat(shards, dim=dim)

    def _merge_rank_captures(self, per_rank_captures: list, requested: list[str]) -> dict[str, Any]:
        """Merge per-rank capture dicts into one (values stay opaque — callers decode):
        PP stages own disjoint hook subsets; TP replicas within a stage agree (verified
        once by _verify_rank_layout), so the first copy wins. A requested, supported
        hook served by NO rank fails loud — zero-filling would be silent data loss
        (same policy as the batched join)."""
        merged: dict[str, Any] = {}
        for captures in per_rank_captures:
            for name, tensor in captures.items():
                if name not in merged:
                    merged[name] = tensor
        missing = [
            name for name in requested if name not in merged and name in self.supported_hook_points
        ]
        if missing:
            raise RuntimeError(
                f"Capture(s) {missing} returned by no rank — a hook fired nowhere "
                "despite passing the boot-time coverage check. Report this."
            )
        return merged

    def _verify_rank_layout(self, per_rank_captures: list) -> None:
        """One-time cross-rank check of the capture layout under TP/PP.

        Invariant: each hook lives on exactly one PP stage and is replicated across
        that stage's ``tp_size`` ranks (every overlay hook point is post-all-reduce).
        A wrong copy count means installation drift; divergent replicas mean a hook
        point moved pre-all-reduce — either way rank-merged reads would be silently
        wrong, so fail loud on the first capture-bearing forward. Ranks serving the
        same hook set are TP replicas of one stage and must report identical fire
        counters; counters are NOT comparable across stages — per-rank installed
        counts overcount modules that exist but never run (tied-embedding aliases,
        archs that instantiate norm on every rank).
        """
        all_names: set[str] = set()
        for captures in per_rank_captures:
            all_names |= set(captures.keys())
        for name in sorted(all_names):
            copies = [
                (rank, caps[name]) for rank, caps in enumerate(per_rank_captures) if name in caps
            ]
            if len(copies) != self._tp_size:
                raise RuntimeError(
                    f"Rank-layout check failed for {name!r}: found on {len(copies)} rank(s) "
                    f"but expected exactly tp_size={self._tp_size} (one PP stage × its TP "
                    "replicas). Per-rank installation drifted — report this."
                )
            rank0, t0 = copies[0]
            for rank, t_r in copies[1:]:
                if t0.shape != t_r.shape or not torch.allclose(
                    t0.float(), t_r.float(), atol=1e-5, rtol=1e-5
                ):
                    diff = (
                        (t0.float() - t_r.float()).abs().max().item()
                        if t0.shape == t_r.shape
                        else float("inf")
                    )
                    raise RuntimeError(
                        f"TP replication check failed for {name!r}: rank {rank0} vs rank "
                        f"{rank} max abs diff {diff:.3e}. This hook point is no longer "
                        "replicated across ranks (vLLM may have moved it pre-all-reduce) — "
                        "merged capture reads would be silently wrong. Report this."
                    )
        counters = [int(c) for c in self._llm.collective_rpc("tl_read_counter")]
        stages: dict = {}
        for rank, captures in enumerate(per_rank_captures):
            stages.setdefault(frozenset(captures.keys()), []).append(rank)
        for ranks in stages.values():
            group = [counters[r] for r in ranks]
            if len(set(group)) > 1:
                raise RuntimeError(
                    f"Fire-counter mismatch within a TP replica group: ranks {ranks} "
                    f"serve the same hooks but fired {group} times. Replicated forwards "
                    "diverged — merged capture reads would be silently wrong. Report this."
                )

    def probe_logit_reconstruction(self) -> bool:
        """One-time unembedding fetch + cache; downgrades ``provides_sequence_logits``
        honestly when no unembedding or logits processor is reachable (the fallback
        path is final-position log-probs, which cannot back a loss). Idempotent — later
        calls return the cached availability."""
        if self._unembed_probed:
            return self._unembed is not None
        # Gathered reads: under TP the unembedding is vocab-sharded per rank.
        weight = None
        for path in self._unembed_paths:
            weight = self._gather_param(f"{path}.weight")
            if weight is not None:
                break
        if weight is None:
            self._unembed_probed = True
            self.provides_sequence_logits = False
            return False
        # Config fields alone miss architecture composition and runtime overrides.
        processors = [
            p for p in self._llm.collective_rpc("tl_get_logits_processor") if p is not None
        ]
        if not processors:
            self._unembed_probed = True
            self.provides_sequence_logits = False
            warnings.warn(
                "vLLM logits processor is unavailable; disabling full-sequence logit reconstruction.",
                UserWarning,
                stacklevel=2,
            )
            return False
        if any(p != processors[0] for p in processors[1:]):
            raise RuntimeError("vLLM logits processor metadata disagrees across ranks.")
        scale, cap = processors[0]["scale"], processors[0]["soft_cap"]
        bias = self._gather_param(f"{self._unembed_paths[0]}.bias")
        d_vocab = int(self.bridge_config.d_vocab)
        # Slice vLLM's vocab-pad rows at cache time; fp32 residency (~2× checkpoint
        # dtype on CPU) trades memory for skipping a full-matrix upcast per forward.
        self._unembed = (
            weight.to(torch.float32)[:d_vocab],
            bias.to(torch.float32)[:d_vocab] if bias is not None else None,
            scale,
            cap,
        )
        self.provides_sequence_logits = True
        self._unembed_probed = True
        return True

    def _reconstruct_logits(self, ln_final: Any) -> torch.Tensor | None:
        """Rebuild real logits from the captured post-weight ln_final:
        ``ln_final @ lm_head.weight.T`` (+ bias), then the engine's softcap and scale.

        vLLM's ``ln_final.hook_normalized`` is the POST-weight RMSNorm value lm_head
        consumes (verified empirically: it equals HF's pre-weight value times the norm
        weight), so no un-fold is needed here — the raw worker value feeds this directly.
        Accepts any ``(..., d_model)`` tensor and returns ``(..., d_vocab)`` on CPU.
        ``None`` if ln_final wasn't captured or no unembedding weight is fetchable —
        the caller then falls back to the sampler's log-probs.
        """
        if ln_final is None or not self.probe_logit_reconstruction():
            return None
        assert self._unembed is not None  # probe returned True
        weight32, bias32, scale, cap = self._unembed
        lf = ln_final.to(device=weight32.device, dtype=torch.float32)
        logits = lf @ weight32.T
        if bias32 is not None:
            logits = logits + bias32.to(device=logits.device)
        d_vocab = int(self.bridge_config.d_vocab)
        if logits.shape[-1] > d_vocab:
            # vLLM pads vocab embeddings to a multiple of 64; its own sampler slices to
            # org_vocab_size before sampling — mirror that, or pad columns (zero-filled
            # at load) become phantom argmax candidates and bias softmax denominators.
            logits = logits[..., :d_vocab]
        if cap is not None:
            logits = cap * torch.tanh(logits / cap)
        if scale != 1.0:
            logits = logits * scale
        if logits.shape[-1] < d_vocab:  # pad the padded-vocab tail (never predicted)
            pad = logits.new_full((*logits.shape[:-1], d_vocab - logits.shape[-1]), float("-inf"))
            logits = torch.cat([logits, pad], dim=-1)
        return logits.cpu()

    def _intervention_args(self, specs: dict) -> tuple:
        """Arguments of the worker's intervention RPCs: ``specs``, plus the final norm's weight
        and bias when an ``ln_final`` edit has to act on the pre-weight value the hook serves."""
        if self._LN_FINAL not in specs or not self._probe_ln_final():
            return (specs,)
        assert self._lnf_denom is not None  # probe returned True
        affine = {
            "weight": encode_tensor(self._lnf_denom),
            "bias": None if self._lnf_bias is None else encode_tensor(self._lnf_bias),
        }
        return (specs, {self._LN_FINAL: affine})

    def _probe_ln_final(self) -> bool:
        """Fetch the final norm's weight and bias once (Gemma folds ``1 + weight``). Warns and
        returns False when the weight is unreachable: ``ln_final`` then stays post-weight, for
        captures and edits alike — loud beats silent cross-backend mismatch."""
        if not self._lnf_probed:
            self._lnf_probed = True
            # The overlay's capture spec owns the module path; derive the weight from
            # it. Gathered read: under PP the final norm lives only on the last stage,
            # so a rank-0 get_param would miss it.
            path = self._capture_paths.get(self._LN_FINAL, "model.norm")
            weight = self._gather_param(f"{path}.weight")
            if weight is None:
                warnings.warn(
                    "ln_final.hook_normalized: norm weight unreachable — captured values "
                    "and edits stay POST-weight and will not match boot_transformers.",
                    UserWarning,
                    stacklevel=4,
                )
            else:
                w = weight.detach().to(torch.float32)
                denom = (1.0 + w) if "gemma" in self.architecture.lower() else w
                # Near-zero weight entries would blow up the division; identity beats inf.
                denom = torch.where(denom.abs() < 1e-6, torch.ones_like(denom), denom)
                self._lnf_denom = denom
                self._lnf_inv_denom = denom.reciprocal()
                # LayerNorm (GPT-2, GPT-NeoX) adds a bias after the weight.
                bias = self._gather_param(f"{path}.bias")
                if bias is not None:
                    self._lnf_bias = bias.detach().to(torch.float32)
        return self._lnf_denom is not None

    def _unfold_ln_final(self, t: torch.Tensor) -> torch.Tensor:
        """Convert vLLM's post-weight final-norm capture to the pre-weight value the
        canonical hook name promises: minus a LayerNorm's bias, then ÷ weight."""
        if not self._probe_ln_final():
            return t
        assert self._lnf_inv_denom is not None  # probe returned True
        t32 = t.to(torch.float32)
        if self._lnf_bias is not None:
            t32 = t32 - self._lnf_bias.to(device=t.device)
        return (t32 * self._lnf_inv_denom.to(device=t.device)).to(t.dtype)

    def close(self) -> None:
        if self._llm is None:  # already closed — keep the refcount single-shot
            return
        # Detach hooks before dropping the LLM so they don't stay registered on
        # worker modules for the life of the process (long-running notebooks).
        log = logging.getLogger("transformer_lens.vllm")
        try:
            self._llm.collective_rpc("tl_remove_hooks")
        except Exception as e:
            # Best-effort: engine may already be torn down or the RPC surface
            # gone. Log so hook-leak debugging has a thread to pull.
            log.debug("tl_remove_hooks failed during close(): %s", e)
        self._llm = None
        self._unembed = None
        self._lnf_denom = None
        self._lnf_inv_denom = None
        self._lnf_bias = None

        global _LIVE_DRIVERS
        with _LIVE_DRIVERS_LOCK:
            _LIVE_DRIVERS -= 1
            last_driver = _LIVE_DRIVERS <= 0
        # vLLM 0.20.2 has no LLM.shutdown(); the distributed teardown below hits
        # process-global state, so it runs only for the last live driver (see
        # _LIVE_DRIVERS). Both calls are best-effort no-ops otherwise.
        if last_driver:
            try:
                from vllm.distributed.parallel_state import (
                    destroy_distributed_environment,
                    destroy_model_parallel,
                )

                destroy_model_parallel()
                destroy_distributed_environment()
            except Exception as e:
                log.debug("vLLM distributed teardown failed during close(): %s", e)
        # Free the caching allocator's blocks here so the caller doesn't have to.
        gc.collect()
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            log.debug("torch.cuda.empty_cache failed during close(): %s", e)

    @staticmethod
    def _synthesize_logits(request_output: Any, n_tokens: int, d_vocab: int) -> torch.Tensor:
        """Build a (1, n_tokens, d_vocab) logits-like tensor from vLLM's sampler output.

        Values are **log-probs**, not raw logits (vLLM returns log_softmax): fine
        for argmax/next-token, wrong for absolute scale (temperature, logit-lens).
        lm_head is bypassed so only position -1 is filled (next-token); earlier
        positions stay -inf — populating them needs prompt_logprobs per call.
        """
        logits = torch.full((1, n_tokens, d_vocab), float("-inf"), dtype=torch.float16)
        gen = request_output.outputs[0] if request_output.outputs else None
        if gen is None:
            return logits
        # Prefer real logprobs; fall back to the generated token id (one-hot-ish)
        # if logprobs weren't requested (e.g. return_logits=False elsewhere).
        if gen.logprobs:
            for token_id, lp_obj in gen.logprobs[0].items():
                logits[0, -1, int(token_id)] = float(lp_obj.logprob)
        elif gen.token_ids:
            logits[0, -1, int(gen.token_ids[0])] = 0.0
        return logits

    def _validate_interventions(self, intervene: Mapping[str, Any]) -> dict:
        """Shared spec validation plus driver-side gating (hook membership, pos support)."""
        out: dict = {}
        for hook_name, spec in intervene.items():
            validated = validate_spec(hook_name, spec, width=self._hook_widths.get(hook_name))
            if hook_name not in self.supported_hook_points:
                raise ValueError(
                    f"Cannot intervene on {hook_name!r}: not in supported_hook_points."
                )
            if validated.get("pos") is not None:
                if self._enable_batching:
                    # The batched/eager path applies ops to the raw tensor, not the
                    # (max_n, width) affine buffers, so it has no position surface.
                    raise NotImplementedError(
                        f"Intervention {hook_name!r}: per-position 'pos' is not supported on the "
                        "batched/eager path. Boot the compiled path (enable_batching=False) with "
                        "enable_position_interventions=True."
                    )
                if not self._enable_position_interventions:
                    # Default affine buffers are (width,) and broadcast across every position;
                    # honoring 'pos' needs the (max_n, width) buffers allocated at boot.
                    raise NotImplementedError(
                        f"Intervention {hook_name!r}: per-position 'pos' requires "
                        "boot_vllm(enable_position_interventions=True) (its default affine "
                        "buffers broadcast across all positions). Use the Inspect/HF backend for "
                        "position-scoped patching, or drop 'pos' for a whole-sequence edit."
                    )
            out[hook_name] = validated
        return out

    @staticmethod
    def _reject_pos_beyond_seq(specs: Mapping[str, Any], seq_len: int) -> None:
        """Fail loud if a spec's 'pos' targets a row past the actual prompt length.

        The compiled hook applies the affine over rows ``[0, seq_len)`` only, so a ``pos``
        in ``[seq_len, max_num_batched_tokens)`` clears the driver's non-negativity check
        and the worker's buffer-capacity check yet is never read — a silent no-op. Bound it
        against the real sequence length (known once ``ids_list`` exists) and raise instead.
        """
        for hook_name, spec in specs.items():
            pos = spec.get("pos")
            if pos is None:
                continue
            idx = [pos] if isinstance(pos, int) else list(pos)
            bad = [p for p in idx if p >= seq_len]
            if bad:
                raise ValueError(
                    f"Intervention {hook_name!r}: 'pos' {bad} is beyond the prompt length "
                    f"{seq_len} (positions are 0-indexed); the edit would be silently ignored."
                )

    @staticmethod
    def _remap_intervention_positions(specs: dict, start: int, seq_len: int) -> dict:
        """Translate caller positions to the trimmed prompt without changing its specs."""
        remapped = {}
        for hook_name, spec in specs.items():
            pos = spec.get("pos")
            if pos is None:
                remapped[hook_name] = spec
                continue
            positions = [pos] if isinstance(pos, int) else list(pos)
            outside = [p for p in positions if p < start or p >= start + seq_len]
            if outside:
                raise ValueError(
                    f"Intervention {hook_name!r}: 'pos' {outside} is outside the unmasked "
                    f"prompt positions [{start}, {start + seq_len})."
                )
            remapped[hook_name] = {
                **spec,
                "pos": pos - start if isinstance(pos, int) else [p - start for p in positions],
            }
        return remapped

    @staticmethod
    def _normalize_input_ids(input_ids: Any) -> list:
        """Coerce input_ids to a flat list[int] for ``TokensPrompt``; batch_size=1 only."""
        if isinstance(input_ids, torch.Tensor):
            ids_list = input_ids.tolist()
        else:
            ids_list = list(input_ids)
        if ids_list and isinstance(ids_list[0], list):
            if len(ids_list) != 1:
                raise NotImplementedError("VLLMDriver supports batch_size=1 only.")
            ids_list = ids_list[0]
        return ids_list

    @staticmethod
    def _trim_masked_prompt(ids: list[int], mask: torch.Tensor) -> tuple[list[int], int]:
        """Remove contiguous padding and retain the caller's starting position."""
        if mask.ndim != 1 or mask.numel() != len(ids):
            raise ValueError(
                f"attention_mask must have one value per input token; got shape "
                f"{tuple(mask.shape)} for {len(ids)} tokens."
            )
        values = mask.tolist()
        if any(value not in (0, 1) for value in values):
            raise ValueError("attention_mask values must be 0 or 1.")
        positions = [index for index, value in enumerate(values) if value == 1]
        if not positions:
            raise ValueError("attention_mask must retain at least one prompt token.")
        first, last = positions[0], positions[-1]
        if last - first + 1 != len(positions):
            raise ValueError("attention_mask cannot have gaps between prompt tokens.")
        return ids[first : last + 1], first

    @staticmethod
    def _restore_masked_positions(
        values: torch.Tensor,
        starts: list[int],
        original_lengths: list[int],
        prompt_lens: list[int],
        pad_value: float,
    ) -> torch.Tensor:
        """Place vLLM's trimmed rows back into the caller's sequence coordinates."""
        restored = values.new_full(
            (len(starts), max(original_lengths), *values.shape[2:]), pad_value
        )
        for row, (start, n_tokens) in enumerate(zip(starts, prompt_lens)):
            restored[row, start : start + n_tokens] = values[row, :n_tokens]
        return restored

    @staticmethod
    def _normalize_input_ids_batched(input_ids: Any) -> list[list[int]]:
        """Coerce to ``list[list[int]]`` (one per prompt); accepts 1-D/2-D tensor,
        flat list (single prompt), or ragged list-of-lists."""
        if isinstance(input_ids, torch.Tensor):
            if input_ids.dim() == 1:
                return [input_ids.tolist()]
            return [row.tolist() for row in input_ids]
        seq = list(input_ids)
        if seq and isinstance(seq[0], (list, tuple)):
            return [list(row) for row in seq]
        return [list(seq)]
