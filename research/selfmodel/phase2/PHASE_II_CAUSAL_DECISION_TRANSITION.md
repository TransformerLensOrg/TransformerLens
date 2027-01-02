# Phase II — Causal Decision Transition & Functional Self-Observation

**Status:** protocol draft; no new experiment has been run  
**Created:** 2026-12-14  
**Scope:** explain and independently test the historical action-preference change observed between 187M and 188M.

## 1. Research question

Why did Agent B's preferred action change between the historical observation points near 187M and 188M, and can a controlled intervention reproduce, suppress, or shift that transition?

The historical observation is a hypothesis generator, not a causal conclusion.

## 2. Evidence baseline

Primary source: [historical 200M readback](../continuity/evidence/READBACK_200M_2026-10-26.md).

The readback reports:
- At approximately 187M, Agent B selected `attack_agent_a` with probability approximately 99.99766%.
- At approximately 188M, Agent B selected `attack_small` with probability approximately 99.99764%.
- The associated reported outcome changed from a small-agent win to a draw.
- The documented observer material includes 1,200 pre-decision observations and 200 post-update states.
- The social holdout was a separate evaluation and failed its behavioral target (`FAILED_BEHAVIORAL_SOCIAL_TRANSFER`).

The original 109M checkpoint SHA-256 recorded in the historical evidence is `01e0c495a110689fce4c87420a01e948a27952924575d543fa5bda136e2c3820`. The final 200M checkpoint SHA-256 is `a094d818be545d2f7c06c50c0ee7aacdee4ac60a72cbdaddf35f15d3ed920d92`. These are historical digest records, not recovered checkpoint bytes. GitHub Actions artifact queries for the historical resume run #40362499818 and social-holdout run #40365587208 currently return no artifacts. The 30-day artifact retention has elapsed; exact continuation cannot be claimed unless the raw checkpoint files are found in another durable source.

## 3. Preflight — do not start training before this passes

1. Pin the exact source commit, dependency lock, environment, model configuration, observer schema, and preprocessing version.
2. Inventory checkpoint files and independently verify their SHA-256 hashes against the recorded values.
3. Determine whether the 150M checkpoint bytes still exist in a durable location. If not, mark exact continuation as blocked.
4. Verify the 200M readback against available source metadata. Record any discrepancy rather than silently reconciling it.
5. Define deterministic replay inputs and verify that the same checkpoint, environment, RNG state, and observation reproduce the same action distribution.
6. If exact historical bytes are unavailable, label any new run a reconstruction or replication — never a continuation of the historical run.

## 4. Hypotheses

- **H1 — update-dependent transition:** the action preference changes because of one or more learning updates in the interval.
- **H2 — state-dependent transition:** the action preference changes because the environment or agent-visible state differs, even with frozen weights.
- **H3 — interaction:** learning updates and state changes jointly produce the transition.
- **H0 — non-replication:** the transition does not reproduce under controlled conditions.

These hypotheses are alternatives to test, not established explanations.

## 5. Experimental arms

All arms must start from the same verified checkpoint and matched environment state wherever possible.

| Arm | Weights / updates | Purpose |
|---|---|---|
| Control | Normal updates | Reproduce the baseline transition |
| Frozen | Weights frozen | Test whether state changes alone can produce it |
| Intervention | Pre-registered lesion / ablation | Test whether a specified component is causally relevant |
| Replication | Independent RNG seeds | Test robustness beyond one trajectory |

The intervention target and expected direction must be registered before running. A lesion can have broad side effects; include functional checks and report them.

## 6. Observation requirements

Increase sampling density around the interval (for example, 186M–189M and around every update in the transition window). Each record should include:
- run ID, source commit, checkpoint hash, config hash, dataset/environment hash, observer schema version;
- episode/update index and wall-clock metadata;
- full visible input and environment state needed for replay;
- action logits as well as normalized probabilities, chosen action, and tie-breaking rule;
- relevant activations and intervention mask;
- pre-update and post-update weight hashes;
- RNG state or a reproducible RNG-state reference;
- integrity digest and explicit missing-field markers.

Do not store only rounded probabilities: near-saturated distributions can hide meaningful differences.

## 7. Analysis plan

1. Plot action logits and probabilities across the transition window.
2. Identify the first observation where the preferred action changes in each arm.
3. Compare matched control/frozen/intervention trajectories.
4. Report uncertainty across independent seeds and all non-replicating runs.
5. Separate temporal association, intervention effect, and mechanistic interpretation.
6. Treat a null or negative result as a valid outcome.

A causal claim requires a pre-registered intervention, reproducible effect, matched controls, and independent replication. A correlation or a single changed action is insufficient.

## 8. Required tests and acceptance criteria

- Unit tests for observer schema validation, hash capture, missing-field handling, and action-logit recording.
- Deterministic replay regression test for identical inputs, weights, environment, and RNG state.
- Intervention tests proving the intended mask is applied and no unintended parameters are changed.
- Integration test that emits a complete, schema-versioned evidence receipt.
- CI tests for all new code; no merge with failing or skipped-required checks.
- At least two independent seeds for any replication claim.
- Final report labels each statement as observation, interpretation, or causal evidence.
- No claims of consciousness, subjective experience, or human-like social understanding.

## 9. Separate social-transfer follow-up

Do not combine the social-transfer question with the causal transition experiment. The historical 72-case holdout passed integrity, auditor, and deterministic replay checks but failed its behavioral objective. Any new holdout must be frozen before evaluation, use explicit protection-behavior criteria, include rule-based and frozen-model baselines, and report false positives, false negatives, role gates, uncertainty, and failures.

If original 72-case raw data are unavailable, a newly generated holdout must be identified as a new dataset, not as a recovery of the old one.

## 10. Stop conditions

Stop before training if the checkpoint/source pairing cannot be verified, deterministic replay fails, or the observer cannot produce complete receipts. Stop and investigate if intervention masks alter unintended parameters or if the environment differs across supposedly matched arms.

## 11. Current execution status

This document remains a protocol draft only. No Phase II run, causal intervention, new holdout, runtime validation, or Phase II regression suite is claimed as completed.

Notebook CI stabilization PR #11 was merged into `main` on 2026-12-14 (merge commit `61e8de510e4abd4cdd6657bd9f03eaf8833350c3`). Its PR-head run #49224138570 completed successfully: 24 jobs succeeded and the two documentation jobs were skipped. The separate post-merge run #49239387412 completed with conclusion `failure`: 24 jobs succeeded and only MPS Checks was `cancelled`. The MPS job returned no step summaries and its log download returned `BlobNotFound`, so the cancellation cause is unknown. This is not a green post-merge gate.

The documentation correction is tracked in PR [#12](https://github.com/OuroborosCollective/ARE-SelfModel-Lab-Forschung-zur-funktionalen-Selbsterkenntnis-k-nstlicher-intelligenz.-der-n/pull/12), branch `docs/phase2-ci-status-2026-12-14`, current head `ebaf0606be575332275686198c55592f01429ccc`. The earlier Checks run #49252014220 for a prior head has completed with cancellations: Python 3.12, Full Code Coverage, MPS, Notebook Checks, Deploy Docs, and Build Docs were cancelled; Python 3.10, 3.11, Benchmark, Type, Format, and Docstring succeeded. It must not be described as still in progress or as green.

For the current PR head, unit-test run #49262031489 succeeded. The main Checks run #49262031662 is still running: Benchmark, Docstring, Type, and Format have succeeded; Python 3.10 and 3.11 and Full Code Coverage are in progress; Python 3.12 and MPS are queued. This is not yet a completed green CI gate. PR #12 remains open and unmerged.

Phase II remains blocked until the post-merge MPS cancellation is resolved and the checkpoint/source preflight in Section 3 passes. The historical resume run #40362499818 and social-holdout run #40365587208 currently expose no downloadable Actions artifacts. The merge of PR #11 and the successful unit-test run do not authorize a new research run.
