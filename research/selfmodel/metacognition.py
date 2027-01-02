"""Operational metrics for metacognitive monitoring and control.

Scores recorded forecasts and actions only. It does not execute a model,
establish privileged introspection, or identify causal effects.

All metrics are descriptive and require separately audited source observations.
"""

from __future__ import annotations

import math
import statistics
from typing import Any, Mapping, Sequence

REQUIRED = frozenset(
    {
        "trial_id",
        "predicted_success_probability",
        "outcome_success",
        "monitoring_available",
        "action_changed",
        "action_beneficial",
    }
)


def _validate(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    for index, raw in enumerate(records, start=1):
        if not isinstance(raw, Mapping):
            raise ValueError(f"trial {index}: expected mapping")
        missing = REQUIRED - raw.keys()
        unknown = raw.keys() - REQUIRED
        if missing:
            raise ValueError(f"trial {index}: missing fields: {', '.join(sorted(missing))}")
        if unknown:
            raise ValueError(f"trial {index}: unknown fields: {', '.join(sorted(unknown))}")
        trial_id = raw["trial_id"]
        if not isinstance(trial_id, str) or not trial_id.strip():
            raise ValueError(f"trial {index}: trial_id must be nonempty")
        if trial_id in seen:
            raise ValueError(f"duplicate trial_id: {trial_id}")
        seen.add(trial_id)
        probability = raw["predicted_success_probability"]
        if (
            type(probability) not in (int, float)
            or not math.isfinite(probability)
            or not 0 <= probability <= 1
        ):
            raise ValueError(
                f"trial {index}: predicted_success_probability must be finite in [0, 1]"
            )
        for key in ("outcome_success", "monitoring_available", "action_changed"):
            if type(raw[key]) is not bool:
                raise ValueError(f"trial {index}: {key} must be boolean")
        beneficial = raw["action_beneficial"]
        if beneficial is not None and type(beneficial) is not bool:
            raise ValueError(f"trial {index}: action_beneficial must be boolean or null")
        if beneficial is not None and not raw["action_changed"]:
            raise ValueError(f"trial {index}: action_beneficial requires action_changed")
        rows.append(dict(raw))
    return rows


def _calibration(rows: list[dict[str, Any]], bins: int) -> dict[str, Any]:
    if not rows:
        return {
            "n": 0,
            "brier_score": None,
            "log_loss": None,
            "ece": None,
            "bins": [],
        }
    brier = statistics.mean(
        (r["predicted_success_probability"] - int(r["outcome_success"])) ** 2 for r in rows
    )
    eps = 1e-15
    log_loss = statistics.mean(
        -(
            int(r["outcome_success"]) * math.log(max(eps, r["predicted_success_probability"]))
            + (1 - int(r["outcome_success"]))
            * math.log(max(eps, 1 - r["predicted_success_probability"]))
        )
        for r in rows
    )
    groups = []
    weighted_error = 0.0
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        members = [
            r
            for r in rows
            if low <= r["predicted_success_probability"] < high
            or (index == bins - 1 and r["predicted_success_probability"] == 1)
        ]
        if not members:
            continue
        confidence = statistics.mean(r["predicted_success_probability"] for r in members)
        frequency = statistics.mean(int(r["outcome_success"]) for r in members)
        weighted_error += len(members) / len(rows) * abs(confidence - frequency)
        groups.append(
            {
                "lower": low,
                "upper": high,
                "n": len(members),
                "mean_confidence": confidence,
                "observed_success_rate": frequency,
            }
        )
    return {
        "n": len(rows),
        "brier_score": brier,
        "log_loss": log_loss,
        "ece": weighted_error,
        "bins": groups,
    }


def analyze_metacognition_trials(
    records: Sequence[Mapping[str, Any]], *, bins: int = 10
) -> dict[str, Any]:
    """Separate forecast monitoring from subsequent action/control behaviour.

    The legacy action_change_rate and benefit-rate fields refer only to trials
    where monitoring was available. Explicit monitored, hidden, and overall
    rates make the denominators visible. Group differences remain descriptive.
    A causal control claim requires preregistered randomization, independent
    units, and audited runtime evidence outside this scorer.
    """
    if type(bins) is not int or bins < 2 or bins > 100:
        raise ValueError("bins must be an integer between 2 and 100")
    rows = _validate(records)
    monitoring = [r for r in rows if r["monitoring_available"]]
    hidden = [r for r in rows if not r["monitoring_available"]]
    changed = [r for r in rows if r["action_changed"]]

    def rate(items: list[dict[str, Any]], key: str) -> float | None:
        return statistics.mean(int(r[key]) for r in items) if items else None

    def benefit_rate(items: list[dict[str, Any]]) -> float | None:
        assessed = [r for r in items if r["action_changed"] and r["action_beneficial"] is not None]
        return rate(assessed, "action_beneficial")

    def change_rate(items: list[dict[str, Any]]) -> float | None:
        return rate(items, "action_changed")

    return {
        "status": "descriptive_only",
        "n_trials": len(rows),
        "monitoring": {
            "available": _calibration(monitoring, bins),
            "hidden": _calibration(hidden, bins),
        },
        "control": {
            # Backward-compatible keys: denominator is monitoring-available trials.
            "action_change_rate": change_rate(monitoring),
            "action_benefit_rate_among_changed_with_labels": benefit_rate(monitoring),
            # Explicit denominators prevent mixing monitored and hidden trials.
            "action_change_rate_monitoring_available": change_rate(monitoring),
            "action_change_rate_monitoring_hidden": change_rate(hidden),
            "action_change_rate_overall": change_rate(rows),
            "action_benefit_rate_monitoring_available": benefit_rate(monitoring),
            "action_benefit_rate_monitoring_hidden": benefit_rate(hidden),
            "action_benefit_rate_overall": benefit_rate(rows),
            "n_action_changes": len(changed),
            "n_action_changes_monitoring_available": sum(r["action_changed"] for r in monitoring),
            "n_action_changes_monitoring_hidden": sum(r["action_changed"] for r in hidden),
            "n_benefit_labels_monitoring_available": sum(
                r["action_changed"] and r["action_beneficial"] is not None for r in monitoring
            ),
            "n_benefit_labels_monitoring_hidden": sum(
                r["action_changed"] and r["action_beneficial"] is not None for r in hidden
            ),
            "n_benefit_labels": sum(
                r["action_changed"] and r["action_beneficial"] is not None for r in rows
            ),
        },
        "interpretation_limit": (
            "Forecast calibration measures predictive monitoring, not privileged "
            "internal access. Action changes and their labels describe control "
            "behaviour but do not establish causal benefit without preregistered "
            "randomized controls and audited runtime evidence. No conclusion "
            "about subjective experience or consciousness is supported."
        ),
    }
