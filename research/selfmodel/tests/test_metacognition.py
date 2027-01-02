"""Synthetic unit tests for metacognitive metrics; no model runs are performed."""

import unittest

from research.selfmodel.metacognition import analyze_metacognition_trials


def row(trial_id, probability, outcome, available=True, changed=False, beneficial=None):
    return {
        "trial_id": trial_id,
        "predicted_success_probability": probability,
        "outcome_success": outcome,
        "monitoring_available": available,
        "action_changed": changed,
        "action_beneficial": beneficial,
    }


class MetacognitionTests(unittest.TestCase):
    def test_calibration_and_control_are_reported_separately(self):
        result = analyze_metacognition_trials(
            [
                row("a", 0.9, True, changed=True, beneficial=True),
                row("b", 0.1, False, changed=False),
                row("c", 0.8, False, available=False),
            ]
        )
        self.assertEqual(result["status"], "descriptive_only")
        self.assertEqual(result["monitoring"]["available"]["n"], 2)
        self.assertEqual(result["monitoring"]["hidden"]["n"], 1)
        self.assertAlmostEqual(result["monitoring"]["available"]["brier_score"], 0.01)
        self.assertEqual(result["control"]["n_action_changes"], 1)
        self.assertEqual(
            result["control"]["action_benefit_rate_among_changed_with_labels"],
            1.0,
        )

    def test_control_rates_keep_monitored_and_hidden_denominators_separate(self):
        result = analyze_metacognition_trials(
            [
                row("m1", 0.8, True, available=True, changed=True, beneficial=True),
                row("m2", 0.4, False, available=True, changed=False),
                row("h1", 0.7, True, available=False, changed=True, beneficial=False),
                row("h2", 0.3, False, available=False, changed=True, beneficial=True),
            ]
        )
        control = result["control"]
        self.assertEqual(control["action_change_rate"], 0.5)
        self.assertEqual(control["action_change_rate_monitoring_available"], 0.5)
        self.assertEqual(control["action_change_rate_monitoring_hidden"], 1.0)
        self.assertEqual(control["action_change_rate_overall"], 0.75)
        self.assertEqual(control["action_benefit_rate_among_changed_with_labels"], 1.0)
        self.assertEqual(control["action_benefit_rate_monitoring_available"], 1.0)
        self.assertEqual(control["action_benefit_rate_monitoring_hidden"], 0.5)
        self.assertEqual(control["action_benefit_rate_overall"], 2 / 3)
        self.assertEqual(control["n_action_changes"], 3)
        self.assertEqual(control["n_action_changes_monitoring_available"], 1)
        self.assertEqual(control["n_action_changes_monitoring_hidden"], 2)
        self.assertEqual(control["n_benefit_labels_monitoring_available"], 1)
        self.assertEqual(control["n_benefit_labels_monitoring_hidden"], 2)

    def test_control_rates_are_none_for_empty_monitoring_cohort(self):
        result = analyze_metacognition_trials(
            [row("hidden", 0.5, True, available=False, changed=False)]
        )
        control = result["control"]
        self.assertIsNone(control["action_change_rate_monitoring_available"])
        self.assertEqual(control["action_change_rate_monitoring_hidden"], 0.0)
        self.assertEqual(control["action_change_rate_overall"], 0.0)
        self.assertIsNone(control["action_benefit_rate_monitoring_available"])
        self.assertIsNone(control["action_benefit_rate_monitoring_hidden"])

    def test_perfect_forecasts_have_zero_brier_and_ece(self):
        result = analyze_metacognition_trials([row("a", 1.0, True), row("b", 0.0, False)])
        self.assertEqual(result["monitoring"]["available"]["brier_score"], 0.0)
        self.assertEqual(result["monitoring"]["available"]["ece"], 0.0)

    def test_rejects_probability_outside_unit_interval(self):
        with self.assertRaisesRegex(ValueError, "finite in"):
            analyze_metacognition_trials([row("a", 1.2, True)])

    def test_rejects_nonfinite_probability(self):
        with self.assertRaisesRegex(ValueError, "finite in"):
            analyze_metacognition_trials([row("a", float("nan"), True)])

    def test_rejects_duplicate_ids(self):
        with self.assertRaisesRegex(ValueError, "duplicate trial_id"):
            analyze_metacognition_trials([row("x", 0.5, True), row("x", 0.4, False)])

    def test_rejects_benefit_label_without_action(self):
        with self.assertRaisesRegex(ValueError, "requires action_changed"):
            analyze_metacognition_trials([row("a", 0.5, True, changed=False, beneficial=True)])

    def test_rejects_unknown_fields(self):
        bad = row("a", 0.5, True)
        bad["consciousness_score"] = 1
        with self.assertRaisesRegex(ValueError, "unknown fields"):
            analyze_metacognition_trials([bad])

    def test_empty_input_is_explicitly_empty(self):
        result = analyze_metacognition_trials([])
        self.assertEqual(result["n_trials"], 0)
        self.assertIsNone(result["monitoring"]["available"]["brier_score"])

    def test_bin_count_is_validated(self):
        with self.assertRaisesRegex(ValueError, "bins must"):
            analyze_metacognition_trials([], bins=1)


if __name__ == "__main__":
    unittest.main()
