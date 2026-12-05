from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from algos.rasha import LevelPromoter
from evals.__main__ import main
from evals.bandit import ClickScenario, evaluate_policy, run_bandits
from evals.charts import write_charts
from evals.halving import ResumePrunedSchedule, SynchronousSchedule, evaluate_schedule, make_curves, run_halving


class FixedArm:
    def __init__(self, arm):
        self.arm = arm
        self.updates = 0

    def sample(self):
        return self.arm, None

    def update(self, arm, reward):
        self.updates += 1

    def best_known_combination(self):
        return self.arm, None


class BanditEvaluationTests(unittest.TestCase):
    def test_perfect_policy_has_zero_regret_with_noisy_rewards_and_ties(self):
        scenario = ClickScenario(np.arange(3).reshape(-1, 1), np.array([0.2, 0.8, 0.8]))
        draws = np.random.default_rng(1).random((20, 2))
        policy = FixedArm(2)
        rows = evaluate_policy(scenario, policy, draws, [1, 4, 20], epsilon=0)
        self.assertEqual([row["budget"] for row in rows], [1, 4, 20])
        self.assertEqual(policy.updates, 20)
        for row in rows:
            self.assertEqual(row["cumulative_pseudo_regret"], 0)
            self.assertEqual(row["simple_regret"], 0)
            self.assertTrue(row["best"])

    def test_suboptimal_policy_has_expected_gap_and_cumulative_loss(self):
        scenario = ClickScenario(np.arange(2).reshape(-1, 1), np.array([0.25, 0.75]))
        draws = np.random.default_rng(1).random((6, 2))
        rows = evaluate_policy(scenario, FixedArm(0), draws, [1, 6], epsilon=0.375)
        for row in rows:
            self.assertEqual(row["simple_regret"], 0.375)
            self.assertEqual(row["cumulative_pseudo_regret"], 0.375 * row["budget"])
            self.assertFalse(row["best"])
            self.assertTrue(row["within_epsilon"])

    def test_policy_and_checkpoint_selection_does_not_change_replay(self):
        settings = {"repeats": 2, "seed": 7, "epsilon": 0.005, "timing": False}
        full = run_bandits(["additive"], ["thompson", "factorized"], [5, 20, 100], **settings)
        subset = run_bandits(["additive"], ["factorized"], [20], **settings)
        self.assertEqual(subset, [row for row in full if row["policy"] == "factorized" and row["budget"] == 20])

    def test_asha_and_thompson_continuation_share_the_same_first_bracket(self):
        rows = run_bandits(
            ["stationary"], ["asha", "asha-thompson"], [100, 250],
            repeats=2, seed=57, epsilon=0.005, timing=False,
        )
        original = [row | {"policy": "asha-thompson"} for row in rows if row["policy"] == "asha"]
        self.assertEqual(original, [row for row in rows if row["policy"] == "asha-thompson"])

    def test_cli_writes_svg_and_per_replicate_json(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            main([
                "--scenario", "additive", "--policy", "ucb1", "--budgets", "5", "10", "--repeats", "2",
                "--timing", "--format", "svg", "--output-dir", directory, "--json", str(output / "results.json"),
            ])
            for file in ("bandit-additive.svg", "bandit-additive-latency.svg"):
                self.assertIn("<svg", (output / file).read_text(encoding="utf-8"))
            self.assertFalse((output / "bandit-additive-diagnostics.svg").exists())
            self.assertIn('"cumulative_pseudo_regret"', (output / "results.json").read_text(encoding="utf-8"))

    def test_best_arm_chart_counts_exact_matches_and_keeps_diagnostics_separate(self):
        rows = [
            {"scenario": "stationary", "policy": "round-robin", "budget": 100,
             "best": best, "within_epsilon": True, "simple_regret": gap, "cumulative_pseudo_regret": 0.0}
            for best, gap in ((True, 0.0), (False, 0.004))
        ]
        with TemporaryDirectory() as directory:
            primary, diagnostics = write_charts(
                rows, Path(directory), suite="bandit", timing=False, diagnostics=True, image_format="svg",
            )
            chart = primary.read_text(encoding="utf-8")
            self.assertIn("Finding the best arm", chart)
            self.assertIn("Round robin  ·  1/2", chart)
            self.assertIn("Reward lost while testing", diagnostics.read_text(encoding="utf-8"))


class ResourceEvaluationTests(unittest.TestCase):
    def test_checkpoint_accounting_and_full_budget_baseline(self):
        schedule = SynchronousSchedule([0, 1], [2])
        scores = np.array([[0.1, 0.9], [0.3, 0.5]])
        rows = evaluate_schedule(schedule, scores, [1, 2.5], [1, 2, 3, 4, 8], workers=2)
        self.assertEqual([row["resource_used"] for row in rows], [1, 2, 3, 4, 4])
        self.assertIsNone(rows[0]["recommendation"])
        self.assertFalse(rows[0]["best"])
        self.assertEqual(rows[1]["recommendation"], 0)
        self.assertEqual(rows[-1]["simple_regret"], 0)
        self.assertTrue(rows[-1]["best"])
        self.assertEqual(rows[-1]["elapsed"], 5)

    def test_late_winner_changes_only_early_quality(self):
        strong, costs = make_curves("predictive", np.random.default_rng(5))
        late, late_costs = make_curves("late-winner", np.random.default_rng(5))
        winner = np.argmax(strong[:, -1])
        np.testing.assert_array_equal(strong[:, -1], late[:, -1])
        np.testing.assert_array_equal(costs, late_costs)
        self.assertEqual(np.argmax(strong[:, 1]), winner)
        self.assertNotEqual(np.argmax(late[:, 1]), winner)

    def test_all_resource_policies_respect_budget_with_parallel_workers(self):
        policies = ["asha", "sync-halving", "random-full", "asha-resume", "sync-halving-resume"]
        rows = run_halving(["late-winner"], policies, [64, 128], seed=1, repeats=3, workers=4)
        self.assertEqual(len(rows), 30)
        for row in rows:
            self.assertLessEqual(row["resource_used"], row["budget"])
            self.assertIn(row["recommendation_resource"], (0, 2, 8, 32))
            self.assertTrue(row["simple_regret"] is None or row["simple_regret"] >= 0)

    def test_resuming_pruned_arms_reuses_previous_resource_and_recovers_late_winner(self):
        scores = np.array([[0.9, 0.6], [0.1, 1.0]])
        for schedule in (
            SynchronousSchedule([0, 1], [1, 2]),
            LevelPromoter(1, 2, 2, 0, 2, rng=np.random.default_rng(0), score_mode="latest"),
        ):
            with self.subTest(schedule=type(schedule).__name__):
                resumed = ResumePrunedSchedule(schedule, [1, 0], full_resource=2)
                rows = evaluate_schedule(resumed, scores, [1, 1], [2, 3, 4, 8], workers=2)
                self.assertEqual([row["resource_used"] for row in rows], [2, 3, 4, 4])
                self.assertEqual(rows[1]["recommendation"], 0)
                self.assertEqual(rows[1]["recommendation_resource"], 2)
                self.assertEqual(rows[2]["recommendation"], 1)
                self.assertTrue(rows[2]["best"])
