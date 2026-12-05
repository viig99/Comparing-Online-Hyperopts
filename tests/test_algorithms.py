from itertools import product
import unittest

import numpy as np

from algos.factorized_bayesian import FactorizedThompsonSampler
from algos.popsearch import PopulationBasedSearch
from algos.rasha import LevelPromoter, RandomAsynchronousSuccessiveHalvingAlgorithm
from algos.thompson_sampler import NormalInverseGammaThompsonSampler, TopTwoNormalInverseGammaThompsonSampler
from algos.ttts import TopTwoThompsonSampler
from algos.ucb1 import UCB1Sampler


class SamplerTests(unittest.TestCase):
    def test_ucb_warmup_returns_one_row(self):
        rows = np.array([[10], [20]])
        sampler = UCB1Sampler(rows, rng=np.random.default_rng(42))
        arm, row = sampler.sample()
        np.testing.assert_array_equal(row, rows[arm])

    def test_ucb_recommends_observed_mean(self):
        sampler = UCB1Sampler(np.array([[10], [20], [30]]))
        sampler.update(0, 0.9)
        for _ in range(3):
            sampler.update(1, 0.4)
        self.assertEqual(sampler.best_known_combination()[0], 0)

        sampler = UCB1Sampler(np.array([[10], [20]]))
        sampler.update(1, -0.5)
        self.assertEqual(sampler.best_known_combination()[0], 1)

    def test_seeded_sampling_and_single_arm(self):
        values = [[0, 1], [0, 1]]
        rows = np.array(list(product(*values)))
        policies = (
            UCB1Sampler,
            NormalInverseGammaThompsonSampler,
            TopTwoNormalInverseGammaThompsonSampler,
            FactorizedThompsonSampler,
            PopulationBasedSearch,
            RandomAsynchronousSuccessiveHalvingAlgorithm,
        )
        for policy in policies:
            for grid, levels in ((rows, values), (rows[:1], [[0], [0]])):
                with self.subTest(policy=policy.__name__, arms=len(grid)):
                    kwargs = {"param_values": levels}
                    first = policy(grid, rng=np.random.default_rng(42), **kwargs)
                    second = policy(grid, rng=np.random.default_rng(42), **kwargs)
                    for _ in range(30):
                        arm, row = first.sample()
                        self.assertEqual(arm, second.sample()[0])
                        np.testing.assert_array_equal(row, grid[arm])
                        first.update(arm, 1.0)
                        second.update(arm, 1.0)
                    arm, row = first.best_known_combination()
                    np.testing.assert_array_equal(row, grid[arm])

    def test_nig_sequential_update_matches_batch_posterior(self):
        sampler = NormalInverseGammaThompsonSampler(np.array([[0], [1]]))
        rewards = np.array([-0.2, 0.1, 0.4, 1.1])
        for reward in rewards:
            sampler.update(0, reward)
        n = len(rewards)
        mean = rewards.mean()
        expected_scale = 1 + ((rewards - mean) ** 2).sum() / 2 + n * mean**2 / (2 * (1 + n))
        np.testing.assert_allclose(
            [sampler.mu0[0], sampler.lambda_[0], sampler.alpha[0], sampler.beta[0]],
            [n * mean / (1 + n), 1 + n, 1 + n / 2, expected_scale],
        )
        np.testing.assert_equal(sampler.lambda_[1], 1)

    def test_factorized_credits_actual_values_on_shuffled_grid(self):
        values = [[0, 1], [0, 1]]
        rows = np.array([[1, 1], [0, 1], [0, 0], [1, 0]])
        sampler = FactorizedThompsonSampler(rows, param_values=values)
        sampler.update(0, 1.0)
        for precision in sampler.lambda_:
            np.testing.assert_array_equal(precision, [1, 2])
        self.assertEqual(sampler.best_known_combination()[0], 0)

    def test_structured_samplers_reject_incomplete_grid(self):
        for policy in (FactorizedThompsonSampler, PopulationBasedSearch):
            with self.subTest(policy=policy.__name__):
                with self.assertRaisesRegex(ValueError, "Cartesian"):
                    policy(np.array([[0, 0], [1, 1]]), param_values=[[0, 1], [0, 1]])

    def test_grid_coordinates_use_the_array_float_precision(self):
        sampler = FactorizedThompsonSampler(
            np.array([[0.2], [0.1]], dtype=np.float32), param_values=[[0.1, 0.2]],
        )
        sampler.update(0, 1.0)
        self.assertEqual(sampler.best_known_combination()[0], 0)

    def test_factorized_balanced_feedback_exposes_interaction_limit(self):
        rows = np.array(list(product(range(2), repeat=2)))
        for rewards, expected_arm in (([0.1, 0.3, 0.5, 0.7], 3), ([0.1, 0.85, 0.8, 0.0], 0)):
            sampler = FactorizedThompsonSampler(rows, param_values=[[0, 1], [0, 1]])
            for arm, reward in enumerate(rewards):
                sampler.update(arm, reward)
            self.assertEqual(sampler.best_known_combination()[0], expected_arm)

    def test_population_restart_reaches_absent_values_on_plateau(self):
        rows = np.arange(6).reshape(-1, 1)
        sampler = PopulationBasedSearch(
            rows, param_values=[list(range(6))], population_size=2, ready_at=1,
            restart_probability=1, rng=np.random.default_rng(42),
        )
        observed = set()
        for _ in range(300):
            arm, _ = sampler.sample()
            observed.add(arm)
            sampler.update(arm, 0.5)
        self.assertEqual(observed, set(range(6)))


class ScriptedSampler:
    def __init__(self, rows, *, draws, rng):
        self.rows = rows
        self.draws = iter(draws)
        self.calls = 0

    def sample(self):
        self.calls += 1
        arm = next(self.draws)
        return arm, self.rows[arm]


class TopTwoTests(unittest.TestCase):
    def test_redraw_accepts_a_distinct_challenger(self):
        sampler = TopTwoThompsonSampler(
            ScriptedSampler, np.array([[10], [20]]), draws=[0, 0, 1],
            beta=0, max_resamples=3, rng=np.random.default_rng(1),
        )
        self.assertEqual(sampler.sample()[0], 1)
        self.assertEqual(sampler.sampler.calls, 3)
        self.assertEqual(sampler.cap_hits, 0)

    def test_cap_is_counted_and_one_arm_skips_redraws(self):
        sampler = TopTwoThompsonSampler(
            ScriptedSampler, np.array([[10], [20]]), draws=[0, 0, 0],
            beta=0, max_resamples=2,
        )
        self.assertEqual(sampler.sample()[0], 0)
        self.assertEqual(sampler.sampler.calls, 3)
        self.assertEqual(sampler.cap_hits, 1)

        sampler = TopTwoThompsonSampler(ScriptedSampler, np.array([[10]]), draws=[0], beta=0)
        self.assertEqual(sampler.sample()[0], 0)
        self.assertEqual(sampler.sampler.calls, 1)
        self.assertEqual(sampler.cap_hits, 0)


class HalvingTests(unittest.TestCase):
    def test_promoted_candidate_finishes_before_exhaustion(self):
        promoter = LevelPromoter(1, 2, 2, 0, 2, rng=np.random.default_rng(0))
        leader = promoter.sample()
        promoter.update(leader, 1)
        follower = promoter.sample()
        promoter.update(follower, 0)
        self.assertEqual(promoter.sample(), leader)
        self.assertFalse(promoter.is_done_processing())
        promoter.update(leader, 1)
        self.assertIsNone(promoter.sample())
        self.assertTrue(promoter.is_done_processing())
        self.assertEqual(promoter.levels[-1].completed_scores, {leader: 1})

    def test_promoted_scores_still_determine_the_cutoff(self):
        promoter = LevelPromoter(1, 2, 2, 0, 4, rng=np.random.default_rng(0))
        first = promoter.sample()
        promoter.update(first, 0.1)
        leader = promoter.sample()
        promoter.update(leader, 0.9)
        self.assertEqual(promoter.sample(), leader)
        promoter.update(leader, 0.9)
        challenger = promoter.sample()
        promoter.update(challenger, 0.8)
        fourth = promoter.sample()
        self.assertNotEqual(fourth, challenger)
        promoter.update(fourth, 0.7)
        self.assertEqual(promoter.sample(), challenger)
        self.assertEqual(len(promoter.levels[0].completed_scores), 4)

    def test_out_of_order_feedback_keeps_pending_arms_distinct(self):
        promoter = LevelPromoter(1, 2, 2, 0, 2, rng=np.random.default_rng(0))
        first, second = promoter.sample(), promoter.sample()
        self.assertNotEqual(first, second)
        self.assertIsNone(promoter.sample())
        self.assertFalse(promoter.is_done_processing())
        promoter.update(second, 1)
        with self.assertRaisesRegex(ValueError, "pending"):
            promoter.update(second, 1)
        promoter.update(first, 0)
        self.assertEqual(promoter.sample(), second)
        promoter.update(second, 1)
        self.assertIsNone(promoter.sample())
        self.assertTrue(promoter.is_done_processing())

    def test_exploitation_does_not_change_completed_rungs(self):
        rows = np.array([[0], [1]])
        sampler = RandomAsynchronousSuccessiveHalvingAlgorithm(
            rows, min_resource_r=1, max_resource_r=2, reduction_factor=2,
            rng=np.random.default_rng(0),
        )
        for _ in range(3):
            arm, _ = sampler.sample()
            sampler.update(arm, float(arm == 0))
        for _ in range(10):
            arm, _ = sampler.sample()
            self.assertEqual(arm, 0)
            sampler.update(arm, 0)
        self.assertEqual(sampler.promoter.levels[-1].completed_scores, {0: 1})

    def test_thompson_continuation_can_recover_an_arm_pruned_on_early_feedback(self):
        sampler = RandomAsynchronousSuccessiveHalvingAlgorithm(
            np.array([[0], [1]]), min_resource_r=1, max_resource_r=2, reduction_factor=2,
            continue_with_thompson=True, rng=np.random.default_rng(42),
        )
        for _ in range(3):
            arm, _ = sampler.sample()
            sampler.update(arm, 0.4 if arm == 1 else 0.0)
        self.assertEqual(sampler.best_known_combination()[0], 1)

        arm, _ = sampler.sample()
        self.assertTrue(sampler.promoter.is_done_processing())
        self.assertEqual(sampler.best_known_combination()[0], 1)
        revisited = {arm}
        sampler.update(arm, 1.0 if arm == 0 else 0.4)
        for _ in range(100):
            arm, _ = sampler.sample()
            revisited.add(arm)
            sampler.update(arm, 1.0 if arm == 0 else 0.4)
        self.assertIn(0, revisited)
        self.assertEqual(sampler.best_known_combination()[0], 0)
        self.assertEqual(sampler.promoter.levels[0].completed_scores, {0: 0.0, 1: 0.4})
        self.assertEqual(sampler.promoter.levels[-1].completed_scores, {1: 0.4})

    def test_resource_ladder_reaches_requested_cap(self):
        promoter = LevelPromoter(4, 30, 4, 0, 16)
        self.assertEqual(promoter.resource_per_level, [4, 16, 30])

    def test_later_observations_do_not_overwrite_a_qualifying_rung_score(self):
        promoter = LevelPromoter(1, 2, 2, 0, 2, score_mode="latest")
        leader = promoter.sample()
        promoter.update(leader, 0.8)
        challenger = promoter.sample()
        promoter.update(challenger, 0.4)
        self.assertEqual(promoter.sample(), leader)
        promoter.update(leader, 0.3)
        self.assertEqual(promoter.levels[0].completed_scores[leader], 0.8)
        self.assertEqual(promoter.levels[1].completed_scores[leader], 0.3)


if __name__ == "__main__":
    unittest.main()
