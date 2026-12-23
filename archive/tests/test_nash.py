from itertools import product as assignments
import math
import unittest
from unittest.mock import patch

import numpy as np

from chores_e1.config import ReferenceConfig
from chores_e1.evaluation import approximation_scores, build_evaluation, nash_scores
from chores_e1.nash import solve_nash


def welfare(weights, owners):
    return math.prod(sum(row[j] for j, a in enumerate(owners) if a == i)
                     for i, row in enumerate(weights))


class NashTest(unittest.TestCase):
    def test_integer_milp_matches_exhaustive_search(self):
        rng = np.random.default_rng(59)
        cases = [[[8, 0, 0, 2], [1, 0, 2, 0]], [[5, 1, 0]], [[1, 1], [1, 1]]]
        for _ in range(8):
            cases.append(rng.integers(0, 15, size=(3, 6)).tolist())
            cases.append((19*rng.integers(1, 11, 6) + rng.integers(0, 4, (3, 6))).tolist())
        for weights in cases:
            n, m = len(weights), len(weights[0])
            owners = solve_nash(weights, use_cache=False)
            expected = max(welfare(weights, o) for o in assignments(range(n), repeat=m))
            self.assertEqual(welfare(weights, owners), expected)

    def test_missing_optimum_preserves_lower_bound(self):
        weights = [[3, 1, 4], [1, 3, 4]]
        self.assertIsNone(solve_nash(weights, use_cache=False, time_limit=0))
        self.assertIsNone(solve_nash([[1, 0], [1, 0]], use_cache=False))
        self.assertIsNone(solve_nash([[1.5, 1], [1, 2]], use_cache=False))
        with patch("chores_e1.evaluation.solve_nash", return_value=None):
            context = build_evaluation(weights, "goods", ReferenceConfig(max_allocations=1))
        score = approximation_scores(weights, [0, 1, 0], "goods", context)
        self.assertIsNone(score["nw_ratio"])
        self.assertIsNone(score["mnw"])
        self.assertGreater(score["nw_ratio_lower"], 0)

    def test_exact_status_and_ratio_are_separate(self):
        # The two products differ by one, despite nearly identical means.
        weights = [[100000, 99999], [100001, 100000]]
        scores = nash_scores(weights, [1, 0], [0, 1])
        self.assertFalse(scores["mnw"])
        self.assertAlmostEqual(scores["nw_ratio"], 1.)
        self.assertEqual(nash_scores([[1, 1], [1, 1]], [1, 0], [0, 1]),
                         {"mnw": True, "nw_ratio": 1.})
