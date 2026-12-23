import unittest
from itertools import product
from unittest.mock import patch

import numpy as np

from chores_e1.config import ReferenceConfig
from chores_e1.evaluation import approximation_scores, build_evaluation
from chores_e1.mms import _milp, _share, mms_shares


class MMSTest(unittest.TestCase):
    def test_exact_solvers_against_enumeration(self):
        rng = np.random.default_rng(42)
        for n in (2, 3, 4):
            for _ in range(10):
                items = tuple(sorted(map(int, rng.integers(1, 15, size=6)), reverse=True))
                partitions = [np.bincount(a, weights=items, minlength=n)
                              for a in product(range(n), repeat=len(items))]
                for goods in (True, False):
                    expected = max(map(min, partitions)) if goods else min(map(max, partitions))
                    self.assertEqual(_share(items, n, goods), expected)
                    self.assertEqual(_milp(items, n, goods), expected)

    def test_mms_independent_of_enumeration(self):
        weights = [[0, 3, 2, 1], [1, 1, 1, 1]]
        for kind in ("goods", "chores"):
            context = build_evaluation(weights, kind, ReferenceConfig(max_allocations=1))
            self.assertIsNone(context.utilities)
            np.testing.assert_allclose(context.mms, [0.5, 0.5])
            scores = approximation_scores(weights, [0, 0, 1, 1], kind, context)
            self.assertTrue(scores["mms"])
            self.assertEqual(scores["mms_alpha"], 1)

    def test_zeros_ties_and_empty_bundles(self):
        weights = [[0, 4], [4, 0], [1, 1]]
        np.testing.assert_allclose(mms_shares(weights, "goods"), [0, 0, 0])
        np.testing.assert_allclose(mms_shares(weights, "chores"), [1, 1, .5])
        self.assertEqual(approximation_scores(weights, [1, 0], "goods")["mms_alpha"], 1)
        self.assertEqual(_share((2, 2, 1), 2, True), 2)

    def test_incomplete_solver_does_not_count_as_failure(self):
        weights = [[1, 3, 2], [1, 2, 3]]
        with patch("chores_e1.evaluation.mms_shares", return_value=None):
            context = build_evaluation(weights, "goods", ReferenceConfig(max_allocations=1))
        scores = approximation_scores(weights, [0, 1, 0], "goods", context)
        self.assertIsNone(scores["mms"])
        self.assertIsNone(scores["mms_alpha"])
