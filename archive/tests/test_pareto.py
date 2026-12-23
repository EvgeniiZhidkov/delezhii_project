"""Check the MILP fallback independently of the experiment's enumeration."""
import csv
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from chores_e1.backfill_po import backfill
from chores_e1.config import ReferenceConfig
from chores_e1.evaluation import approximation_scores, build_evaluation
from chores_e1.pareto import pareto_optimal


class ParetoTests(unittest.TestCase):
    def test_all_allocations_match_direct_comparisons(self):
        for weights in (np.array([[0, 3, 5], [2, 1, 0], [1, 2, 4]]),
                        np.array([[10, 21, 33], [13, 20, 32], [11, 23, 30]]),
                        np.array([[.25, .75, .5], [.5, .25, 1.]])):
            n, m = weights.shape
            assignments = list(itertools.product(range(n), repeat=m))
            scores = np.array([[sum(weights[i, j] for j, a in enumerate(o) if a == i)
                                for i in range(n)] for o in assignments])
            for kind, sign in (("goods", 1), ("chores", -1)):
                for allocation, own in zip(assignments, scores):
                    gain = sign * (scores - own)
                    dominated = ((gain >= 0).all(axis=1) & (gain > 0).any(axis=1)).any()
                    self.assertIs(pareto_optimal(weights, allocation, kind), not dominated)

    def test_three_way_trade_and_timeout(self):
        # No pair can exchange items profitably, but a cycle improves all three.
        weights = [[2, 3, 1], [1, 2, 3], [3, 1, 2]]
        owners = [0, 1, 2]
        context = build_evaluation(weights, "goods", ReferenceConfig(max_allocations=1))
        score = approximation_scores(weights, owners, "goods", context)
        self.assertIs(score["po"], False)
        self.assertIsNone(score["po_alpha"])
        with patch("chores_e1.pareto.milp", return_value=SimpleNamespace(status=1, x=None)):
            self.assertIsNone(approximation_scores(weights, owners, "goods", context)["po"])

    def test_reject_invalid_witness(self):
        weights = [[2, 3, 1], [1, 2, 3], [3, 1, 2]]
        with patch("chores_e1.pareto.milp", return_value=SimpleNamespace(status=0, x=np.ones(9))):
            self.assertIsNone(pareto_optimal(weights, [0, 1, 2], "goods"))

    def test_fill_only_missing_values_and_keep_trials_separate(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "public_results.csv"
            path.write_text("setting,base_id,group,kind,method,repeat,valid,po,ef1\n"
                            "2×2,0,paper,goods,Model,0,True,,True\n"
                            "2×2,0,paper,goods,Model,1,True,,False\n"
                            "2×2,0,paper,goods,Model,2,True,True,True\n")
            trial = dict(setting="2×2", base_id=0, group="paper", kind="goods",
                         method="Model", source="model", weights=[[3, 1], [1, 3]])
            with (folder / "allocations.jsonl").open("w") as stream:
                for repeat, items in [(1, ["G2", "G1"]), (0, ["G1", "G2"])]:
                    bundles = {"A1": [items[0]], "A2": [items[1]]}
                    print(json.dumps(dict(trial, bundles=bundles, repeat=repeat)), file=stream)
            self.assertEqual(backfill(folder), (2, 0))
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["po"] for r in rows], ["True", "False", "True"])
            self.assertEqual([r["ef1"] for r in rows], ["True", "False", "True"])
            self.assertEqual(backfill(folder), (0, 0))
