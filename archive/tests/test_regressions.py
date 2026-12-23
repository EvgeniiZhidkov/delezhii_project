"""Offline reproductions of the December audit, including real archive pairs."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import pandas as pd

from chores_e1 import ExperimentConfig, ModelConfig, Setting, run_experiment, analyze_file
from chores_e1.analysis import paired_differences, per_instance, summarize
from chores_e1.backends import BackendReply, DEEPSEEK_API_KEY_ENV
from chores_e1.budget import BudgetBackend
from chores_e1.experiment import saved_model_replies
from chores_e1.evidence import verify
from chores_e1.plotting import radar_table

RUNS = Path(__file__).resolve().parents[2] / "runs"


def model_rows(suffix):
    df = pd.read_csv(next(RUNS.glob("*" + suffix)) / "public_results.csv")
    return df[df.source == "model"]


class PairTests(unittest.TestCase):
    def test_new_pilot_is_disjoint_and_has_two_domains(self):
        from chores_e1.matrices import load_matrices, matrix_path
        from chores_e1.nash import matrix_key
        config = ExperimentConfig.load(RUNS.parent / "configs/article_pilot.json")
        instances = load_matrices(config)
        ids = {matrix_key(i.weights) for i in instances}
        self.assertEqual(len(ids), 30)
        self.assertEqual(set(config.kinds), {"goods", "chores"})
        self.assertFalse(config.retry_max_tokens or config.explain_deviations)
        self.assertEqual(config.api_budget_cny, 50)
        for file in (RUNS.parent / "matrices").glob("*.json"):
            if file.name != matrix_path(config).name:
                old = json.loads(file.read_text())["matrices"]
                self.assertFalse(ids.intersection(matrix_key(r["weights"]) for r in old))

    def test_two_seeds_with_identical_local_indices(self):
        a, b = model_rows("82e0999a"), model_rows("3e3c680c")
        self.assertFalse(set(a.matrix_id) & set(b.matrix_id))
        both = pd.concat([a, b])
        self.assertEqual(len(per_instance(both)), 200)
        paired = paired_differences(both, n_base=1, n_boot=20)
        self.assertEqual(paired.n_instances.sum(), 100)
        self.assertTrue((paired.expected_instances == 2).all())
        mixed = pd.concat([a[a.kind == "goods"], b[b.kind == "chores"]])
        diff = paired_differences(mixed, n_boot=20)
        self.assertEqual(diff.n_instances.sum(), 0)
        self.assertTrue(diff["mean"].isna().all())
        with self.assertRaisesRegex(ValueError, "matrix_id"):
            per_instance(pd.concat([a, b.drop(columns="matrix_id")]))

    def test_pairing_ignores_local_number_but_requires_both_scores(self):
        df = model_rows("82e0999a")
        df.loc[df.kind == "chores", "base_id"] += 90
        df.loc[df.index[0], "valid"] = False
        self.assertEqual(paired_differences(df, n_boot=20).n_instances.sum(), 50)
        self.assertEqual(paired_differences(df, n_boot=20, valid_only=True).n_instances.sum(), 49)

    def test_boundary_rate_and_cluster_interval(self):
        rows = model_rows("combined_20261209")
        rows = rows[rows.setting == "5×15"]
        summary = summarize(rows, n_boot=30)
        ef1 = summary[summary.metric == "ef1"]
        self.assertTrue((ef1.n_instances == 5).all())
        self.assertTrue(ef1.low.between(.56, .57).all())
        self.assertTrue((ef1.high == 1).all())
        from types import SimpleNamespace
        pooled = radar_table(SimpleNamespace(rows=rows, config=ExperimentConfig()), metrics=["ef1"], n_boot=30)
        self.assertEqual(pooled.iloc[0].n_defined, 15)
        self.assertTrue(pooled.low.isna().all())

    def test_recovered_legacy_reports(self):
        for folder, count in (("algorithms_3x6_n20", 700), ("model_gpt-6.1-sol", 225)):
            self.assertEqual(verify(RUNS / "legacy_3x6_reports" / folder), count)

    def test_archived_evidence_and_reviews(self):
        for suffix, expected in (("combined_20261209", 142), ("82e0999a", 93),
                                 ("3e3c680c", 94), ("eaaa6247", 93)):
            folder = next(RUNS.glob("*" + suffix))
            records = [json.loads(line) for line in (folder / "allocations.jsonl").read_text().splitlines()]
            self.assertEqual(sum(r["source"] == "reference" and bool(r["bundles"]) for r in records), expected)
            self.assertEqual(verify(folder), len(pd.read_csv(folder / "public_results.csv")))
        reviews = pd.read_csv(next(RUNS.glob("*combined_20261209")) / "review_status.csv")
        self.assertEqual((len(reviews), reviews.reviewed.sum()), (11, 2))


class ResumeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.model = ModelConfig(label="Flash", backend="api", model="deepseek-flash", max_tokens=10)
        self.config = ExperimentConfig(settings=(Setting(2, 2),), output_dir=temp.name, n_base=1,
            groups=("uniform",), kinds=("chores",), prompt_variants=("free_check_short",),
            models=(self.model,), retry_max_tokens=100, explain_deviations=True,
            explanation_max_tokens=50, jobs=2, api_budget_cny=1)
        self.calls = []

    def complete(self, request, *, timeout):
        data = json.loads(request.data)
        self.calls.append((len(data["messages"]), data["max_tokens"]))
        cut = data["max_tokens"] == 10
        text = "{" if cut else ('{"owners":[1,1]}' if len(data["messages"]) == 1 else "Так решил")
        return BytesIO(json.dumps({"id": "test", "model": "deepseek-flash",
            "usage": {"prompt_tokens": 20, "completion_tokens": 10},
            "choices": [{"message": {"content": text}, "finish_reason": "length" if cut else "stop"}]}).encode())

    def test_resume_reuses_matching_review_and_honors_disabled_retry(self):
        with patch.dict("os.environ", {DEEPSEEK_API_KEY_ENV: "test"}), patch("chores_e1.backends.build_opener") as opener:
            opener.return_value.open.side_effect = self.complete
            first = run_experiment(self.config)
            self.assertEqual(self.calls, [(1, 10), (1, 100), (3, 50)])
            row = first.rows.iloc[-1]
            self.assertTrue(row.valid and row.retested)
            self.assertFalse(row.initial_valid or row.initial_ef1)
            second = run_experiment(self.config, resume_from=first.directory)
            self.assertTrue(json.loads(second.deviation_report.read_text())["reused"])
            self.assertEqual((first.directory / "budget.json").read_bytes(),
                             (second.directory / "budget.json").read_bytes())
            with self.assertRaisesRegex(ValueError, "retry_max_tokens"):
                saved_model_replies(replace(self.config, retry_max_tokens=80), second.directory)
            off = run_experiment(replace(self.config, retry_max_tokens=None), resume_from=first.directory)
            self.assertEqual(len(self.calls), 3)
            row = off.rows.iloc[-1]
            self.assertFalse(row.valid or row.retested)
            self.assertEqual(row.final_max_tokens, 10)
            pd.testing.assert_frame_equal(off.rows, analyze_file(off.directory).rows)
            review = json.loads(first.deviation_report.read_text())
            review["messages"][1]["content"] = "другой ответ"
            first.deviation_report.write_text(json.dumps(review))
            run_experiment(self.config, resume_from=first.directory)
            self.assertEqual(self.calls[3:], [(3, 50)])

    def test_parallel_reservations_and_unknown_usage(self):
        entered = threading.Event()
        release = threading.Event()
        calls = []
        def complete(*args):
            calls.append(1)
            entered.set()
            release.wait(timeout=3)
            return BackendReply(raw="ok")  # no usage — keep the entire reserve
        config = replace(self.config, api_input_limit=200, api_budget_cny=.00048)
        folder = Path(config.output_dir)
        budget = BudgetBackend(complete, config, folder)
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(budget, "a", self.model, folder)
            self.assertTrue(entered.wait(2))
            second = pool.submit(budget, "b", self.model, folder)
            release.set()
            first.result(timeout=3)
            with self.assertRaisesRegex(RuntimeError, "бюджета"):
                second.result(timeout=3)
        self.assertEqual(len(calls), 1)
        self.assertEqual(float(budget.spent), .00048)
        with self.assertRaisesRegex(RuntimeError, "длины входа"):
            budget("a"*80, self.model, folder)

    def test_cached_reference_enriches_only_published_replay(self):
        config = replace(self.config, models=(), retry_max_tokens=None)
        with patch("chores_e1.experiment.exact_reference") as solve:
            from chores_e1.reference import ReferenceResult
            solve.return_value = ReferenceResult("milp", "skipped")
            first = run_experiment(config)
        with patch("chores_e1.experiment.lookup_ef1", return_value=[0, 1]):
            original = analyze_file(first.directory, published=False)
            enriched = analyze_file(first.directory)
        self.assertTrue(original.rows.gap.isna().all())
        self.assertEqual(enriched.rows.iloc[0].reference_origin, "milp")
        self.assertEqual(enriched.rows.iloc[0].gap, 0)
