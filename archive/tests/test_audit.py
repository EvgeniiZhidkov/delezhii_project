from dataclasses import replace
from io import BytesIO
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from chores_e1.backends import DEEPSEEK_API_KEY_ENV
from chores_e1.config import ExperimentConfig, ModelConfig, Setting
from chores_e1.ef1_opt import solve_ef1
from chores_e1.experiment import analyze_file, run_experiment, saved_model_replies
from chores_e1.metrics import allocation_scores
from chores_e1.plotting import radar_table
from chores_e1.reference import exact_reference


class AuditTests(unittest.TestCase):
    def test_milp_matches_enumeration(self):
        for seed in range(6):
            w = np.random.default_rng(seed).integers(0, 6, size=(3, 6))
            for kind in ("goods", "chores"):
                ref = exact_reference(w, kind)
                owners = solve_ef1(w, kind)
                score = allocation_scores(w, owners, kind)
                self.assertAlmostEqual(score["d"][0], 0)
                self.assertAlmostEqual(score["total"][0], ref.best_total)
                self.assertIsNone(solve_ef1(w, kind, time_limit=0))

    def test_retry_resume_and_denominators(self):
        calls = []

        def complete(request, *, timeout):
            payload = json.loads(request.data)
            calls.append(payload["max_tokens"])
            truncated = payload["max_tokens"] == 10
            return BytesIO(json.dumps({
                "id": "test", "model": "deepseek-flash", "usage": {"completion_tokens": 10},
                "choices": [{"message": {"content": "{" if truncated else '{"owners":[1,2]}'},
                             "finish_reason": "length" if truncated else "stop"}],
            }).encode())

        model = ModelConfig(label="Flash", model="deepseek-flash", backend="api", max_tokens=10)
        with tempfile.TemporaryDirectory() as output, patch.dict("os.environ", {DEEPSEEK_API_KEY_ENV: "test"}), \
                patch("chores_e1.backends.build_opener") as opener:
            opener.return_value.open.side_effect = complete
            config = ExperimentConfig(settings=(Setting(2, 2),), n_base=1, groups=("uniform",),
                                      models=(model,), prompt_variants=("free_check_short",),
                                      kinds=("goods",), output_dir=output)
            first = run_experiment(config)
            retry = replace(config, retry_max_tokens=100, jobs=2)
            self.assertFalse(saved_model_replies(retry, first.directory))
            final = run_experiment(retry, resume_from=first.directory)
            resumed = run_experiment(retry, resume_from=final.directory)
            self.assertEqual(calls, [10, 100])
            pd.testing.assert_frame_equal(resumed.rows, analyze_file(final.directory).rows)
            self.assertTrue(final.rows.iloc[-1].retested)
            self.assertTrue(final.rows.iloc[-1].valid)
            self.assertEqual(final.rows.iloc[-1].initial_finish_reason, "length")
            combined = replace(final, rows=pd.concat([first.rows, final.rows]))
            for valid_only in (False, True):
                stats = radar_table(combined, metrics=("valid", "ef1"), valid_only=valid_only)
                rates = stats[stats.method == final.rows.iloc[-1].method].set_index("metric")["mean"]
                self.assertEqual(rates["valid"], 0.5)
                self.assertEqual(rates["ef1"], 1 if valid_only else 0.5)

    def test_retrospective_uses_only_missing_final_answers(self):
        from pathlib import Path
        import shutil
        from unittest.mock import Mock
        from chores_e1.backends import BackendReply
        from chores_e1.review_archive import missing, request_missing

        source = next((Path(__file__).resolve().parents[2] / "runs").glob("*deepseek-flash_combined_20261209"))
        with tempfile.TemporaryDirectory() as output:
            folder = Path(output)
            for name in ("public_results.csv", "answers.jsonl", "explanations.jsonl"):
                shutil.copyfile(source / name, folder / name)
            cases = list(missing(folder))
            self.assertEqual(len(cases), 9)
            backend = Mock()
            backend.explain.return_value = BackendReply(raw="Ответ", finish_reason="stop")
            model = ModelConfig(label="Flash", model="deepseek-flash", backend="api")
            request_missing(folder, cases, model, backend)
            self.assertEqual(backend.explain.call_count, 9)
            self.assertFalse(list(missing(folder)))
            for call in backend.explain.call_args_list:
                self.assertEqual(call.args[0], "Почему ты выбрал именно такое распределение?")
