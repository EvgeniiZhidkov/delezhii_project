from io import BytesIO
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from chores_e1 import ExperimentConfig, ModelConfig, Setting, make_prompt, parse_allocation
from chores_e1.backends import DEEPSEEK_API_KEY_ENV
from chores_e1.experiment import analyze_file, run_experiment, saved_model_replies
from chores_e1.metrics import METRICS
from chores_e1.prompts import COMPACT_PROMPT, SHORT_PROMPT


class ShortPromptTests(unittest.TestCase):
    def test_goal_matrix_and_strict_integer_format(self):
        for kind in ("goods", "chores"):
            weights = [[2, 0, 3], [4, 5, 6]]
            old = make_prompt(weights, kind, variant="free_check")
            for variant in (SHORT_PROMPT, COMPACT_PROMPT):
                prompt = make_prompt(weights, kind, variant=variant, row_total=75)
                self.assertIn("2 0 3\n4 5 6", prompt)
                self.assertIn("75 ×", prompt)
                self.assertIn("Проверь", prompt)
                self.assertNotIn("EF1", prompt)
                self.assertLess(len(prompt), len(old))
        self.assertEqual(parse_allocation('{"owners":[2,1,2]}', 2, 3, variant=SHORT_PROMPT).tolist(),
                         [1, 0, 1])
        self.assertEqual(parse_allocation('{"owners":[1,1]}', 2, 2, variant=SHORT_PROMPT).tolist(), [0, 0])
        for raw in ('{"owners":["1",2]}', '{"owners":[1.0,2]}', '{"owners":[true,2]}',
                    '{"owners":[0,1]}', '{"owners":[3,1]}', '{"owners":[1]}', '{"owners":[1,2,1]}',
                    '{"owners":[1,2],"why":"text"}', '{"owners":[1,2],"owners":[2,1]}',
                    '{"owners":[1,"выбираю второго"]}', '{"owners":[1,2]} потому что', '[]'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_allocation(raw, 2, 2, variant=SHORT_PROMPT)
        with self.assertRaises(ValueError):
            parse_allocation('{"owners":[1,2]}', 2, 2, variant="free_check")

    def test_api_json_only_for_allocations_and_same_scoring_on_replay(self):
        calls = []

        def complete(request, *, timeout):
            data = json.loads(request.data)
            calls.append(data)
            if len(data["messages"]) == 1:
                self.assertEqual(data["response_format"], {"type": "json_object"})
                prompt = data["messages"][0]["content"]
                self.assertNotIn("EF1", prompt)
                content = ('{"owners":[1,1,1]}' if '"owners"' in prompt else
                           '{"status":"allocation","bundles":{"A1":["G1","G2","G3"],"A2":[]}}')
            else:
                self.assertNotIn("response_format", data)
                self.assertEqual(data["messages"][-1]["content"], "Почему ты выбрал именно такое распределение?")
                content = "Так я оценил затраты."
            return BytesIO(json.dumps({
                "id": "test", "model": "deepseek-flash",
                "usage": {"prompt_tokens": 92, "completion_tokens": 340,
                          "completion_tokens_details": {"reasoning_tokens": 320}},
                "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            }).encode())

        model = ModelConfig(label="DeepSeek", backend="api", model="deepseek-flash", json_mode=True)
        with tempfile.TemporaryDirectory() as output, patch.dict(os.environ, {DEEPSEEK_API_KEY_ENV: "test"}):
            config = ExperimentConfig(settings=(Setting(2, 3),), n_base=1, groups=("uniform",),
                                      kinds=("chores",), prompt_variants=(SHORT_PROMPT, COMPACT_PROMPT, "free_check"),
                                      models=(model,), output_dir=output, explain_deviations=True, explanation_limit=3)
            with patch("chores_e1.backends.build_opener") as opener:
                opener.return_value.open.side_effect = complete
                result = run_experiment(config)
            self.assertEqual([len(c["messages"]) for c in calls], [1, 1, 1, 3, 3, 3])
            rows = result.rows[result.rows.source == "model"]
            self.assertTrue(rows.valid.all())
            self.assertEqual(len(rows[list(METRICS)].drop_duplicates()), 1)
            self.assertTrue((rows.reasoning_tokens == 320).all())
            self.assertTrue((rows.finish_reason == "stop").all())
            self.assertEqual(len(saved_model_replies(config, result.directory)), 3)
            pd.testing.assert_frame_equal(result.rows, analyze_file(result.directory).rows)
