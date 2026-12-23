from dataclasses import replace
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from chores_e1 import (ExperimentConfig, Setting, analyze_file, load_matrices,
                       matrix_path, prepare_matrices, run_experiment)


class MatrixFilesTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = ExperimentConfig(settings=(Setting(2, 3),), groups=("paper", "uniform"),
                                       n_base=2, seed=811, output_dir=str(self.root / "runs"))

    def test_prepare_once_then_run_and_replay_without_generator(self):
        path = prepare_matrices(self.config)
        original = path.read_bytes()
        config = replace(self.config, kinds=("chores",), jobs=4, prompt_variants=("free",))
        self.assertEqual(matrix_path(config), path)
        self.assertNotEqual(matrix_path(replace(config, seed=812)), path)
        self.assertNotEqual(matrix_path(replace(config, paper_lambda=10)), path)
        with patch("chores_e1.data.generate_instances", side_effect=AssertionError("regenerated")):
            self.assertEqual(prepare_matrices(config), path)
            rows = load_matrices(config)
            self.assertEqual(len(rows), 4)
            self.assertFalse(rows[0].weights.flags.writeable)
            result = run_experiment(config)
            snapshot = result.directory / "matrices.json"
            self.assertEqual(snapshot.read_bytes(), original)
            manifest = json.loads((result.directory / "manifest.json").read_text())
            self.assertEqual(manifest["matrices"]["sha256"], hashlib.sha256(original).hexdigest())
            path.unlink()
            self.assertTrue(analyze_file(result.directory).complete)
            run_experiment(config, resume_from=result.directory)
            snapshot.write_bytes(original + b" ")
            with self.assertRaisesRegex(ValueError, "отличается"):
                analyze_file(result.directory)

    def test_explicit_file_missing_mismatched_or_corrupt_fails_before_run(self):
        path = self.root / "custom.json"
        with self.assertRaises(FileNotFoundError):
            run_experiment(self.config, matrix_file=path)
        prepare_matrices(self.config, path)
        with self.assertRaisesRegex(ValueError, "Параметры"):
            run_experiment(replace(self.config, n_base=1), matrix_file=path)
        data = json.loads(path.read_text())
        data["matrices"][0]["weights"][0][0] += 1
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "Контрольная сумма"):
            prepare_matrices(self.config, path)
        self.assertFalse(Path(self.config.output_dir).exists())

    def test_all_shipped_configs_have_ready_inputs(self):
        root = Path(__file__).resolve().parents[2]
        with patch("chores_e1.data.generate_instances", side_effect=AssertionError("regenerated")):
            for name, count in (("pilot", 25), ("scaling", 1000), ("no_efx", 3)):
                config = ExperimentConfig.load(root / "configs" / f"{name}.json")
                self.assertEqual(len(load_matrices(config)), count)

    def test_published_inputs_match_saved_allocation_records(self):
        root = Path(__file__).resolve().parents[2]
        for filename, seed, n_base, groups in [
            ("*combined*/allocations.jsonl", 20261109, 5, ("paper", "uniform", "no_ef")),
            ("*3e3c680c/allocations.jsonl", 20261110, 1, ("paper", "uniform", "r=2", "r=10", "no_ef")),
        ]:
            config = replace(ExperimentConfig.load(root / "configs/scaling.json"),
                             seed=seed, n_base=n_base, groups=groups)
            inputs = load_matrices(config, root / matrix_path(config))
            actual = {instance.key: instance.weights.tolist() for instance in inputs}
            seen = set()
            with next((root / "runs").glob(filename)).open() as stream:
                for line in stream:
                    trial = json.loads(line)
                    key = (trial["setting"], trial["base_id"], trial["group"])
                    self.assertEqual(actual[key], trial["weights"])
                    seen.add(key)
            self.assertEqual(seen, set(actual))
