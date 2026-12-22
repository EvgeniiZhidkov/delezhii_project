import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[2]


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.output = Path(temporary.name)
        subprocess.run(
            [sys.executable, str(ROOT / "site" / "build_site.py"), "--output", str(cls.output)],
            cwd=ROOT,
            check=True,
        )

    def test_fallback_contains_interactive_and_report_runs(self):
        files = json.loads((self.output / "data.json").read_bytes())["files"]
        filenames = {Path(path).name for path in files}
        self.assertTrue({"results.csv", "scaling_summary.csv", "no_efx_chores.csv"} <= filenames)
        tracked = set(subprocess.check_output(
            ["git", "ls-files", "-z", "--", "runs/"], cwd=ROOT, text=True,
        ).split("\0"))
        self.assertTrue(set(files) <= tracked)
        for path in files:
            self.assertEqual((self.output / path).read_bytes(), (ROOT / path).read_bytes())

    def test_archive_task_types(self):
        data = json.loads((self.output / "data.json").read_bytes())
        profiles = data["profiles"]
        self.assertEqual(set(profiles), {str(Path(path).parent) for path in data["files"]})
        combined = "runs/e1_10sizes-3x6-to-10x50_150matrices_deepseek-flash_combined_20261209"
        self.assertEqual(profiles[combined]["kinds"], ["chores"])
        self.assertEqual(profiles["runs/3x6_5matrices_gpt-6.1-sol_4prompts"]["kinds"], ["chores", "goods"])
        self.assertTrue(profiles["runs/legacy_3x6_100matrices_algorithms"]["heuristic"])
        html = (self.output / "index.html").read_text()
        self.assertIn('id="archive-domain"', html)
        self.assertIn('data-sort="domain"', html)

    def test_page_loads_assets_versioned_by_content(self):
        script = (self.output / "app.js").read_bytes()
        scaling = (self.output / "scaling.js").read_bytes()
        stylesheet = (self.output / "style.css").read_bytes()
        payload = (self.output / "data.json").read_bytes()
        shared = (self.output / "shared.js").read_bytes()
        examples = (self.output / "examples.js").read_bytes()
        compare = (self.output / "compare.js").read_bytes()
        revision = hashlib.sha256(
            payload + script + scaling + stylesheet + shared + examples + compare
        ).hexdigest()[:12]
        html = (self.output / "index.html").read_text(encoding="utf-8")

        self.assertIn(f'src="app-{revision}.js" data-results="data-{revision}.json"', html)
        for name in ("run.html", "scaling.html"):
            self.assertIn(f'src="scaling-{revision}.js"', (self.output / name).read_text())
        self.assertIn(f'href="style-{revision}.css"', html)
        self.assertEqual((self.output / f"app-{revision}.js").read_bytes(), script)
        self.assertEqual((self.output / f"scaling-{revision}.js").read_bytes(), scaling)
        self.assertEqual((self.output / f"style-{revision}.css").read_bytes(), stylesheet)
        self.assertEqual((self.output / f"data-{revision}.json").read_bytes(), payload)

    def test_comparison_links_and_controls(self):
        for name in ("index", "compare"):
            html = (self.output / f"{name}.html").read_text()
            self.assertLess(html.index('src="compare-'), html.index('src="app-'))
        self.assertIn('id="pair-start" disabled', (self.output / "index.html").read_text())
        self.assertIn('id="compare-run"', (self.output / "run.html").read_text())
        comparison = (self.output / "compare.html").read_text()
        for control in ("pair-a", "pair-b", "method-a", "method-b", "pair-kind", "pair-size",
                        "pair-group", "pair-metric", "pair-metrics", "pair-sizes"):
            self.assertEqual(comparison.count(f'id="{control}"'), 1)

    def test_sections_have_dedicated_pages(self):
        sections = {
            "compare": "pair-metrics", "index": "archive-rows", "run": "run-results", "project": "method",
            "examples": "example-toggle", "data": "paper", "scaling": "scaling-run",
        }
        for page, section in sections.items():
            with self.subTest(page=page):
                html = (self.output / f"{page}.html").read_text()
                self.assertEqual(html.count("<h1"), 1)
                self.assertEqual(html.count('aria-current="page"'), 1)
                for other, marker in sections.items():
                    self.assertEqual(f'id="{marker}"' in html, page == other)
                self.assertEqual('data-results=' in html, page in {"index", "run", "scaling", "compare"})
                if page in {"run", "scaling"}:
                    self.assertIn('href="project.html#method"', html)
                self.assertNotIn("EFX+", html)
        self.assertIn('Число предметов <var>m</var>', (self.output / "scaling.html").read_text())
        self.assertIn('id="experiment"', (self.output / "project.html").read_text())
        for filename in ("app.js", "scaling.js"):
            self.assertNotIn("EFX+", (self.output / filename).read_text())

    def test_page_links_and_anchors_resolve(self):
        import re
        from urllib.parse import urlsplit
        for path in self.output.glob("*.html"):
            html = path.read_text()
            for href in re.findall(r'(?:href|src)="([^"]+)"', html):
                link = urlsplit(href)
                if link.scheme:
                    continue
                target = self.output / link.path if link.path else path
                if target.is_dir():
                    target /= "index.html"
                self.assertTrue(target.is_file(), f"{path.name} -> {href}")
                if link.fragment:
                    self.assertIn(f'id="{link.fragment}"', target.read_text())

    def test_fallback_excludes_journals_and_source_snapshots(self):
        self.assertFalse(list(self.output.rglob("journal.jsonl")))
        self.assertFalse(list(self.output.rglob("source/")))

    def test_builder_is_excluded_from_published_files(self):
        self.assertFalse((self.output / "build_site.py").exists())

    def test_public_export_excludes_run_metadata(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "results.csv").write_text(
                "setting,base_id,group,kind,method,ef1,usage,format_error\n"
                "3×6,0,paper,goods,Round-Robin,True,internal,internal\n",
                encoding="utf-8",
            )
            subprocess.run(
                [sys.executable, str(ROOT / "site" / "export_results.py"), str(folder)],
                check=True,
            )
            with (folder / "public_results.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows, [{
                "setting": "3×6", "base_id": "0", "group": "paper", "kind": "goods",
                "method": "Round-Robin", "ef1": "True",
            }])
            self.assertFalse((folder / "model_details.json").exists())

    def test_model_export_keeps_the_logged_prompt_and_resolved_model(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "results.csv").write_text(
                "setting,base_id,group,kind,source,method,repeat\n"
                "3×6,0,paper,goods,model,Codex,1\n",
                encoding="utf-8",
            )
            trial = {"setting": "3×6", "base_id": 0, "group": "paper", "kind": "goods",
                     "source": "model", "method": "Codex", "repeat": 1, "prompt": "Распредели блага.\n",
                     "backend": {"resolved_models": ["actual-model"], "raw": "private answer"}}
            (folder / "journal.jsonl").write_text(json.dumps(trial) + "\n", encoding="utf-8")
            subprocess.run(
                [sys.executable, str(ROOT / "site" / "export_results.py"), str(folder)],
                check=True,
            )
            details = json.loads((folder / "model_details.json").read_text(encoding="utf-8"))
            self.assertEqual(details, {
                "model_names": {"Codex": "actual-model"},
                "prompts": [{"setting": "3×6", "base_id": 0, "group": "paper", "kind": "goods",
                             "method": "Codex", "text": "Распредели блага.\n"}],
            })

    def test_public_export_computes_joint_fairness_for_each_allocation(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "results.csv").write_text(
                "setting,base_id,group,kind,method,ef1,efx,sd_ef1\n"
                "3×6,0,paper,goods,DeepSeek,True,True,True\n"
                "3×6,1,paper,goods,DeepSeek,True,False,True\n"
                "3×6,0,paper,chores,Round-Robin,True,True,\n",
                encoding="utf-8",
            )
            subprocess.run(
                [sys.executable, str(ROOT / "site" / "export_results.py"), str(folder)],
                check=True,
            )
            with (folder / "public_results.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([(row["efx_sd_ef1"], row["all_fair"]) for row in rows],
                             [("True", "True"), ("False", "False"), ("", "")])
