"""Exercise subprocess handling with a fake CLI; never contact a model."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from chores_e1.backends import CodexBackend
from chores_e1.config import ExperimentConfig, ModelConfig, Setting
from chores_e1.diagnostics import explain_allocations
from chores_e1.experiment import analyze_file, run_experiment


class BackendTests(unittest.TestCase):
    def make_cli(self, root, body):
        path = root / "fake-codex"
        path.write_text(f"#!{sys.executable}\n" + '''import json,os,sys,time
from pathlib import Path
if '--version' in sys.argv:
 print('fixture-cli 1.0'); sys.exit(0)
if 'login' in sys.argv:
 print('Logged in using ChatGPT'); sys.exit(0)
''' + body, encoding="utf-8")
        path.chmod(0o700)
        return path

    def test_fresh_profile_complete_answer_and_model_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            auth_home = root / "original-home"
            auth_home.mkdir()
            (auth_home / "auth.json").write_text('{"fixture":"not-a-real-credential"}')
            (auth_home / "config.toml").write_text('some_user_config = true')
            executable = self.make_cli(root, '''
home = Path(os.environ['CODEX_HOME'])
assert home != Path(''' + repr(str(auth_home)) + ''')
assert (home/'auth.json').is_file()
assert not (home/'config.toml').exists()
assert 'OPENAI_API_KEY' not in os.environ
assert '--ignore-user-config' in sys.argv and '--ignore-rules' in sys.argv
assert sys.stdin.read() == 'fixture prompt'
reply = Path(sys.argv[sys.argv.index('--output-last-message')+1])
reply.write_text('fixture response')
sessions = home/'sessions'; sessions.mkdir()
(sessions/'rollout.jsonl').write_text(json.dumps({'type':'turn_context','payload':{'model':'fixture-model'}})+'\\n')
print(json.dumps({'type':'turn.completed','usage':{'input_tokens':3,'output_tokens':2}}))
''')
            call = root / "call"
            with patch.dict(os.environ, {"CODEX_HOME": str(auth_home), "OPENAI_API_KEY": "fixture-ignored"}):
                backend = CodexBackend(str(executable))
                reply = backend("fixture prompt", ModelConfig(), call)
            self.assertIsNone(reply.error)
            self.assertEqual(reply.raw, "fixture response")
            self.assertEqual(reply.resolved_models, ["fixture-model"])
            self.assertEqual(reply.usage["input_tokens"], 3)
            self.assertTrue((call / "stdout.jsonl").is_file())
            self.assertTrue((call / "sessions" / "rollout.jsonl").is_file())
            self.assertFalse(list(call.rglob("auth.json")))

    def test_tool_violation_and_timeout_keep_diagnostics(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            executable = self.make_cli(root, '''
print(json.dumps({'type':'item.completed','item':{'type':'command_execution'}}),flush=True)
print(json.dumps({'type':'turn.completed'}),flush=True)
''')
            backend = CodexBackend(str(executable))
            reply = backend("prompt", ModelConfig(), root / "violation")
            self.assertIn("политика", reply.error)
            self.assertIsNone(reply.raw)
            self.assertIn("command_execution", (root / "violation" / "stdout.jsonl").read_text())
            executable = self.make_cli(root, '''
print('started fixture',flush=True)
time.sleep(2)
''')
            reply = CodexBackend(str(executable))("prompt", ModelConfig(timeout=0.1), root / "timeout")
            self.assertIn("Таймаут", reply.error)
            self.assertIn("started fixture", (root / "timeout" / "stdout.jsonl").read_text())

    def test_parallel_failure_stops_active_cli_and_saves_diagnostics(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            executable = self.make_cli(root, '''
call = Path(sys.argv[sys.argv.index('--output-last-message')+1]).parent
if call.name == '000005':
    deadline = time.monotonic() + 5
    while not (call.parent/'000009'/'started').exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    sys.exit(15)
print('started fixture', flush=True)
(call/'started').touch()
time.sleep(20)
''')
            config = ExperimentConfig(settings=(Setting(2, 2),), n_base=2, groups=("uniform",),
                                      models=(ModelConfig(),), jobs=2, output_dir=str(root / "runs"))
            started = time.monotonic()
            with patch.dict(os.environ, {"CODEX_HOME": str(root)}), self.assertRaisesRegex(RuntimeError, "кодом 15"):
                run_experiment(config, backend=CodexBackend(str(executable)))
            self.assertLess(time.monotonic() - started, 10)
            run, = (root / "runs").iterdir()
            self.assertEqual({path.name for path in (run / "calls").iterdir()}, {"000005", "000009"})
            cancelled = run / "calls" / "000009"
            self.assertIn("started fixture", (cancelled / "stdout.jsonl").read_text())
            self.assertEqual(json.loads((cancelled / "metadata.json").read_text())["error"], "Запрос отменён")
            self.assertFalse(analyze_file(run, allow_partial=True).complete)

    def test_deviation_forks_the_saved_answer_and_keeps_scores(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            executable = self.make_cli(root, '''
home = Path(os.environ['CODEX_HOME'])
answer = Path(sys.argv[sys.argv.index('--output-last-message')+1])
sessions = home / 'sessions'
position = answer.parent.name
prompt = sys.stdin.read()
if 'fork' in sys.argv:
    assert sys.argv[-2:] == ['original-' + position, '-']
    assert (sessions / 'rollout.jsonl').read_text() == 'history ' + position
    if position == '000009':
        sys.exit(12)
    assert 'Нарушен формат ответа' in prompt
    assert 'Объясни распределение из своего предыдущего сообщения' in prompt
    thread = 'branch-' + position
    answer.write_text('Я назначил позицию дважды.', encoding='utf-8')
else:
    assert not sessions.exists()
    sessions.mkdir()
    (sessions / 'rollout.jsonl').write_text('history ' + position)
    thread = 'original-' + position
    answer.write_text('invalid JSON')
print(json.dumps({'type':'thread.started','thread_id':thread}))
print(json.dumps({'type':'turn.completed','usage':{'input_tokens':3,'output_tokens':2}}))
''')
            config = ExperimentConfig(settings=(Setting(2, 2),), n_base=1, groups=("uniform",),
                                      models=(ModelConfig(),), explanation_limit=1, explain_deviations=True,
                                      output_dir=str(root / "runs"))
            with patch.dict(os.environ, {"CODEX_HOME": str(root)}):
                backend = CodexBackend(str(executable))
                result = run_experiment(config, backend=backend)
                self.assertEqual(result.deviation_report.name, "deviation_explanations.jsonl")
                first, = map(json.loads, result.deviation_report.read_text().splitlines())
                self.assertEqual(first["session_id"], "branch-000005")
                self.assertEqual(first["messages"][1]["content"], "invalid JSON")
                self.assertEqual(first["messages"][3]["content"], "Я назначил позицию дважды.")
                self.assertFalse(first["checks"]["valid"])
                original = result.directory / "calls" / "000005" / "sessions" / "rollout.jsonl"
                self.assertEqual(original.read_text(), "history 000005")
                journal = result.directory / "journal.jsonl"
                scored = result.directory / "results.csv"
                before = journal.read_bytes(), scored.read_bytes()
                replayed = analyze_file(result.directory)
                failed = explain_allocations(replayed, trial=9, backend=backend)
                self.assertNotEqual(failed, result.deviation_report)
                failure, = map(json.loads, failed.read_text().splitlines())
                self.assertIn("кодом 12", failure["error"])
                self.assertEqual(len(failure["messages"]), 3)
                self.assertTrue(replayed.complete)
                self.assertTrue(replayed.rows.equals(result.rows))
                self.assertEqual(before, (journal.read_bytes(), scored.read_bytes()))


if __name__ == "__main__":
    unittest.main()
