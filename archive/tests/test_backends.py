"""Exercise the CLI and API transports with local fixtures."""
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from chores_e1.backends import CodexBackend, DEEPSEEK_API_KEY_ENV, DeepSeekBackend, _deepseek_api_key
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
    assert prompt == 'Почему ты выбрал именно такое распределение?'
    if position == '000009':
        sys.exit(12)
    thread = 'branch-' + position
    answer.write_text('Я назначил позицию дважды.', encoding='utf-8')
else:
    assert not sessions.exists()
    sessions.mkdir()
    (sessions / 'rollout.jsonl').write_text('history ' + position)
    thread = 'original-' + position
    if position == '000009':
        answer.write_text(json.dumps({'status': 'allocation', 'bundles': {'A1': ['G1', 'G2'], 'A2': []}}))
    else:
        answer.write_text('invalid JSON')
print(json.dumps({'type':'thread.started','thread_id':thread}))
print(json.dumps({'type':'turn.completed','usage':{'input_tokens':3,'output_tokens':2}}))
''')
            config = ExperimentConfig(settings=(Setting(2, 2),), n_base=1, groups=("uniform",),
                                      models=(ModelConfig(),), prompt_variants=("free",),
                                      explanation_limit=1, explain_deviations=True,
                                      output_dir=str(root / "runs"))
            with patch.dict(os.environ, {"CODEX_HOME": str(root)}):
                backend = CodexBackend(str(executable))
                result = run_experiment(config, backend=backend)
                self.assertEqual(result.deviation_report.name, "deviation_explanations.jsonl")
                first, = map(json.loads, result.deviation_report.read_text().splitlines())
                self.assertEqual(first["session_id"], "branch-000005")
                self.assertEqual(first["messages"][1]["content"], "invalid JSON")
                self.assertEqual(first["messages"][2]["content"], "Почему ты выбрал именно такое распределение?")
                self.assertEqual(first["messages"][3]["content"], "Я назначил позицию дважды.")
                self.assertFalse(first["checks"]["valid"])
                self.assertIn("Нарушен формат ответа", first["reason"])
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
                self.assertTrue(failure["checks"]["valid"])
                self.assertFalse(failure["checks"]["ef1"])
                self.assertIn("Проверка EF1 не пройдена", failure["reason"])
                self.assertEqual(len(failure["messages"]), 3)
                self.assertTrue(replayed.complete)
                self.assertTrue(replayed.rows.equals(result.rows))
                self.assertEqual(before, (journal.read_bytes(), scored.read_bytes()))


class DeepSeekTests(unittest.TestCase):
    def test_api_run_and_followup_reconstruct_the_original_messages(self):
        requests = []
        allocation = '{"status":"allocation","bundles":{"A1":["G1","G2"],"A2":[]}}'

        def complete(request, *, timeout):
            self.assertEqual(request.full_url, "https://api.deepseek.com/chat/completions")
            self.assertEqual(request.get_header("Authorization"), "Bearer fixture-key")
            self.assertEqual(timeout, 180)
            payload = json.loads(request.data)
            self.assertEqual(set(payload), {"model", "messages", "max_tokens"})
            self.assertEqual(payload["model"], "deepseek-flash")
            self.assertEqual(payload["max_tokens"], 131_072)
            messages = payload["messages"]
            requests.append(messages)
            content = allocation if len(messages) == 1 else "Мой выбор объясняется оценками."
            finish_reason = "stop"
            if len(messages) == 1 and messages[0]["content"].startswith("Распредели неделимые блага."):
                content, finish_reason = "", "length"
            return BytesIO(json.dumps({
                "id": "test-response", "model": "deepseek-flash", "usage": {"prompt_tokens": 10},
                "choices": [{"message": {"content": content}, "finish_reason": finish_reason}],
            }).encode())

        model = ModelConfig(label="DeepSeek Flash", model="deepseek-flash", backend="api", max_tokens=131_072)
        with tempfile.TemporaryDirectory() as output, patch.dict(os.environ, {DEEPSEEK_API_KEY_ENV: "fixture-key"}):
            config = ExperimentConfig(settings=(Setting(2, 2),), n_base=1, groups=("uniform",),
                                      models=(model,), prompt_variants=("free",), output_dir=output,
                                      jobs=2, explain_deviations=True, explanation_limit=1)
            with patch("chores_e1.backends.build_opener") as opener:
                opener.return_value.open.side_effect = complete
                result = run_experiment(config)
                replayed = analyze_file(result.directory)
                report = explain_allocations(replayed, trial=9)
            self.assertTrue(replayed.complete)
            self.assertTrue(replayed.rows.equals(result.rows))
            self.assertEqual([len(messages) for messages in requests], [1, 1, 3, 3])
            for path, messages in zip((result.deviation_report, report), requests[2:]):
                entry, = map(json.loads, path.read_text().splitlines())
                self.assertEqual(entry["trial"], 9)
                original_call = result.directory / "calls" / f"{entry['trial']:06d}"
                self.assertEqual(messages, [
                    {"role": "user", "content": (original_call / "prompt.txt").read_text()},
                    {"role": "assistant", "content": allocation},
                    {"role": "user", "content": "Почему ты выбрал именно такое распределение?"},
                ])
                self.assertIn("Проверка EF1 не пройдена", entry["reason"])
                self.assertEqual(entry["messages"][:3], messages)
                metadata = (original_call / "metadata.json").read_text()
                self.assertIn('"prompt_tokens": 10', metadata)
                self.assertNotIn("fixture-key", metadata)

    def test_key_uses_environment_then_project_files(self):
        with tempfile.TemporaryDirectory() as output, patch.dict(os.environ, {}, clear=True):
            local = Path(output) / "e1.env"
            sibling = Path(output) / "e4.env"
            sibling.write_text(f'export {DEEPSEEK_API_KEY_ENV}="fixture-e4" # comment\n')
            with patch("chores_e1.backends.DEEPSEEK_ENV_FILES", (local, sibling)):
                self.assertEqual(_deepseek_api_key(), "fixture-e4")
                local.write_text(f"{DEEPSEEK_API_KEY_ENV}=fixture-local\n")
                self.assertEqual(_deepseek_api_key(), "fixture-local")
                with patch.dict(os.environ, {DEEPSEEK_API_KEY_ENV: "fixture-process"}):
                    self.assertEqual(_deepseek_api_key(), "fixture-process")

    def test_http_error_is_logged_without_the_response_body(self):
        model = ModelConfig(model="deepseek-flash", backend="api")
        with tempfile.TemporaryDirectory() as output, patch.dict(os.environ, {DEEPSEEK_API_KEY_ENV: "fixture-key"}):
            with patch("chores_e1.backends.build_opener") as opener:
                opener.return_value.open.side_effect = HTTPError(
                    "https://api.deepseek.com/chat/completions", 401, "Unauthorized", {}, BytesIO(b"fixture-key"))
                call = Path(output) / "000001"
                reply = DeepSeekBackend()("prompt", model, call)
            self.assertEqual(reply.error, "DeepSeek API вернул HTTP 401")
            self.assertNotIn("fixture-key", (call / "metadata.json").read_text())


if __name__ == "__main__":
    unittest.main()
