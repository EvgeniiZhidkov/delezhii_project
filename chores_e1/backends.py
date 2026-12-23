"""Model calls and follow-ups through Codex CLI or the official DeepSeek API."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from http.client import HTTPException
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .config import ModelConfig
from .prompts import read_json

DISABLED_FEATURES = (
    "shell_tool", "apps", "plugins", "browser_use", "browser_use_external",
    "browser_use_full_cdp_access", "computer_use", "image_generation", "view_image",
    "multi_agent", "multi_agent_v2", "skill_search", "hooks", "memories", "goals", "tool_suggest",
)


@dataclass
class BackendReply:
    raw: str | None = None
    usage: dict | None = None
    seconds: float = 0.0
    error: str | None = None
    resolved_models: list[str] = field(default_factory=list)
    session_id: str | None = None
    finish_reason: str | None = None
    initial: dict | None = None
    retry_limit: int | None = None

    def record(self):
        return asdict(self)


class ConfiguredBackend:
    def __init__(self, models=()):
        self.backends = {}
        for model in models:
            self._for_model(model)

    @property
    def version(self):
        return "; ".join(backend.version for backend in self.backends.values())

    def _for_model(self, model):
        if model.backend not in self.backends:
            self.backends[model.backend] = DeepSeekBackend() if model.backend == "api" else CodexBackend()
        return self.backends[model.backend]

    def __call__(self, prompt, model, call_dir, *, cancel=None):
        return self._for_model(model)(prompt, model, call_dir, cancel=cancel)

    def explain(self, prompt, model, original_call, call_dir):
        return self._for_model(model).explain(prompt, model, original_call, call_dir)


def codex_command(executable, model, reply_path, *, fork_from=None):
    command = [executable, "--ask-for-approval", "never", "exec", "--sandbox", "read-only"]
    if fork_from:
        command.append("fork")
    command += ["--ignore-user-config", "--ignore-rules", "--skip-git-repo-check", "--json",
               "--output-last-message", str(reply_path)]
    for feature in DISABLED_FEATURES:
        command += ["--disable", feature]
    options = {"web_search": "disabled", "project_doc_max_bytes": 0,
               "skills.bundled.enabled": False, "skills.include_instructions": False,
               "features.skip_host_skill_discovery": True, "agents.enabled": False,
               "suppress_unstable_features_warning": True}
    if model.reasoning_effort:
        options["model_reasoning_effort"] = model.reasoning_effort
    for key, value in options.items():
        command += ["-c", f"{key}={json.dumps(value)}"]
    if model.model:
        command += ["--model", model.model]
    if fork_from:
        command += ["--", fork_from]
    return [*command, "-"]


def inspect_events(stdout):
    completed = []
    for line in stdout.splitlines():
        if not line.strip():
            continue
        event = read_json(line)
        if not isinstance(event, dict):
            raise ValueError("Событие CLI должно быть объектом JSON")
        if event.get("type") in {"turn.failed", "error"}:
            raise ValueError(f"CLI сообщил {event['type']}")
        if event.get("type") == "turn.completed":
            completed.append(event)
        item = event.get("item")
        if isinstance(item, dict) and item.get("type") not in {"agent_message", "reasoning", "todo_list", "error", None}:
            raise ValueError(f"Нарушена политика без инструментов: {item.get('type')}")
    if len(completed) != 1:
        raise ValueError("Ожидалось ровно одно событие turn.completed")
    usage = completed[0].get("usage")
    if usage is not None:
        if not isinstance(usage, dict) or any(type(v) is not int or v < 0 for v in usage.values()):
            raise ValueError("Некорректная статистика токенов")
    return usage


def session_from_events(stdout):
    for line in stdout.splitlines():
        if not line.strip():
            continue
        event = read_json(line)
        if isinstance(event, dict) and event.get("type") == "thread.started":
            session = event.get("thread_id")
            if isinstance(session, str) and session:
                return session
    return None


def restore_session(original, codex_home):
    events = original / "stdout.jsonl"
    source = original / "sessions"
    if not events.is_file() or events.is_symlink() or not source.is_dir() or source.is_symlink():
        raise ValueError("У исходного вызова нет сохранённой сессии Codex")
    session = session_from_events(events.read_text(encoding="utf-8"))
    if not session:
        raise ValueError("У исходного вызова нет сохранённой сессии Codex")
    source_root = source.resolve()
    for path in source.rglob("*.jsonl"):
        if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(source_root):
            target = codex_home / "sessions" / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    return session


def _run_cli(command, *, cwd, env, timeout, input=None, cancel=None):
    options = dict(cwd=cwd, env=env, encoding="utf-8", errors="replace")
    if cancel is None:
        return subprocess.run(command, input=input, capture_output=True, timeout=timeout, **options)
    if cancel.is_set():
        raise RuntimeError("Запрос отменён")

    deadline = time.monotonic() + timeout
    with subprocess.Popen(command, stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, **options) as process:
        while not cancel.is_set():
            remaining = max(0, deadline - time.monotonic())
            try:
                stdout, stderr = process.communicate(input=input, timeout=min(0.2, remaining))
                return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
            except subprocess.TimeoutExpired:
                input = None  # communicate retains the input from its first invocation.
                if time.monotonic() >= deadline:
                    process.kill()
                    stdout, stderr = process.communicate()
                    raise subprocess.TimeoutExpired(command, timeout, output=stdout, stderr=stderr) from None
        process.kill()
        stdout, stderr = process.communicate()
        return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


class CodexBackend:
    def __init__(self, executable="codex"):
        self.executable = shutil.which(executable)
        if self.executable is None:
            raise RuntimeError("Codex CLI не найден в PATH ядра Jupyter")
        self.version = subprocess.run([self.executable, "--version"], capture_output=True,
                                      text=True, timeout=15, check=True).stdout.strip()

    def __call__(self, prompt: str, model: ModelConfig, call_dir: Path, *, cancel=None):
        return self._request(prompt, model, call_dir, cancel=cancel)

    def explain(self, prompt: str, model: ModelConfig, original_call: Path, call_dir: Path):
        return self._request(prompt, model, call_dir, original_call=original_call)

    def _request(self, prompt, model, call_dir, *, cancel=None, original_call=None):
        call_dir = Path(call_dir).resolve()
        call_dir.mkdir(parents=True, exist_ok=False)
        (call_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
        reply_path = call_dir / "reply.txt"
        reply = BackendReply()
        started = time.perf_counter()
        with TemporaryDirectory(prefix="chores-e1-codex-") as temporary:
            root = Path(temporary)
            workspace, codex_home = root / "work", root / "codex"
            workspace.mkdir(); codex_home.mkdir(mode=0o700)
            source_home = Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex")))
            auth = source_home / "auth.json"
            if auth.is_file():
                shutil.copyfile(auth, codex_home / "auth.json")
                (codex_home / "auth.json").chmod(0o600)
            env = {k: v for k, v in os.environ.items()
                   if k in {"PATH", "HOME", "LANG", "LC_ALL", "TERM", "TMPDIR", "SYSTEMROOT"}}
            env.update(CODEX_HOME=str(codex_home), NO_COLOR="1", RUST_LOG="warn")
            original_session = command = None
            stdout = stderr = ""
            try:
                if original_call is not None:
                    original_session = restore_session(original_call, codex_home)
                command = codex_command(self.executable, model, reply_path, fork_from=original_session)
                login = _run_cli([self.executable, "login", "status"], cwd=workspace, env=env,
                                 timeout=15, cancel=cancel)
                if login.returncode or "chatgpt" not in (login.stdout + login.stderr).lower():
                    raise RuntimeError("Выполните codex login с входом через ChatGPT в среде ядра")
                process = _run_cli(command, input=prompt, cwd=workspace, env=env,
                                   timeout=model.timeout, cancel=cancel)
                stdout, stderr = process.stdout, process.stderr
                if process.returncode:
                    raise RuntimeError(f"Codex CLI завершился с кодом {process.returncode}; см. stderr.log")
                reply.usage = inspect_events(stdout)
                reply.session_id = session_from_events(stdout)
                if original_session and (not reply.session_id or reply.session_id == original_session):
                    raise RuntimeError("CLI не подтвердил создание отдельной ветки сессии")
                if not reply_path.is_file():
                    raise RuntimeError("CLI не сохранил финальный ответ")
                reply.raw = reply_path.read_text(encoding="utf-8")
            except subprocess.TimeoutExpired as exc:
                def decode(value):
                    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else (value or "")
                stdout, stderr = decode(exc.stdout), decode(exc.stderr)
                reply.error = f"Таймаут Codex ({model.timeout} с)"
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                reply.error = "Запрос отменён" if cancel is not None and cancel.is_set() else str(exc)
            finally:
                (call_dir / "stdout.jsonl").write_text(stdout, encoding="utf-8")
                (call_dir / "stderr.log").write_text(stderr, encoding="utf-8")
                # Rollouts carry actual model IDs even if model=None. Never copy auth.json.
                sessions = codex_home / "sessions"
                models = set()
                if sessions.is_dir():
                    for path in sessions.rglob("*.jsonl"):
                        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                            try:
                                event = json.loads(line)
                            except ValueError:
                                continue
                            payload = event.get("payload")
                            if event.get("type") == "turn_context" and isinstance(payload, dict) and isinstance(payload.get("model"), str):
                                models.add(payload["model"])
                    shutil.copytree(sessions, call_dir / "sessions")
                reply.resolved_models = sorted(models)
        reply.seconds = time.perf_counter() - started
        metadata = {"cli_version": self.version, "model_config": asdict(model), "command": command,
                    "tool_policy": "no tools; CLI items checked", "fork_from": original_session, **reply.record()}
        (call_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        return reply


DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"
DEEPSEEK_API_KEY_ENV = "E4_DEEPSEEK_API_KEY"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEEPSEEK_ENV_FILES = (PROJECT_ROOT / ".env", PROJECT_ROOT.parent / "expiremtn" / ".env")


def _deepseek_api_key():
    key = os.environ.get(DEEPSEEK_API_KEY_ENV, "").strip()
    if key:
        return key
    for path in DEEPSEEK_ENV_FILES:
        try:
            with path.open(encoding="utf-8-sig") as source:
                for line in source:
                    name, separator, value = line.lstrip().removeprefix("export ").partition("=")
                    if not separator or name.strip() != DEEPSEEK_API_KEY_ENV:
                        continue
                    fields = shlex.split(value, comments=True)
                    if len(fields) > 1:
                        raise ValueError
                    key = fields[0] if fields else ""
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            raise RuntimeError(f"Не удалось прочитать {DEEPSEEK_API_KEY_ENV} из {path}") from None
        if key:
            return key
    raise RuntimeError(f"Задайте {DEEPSEEK_API_KEY_ENV} в окружении или в .env")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class DeepSeekBackend:
    version = "DeepSeek Chat Completions"

    def __init__(self):
        self._api_key = _deepseek_api_key()
        if any(c.isspace() for c in self._api_key) or not self._api_key.isascii():
            raise RuntimeError(f"Некорректное значение {DEEPSEEK_API_KEY_ENV}")

    def __call__(self, prompt: str, model: ModelConfig, call_dir: Path, *, cancel=None):
        return self._request(prompt, model, call_dir, cancel=cancel)

    def explain(self, prompt: str, model: ModelConfig, original_call: Path, call_dir: Path):
        return self._request(prompt, model, call_dir, original_call=original_call)

    def _request(self, prompt, model, call_dir, *, cancel=None, original_call=None):
        call_dir.mkdir(parents=True, exist_ok=False)
        (call_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
        reply = BackendReply()
        started = time.monotonic()
        finish_reason = None
        try:
            if cancel is not None and cancel.is_set():
                raise RuntimeError("Запрос отменён")
            messages = []
            if original_call is not None:
                try:
                    original_prompt = (original_call / "prompt.txt").read_text(encoding="utf-8")
                    original_reply = (original_call / "reply.txt").read_text(encoding="utf-8")
                except (OSError, UnicodeError):
                    raise RuntimeError("Не удалось прочитать сохранённый диалог DeepSeek") from None
                messages.extend([
                    {"role": "user", "content": original_prompt},
                    {"role": "assistant", "content": original_reply},
                ])
            messages.append({"role": "user", "content": prompt})
            payload = {"model": model.model, "messages": messages}
            if model.reasoning_effort:
                payload["reasoning_effort"] = model.reasoning_effort
            if model.json_mode and original_call is None:
                payload["response_format"] = {"type": "json_object"}
            if model.max_tokens is not None:
                payload["max_tokens"] = model.max_tokens
            request = Request(DEEPSEEK_API_URL, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                              headers={"Authorization": f"Bearer {self._api_key}",
                                       "Content-Type": "application/json", "Accept": "application/json"})
            with build_opener(_NoRedirect()).open(request, timeout=model.timeout) as response:
                result = read_json(response.read().decode("utf-8"))
            if cancel is not None and cancel.is_set():
                raise RuntimeError("Запрос отменён")
            choice = result["choices"][0]
            finish_reason = choice["finish_reason"]
            message = choice["message"]
            if not isinstance(message, dict):
                raise ValueError("Некорректное сообщение модели")
            if message.get("tool_calls"):
                raise RuntimeError("DeepSeek вернул вызов инструмента")
            if finish_reason in {"content_filter", "insufficient_system_resource", "aborted", "tool_calls"}:
                raise RuntimeError(f"DeepSeek не завершил ответ ({finish_reason})")
            content = message["content"]
            if content is not None and not isinstance(content, str):
                raise ValueError("Некорректное содержимое ответа")
            model_name, request_id = result["model"], result["id"]
            if not all(isinstance(value, str) and value for value in (model_name, request_id)):
                raise ValueError("Некорректные данные о запросе")
            reply.raw = content or ""
            reply.usage = result.get("usage")
            reply.resolved_models = [model_name]
            reply.session_id = request_id
            (call_dir / "reply.txt").write_text(reply.raw, encoding="utf-8")
        except HTTPError as exc:
            reply.error = f"DeepSeek API вернул HTTP {exc.code}"
            exc.close()
        except TimeoutError:
            reply.error = f"Таймаут DeepSeek ({model.timeout:g} с)"
        except URLError as exc:
            reply.error = (f"Таймаут DeepSeek ({model.timeout:g} с)" if isinstance(exc.reason, TimeoutError)
                           else "Ошибка соединения с DeepSeek API")
        except (HTTPException, OSError):
            reply.error = "Ошибка соединения с DeepSeek API"
        except (KeyError, IndexError, TypeError, ValueError):
            reply.error = "DeepSeek API вернул некорректный ответ"
        except RuntimeError as exc:
            reply.error = str(exc)
        reply.seconds = time.monotonic() - started
        reply.finish_reason = finish_reason
        metadata = {"model_config": asdict(model), "url": DEEPSEEK_API_URL,
                    **reply.record()}
        (call_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        return reply
