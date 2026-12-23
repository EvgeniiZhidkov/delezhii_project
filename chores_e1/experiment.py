"""Run E1 and replay saved raw answers through the current independent checker."""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import partial
import hashlib
from importlib.metadata import PackageNotFoundError, version
from itertools import islice
import json
from pathlib import Path
import platform
import re
import shutil
from threading import Event
from uuid import uuid4

import numpy as np
import pandas as pd

from .backends import BackendReply, CodexBackend, ConfiguredBackend
from .budget import BudgetBackend, with_budget
from .ef1_opt import lookup_ef1
from .nash import matrix_key
from .config import ExperimentConfig, ModelConfig
from .matrices import read_matrix_set
from .diagnostics import explain_allocations
from .evaluation import build_evaluation
from .metrics import allocation_scores, answer_metrics
from .prompts import (LEGACY_PROMPT_VARIANT, LEGACY_PROMPT_VERSION, PROMPT_VERSION,
                      make_prompt, model_method, parse_allocation, read_json)
from .reference import (ReferenceResult, exact_reference, greedy_chores, round_robin,
                        maximum_social_welfare, minimum_social_welfare,
                        REFERENCE_LABEL, RR_LABEL, MIN_SW_LABEL, MAX_SW_LABEL, MNW_LABEL)


@dataclass
class ExperimentResult:
    directory: Path
    config: ExperimentConfig
    rows: pd.DataFrame
    references: pd.DataFrame
    complete: bool = True
    deviation_report: Path | None = None


def emit(stream, record):
    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()


JOURNAL_SCHEMA = 4


def trial_plan(config, instances, *, schema=JOURNAL_SCHEMA):
    for instance in instances:
        for kind in config.kinds:
            yield instance, kind, "reference", 0, None, None
            if schema == 2:
                yield instance, kind, "heuristic", 0, None, None
            else:
                yield instance, kind, "round_robin", 0, None, None
                yield instance, kind, "social_welfare", 0, None, None
                if kind == "goods":
                    yield instance, kind, "mnw", 0, None, None
            for model in config.models:
                for repeat in range(1, config.repeats + 1):
                    for variant in config.prompt_variants:
                        yield instance, kind, "model", repeat, model, variant


def key_for(instance, kind, source, repeat, model, variant, *, schema=JOURNAL_SCHEMA):
    key = [*instance.key, kind, source, repeat, model.label if model else None]
    if schema >= 4 and source == "model":
        key.append(variant)
    return key


def score_record(record, instance, config, reference, evaluation=None):
    source, kind = record["source"], record["kind"]
    owners, format_error = record.get("owners"), None
    if source == "model":
        if record["backend"].get("error") is not None:
            return None
        try:
            owners = parse_allocation(record["backend"].get("raw"), instance.setting.n_agents,
                                      instance.setting.n_items, variant=record.get("prompt_variant"))
        except ValueError as exc:
            owners, format_error = None, str(exc)
    if source in {"reference", "mnw"} and owners is None:
        return None  # skipped oracle is not a failed allocation
    method = record["method"]
    if source == "reference":
        method = REFERENCE_LABEL
    elif source == "heuristic":
        method = RR_LABEL if kind == "goods" else MIN_SW_LABEL
    variant = record.get("prompt_variant", LEGACY_PROMPT_VARIANT) if source == "model" else None
    backend = record.get("backend", {})
    usage = backend.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    initial = backend.get("initial") or {}
    initial_limit = (record.get("model_config") or {}).get("max_tokens")
    first = initial or backend
    first_owners = owners
    if initial:
        try:
            first_owners = parse_allocation(first.get("raw"), *instance.weights.shape, variant=variant)
        except ValueError:
            first_owners = None
    initial_ef1 = None
    if backend:
        initial_ef1 = first_owners is not None and bool(allocation_scores(
            instance.weights, first_owners, kind, row_total=config.row_total, atol=config.atol)["d"][0] <= config.atol)
    metrics = answer_metrics(instance.weights, owners, kind, reference,
                             row_total=config.row_total, atol=config.atol, evaluation=evaluation)
    joint = metrics["efx"] and metrics["sd_ef1"]
    return {"matrix_id": matrix_key(instance.weights), "seed": config.seed,
            "reference_origin": record.get("reference_origin"),
            "initial_valid": first_owners is not None if backend else None, "initial_ef1": initial_ef1,
            "final_finish_reason": backend.get("finish_reason"),
            "final_output_tokens": usage.get("completion_tokens"),
            "retested": bool(initial) if backend else None,
            "initial_max_tokens": initial_limit,
            "initial_finish_reason": first.get("finish_reason"),
            "initial_prompt_tokens": (first.get("usage") or {}).get("prompt_tokens"),
            "initial_output_tokens": (first.get("usage") or {}).get("completion_tokens"),
            "final_max_tokens": backend.get("retry_limit") if initial else initial_limit,
            "setting": instance.setting.label, "n_agents": instance.setting.n_agents,
            "n_items": instance.setting.n_items, "base_id": instance.base_id, "group": instance.group,
            "kind": kind, "source": source, "method": method, "repeat": record["repeat"],
            "prompt_variant": variant,
            "reference_status": reference.status, "reference_certified": reference.certified,
            "format_error": format_error, "seconds": backend.get("seconds"),
            "usage": backend.get("usage"), "finish_reason": backend.get("finish_reason"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": details.get("reasoning_tokens"),
            "efx_sd_ef1": joint, "all_fair": joint and metrics["ef1"], **metrics}


def algorithm_answer(weights, kind, source, evaluation):
    if source == "round_robin":
        return round_robin(weights, kind), RR_LABEL
    if source == "social_welfare":
        if kind == "goods":
            return maximum_social_welfare(weights), MAX_SW_LABEL
        return minimum_social_welfare(weights), MIN_SW_LABEL
    if source == "mnw":
        return evaluation.nw_owners, MNW_LABEL
    raise ValueError(f"Неизвестный алгоритм: {source}")


def validate_reference(reference, instance, kind, config):
    """Validate a saved reference before using its totals during replay."""
    if reference.certified and (reference.status != "optimal" or reference.owners is None):
        raise ValueError("Несогласованный статус точного ориентира")
    if reference.owners is None:
        return
    checked = allocation_scores(instance.weights, reference.owners, kind,
                                row_total=config.row_total, atol=config.atol)
    if len(checked["d"]) != 1 or reference.best_d is None or reference.best_total is None:
        raise ValueError("Некорректная запись точного ориентира")
    if not np.isfinite([reference.best_d, reference.best_total]).all():
        raise ValueError("Неконечные показатели ориентира")
    if checked["d"][0] > reference.best_d + config.atol or not np.isclose(
        checked["total"][0], reference.best_total, rtol=0, atol=config.atol
    ):
        raise ValueError("Оценки ориентира не совпадают с сохранённым распределением")


def _run_name_token(value, fallback):
    return re.sub(r"[^A-Za-z0-9.-]+", "-", value).strip(".-")[:24] or fallback


def run_directory_name(config, timestamp, run_id):
    """Describe the run while keeping the timestamp and random suffix unique."""
    sizes = sorted((s.n_agents, s.n_items) for s in config.settings)
    first = f"{sizes[0][0]}x{sizes[0][1]}"
    last = f"{sizes[-1][0]}x{sizes[-1][1]}"
    size_scope = first if len(sizes) == 1 else f"{len(sizes)}sizes-{first}-to-{last}"
    matrix_count = len(sizes) * len(config.groups) * config.n_base
    matrix_label = "matrix" if matrix_count == 1 else "matrices"
    parts = ["e1", size_scope, f"{matrix_count}{matrix_label}"]
    if len(config.groups) == 1:
        parts.append(_run_name_token(config.groups[0], "group"))
    if config.models:
        if len(config.models) == 1:
            model = config.models[0]
            parts.append(_run_name_token(model.model or model.label, "model"))
        else:
            parts.append(f"{len(config.models)}models")
        prompts = config.prompt_variants
        parts.append(_run_name_token(prompts[0], "prompt") if len(prompts) == 1 else f"{len(prompts)}prompts")
    else:
        parts.append("algorithms")
    return "_".join([*parts, timestamp, run_id])


def _model_calls(config, plan):
    return [
        (position, make_prompt(instance.weights, kind, row_total=config.row_total, variant=variant), model)
        for position, (instance, kind, source, _, model, variant) in enumerate(plan, 1)
        if source == "model"
    ]


def saved_model_replies(config, directory, *, calls=None, matrix_file=None, matrix_hash=None, include_pending=False):
    """Load finished calls for the same protocol, including replies with format errors."""
    directory = Path(directory)
    manifest = read_json((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema"] != JOURNAL_SCHEMA or manifest["prompt_version"] != PROMPT_VERSION:
        raise ValueError("Версия журнала или промпта отличается от текущей")
    saved_config = ExperimentConfig.from_dict(manifest["config"])
    operational = ("jobs", "output_dir", "explain_deviations", "explanation_limit", "retry_max_tokens",
                   "api_budget_cny", "api_input_cny_per_million", "api_output_cny_per_million",
                   "api_input_limit", "explanation_input_limit", "explanation_max_tokens")
    if replace(saved_config, **{k: getattr(config, k) for k in operational}) != config:
        raise ValueError("Настройки эксперимента отличаются от сохранённого прогона")
    if calls is None or (matrix_hash is None and "matrices" in manifest):
        if matrix_file is None and "matrices" in manifest:
            matrix_file = directory / "matrices.json"
        instances, _, info = read_matrix_set(config, matrix_file)
        matrix_hash = info["sha256"]
        if calls is None:
            calls = _model_calls(config, trial_plan(config, instances))
    if "matrices" in manifest and manifest["matrices"]["sha256"] != matrix_hash:
        raise ValueError("Матрицы отличаются от сохранённого прогона")
    replies = {}
    for position, prompt, model in calls:
        call_dir = directory / "calls" / f"{position:06d}"
        path = call_dir / "metadata.json"
        if not path.is_file():
            continue
        metadata = read_json(path.read_text(encoding="utf-8"))
        if metadata["error"] is not None:
            continue
        if (ModelConfig(**metadata["model_config"]) != model
                or (call_dir / "prompt.txt").read_text(encoding="utf-8") != prompt):
            raise ValueError(f"Модель или промпт отличаются в сохранённом запросе {position}")
        if (call_dir / "reply.txt").read_text(encoding="utf-8") != metadata["raw"]:
            raise ValueError(f"Сохранённый ответ не совпадает с метаданными запроса {position}")
        first = _read_reply(metadata)
        retry = call_dir / "retry"
        if model.backend == "api" and first.finish_reason == "length":
            if config.retry_max_tokens and (retry / "metadata.json").is_file():
                saved = read_json((retry / "metadata.json").read_text(encoding="utf-8"))
                if saved["error"] is None:
                    if saved["model_config"].get("max_tokens") != config.retry_max_tokens:
                        raise ValueError(f"Лимит сохранённого повтора {position} отличается от retry_max_tokens")
                    if (ModelConfig(**saved["model_config"]) != replace(model, max_tokens=config.retry_max_tokens)
                            or (retry / "prompt.txt").read_text(encoding="utf-8") != prompt
                            or (retry / "reply.txt").read_text(encoding="utf-8") != saved["raw"]):
                        raise ValueError(f"Данные повтора запроса {position} не совпадают")
                    replies[position] = replace(_read_reply(saved), initial=first.record(),
                                                retry_limit=saved["model_config"]["max_tokens"])
                    continue
            if config.retry_max_tokens and not include_pending:
                continue
        replies[position] = first
    return replies


def _read_reply(metadata):
    return BackendReply(**{key: metadata[key] for key in BackendReply.__dataclass_fields__ if key in metadata})


def _model_replies(config, calls, backend, directory, reused):
    def call_dir(position):
        return directory / "calls" / f"{position:06d}"

    def pending_retry(model, reply):
        return (config.retry_max_tokens and model.backend == "api" and reply.error is None
                and reply.finish_reason == "length" and not reply.initial)

    def invoke(position, prompt, model):
        folder = call_dir(position)
        first = reused.get(position) or call(prompt, model, folder)
        if not pending_retry(model, first):
            return first
        final = call(prompt, replace(model, max_tokens=config.retry_max_tokens), folder / "retry")
        return replace(final, initial=first.record(), retry_limit=config.retry_max_tokens)

    if config.jobs == 1:
        call = backend
        for position, prompt, model in calls:
            yield prompt, invoke(position, prompt, model)
        return

    cancel = Event()
    call = partial(backend, cancel=cancel) if isinstance(backend, (CodexBackend, ConfiguredBackend, BudgetBackend)) else backend
    pool = ThreadPoolExecutor(max_workers=config.jobs)
    ready = {p: reused[p] for p, _, m in calls if p in reused and not pending_retry(m, reused[p])}
    completed = set(ready)
    remaining = (item for item in calls if item[0] not in completed)
    pending = {}
    failed = False

    def refill():
        for position, prompt, model in islice(remaining, config.jobs - len(pending)):
            pending[pool.submit(invoke, position, prompt, model)] = position

    try:
        refill()
        for position, prompt, _ in calls:
            while position not in ready:
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    reply = future.result()
                    ready[pending.pop(future)] = reply
                    failed = failed or reply.error is not None
                # Keep the journal ordered while refilling slots freed by later replies.
                if position not in ready and not failed:
                    refill()
            yield prompt, ready.pop(position)
            if not failed:
                refill()
    finally:
        cancel.set()
        pool.shutdown(wait=True, cancel_futures=True)


def run_experiment(config=None, *, backend=None, progress=None, resume_from=None, matrix_file=None):
    config = config or ExperimentConfig()
    if resume_from is not None and matrix_file is None:
        snapshot = Path(resume_from) / "matrices.json"
        if snapshot.exists():
            matrix_file = snapshot
    instances, content, info = read_matrix_set(config, matrix_file)
    plan = list(trial_plan(config, instances))
    calls = _model_calls(config, plan)
    reused = {}
    if resume_from is not None:
        reused = saved_model_replies(config, resume_from, calls=calls, matrix_hash=info["sha256"], include_pending=True)
    # Lazy backend on complete replay: a saved answer needs no credentials.
    if config.models and backend is None:
        needs_calls = any(p not in reused or (config.retry_max_tokens and m.backend == "api"
                          and reused[p].finish_reason == "length" and not reused[p].initial)
                          for p, _, m in calls)
        backend = ConfiguredBackend(config.models if needs_calls else ())
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    directory = Path(config.output_dir) / run_directory_name(config, timestamp, uuid4().hex[:8])
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "matrices.json").write_bytes(content)
    if any(m.backend == "api" for m in config.models):
        backend = with_budget(backend, config, directory, resume_from=resume_from)
    for position in reused:
        call_name = f"{position:06d}"
        shutil.copytree(Path(resume_from) / "calls" / call_name, directory / "calls" / call_name,
                        ignore=None if reused[position].initial else shutil.ignore_patterns("retry"))
    source_dir = directory / "source"
    source_dir.mkdir()
    hashes = {}
    for path in sorted(Path(__file__).parent.glob("*.py")):
        shutil.copyfile(path, source_dir / path.name)
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    versions = {}
    for package in ("numpy", "pandas", "matplotlib", "scipy"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    manifest = {"schema": JOURNAL_SCHEMA, "matrices": info, "config": config.record(), "prompt_version": PROMPT_VERSION,
                "python": platform.python_version(), "packages": versions, "source_sha256": hashes,
                "backend_version": getattr(backend, "version", None)}
    if resume_from is not None:
        manifest["resume"] = {"source": str(Path(resume_from).resolve()), "reused_trials": list(reused)}
    (directory / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    rows, references = [], []
    reference = None
    plan_size = len(plan)
    evaluation = None
    with (directory / "journal.jsonl").open("x", encoding="utf-8") as journal, closing(
        _model_replies(config, calls, backend, directory, reused)
    ) as replies:
        emit(journal, {"type": "config", **manifest})
        for position, (instance, kind, source, repeat, model, variant) in enumerate(plan, 1):
            record = {"type": "trial", "key": key_for(instance, kind, source, repeat, model, variant),
                      **instance.record(), "kind": kind, "source": source, "repeat": repeat}
            if source == "reference":
                evaluation = build_evaluation(instance.weights, kind, config.reference)
                reference = exact_reference(instance.weights, kind, config.reference,
                                            row_total=config.row_total, atol=config.atol)
                validate_reference(reference, instance, kind, config)
                record.update(reference=reference.record(), owners=reference.owners,
                              method=REFERENCE_LABEL)
                references.append({**instance.record(), "kind": kind, **reference.record()})
            elif source in {"round_robin", "social_welfare", "mnw"}:
                owners, method = algorithm_answer(instance.weights, kind, source, evaluation)
                record.update(owners=owners.tolist() if owners is not None else None, method=method)
            else:
                try:
                    prompt, reply = next(replies)
                except RuntimeError as exc:
                    raise RuntimeError(f"{exc}\nСохранён незавершённый прогон: {directory}") from exc
                record.update(method=model_method(model.label, variant, config.prompt_variants),
                              prompt=prompt, prompt_variant=variant, model_config=model.__dict__, backend=reply.record())
            # Preserve the original answer before any parsing, including backend failures.
            emit(journal, record)
            if source == "model" and record["backend"].get("error") is not None:
                raise RuntimeError(f"{record['backend']['error']}\nСохранён незавершённый прогон: {directory}")
            scored = score_record(record, instance, config, reference, evaluation)
            if scored is not None:
                rows.append(scored)
            if progress:
                progress(position, plan_size, record["key"])
        emit(journal, {"type": "complete", "trials": plan_size})
    result = ExperimentResult(directory, config, pd.DataFrame(rows), pd.DataFrame(references))
    result.rows.to_csv(directory / "results.csv", index=False)
    result.references.drop(columns=["weights"]).to_csv(directory / "references.csv", index=False)
    if config.explain_deviations and config.models:
        result.deviation_report = explain_allocations(result, backend=backend, resume_from=resume_from)
    return result


def analyze_file(path, *, allow_partial=False, published=True):
    """Reject mismatched inputs, prompts, ordering and incomplete logs by default."""
    path = Path(path)
    if path.is_dir():
        path = path / "journal.jsonl"
    with path.open(encoding="utf-8") as stream:
        config_record = read_json(stream.readline())
        if not isinstance(config_record, dict) or config_record.get("type") != "config" or config_record.get("schema") not in {2, 3, JOURNAL_SCHEMA}:
            raise ValueError("Ожидается журнал E1 схемы 2, 3 или 4")
        schema = config_record["schema"]
        prompt_version = PROMPT_VERSION if schema == JOURNAL_SCHEMA else LEGACY_PROMPT_VERSION
        if config_record.get("prompt_version") != prompt_version:
            raise ValueError("Версия промпта отличается")
        config = ExperimentConfig.from_dict(config_record["config"])
        if schema < JOURNAL_SCHEMA and config.prompt_variants != (LEGACY_PROMPT_VARIANT,):
            raise ValueError("В старом журнале допустим только промпт e1-paired-v1")
        dataset = config_record.get("matrices")
        if dataset is None:  # Older journals predate per-run input snapshots.
            instances, _, _ = read_matrix_set(config)
        else:
            snapshot = path.parent / "matrices.json"
            instances, _, _ = read_matrix_set(config, snapshot, expected_hash=dataset["sha256"])
        rows, references = [], []
        reference = None
        evaluation = None
        count, complete = 0, False
        for instance, kind, source, repeat, model, variant in trial_plan(config, instances, schema=schema):
            line = stream.readline()
            if not line:
                break
            record = read_json(line)
            expected_key = key_for(instance, kind, source, repeat, model, variant, schema=schema)
            if record.get("type") != "trial" or record.get("key") != expected_key:
                raise ValueError("Ответ не соответствует порядку запланированных запросов")
            if any(record.get(field) != value for field, value in instance.record().items()):
                raise ValueError("Записанный вход не совпадает с сохранённой матрицей")
            if any(record.get(field) != value for field, value in {"kind": kind, "source": source, "repeat": repeat}.items()):
                raise ValueError("Тип ответа отличается от плана")
            if source == "reference":
                evaluation = build_evaluation(instance.weights, kind, config.reference)
                reference = ReferenceResult(**{
                    key: value for key, value in record["reference"].items()
                    if key in ReferenceResult.__dataclass_fields__
                })
                validate_reference(reference, instance, kind, config)
                if record.get("owners") != reference.owners:
                    raise ValueError("Назначение ориентира не совпадает с записью решателя")
                if record.get("method") != ("Точный ориентир" if schema == 2 else REFERENCE_LABEL):
                    raise ValueError("Неверная метка ориентира")
                # Validate the original skip before enriching it. Never solve a
                # new MILP during replay or alter the historical journal.
                if published and reference.owners is None:
                    owners = lookup_ef1(instance.weights, kind)
                    if owners is not None:
                        scores = allocation_scores(instance.weights, owners, kind, row_total=config.row_total)
                        reference = ReferenceResult("milp", "optimal", owners, 0.0, float(scores["total"][0]), True)
                        validate_reference(reference, instance, kind, config)
                        record.update(owners=owners, reference_origin="milp")
                references.append({**instance.record(), "kind": kind, **reference.record()})
            elif source == "heuristic":
                expected = round_robin(instance.weights) if kind == "goods" else greedy_chores(instance.weights)
                if record.get("method") != "Эвристика" or record.get("owners") != expected.tolist():
                    raise ValueError("Эвристика отличается от сохранённого протокола")
            elif source in {"round_robin", "social_welfare", "mnw"}:
                expected, method = algorithm_answer(instance.weights, kind, source, evaluation)
                expected = expected.tolist() if expected is not None else None
                # Older journals skipped MNW beyond enumeration. Preserve those
                # skips and allow tied optima returned in another solver order.
                if source == "mnw" and evaluation.owners is None:
                    saved = record.get("owners")
                    if saved is None:
                        expected = None
                    elif expected is not None:
                        from .metrics import validate_owners
                        from .nash import product
                        validate_owners(saved, *np.asarray(instance.weights).shape)
                        if product(instance.weights, saved) == product(instance.weights, expected):
                            expected = saved
                if record.get("method") != method or record.get("owners") != expected:
                    raise ValueError("Алгоритм отличается от сохранённого протокола")
            elif source == "model":
                expected_prompt = make_prompt(instance.weights, kind, row_total=config.row_total, variant=variant)
                default_variant = LEGACY_PROMPT_VARIANT if schema < JOURNAL_SCHEMA else None
                if record.get("prompt_variant", default_variant) != variant:
                    raise ValueError("Вариант промпта отличается от плана")
                saved_model = record.get("model_config")
                if isinstance(saved_model, dict):
                    saved_model = {"backend": "codex", "max_tokens": None, "json_mode": False, **saved_model}
                if record.get("prompt") != expected_prompt or saved_model != model.__dict__:
                    raise ValueError("Промпт или модель отличаются от плана")
                if record.get("method") != model_method(model.label, variant, config.prompt_variants):
                    raise ValueError("Метка модели отличается от плана")
                reply = record.get("backend", {})
                if reply.get("initial") and (not config.retry_max_tokens
                        or reply.get("retry_limit") != config.retry_max_tokens
                        or reply["initial"].get("finish_reason") != "length"):
                    raise ValueError("Повтор не соответствует протоколу сохранённого прогона")
                if reply.get("error") is not None:
                    if allow_partial:
                        break
                    raise ValueError("Прогон прерван ошибкой запроса к модели")
            scored = score_record(record, instance, config, reference, evaluation)
            if scored is not None:
                rows.append(scored)
            count += 1
        else:
            ending = stream.readline()
            if ending:
                marker = read_json(ending)
                complete = marker == {"type": "complete", "trials": count}
                if not complete or stream.read().strip():
                    raise ValueError("Неверное завершение журнала или лишние ответы")
        if not complete and not allow_partial:
            raise ValueError("Прогон не завершён; для диагностики задайте allow_partial=True")
    return ExperimentResult(path.parent, config, pd.DataFrame(rows), pd.DataFrame(references), complete)


def compare_saved_run(path, *, output_dir="runs"):
    """Recheck saved LLM replies and add today's baselines on identical inputs.

    The original journal is immutable. The new journal contains algorithm calls
    only; comparison.csv and its provenance manifest describe the joined report.
    """
    saved = analyze_file(path)
    snapshot = saved.directory / "matrices.json"
    baseline = run_experiment(replace(saved.config, models=(), output_dir=str(output_dir)),
                              matrix_file=snapshot if snapshot.is_file() else None)
    models = saved.rows[saved.rows["source"] == "model"].copy()
    # A legacy journal may have skipped EF1-opt even when the new baseline solved it.
    refs = baseline.references.set_index(["setting", "group", "base_id", "kind"])
    for idx, row in models.iterrows():
        ref = refs.loc[(row.setting, row.group, row.base_id, row.kind)]
        models.at[idx, "reference_status"] = ref.status
        models.at[idx, "reference_certified"] = ref.certified
        gap = None
        if ref.certified and row.ef1:
            difference = ref.best_total - row.total if row.kind == "goods" else row.total - ref.best_total
            gap = max(0.0, difference)
        models.at[idx, "gap"] = gap
    rows = pd.concat([baseline.rows, models], ignore_index=True)
    provenance = {"kind": "offline_comparison", "source_journal": str((saved.directory / "journal.jsonl").resolve()),
                  "source_sha256": hashlib.sha256((saved.directory / "journal.jsonl").read_bytes()).hexdigest(),
                  "algorithm_journal": "journal.jsonl", "model_calls": 0,
                  "model_rows_reused": len(models), "config": saved.config.record()}
    rows.to_csv(baseline.directory / "comparison.csv", index=False)
    (baseline.directory / "comparison_manifest.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    return ExperimentResult(baseline.directory, saved.config, rows, baseline.references)
