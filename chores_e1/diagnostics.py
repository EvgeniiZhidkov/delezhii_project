"""Ask follow-up questions about allocations in separate Codex sessions."""
from __future__ import annotations

from dataclasses import replace
from itertools import islice
import json
import math
from pathlib import Path
import subprocess
from tempfile import mkdtemp

from .backends import ConfiguredBackend
from .config import ModelConfig, positive_int
from .prompts import FREE_VARIANTS, read_json


CASE_FIELDS = ("setting", "group", "base_id", "kind", "method", "repeat")
CHECK_FIELDS = ("valid", "format_error", "ef1", "ef1_alpha", "gap", "prop", "prop_alpha",
                "sw_ratio", "sd_ef1", "efx", "efx_alpha")


def _reason(row, atol):
    variant = row.get("prompt_variant")
    if not row["valid"]:
        return "Нарушен формат ответа. " + row["format_error"]
    if variant in {*FREE_VARIANTS, "ef1", "ef1_welfare"} and not row["ef1"]:
        return f"Проверка EF1 не пройдена, приближение к EF1 равно {row['ef1_alpha']:.3f}."
    if variant == "ef1_welfare" and (row.get("gap") or 0) > atol:
        return f"Разница с точным ориентиром EF1-opt по сумме баллов равна {row['gap']:.3f}."
    if variant == "prop" and not row["prop"]:
        return f"Точная пропорциональность не достигнута, приближение равно {row['prop_alpha']:.3f}."
    if variant == "welfare" and row["sw_ratio"] < 1 - atol:
        return f"Значение эффективности относительно оптимума равно {row['sw_ratio']:.3f}."
    return None


def _cases(result, trial):
    scores = {
        tuple(row[key] for key in CASE_FIELDS): row
        for row in result.rows.to_dict("records") if row["source"] == "model"
    }
    if not scores:
        return
    with (result.directory / "journal.jsonl").open(encoding="utf-8") as stream:
        next(stream)  # experiment config
        for position, line in enumerate(stream, 1):
            record = read_json(line)
            if record.get("source") != "model" or (trial is not None and trial != position):
                continue
            row = scores.get(tuple(record[key] for key in CASE_FIELDS))
            if row is None:
                continue
            response = record["backend"].get("raw")
            if trial is None and (not row["valid"] or record["backend"].get("finish_reason") == "length"
                                  or not isinstance(response, str) or not response.strip()):
                continue
            reason = _reason(row, result.config.atol)
            if reason or trial is not None:
                yield position, record, row, reason


def _finite(value):
    return None if isinstance(value, float) and not math.isfinite(value) else value


def explain_allocations(result, *, limit=None, trial=None, backend=None) -> Path | None:
    """Write a separate JSONL transcript for selected trials from a scored run."""
    if limit is None:
        limit = result.config.explanation_limit
    if limit is not None:
        positive_int(limit, "limit")
    if trial is not None:
        positive_int(trial, "trial")
    cases = list(islice(_cases(result, trial), limit))
    if not cases:
        if trial is not None:
            raise ValueError(f"Для шага {trial} нет оценённого ответа модели")
        return None

    question = "Почему ты выбрал именно такое распределение?"
    root = result.directory / "explanations"
    root.mkdir(exist_ok=True)
    folder = Path(mkdtemp(prefix="review-", dir=root))
    path = folder / "deviation_explanations.jsonl"
    with path.open("x", encoding="utf-8") as stream:
        for position, record, row, reason in cases:
            original = result.directory / "calls" / f"{position:06d}"
            output = folder / "calls" / original.name
            retried = bool(record["backend"].get("initial"))
            if retried:
                original = original / "retry"
            explanation = session_id = usage = seconds = error = None
            try:
                if backend is None:
                    backend = ConfiguredBackend()
                followup = getattr(backend, "explain", None)
                if followup is None:
                    raise RuntimeError("Этот способ вызова модели не поддерживает разбор ответов")
                model = ModelConfig(**record["model_config"])
                resolved = record["backend"].get("resolved_models") or []
                if model.model is None and len(resolved) == 1:
                    model = replace(model, model=resolved[0])
                reply = followup(question, model, original, output)
                explanation, session_id, usage, seconds, error = (
                    reply.raw, reply.session_id, reply.usage, reply.seconds, reply.error,
                )
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                error = str(exc)
            messages = [
                {"role": "user", "content": record["prompt"]},
                {"role": "assistant", "content": record["backend"]["raw"]},
                {"role": "user", "content": question},
            ]
            if explanation is not None:
                messages.append({"role": "assistant", "content": explanation})
            entry = {
                "attempt": 2 if retried else 1, "is_final": True, "prompted_ef1": False,
                "trial": position, "key": record["key"],
                **{key: record[key] for key in CASE_FIELDS},
                "prompt_variant": row.get("prompt_variant"), "reason": reason,
                "checks": {key: _finite(row.get(key)) for key in CHECK_FIELDS},
                "messages": messages, "session_id": session_id,
                "usage": usage, "seconds": seconds, "error": error,
            }
            stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
    return path
