"""Offline publication of answers, assignments and explanation coverage."""
import argparse
import csv
import json
from pathlib import Path

from .backfill_po import key
from .diagnostics import CASE_FIELDS
from .ef1_opt import lookup_ef1
from .nash import matrix_key
from .prompts import parse_allocation
from .review_archive import final_reviews, records


def write_jsonl(path, rows):
    content = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)
    path.write_text(content, encoding="utf-8")


def bundles(weights, owners):
    if owners is None:
        return None
    return {f"A{i+1}": [f"G{j+1}" for j, owner in enumerate(owners) if owner == i]
            for i in range(len(weights))}


def journal_evidence(folder):
    answers, allocations = [], []
    for trial, r in enumerate(records(folder / "journal.jsonl")):
        if r.get("type") != "trial":
            continue
        common = {field: r[field] for field in CASE_FIELDS}
        common["trial"] = trial
        weights, owners, attempt = r["weights"], r.get("owners"), None
        if r["source"] == "model":
            model, backend = r["model_config"], r["backend"]
            attempts = ([backend["initial"]] if backend.get("initial") else []) + [backend]
            for attempt, reply in enumerate(attempts, 1):
                try:
                    owners = parse_allocation(reply["raw"], len(weights), len(weights[0]),
                                              variant=r.get("prompt_variant"))
                except ValueError:
                    owners = None
                answers.append(dict(common, attempt=attempt, variant=r.get("prompt_variant"),
                                    model=model.get("model"), prompt=r["prompt"], raw_answer=reply["raw"],
                                    valid=owners is not None, finish_reason=reply.get("finish_reason"),
                                    max_output_tokens=model.get("max_tokens") if attempt == 1 else backend["retry_limit"],
                                    output_tokens=(reply.get("usage") or {}).get("completion_tokens")))
        allocations.append(dict(common, source=r["source"], attempt=attempt, weights=weights,
                                bundles=bundles(weights, owners)))
    return answers, allocations


def review_status(folder, scores):
    final, reviewed = final_reviews(folder)
    with (folder / "review_status.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, [*CASE_FIELDS, "matrix_id", "trial", "attempt", "reviewed"], lineterminator="\n")
        writer.writeheader()
        for k, row in scores.items():
            if row["source"] == "model" and row["valid"] == "True" and row["ef1"] == "False":
                answer = final[k]
                writer.writerow(dict({field: row[field] for field in CASE_FIELDS}, matrix_id=row["matrix_id"],
                                     trial=answer["trial"], attempt=answer["attempt"], reviewed=k in reviewed))


def export(folder):
    with (folder / "public_results.csv").open(encoding="utf-8") as stream:
        scores = {key(r): r for r in csv.DictReader(stream)}
    if (folder / "journal.jsonl").exists():
        answers, allocations = journal_evidence(folder)
    else:
        answers = list(records(folder / "answers.jsonl"))
        allocations = list(records(folder / "allocations.jsonl"))
    present = set()
    for row in allocations:
        k = key(row)
        if k not in scores:
            continue
        score = scores[k]
        if matrix_key(row["weights"]) != score["matrix_id"]:
            raise ValueError(f"Матрица отличается от CSV для {k}")
        if score.get("reference_origin") == "milp":
            owners = lookup_ef1(row["weights"], row["kind"])
            row.update(bundles=bundles(row["weights"], owners), reference_origin="milp")
        if row.get("bundles"):
            present.add(k)
    missing = {k for k, score in scores.items() if score["valid"] == "True"} - present
    if missing:
        raise ValueError(f"Нет назначения для {next(iter(missing))}")
    if not (folder / "answers.jsonl").exists():
        write_jsonl(folder / "answers.jsonl", answers)
    write_jsonl(folder / "allocations.jsonl", allocations)
    if not (folder / "explanations.jsonl").exists():
        reviews = []
        for path in sorted(folder.glob("explanations/*/deviation_explanations.jsonl")):
            for r in records(path):
                fields = (*CASE_FIELDS, "trial", "messages", "reason", "checks")
                review = {field: r[field] for field in fields}
                review.update(attempt=r.get("attempt", 1), is_final=r.get("is_final", True),
                              prompted_ef1="EF1" in r["messages"][2]["content"],
                              finish_reason=r.get("finish_reason"), error=bool(r.get("error")))
                reviews.append(review)
        if reviews:
            write_jsonl(folder / "explanations.jsonl", reviews)
    review_status(folder, scores)


def verify(folder):
    """Check public evidence without private calls, estimation or optimization."""
    from math import isclose
    from .metrics import allocation_scores, sd_scores

    final, _ = final_reviews(folder)
    with (folder / "public_results.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    scores = {key(r): r for r in rows}
    if len(scores) != len(rows) or set(final) != {key(r) for r in rows if r["source"] == "model"}:
        raise ValueError("Состав ответов отличается от CSV")
    totals, refs = {}, {}
    for entry in records(folder / "allocations.jsonl"):
        k = key(entry)
        if k not in scores and entry["bundles"] is None:
            continue
        row = scores[k]
        w, kind = entry["weights"], entry["kind"]
        n, m = len(w), len(w[0])
        if matrix_key(w) != row["matrix_id"] or k in totals:
            raise ValueError(f"Другая матрица или повтор строки {k}")
        if entry["source"] == "model":
            answer = final[k]
            try:
                raw = parse_allocation(answer["raw_answer"], n, m, variant=answer["variant"])
            except ValueError:
                raw = None
            if (answer["attempt"] != entry["attempt"] or bundles(w, raw) != entry["bundles"]
                    or (raw is not None) != (row["valid"] == "True")):
                raise ValueError(f"Ответ не совпадает с назначением {k}")
        if row["valid"] != "True":
            totals[k] = None
            continue
        owners = parse_allocation(json.dumps(dict(status="allocation", bundles=entry["bundles"])), n, m)
        stats = allocation_scores(w, owners, kind)
        totals[k] = float(stats["total"][0])
        if (not isclose(totals[k], float(row["total"]), abs_tol=1e-8)
                or (stats["d"][0] <= 1e-9) != (row["ef1"] == "True")
                or sd_scores(w, owners, kind)["sd_ef1"][0] != (row["sd_ef1"] == "True")):
            raise ValueError(f"Метрики отличаются от CSV для {k}")
        if entry["source"] == "reference":
            refs[row["matrix_id"], kind] = totals[k]
    if totals.keys() != scores.keys():
        raise ValueError("Не для всех строк есть распределения")
    for k, row in scores.items():
        ref = refs.get((row["matrix_id"], row["kind"]))
        if ref is None or row["ef1"] != "True":
            if row["gap"]:
                raise ValueError(f"Разрыв без ориентира или EF1 для {k}")
            continue
        gap = (totals[k] - ref) * (1 if row["kind"] == "chores" else -1)
        if not row["gap"] or not isclose(gap, float(row["gap"]), abs_tol=1e-8):
            raise ValueError(f"Неверный разрыв для {k}")
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--verify", action="store_true", help="Только проверить опубликованные файлы")
    args = parser.parse_args()
    for folder in args.folders:
        if not args.verify:
            export(folder)
        print(f"{folder.name} — проверено строк {verify(folder)}")
