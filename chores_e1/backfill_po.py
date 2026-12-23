"""Recompute exact PO from saved assignments, without making model calls."""
import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path

from .pareto import pareto_optimal
from .prompts import parse_allocation


def key(row):
    return tuple(str(row[name]) for name in ("setting", "base_id", "group", "kind", "method", "repeat"))


@lru_cache(maxsize=50000)
def check(weights, owners, kind):
    return pareto_optimal(weights, owners, kind)


def backfill(folder, filename="public_results.csv"):
    path = folder / filename
    source = folder / "allocations.jsonl"
    if not source.exists():
        source = folder / "journal.jsonl"
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        rows = list(reader)
    missing = {key(row) for row in rows if not row.get("po") and row["valid"] == "True"}
    if not missing:
        return 0, 0
    answers = {}
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if record.get("type", "trial") != "trial" or key(record) not in missing:
                continue
            weights = tuple(map(tuple, record["weights"]))
            n, m = len(weights), len(weights[0])
            if "bundles" in record:
                raw = json.dumps({"status": "allocation", "bundles": record["bundles"]})
                owners = parse_allocation(raw, n, m)
            elif record["source"] == "model":
                owners = parse_allocation(record["backend"]["raw"], n, m)
            else:
                owners = record["owners"]
            allocation = weights, tuple(map(int, owners)), record["kind"]
            if answers.setdefault(key(record), allocation) != allocation:
                raise ValueError(f"Conflicting assignments for {key(record)} in {folder}")
    if missing - answers.keys():
        raise ValueError(f"Missing assignment for {next(iter(missing - answers.keys()))} in {folder}")
    updated = 0
    for row in rows:
        if key(row) in missing and not row.get("po") and row["valid"] == "True":
            result = check(*answers[key(row)])
            if result is not None:
                row["po"] = result
                updated += 1
    if updated:
        if "po" not in columns:
            columns.append("po")
        temporary = path.with_suffix(".po.tmp")
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, columns, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    return updated, len(missing) - updated


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--filename", choices=["public_results.csv", "results.csv"], default="public_results.csv")
    args = parser.parse_args()
    for folder in args.folders:
        updated, pending = backfill(folder, args.filename)
        print(f"{folder}: {updated} updated, {pending} unresolved", flush=True)
