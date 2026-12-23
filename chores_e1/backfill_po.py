"""Recompute exact PO, MMS or MNW from saved assignments, without making model calls."""
import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from .data import row_shares
from .evaluation import mms_scores, nash_scores
from .nash import solve_nash
from .mms import mms_shares
from .pareto import pareto_optimal
from .prompts import parse_allocation


def key(row):
    return tuple(str(row[name]) for name in ("setting", "base_id", "group", "kind", "method", "repeat"))


@lru_cache(maxsize=50000)
def check(weights, owners, kind, metric="po"):
    if metric == "po":
        value = pareto_optimal(weights, owners, kind)
        return {} if value is None else {"po": value}
    if metric == "mnw":
        winner = solve_nash(weights)
        return {} if winner is None else nash_scores(weights, owners, winner)
    guarantees = mms_shares(weights, kind)
    if guarantees is None:
        return {}
    assigned = np.asarray(owners)[None, :] == np.arange(len(weights))[:, None]
    own = (row_shares(weights) * assigned).sum(axis=1)
    return mms_scores(own, guarantees, kind)


def backfill(folder, filename="public_results.csv", *, metric="po"):
    fields = {"po": ("po",), "mms": ("mms", "mms_alpha"), "mnw": ("mnw", "nw_ratio")}[metric]
    path = folder / filename
    source = folder / "allocations.jsonl"
    if not source.exists():
        source = folder / "journal.jsonl"
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        rows = list(reader)
    missing = {key(row) for row in rows if row["valid"] == "True"
               and (metric != "mnw" or row["kind"] == "goods")
               and any(not row.get(k) for k in fields)}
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
                owners = parse_allocation(record["backend"]["raw"], n, m, variant=record.get("prompt_variant"))
            else:
                owners = record["owners"]
            allocation = weights, tuple(map(int, owners)), record["kind"]
            if answers.setdefault(key(record), allocation) != allocation:
                raise ValueError(f"Conflicting assignments for {key(record)} in {folder}")
    if missing - answers.keys():
        raise ValueError(f"Missing assignment for {next(iter(missing - answers.keys()))} in {folder}")
    updated = 0
    for row in rows:
        if key(row) in missing and any(not row.get(k) for k in fields) and row["valid"] == "True":
            result = check(*answers[key(row)], metric)
            if result:
                row.update(result)
                updated += 1
    if updated:
        columns.extend(k for k in fields if k not in columns)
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
    parser.add_argument("--metric", choices=["po", "mms", "mnw"], default="po")
    args = parser.parse_args()
    for folder in args.folders:
        updated, pending = backfill(folder, args.filename, metric=args.metric)
        print(f"{folder}: {updated} updated, {pending} unresolved", flush=True)
