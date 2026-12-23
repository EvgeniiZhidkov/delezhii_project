"""Recompute integer MMS thresholds from the saved inputs, bypassing the CSV cache."""
import argparse
import csv
import json
from pathlib import Path
import sys

from chores_e1.mms import _share


def profiles(paths):
    rows = set()
    for path in paths:
        for record in json.loads(path.read_text(encoding="utf-8"))["matrices"]:
            weights = record["weights"]
            for row in weights:
                if not all(float(x).is_integer() and x >= 0 for x in row) or not any(row):
                    raise ValueError(f"Expected nonnegative integer weights with positive sum in {path}")
                items = tuple(sorted((int(x) for x in row if x), reverse=True))
                rows.add((len(weights), items))
    return sorted(rows, key=lambda x: (x[0], len(x[1]), x[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--time-limit", type=float, default=60, help="Seconds per MILP solve")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["n", "values", "goods", "chores"])
    missing = 0
    for n, items in profiles(args.paths):
        scores = [_share(items, n, goods, time_limit=args.time_limit) for goods in (True, False)]
        missing += scores.count(None)
        writer.writerow([n, " ".join(map(str, items)), *(int(x) if x is not None else "" for x in scores)])
    if missing:
        sys.exit(f"{missing} unresolved thresholds left blank")


if __name__ == "__main__":
    main()
