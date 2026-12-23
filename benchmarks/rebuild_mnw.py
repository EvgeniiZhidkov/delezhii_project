"""Recompute the goods benchmarks without reading previously saved optima."""
import argparse
import csv
import json
from pathlib import Path
import sys

from chores_e1.nash import matrix_key, product, solve_nash


def inputs(paths):
    matrices = {}
    for path in paths:
        for record in json.loads(path.read_text(encoding="utf-8"))["matrices"]:
            weights = record["weights"]
            if not all(float(x).is_integer() and x >= 0 for row in weights for x in row):
                raise ValueError(f"Expected nonnegative integer weights in {path}")
            key = len(weights), len(weights[0]), matrix_key(weights)
            matrices[key] = weights
    return sorted(matrices.items())


def write_table(paths, solve, stream):
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["n", "m", "sha256", "owners", "product"])
    missing = 0
    for (n, m, digest), weights in inputs(paths):
        owners = solve(weights)
        if owners is None:
            missing += 1
            continue
        writer.writerow([n, m, digest, " ".join(map(str, owners)), product(weights, owners)])
    return missing


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--time-limit", type=float, default=120, help="Seconds per matrix")
    args = parser.parse_args()
    missing = write_table(args.paths, lambda w: solve_nash(w, time_limit=args.time_limit, use_cache=False),
                          sys.stdout)
    if missing:
        sys.exit(f"{missing} matrices without a certified positive optimum")
