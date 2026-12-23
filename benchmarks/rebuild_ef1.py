"""Recompute EF1 optima independently of the published table."""
import argparse
import csv
from pathlib import Path
import sys

from benchmarks.rebuild_mnw import inputs
from chores_e1.ef1_opt import solve_ef1
from chores_e1.metrics import allocation_scores


def write_table(paths, stream, time_limit):
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["n", "m", "sha256", "kind", "owners", "total"])
    missing = 0
    for (n, m, digest), weights in inputs(paths):
        if n**m <= 10000:
            continue
        for kind in ("goods", "chores"):
            owners = solve_ef1(weights, kind, time_limit=time_limit)
            if owners is None:
                missing += 1
                continue
            total = allocation_scores(weights, owners, kind)["total"][0]
            writer.writerow([n, m, digest, kind, " ".join(map(str, owners)), total])
    return missing


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--time-limit", type=float, default=30)
    args = parser.parse_args()
    missing = write_table(args.paths, sys.stdout, args.time_limit)
    print(f"{missing} cases without a certified optimum", file=sys.stderr)
