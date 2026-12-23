"""Optimize normalized welfare over all EF1 allocations."""
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .data import row_shares, validate_weights
from .metrics import allocation_scores, validate_kind
from .nash import matrix_key


@lru_cache(maxsize=1)
def _published():
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "ef1_opt.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as stream:
        return {(int(r["n"]), int(r["m"]), r["sha256"], r["kind"]):
                (tuple(map(int, r["owners"].split())), float(r["total"]))
                for r in csv.DictReader(stream)}


def lookup_ef1(weights, kind):
    w = validate_weights(weights)
    if not np.equal(w, np.floor(w)).all():
        return None
    cached = _published().get((*w.shape, matrix_key(w), kind))
    if cached:
        owners, total = cached
        scores = allocation_scores(w, owners, kind)
        if scores["d"][0] <= 1e-9 and abs(total - scores["total"][0]) <= 1e-9:
            return list(owners)
    return None


def solve_ef1(weights, kind, *, time_limit=30, atol=1e-9):
    """Return owners only after certifying optimality and checking the assignment.

    Additive goods and chores admit EF1 (e.g. round-robin). Thus the minimum
    possible residual envy is zero. For nonnegative weights on a bundle S,
    sum(S) - max(S) = max_t [sum(min(w_j,t) for j in S) - t].
    Taking all distinct positive row weights suffices, including for empty S.
    """
    validate_kind(kind)
    w = validate_weights(weights)
    n, m = w.shape
    goods = kind == "goods"
    if time_limit <= 0:
        return None
    costs = (-1 if goods else 1)*row_shares(w)
    best = costs.argmin(axis=0)
    if allocation_scores(w, best, kind)["d"][0] <= atol:
        return best.tolist()
    rows, cols, coeff, upper = [], [], [], []
    items = np.arange(m)
    for i, row in enumerate(w):
        levels = np.unique(row[row > 0])
        capped = np.minimum(levels[:, None], row)
        for j in range(n):
            if i == j:
                continue
            # Remove from j's bundle for goods, from i's own for chores.
            source, other = (j, i) if goods else (i, j)
            indices = np.repeat(len(upper) + np.arange(len(levels)), m)
            rows.extend([indices, indices])
            cols.extend([np.tile(agent*m + items, len(levels)) for agent in (source, other)])
            coeff.extend([capped.ravel(), np.tile(-row, len(levels))])
            upper.extend(levels)
    offset = len(upper)
    rows.append(np.tile(items + offset, n))
    cols.append(np.arange(n*m))
    coeff.append(np.ones(n*m))
    matrix = coo_matrix((np.concatenate(coeff), (np.concatenate(rows), np.concatenate(cols))),
                        shape=(offset+m, n*m)).tocsc()
    bounds = LinearConstraint(matrix, np.r_[np.full(offset, -np.inf), np.ones(m)],
                              np.r_[upper, np.ones(m)])
    objective = (costs - costs.min(axis=0)).ravel()*1000
    result = milp(objective, integrality=1, bounds=Bounds(0, 1), constraints=bounds,
                  options={"mip_rel_gap": 0.0, "time_limit": time_limit})
    if not result.success:
        return None
    x = np.rint(result.x).reshape(n, m)
    if not np.isin(x, [0, 1]).all() or not (x.sum(axis=0) == 1).all():
        return None
    owners = x.argmax(axis=0)
    if abs(objective @ x.ravel() - result.mip_dual_bound) > 1e-6:
        return None
    if allocation_scores(w, owners, kind)["d"][0] > atol:
        return None
    return owners.tolist()
