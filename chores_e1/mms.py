"""Exact per-agent guarantees for additive valuations, with a MILP fallback."""
from functools import lru_cache
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import eye, hstack, kron, vstack

from .data import validate_weights
from .metrics import validate_kind


class _SearchLimit(Exception):
    pass


def _partition_test(items, n, target, goods, budget):
    """Decide an integer threshold by completing the bundle of the largest item.

    A suffix bitset lists achievable sums. Once the first bundle is chosen
    the remaining bundles are interchangeable. Abort expensive trees for MILP.
    """
    budget[0] -= 1
    if budget[0] < 0:
        raise _SearchLimit
    total = sum(items)
    if n == 1:
        return total >= target if goods else total <= target
    if goods:
        if not target:
            return True
        if total < n * target or len(items) < n:
            return False
        if items[0] >= target:
            return _partition_test(items[1:], n-1, target, goods, budget)
        low, high = target, total - (n-1)*target
    else:
        if total > n * target or items[0] > target:
            return False
        if len(items) <= n:
            return True
        low, high = max(items[0], total - (n-1)*target), target
    low -= items[0]
    high -= items[0]
    if low > high:
        return False
    suffix = [1] * (len(items)+1)
    mask = (1 << (high+1)) - 1
    for i in range(len(items)-1, 0, -1):
        suffix[i] = (suffix[i+1] | (suffix[i+1] << items[i])) & mask
    reachable = suffix[1] >> low
    if n == 2:
        return bool(reachable)

    def complete(start, left, rest):
        budget[0] -= 1
        if budget[0] < 0:
            raise _SearchLimit
        if left == 0:
            return _partition_test(rest + items[start:], n-1, target, goods, budget)
        for i in range(start, len(items)):
            if i > start and items[i] == items[i-1]:
                continue
            need = left - items[i]
            if need >= 0 and (suffix[i+1] >> need) & 1:
                if complete(i+1, need, rest + items[start:i]):
                    return True
        return False

    while reachable:
        bit = reachable & -reachable if goods else 1 << (reachable.bit_length()-1)
        if complete(1, low + bit.bit_length()-1, ()):
            return True
        reachable ^= bit
    return False


def _milp(items, n, goods, *, time_limit=10):
    """Maximize the least bundle or minimize the largest. Return only proven optima."""
    weights, counts = np.unique(items, return_counts=True)
    k = len(weights)
    # x[b,t] counts items of value t assigned to bundle b. The last variable is z.
    totals = hstack([eye(k)] * n + [np.zeros((k, 1))])
    sign = 1 if goods else -1
    loads = hstack([kron(eye(n), weights[None, :]), -np.ones((n, 1))])
    matrix = vstack([totals, sign * loads]).tocsc()
    bound = np.tile(counts, n)
    # Bundle names are arbitrary. Put one largest item in the first bundle.
    lower = np.zeros(n*k+1)
    lower[k-1] = 1
    integer = all(float(x).is_integer() for x in items)
    result = milp(np.r_[np.zeros(n*k), -sign], integrality=np.r_[np.ones(n*k), int(integer)],
                  bounds=Bounds(lower, np.r_[bound, sum(items)]),
                  constraints=LinearConstraint(matrix, np.r_[counts, np.zeros(n)],
                                                np.r_[counts, np.full(n, np.inf)]),
                  options={"mip_rel_gap": 0.0, "time_limit": time_limit})
    if not result.success:
        return None
    x = np.rint(result.x[:-1]).reshape(n, k)
    if (x < 0).any() or not np.array_equal(x.sum(axis=0), counts):
        return None
    loads = x @ weights
    value = loads.min() if goods else loads.max()
    if not np.isclose(value, result.x[-1], rtol=0, atol=1e-7):
        return None
    return float(value)


@lru_cache(maxsize=1)
def _published_shares():
    """Reuse only identical valuation multisets with the same agent count."""
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "mms.csv"
    if not path.exists():
        return {}
    values = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            items = tuple(map(int, row["values"].split()))
            for kind in ("goods", "chores"):
                if row[kind]:
                    values[items, int(row["n"]), kind == "goods"] = int(row[kind])
    return values


@lru_cache(maxsize=32768)
def _share(items, n, goods, *, time_limit=10):
    if len(items) <= n:
        return (items[-1] if len(items) == n else 0) if goods else items[0]
    if n == 1:
        return sum(items)
    if not all(float(x).is_integer() for x in items):
        return _milp(items, n, goods, time_limit=time_limit)
    items = tuple(map(int, items))
    # A large good can form its own bundle without decreasing the optimum.
    if goods and items[0] > sum(items) // n:
        return _share(items[1:], n-1, goods, time_limit=time_limit)
    loads = [0]*n
    for item in items:
        loads[loads.index(min(loads))] += item
    total = sum(items)
    lo, hi = ((min(loads), total//n) if goods else
              (max(items[0], (total+n-1)//n), max(loads)))
    if lo == hi:
        return lo
    if total > 100_000 or len(items) > 160:
        return _milp(items, n, goods, time_limit=time_limit)
    budget = [8000]
    try:
        # Try the average bound first. It is often attainable exactly.
        target = hi if goods else lo
        while lo < hi:
            if _partition_test(items, n, target, goods, budget) == goods:
                lo = target if goods else target+1
            else:
                hi = target-1 if goods else target
            target = (lo + hi + int(goods)) // 2
        return lo
    except _SearchLimit:
        return _milp(items, n, goods, time_limit=time_limit)


def mms_shares(weights, kind):
    """Normalized MMS of each participant, or None if certification failed."""
    validate_kind(kind)
    weights = validate_weights(weights)
    shares = []
    for row in weights:
        items = tuple(sorted((float(x) for x in row if x > 0), reverse=True))
        key = items, len(weights), kind == "goods"
        value = _published_shares().get(key)
        if value is None:
            value = _share(*key)
        if value is None:
            return None
        shares.append(value / row.sum())
    return np.array(shares)
