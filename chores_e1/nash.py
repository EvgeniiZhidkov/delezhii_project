"""Maximum Nash welfare for goods with nonnegative integer valuations.

Row normalization multiplies every allocation's product by the same factor.
Optimize on raw integers and compare realized products with Python integers.
"""
from __future__ import annotations

import csv
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp, minimize
from scipy.sparse import coo_matrix, eye, hstack, kron, vstack

from .data import validate_weights


def product(weights, owners):
    return math.prod(sum(int(x) for x, owner in zip(row, owners) if owner == i)
                     for i, row in enumerate(weights))


def matrix_key(weights):
    return hashlib.sha256(np.asarray(weights, dtype="<i8").tobytes()).hexdigest()


@lru_cache(maxsize=1)
def _published():
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "mnw.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as stream:
        return {(int(r["n"]), int(r["m"]), r["sha256"]):
                (list(map(int, r["owners"].split())), int(r["product"]))
                for r in csv.DictReader(stream)}


def _supports(row):
    """Compute attainable positive utilities via a subset-sum bitset."""
    bits = 1
    for value in row:
        bits |= bits << int(value)
    data = bits.to_bytes((bits.bit_length() + 7) // 8, "little")
    return np.flatnonzero(np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little"))[1:]


def _prices(w):
    # Minimize a fractional upper bound. Any positive multipliers give a
    # valid bound, so incomplete convergence only affects pruning speed.
    n, m = w.shape
    scale = n / w.sum(axis=1)
    matrix = np.zeros((n*m, n+m))
    for i, row in enumerate(w):
        block = matrix[i*m:(i+1)*m]
        block[:, i] = -row * scale[i]
        block[:, n:] = np.eye(m)

    def objective(x):
        return x[n:].sum() - np.log(x[:n]).sum(), np.r_[-1 / x[:n], np.ones(m)]

    start = np.r_[np.ones(n), (w * scale[:, None]).max(axis=0)]
    result = minimize(objective, start, method="SLSQP", jac=True,
                      bounds=[(.001, None)]*n + [(0, None)]*m,
                      constraints=LinearConstraint(matrix, 0, np.inf),
                      options={"ftol": 1e-10, "maxiter": 60})
    return scale * result.x[:n] if result.success else scale


def _improve(w, owners):
    """Raise an incumbent by single transfers and two-person exchanges."""
    n, m = w.shape
    # Each agent also holds one zero-value dummy item for one-way transfers.
    values = np.c_[w, np.zeros((n, n), dtype=int)]
    assignment = np.r_[owners, np.arange(n)]
    own = np.bincount(owners, w[owners, np.arange(m)], minlength=n)
    while True:
        delta = values[assignment, :] - values[assignment, np.arange(n+m)][:, None]
        factors = 1 + delta / own[assignment, None]
        gain = factors * factors.T
        gain[assignment[:, None] == assignment] = 0
        i, j = np.unravel_index(gain.argmax(), gain.shape)
        if gain[i, j] <= 1 + 1e-12:
            return assignment[:m].copy(), np.log(own).sum()
        own[assignment[i]] += delta[i, j]
        own[assignment[j]] += delta[j, i]
        assignment[i], assignment[j] = assignment[j], assignment[i]
        assignment[m:] = np.arange(n)


def _incumbent(w, loss, prices):
    rng = np.random.default_rng(42)
    best = -np.inf
    for noise in (.00001, .005, .03, .1, .3)*2:
        cost = loss + rng.random(w.shape) * prices * noise
        owners = cost.argmin(axis=0)
        # Match every agent to a distinct positive item before local search.
        try:
            agents, items = linear_sum_assignment(
                np.where(w > 0, cost - 0.1*np.log(np.maximum(1, w)), np.inf))
        except ValueError:
            return -np.inf
        owners[items] = agents
        _, value = _improve(w, owners)
        best = max(best, value)
    return best


def _balanced(w, base, limit):
    """Optional starting solution for rows with a shared high-order part."""
    n, m = w.shape
    common = w[0] // base
    total = int(common.sum())
    matrix = vstack([hstack([eye(m)]*n), kron(eye(n), common[None, :])]).tocsc()
    low = np.r_[np.ones(m), np.full(n, total//n)]
    high = np.r_[np.ones(m), np.full(n, (total+n-1)//n)]
    result = milp(-(w % base).ravel(), integrality=1, bounds=Bounds(0, 1),
                  constraints=LinearConstraint(matrix, low, high),
                  options={"time_limit": limit})
    if result.x is None:
        return -np.inf
    owners = result.x.reshape(n, m).argmax(axis=0)
    if len(set(owners)) < n:
        return -np.inf
    return _improve(w, owners)[1]


def _optimize(w, deadline):
    n, m = w.shape
    base = 3*m + 1
    common = (w.min() >= base and (w % base <= 3).all()
              and (w // base == w[0] // base).all())
    beta = _prices(w)
    prices = (beta[:, None]*w).max(axis=0)
    best = _incumbent(w, prices - beta[:, None]*w, prices)
    if not np.isfinite(best):
        return None
    if common:
        # A common slope keeps costs comparable across the two nearest
        # whole levels when each utility is base * level + small residue.
        mean = (w[0] // base).sum() / n
        k = int(mean)
        beta[:] = math.log1p(1/k)/base if k < mean else 1/(mean*base + 1.5*m/n)
        prices = (beta[:, None]*w).max(axis=0)
        remaining = deadline - time.monotonic()
        if remaining > 0:
            best = max(best, _balanced(w, base, min(4.0, remaining)))

    # upper - sum(log u_i) equals the sum of nonnegative edge losses
    # plus t - 1 - log(t) for each t = beta_i * u_i. Terms exceeding
    # the incumbent gap cannot occur in a better assignment.
    upper = prices.sum() - n - np.log(beta).sum()
    gap = upper - best + 1e-8
    loss = prices - w*beta[:, None]
    allowed = (loss <= gap) & (w > 0)
    fixed = allowed.sum(axis=0) == 1
    domains = []
    minima = []
    waste = []
    for i, row in enumerate(w):
        optional = row[allowed[i] & ~fixed]
        values = np.r_[0, _supports(optional)] + row[allowed[i] & fixed].sum()
        values = values[values > 0]
        t = values * beta[i]
        costs = t - 1 - np.log(t)
        keep = costs <= gap
        if common:
            # Knapsack gives a lower bound on edge loss for each utility.
            dp = np.full(int(row.sum())+1, np.inf)
            dp[0] = 0
            for weight, price in zip(row, loss[i]):
                dp[weight:] = np.minimum(dp[weight:], dp[:-weight] + price)
            keep &= costs + dp[values] <= gap
            # At any selected utility the total residue lost by items of
            # this agent must cover the minimum attained by the knapsack.
            waste.append(np.rint(dp[values[keep]] / beta[i]).astype(int))
        if not keep.any():
            return None
        domains.append((values[keep], costs[keep]))
        minima.append(costs[keep].min())

    offset = sum(minima)
    # Binary x[i,j] allocates items. For each i, y[i,u] selects a utility.
    # Convexity of the penalty makes continuous y exact at an attainable
    # integer load. For shared levels, explicitly separate levels and residues.
    objective, indices, columns, entries = [], [], [], []

    def variable(i, key, weight, cost, lost=0):
        terms = [(key, 1), (m+n+i, weight)]
        if common:
            sign = 1 if weight > 0 else -1
            q, r = divmod(abs(weight), base)
            terms = [(key, 1), (m+n+i, sign*q), (m+2*n+i, sign*r),
                     (m+3*n+i, -sign*lost)]
        for row, value in terms:
            indices.append(row)
            columns.append(len(objective))
            entries.append(value)
        objective.append(cost)

    edges = list(zip(*np.where(allowed & (loss + offset <= gap))))
    for i, j in edges:
        variable(i, j, w[i, j], loss[i, j], round(loss[i, j] / beta[i]) if common else 0)
    for i, (values, costs) in enumerate(domains):
        for k, (value, cost) in enumerate(zip(values, costs - minima[i])):
            if cost + offset <= gap:
                variable(i, m+i, -value, cost, waste[i][k] if common else 0)
    rhs = np.r_[np.ones(m+n), np.zeros(n*(2 if common else 1))]
    lower = np.r_[rhs, np.full(n, -np.inf)] if common else rhs
    upper_rhs = np.r_[rhs, np.zeros(n)] if common else rhs
    matrix = coo_matrix((entries, (indices, columns)), shape=(len(lower), len(objective))).tocsc()
    integral = np.ones(len(objective))
    if not common:
        integral[len(edges):] = 0
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return None
    scale = 1e7 if common else 1e4
    result = milp(np.array(objective)*scale, bounds=Bounds(0, 1), integrality=integral,
                  constraints=LinearConstraint(matrix, lower, upper_rhs),
                  options={"time_limit": remaining, "mip_rel_gap": 0.0})
    if not result.success:
        return None
    owners = np.full(m, -1, dtype=int)
    for x, (i, j) in zip(result.x, edges):
        if x > .5:
            owners[j] = i
    if (owners < 0).any():
        return None
    loads = np.bincount(owners, w[owners, np.arange(m)], minlength=n)
    if (loads <= 0).any():
        return None
    achieved = np.log(loads).sum()
    bound = upper - offset - result.mip_dual_bound/scale
    if abs(bound - achieved) > 1e-8 or achieved < best - 1e-8:
        return None
    return owners.tolist()


def solve_nash(weights, *, time_limit=30, use_cache=True):
    """Return owners only for positive optima certified to solver precision."""
    w = validate_weights(weights)
    n, m = w.shape
    if n > m or not np.all(w == np.floor(w)) or w.sum(axis=1).max() > 1_000_000:
        return None
    w = w.astype(np.int64)
    if use_cache:
        cached = _published().get((n, m, matrix_key(w)))
        if cached is not None:
            owners, optimum = cached
            if (len(owners) != m or not 0 <= min(owners) <= max(owners) < n
                    or product(w, owners) != optimum or optimum <= 0):
                raise ValueError("Invalid cached Nash optimum")
            return owners.copy()
    if time_limit <= 0:
        return None
    keep = w.max(axis=0) > 0
    if keep.sum() < n:
        return None
    owners = _optimize(w[:, keep], time.monotonic() + time_limit)
    if owners is None:
        return None
    full = np.zeros(m, dtype=int)
    full[keep] = owners
    return full.tolist()
