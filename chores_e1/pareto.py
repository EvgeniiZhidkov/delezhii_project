"""Pareto dominance for indivisible items outside the enumeration budget."""
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import block_diag, csr_matrix, eye, hstack, vstack

from .data import validate_weights
from .metrics import validate_kind, validate_owners


def _bundle_values(values):
    return block_diag([csr_matrix(row[None, :]) for row in values])


def _improving_trade(values, owners):
    """A two-person exchange of up to two items each is a dominance witness."""
    bundles = []
    for agent in range(len(values)):
        items = values[:, owners == agent]
        i, j = np.triu_indices(items.shape[1], 1)
        bundles.append(np.column_stack((np.zeros(len(values)), items, items[:, i] + items[:, j])))
    for i, left in enumerate(bundles):
        for j, right in enumerate(bundles[:i]):
            gain_i = right[i] - left[i, :, None]
            gain_j = left[j, :, None] - right[j]
            if ((gain_i >= 0) & (gain_j >= 0) & (gain_i + gain_j > 0)).any():
                return True
    return False


def pareto_optimal(weights, owners, kind, *, atol=1e-9, time_limit=60.0):
    """True if dominance is infeasible, False for a verified witness, None if unresolved."""
    validate_kind(kind)
    weights = validate_weights(weights)
    n, m = weights.shape
    owners, = validate_owners(owners, n, m)
    # Sign makes larger better in either domain. Positive row scaling preserves PO.
    values = weights if kind == "goods" else -weights
    current = np.arange(n)[:, None] == owners
    own = (values * current).sum(axis=1)
    totals = weights.sum(axis=1)
    tolerance = atol * totals
    discrete = np.all(weights == np.floor(weights)) and np.all(tolerance < 1)
    # An assignment individually maximizing each item's signed contribution is PO.
    if discrete and np.all(values[owners, np.arange(m)] == values.max(axis=0)):
        return True

    if discrete and m <= 60 and _improving_trade(values, owners):
        return False

    # x[i,j] is binary. Each column sums to one and nobody can lose.
    items = hstack([eye(m)] * n)
    scores = _bundle_values(values)
    if discrete:
        # Integer weights imply strict improvement iff total gain is at least one.
        # In no_ef, each value is B * common[j] + noise, with total
        # noise < B per row. A Pareto improvement must preserve each
        # person's common sum (no one may lose and their sum is fixed).
        base = 3*m + 1
        common, noise = np.divmod(weights, base)
        if (common == common[0]).all() and (noise.sum(axis=1) < base).all():
            residue = noise if kind == "goods" else -noise
            parts = _bundle_values(common)
            scores = _bundle_values(residue)
            target = (common * current).sum(axis=1)
            remainder = (residue * current).sum(axis=1)
            matrix = vstack([items, parts, -parts, scores, residue.reshape(1, -1)])
            lower = np.r_[np.ones(m), target, -target, remainder, remainder.sum() + 1]
        else:
            matrix = vstack([items, scores, values.reshape(1, -1)])
            lower = np.r_[np.ones(m), own, own.sum() + 1]
        objectives = [np.zeros(n*m)]
    else:
        # For fractional valuations a sum of tiny gains need not exceed atol
        # for any one agent. Maximize each agent's gain separately.
        scale = 1e5 / totals
        matrix = vstack([items, scores.multiply(scale[:, None])])
        lower = np.r_[np.ones(m), (own - tolerance) * scale]
        objectives = (-matrix.getrow(m + i).toarray().ravel() for i in range(n))
    upper = np.r_[np.ones(m), np.full(len(lower) - m, np.inf)]
    constraint = LinearConstraint(matrix.tocsc(), lower, upper)
    unresolved = False
    for i, objective in enumerate(objectives):
        result = milp(objective, integrality=1, bounds=Bounds(0, 1),
                      constraints=constraint, options={"time_limit": time_limit, "mip_rel_gap": 0.0})
        if result.x is not None:
            candidate = np.rint(result.x).reshape(n, m)
            gain = (values * candidate).sum(axis=1) - own
            if (np.isin(candidate, [0, 1]).all() and (candidate.sum(axis=0) == 1).all()
                    and (gain >= -tolerance).all() and (gain > tolerance).any()):
                return False
        if discrete:
            return True if result.status == 2 else None
        if not result.success or -result.fun > (own[i] + tolerance[i]) * scale[i]:
            unresolved = True
    return None if unresolved else True
