"""Matrix-level aggregation and paired cluster bootstrap."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from .metrics import METRICS

BASE_KEYS = ["setting", "method", "kind", "group", "matrix_id"]
RATES = {"valid", "ef", "ef1", "efx", "sd_ef", "sd_ef1", "efx_sd_ef1", "all_fair",
         "po", "mms", "mnw", "prop", "prop1", "wrong_side_only", "goods_rule_only"}


def per_instance(rows, *, valid_only=False):
    """Match by content. The local base number is only a resampling block."""
    if rows.empty:
        return pd.DataFrame()
    numeric = rows.copy()
    if "matrix_id" in numeric:
        if numeric.matrix_id.fillna("").eq("").any():
            raise ValueError("Для сравнения нужны matrix_id у всех матриц")
    else:
        # Legacy single-run frames have no fingerprints. Never mix known runs.
        if any(numeric[k].nunique(dropna=False) > 1 for k in ("seed", "run_id", "dataset_id") if k in numeric):
            raise ValueError("Нельзя объединять выборки без matrix_id")
        numeric["matrix_id"] = numeric.base_id
    if "nw_ratio_lower" not in numeric:
        numeric["nw_ratio_lower"] = numeric["nw_ratio"]
    numeric[list(METRICS)] = numeric[list(METRICS)].astype(float)
    if valid_only:
        numeric.loc[numeric.valid != 1, [k for k in METRICS if k != "valid"]] = np.nan
    # Keep correlated valuation groups together. For legacy archives without
    # a seed, shared local indices remain in one conservative cluster.
    block = numeric.base_id.astype(str)
    if "seed" in numeric:
        block = numeric.seed.astype(str) + "/" + block
    numeric["block"] = block.groupby([numeric.setting, numeric.group, numeric.matrix_id],
                                     sort=False).transform("first")
    grouped = numeric.groupby(BASE_KEYS, sort=False)
    base = grouped[list(METRICS)].mean()
    base["block"] = grouped.block.first()
    return base


def rate_interval(mean, count):
    """Wilson interval for one binary outcome per independent observation."""
    ci = binomtest(round(mean * count), count).proportion_ci(method="wilson")
    return max(0., ci.low), min(1., ci.high)


def _interval(values, draws, *, metric=None):
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    count = int(finite.sum())
    if not count:
        return np.nan, np.nan, np.nan, 0
    mean = float(values[finite].mean())
    if metric in RATES and np.isin(values[finite], [0, 1]).all():
        return mean, *rate_interval(mean, count), count
    if count < 2:
        return mean, np.nan, np.nan, count
    samples = values[draws]
    counts = np.isfinite(samples).sum(axis=1)
    means = np.divide(np.nansum(samples, axis=1), counts,
                      out=np.full(len(samples), np.nan), where=counts > 0)
    low, high = np.quantile(means[np.isfinite(means)], [0.025, 0.975])
    if low == high:
        low = high = np.nan
    return mean, float(low), float(high), count


def _samples(base, n_base, seed, n_boot):
    """Use one common ordering per size and generator, even with missing scores."""
    if type(n_boot) is not int or n_boot < 1:
        raise ValueError("n_boot должен быть положительным целым")
    pools = {}
    for key, frame in base.groupby(level=["setting", "group"], sort=False):
        ids = frame.index.get_level_values("matrix_id").unique()
        size = max(len(ids), n_base or 0)
        draws = np.random.default_rng(seed).integers(size, size=(n_boot, size))
        pools[key] = (ids, size, draws)
    return pools


def summarize(rows, *, n_base=None, seed=42, n_boot=3000, valid_only=False):
    """Keep format coverage on all attempts even when filtering fairness scores."""
    base = per_instance(rows, valid_only=valid_only)
    if base.empty:
        return pd.DataFrame()
    pools = _samples(base, n_base, seed, n_boot)
    records = []
    for key, frame in base.groupby(level=BASE_KEYS[:-1], sort=False):
        ids, size, draws = pools[key[0], key[-1]]
        values = frame.droplevel(BASE_KEYS[:-1]).reindex(ids).reset_index(drop=True).reindex(range(size))
        for metric in METRICS:
            mean, low, high, defined = _interval(values[metric], draws, metric=metric)
            records.append(dict(zip(BASE_KEYS[:-1], key), metric=metric, mean=mean,
                                low=low, high=high, n_instances=defined,
                                expected_instances=size))
    return pd.DataFrame(records)


def paired_differences(rows, *, metric="ef1", n_base=None, seed=42, n_boot=3000, valid_only=False):
    """Compute chores−goods only for identical matrices with both scores."""
    if metric not in METRICS:
        raise ValueError(f"Неизвестная метрика: {metric}")
    base = per_instance(rows, valid_only=valid_only)
    if base.empty:
        return pd.DataFrame()
    pools = _samples(base, n_base, seed, n_boot)
    records = []
    keys = ["setting", "method", "group"]
    for key, frame in base[metric].groupby(level=keys, sort=False):
        ids, size, draws = pools[key[0], key[-1]]
        pivot = frame.droplevel(keys).unstack("kind").reindex(ids)
        if not {"goods", "chores"} <= set(pivot):
            continue
        difference = (pivot["chores"] - pivot["goods"]).reset_index(drop=True).reindex(range(size))
        mean, low, high, count = _interval(difference, draws)
        records.append(dict(zip(keys, key), metric=metric, mean=mean, low=low, high=high,
                            n_instances=count, expected_instances=size))
    return pd.DataFrame(records)


def summary_table(rows, *, valid_only=False):
    base = per_instance(rows, valid_only=valid_only)
    if base.empty:
        return base
    grouped = base.groupby(level=BASE_KEYS[:-1], sort=False)
    table = grouped[list(METRICS)].mean()
    table["n_instances"] = grouped.size()
    return table
