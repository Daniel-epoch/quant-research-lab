
"""Frozen research manifests, candidate registry and portfolio factor weights."""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from factor_gp_data import Dates, json_hash


def json_ready(value):
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if isinstance(value, float) and not np.isfinite(value) or value is pd.NA:
        return None
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    filename = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            filename = handle.name
            json.dump(json_ready(value), handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(filename, path)
    finally:
        if filename is not None:
            Path(filename).unlink(missing_ok=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def seal(manifest):
    clean = json_ready(manifest)
    return {**clean, "manifest_id": json_hash(clean)}


def verify_seal(sealed):
    content = dict(sealed)
    identifier = content.pop("manifest_id")
    if json_hash(content) != identifier:
        raise ValueError("The frozen manifest has changed.")
    return identifier


def holdout_guard(period: Dates, development_end, development_paths, holdout_paths):
    if period.start <= pd.Timestamp(development_end):
        raise ValueError("Final holdout must begin strictly after the development interval.")
    develop = {Path(p).resolve() for p in development_paths}
    holdout = {Path(p).resolve() for p in holdout_paths}
    if not holdout or develop & holdout:
        raise ValueError("Configure independent local price inputs for the final holdout.")


def make_weights(factors, target, icirs, fit_dates, validation_dates, alphas=(0.01, 0.1, 1.0, 10.0)):
    ids = list(factors)
    fit_dates, validation_dates = pd.Index(fit_dates), pd.Index(validation_dates)
    if not ids or fit_dates.empty or validation_dates.empty or fit_dates.max() >= validation_dates.min():
        raise ValueError("Weights require candidates and ordered nonoverlapping fit/validation dates.")
    for factor in factors.values():
        if not factor.index.equals(target.index) or not factor.columns.equals(target.columns):
            raise ValueError("Factor and target axes must match.")
    equal = np.full(len(ids), 1.0 / len(ids))
    raw = np.array([icirs.get(identifier, np.nan) for identifier in ids], dtype=float)
    raw = np.where(np.isfinite(raw), np.maximum(0, raw), 0)
    icir = raw / raw.sum() if raw.sum() > 0 else equal.copy()

    # Accumulate date-block sufficient statistics rather than stack the whole panel.
    def moments(dates):
        gram = np.zeros((len(ids), len(ids)))
        cov = np.zeros(len(ids))
        y_squared, n = 0., 0
        for date in dates:
            x = np.column_stack([factors[i].loc[date].to_numpy(dtype=float) for i in ids])
            y = target.loc[date].to_numpy(dtype=float)
            use = np.isfinite(x).all(axis=1) & np.isfinite(y)
            if use.sum() <= len(ids):
                continue
            x, y = x[use], y[use]
            x, y = x - x.mean(axis=0), y - y.mean()
            gram += x.T @ x
            cov += x.T @ y
            y_squared += y @ y
            n += len(y)
        if not n:
            raise ValueError("Ridge has no common fit or validation observations.")
        return gram / n, cov / n, y_squared / n

    a, b, _ = moments(fit_dates)
    av, bv, _ = moments(validation_dates)
    trials = [np.linalg.solve(a + alpha * np.eye(len(ids)), b) for alpha in alphas]
    chosen = int(np.argmin([w @ av @ w - 2 * w @ bv for w in trials]))
    ridge = trials[chosen]
    if np.abs(ridge).sum() > 0:
        ridge /= np.abs(ridge).sum()
    else:
        ridge = equal.copy()
    return {"equal": dict(zip(ids, equal.tolist())), "icir": dict(zip(ids, icir.tolist())),
            "ridge": dict(zip(ids, ridge.tolist())), "ridge_alpha": float(alphas[chosen]),
            "icir_equal_fallback": bool(raw.sum() == 0)}


def composite_scores(factors, weights):
    result = None
    for identifier, weight in weights.items():
        if weight == 0:
            continue
        contribution = factors[identifier] * weight
        result = contribution if result is None else result + contribution
    if result is None:
        raise ValueError("The composite needs a nonzero weight.")
    return result


def register_factors(path, frozen, approved_ids):
    identifier = verify_seal(frozen)
    candidates = {item["id"]: item for item in frozen["factors"]}
    if not approved_ids or not set(approved_ids).issubset(candidates):
        raise ValueError("Explicitly select known frozen factor IDs.")
    path = Path(path)
    registry = read_json(path) if path.exists() else {"schema": 1, "versions": {}}
    for factor_id in dict.fromkeys(approved_ids):
        factor = candidates[factor_id]
        version = f"{factor_id}:{identifier}"
        registry["versions"].setdefault(version, {"factor": factor, "manifest": frozen})
    write_json(path, registry)
    return registry
