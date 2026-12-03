import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from factor_gp_search import (
    SearchConfig, daily_rank_ic, evaluate_tree, search_factors,
    structural_id, tree_from_dict, tree_to_dict, _Evaluator,
)
from genetic_factor_ga import Node


def panel():
    rng = np.random.default_rng(41)
    dates = pd.date_range("2021-01-01", periods=60, freq="B")
    a = pd.DataFrame(rng.normal(size=(60, 24)), index=dates)
    b = pd.DataFrame(rng.normal(size=a.shape), index=dates)
    return {"a": a, "b": b}, -a + b * 0.3, dates


def test_paired_spearman_with_ties_and_alignment():
    x = pd.DataFrame([[1., np.inf, 3, 3, 1], [np.nan, 1, 1, 2, 3], [1, 1, 1, 1, 1]])
    y = pd.DataFrame([[3., 5, 1, 2, 5], [1., 2, 2, 3, np.nan], [1, 2, 3, 4, 5]])
    expected = pd.Series([-0.8944271909999159, 1., np.nan], name="rank_ic")
    for backend in ("reference", "numba"):
        got = daily_rank_ic(x, y, min_stocks=3, min_stock_coverage=.7,
                            backend=backend, threads=2)
        pd.testing.assert_series_equal(got, expected)
    with pytest.raises(ValueError, match="axes"):
        daily_rank_ic(x, y.rename(columns={4: 9}))


def test_tree_identity_and_round_trip():
    left = Node("feature", [], "ts_mean(a, 3)")
    right = Node("ts_mean", [Node("feature", [], "a")], 3)
    assert str(left) == str(right)
    assert structural_id(left) != structural_id(right)
    assert tree_to_dict(tree_from_dict(tree_to_dict(right))) == tree_to_dict(right)
    data, _, _ = panel()
    pd.testing.assert_frame_equal(evaluate_tree(right, data), data["a"].rolling(3).mean())


def test_parallel_rolling_preserves_reference_rank_and_missingness():
    rng = np.random.default_rng(101)
    matrix = rng.normal(size=(1000, 512))
    matrix[10:20, 0:20] = 0
    matrix[30:40, 15:30] = np.inf
    matrix[35:45, 30:40] = np.nan
    features = {"x": pd.DataFrame(matrix)}
    tree = Node("ts_std", [Node("ts_mean", [Node("feature", [], "x")], 3)], 5)
    reference = evaluate_tree(tree, features)
    optimized = _Evaluator(features, 2, backend="numba", threads=2)(tree)
    pd.testing.assert_frame_equal(reference, optimized, check_exact=True)
    target = pd.DataFrame(rng.integers(0, 12, size=matrix.shape).astype(float))
    target.iloc[40:50, 40:60] = np.nan
    pd.testing.assert_series_equal(
        daily_rank_ic(reference, target), daily_rank_ic(optimized, target, backend="numba", threads=2)
    )


def test_search_recovery_and_future_isolation(tmp_path):
    data, target, dates = panel()
    config = SearchConfig(generations=6, population_size=16, max_depth=3,
                          budget=22, min_stocks=8, min_days=8,
                          threads=2, windows=(2, 3), cache_mb=1)
    label_end = pd.Series(dates, index=dates).shift(-1)
    args = dict(train_start=dates[8], train_end=dates[49], label_end_dates=label_end)
    continuous_path = tmp_path / "continuous.json"
    continuous = search_factors(data, target, archive_path=continuous_path, config=config, **args)
    assert len(continuous["candidates"]) == config.budget
    assert continuous["sample"]["first_feature_date"] == dates[0].isoformat()
    assert continuous["candidates"][0]["train"]["n_days"] <= 41
    assert all(row["id"] == structural_id(tree_from_dict(row["tree"]))
               for row in continuous["candidates"])
    assert json.loads(continuous_path.read_text()) == continuous

    def interrupt(_):
        raise RuntimeError("interrupted")

    resumed = tmp_path / "resumed.json"
    with pytest.raises(RuntimeError, match="interrupted"):
        search_factors(data, target, archive_path=resumed, config=config, log=interrupt, **args)
    assert search_factors(data, target, archive_path=resumed, config=config, resume=True, **args) == continuous

    altered = {name: panel.copy() for name, panel in data.items()}
    changed_target = target.copy()
    for frame in (*altered.values(), changed_target):
        frame.iloc[50:] = frame.iloc[50:] * 40
    changed_target.iloc[49] *= -50  # label ends across boundary
    assert search_factors(altered, changed_target, archive_path=tmp_path / "future.json",
                          config=config, **args) == continuous
    with pytest.raises(ValueError, match="checkpoint"):
        search_factors(data, target, archive_path=resumed, resume=True,
                       config=replace(config, seed=1), **args)


def test_search_retries_one_memory_pressure_failure(tmp_path, monkeypatch):
    from factor_gp_search import _RankScorer

    data, target, dates = panel()
    config = SearchConfig(generations=1, population_size=5, max_depth=3,
                          budget=3, min_stocks=8, min_days=8, threads=2, cache_mb=1)
    args = dict(train_start=dates[8], train_end=dates[49], config=config, log=None)
    expected = search_factors(data, target, archive_path=tmp_path / "expected.json", **args)
    original = _RankScorer.ic
    failed = False

    def once(self, factor):
        nonlocal failed
        if not failed:
            failed = True
            raise MemoryError("temporary memory pressure")
        return original(self, factor)

    monkeypatch.setattr(_RankScorer, "ic", once)
    retried = search_factors(data, target, archive_path=tmp_path / "retried.json", **args)
    assert failed
    assert retried == expected
