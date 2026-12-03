import numpy as np
import pandas as pd
import pytest

from factor_gp_evaluation import (
    daily_rank_ic,
    delayed_prediction,
    evaluate_factor,
    evaluate_signal,
    hac_mean_test,
    market_regimes,
    preprocess_factor,
    quantile_groups,
)


def frame(values):
    values = np.atleast_2d(values)
    return pd.DataFrame(values, pd.bdate_range("2021-01-04", periods=len(values)))


def test_rank_ic_uses_paired_ranks_and_checks_exact_alignment():
    factor = frame([[0, 1, 1, 3, 5, 9], [0, 0, 0, 0, 0, 0]])
    target = frame([[2, 1, 4, 0, 0, np.nan], [0, 1, 2, 3, 4, 5]])
    universe = frame([[True, True, True, False, True, True], [True] * 6])
    ic = daily_rank_ic(factor, target, universe=universe, min_stocks=3)
    keep = [0, 1, 2, 4]
    expected = factor.iloc[0, keep].rank().corr(target.iloc[0, keep].rank())
    assert ic["rank_ic"].iloc[0] == pytest.approx(expected)
    assert np.isnan(ic["rank_ic"].iloc[1])
    assert ic["label_count"].tolist() == [4, 6]
    assert ic["factor_count"].tolist() == [5, 6]
    assert ic["paired_count"].tolist() == [4, 6]
    with pytest.raises(ValueError, match="aligned"):
        daily_rank_ic(factor, target.iloc[:, ::-1])


def test_ties_share_bucket_and_missing_return_does_not_change_membership():
    factor = frame([[0] * 9 + [1], np.arange(10)])
    target = frame([[0.01] * 10, [np.nan, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]])
    membership = quantile_groups(factor, n_groups=5, min_stocks=5)
    assert membership.iloc[0, :9].nunique() == 1
    assert membership.iloc[0, -1] == 5
    out = evaluate_signal(factor, target, n_groups=5, min_stocks=5)
    assert out["group_sizes"].iloc[1].tolist() == [2] * 5
    assert out["group_coverage"].iloc[1]["G1"] == pytest.approx(0.5)
    assert np.isnan(out["spread"].iloc[1])
    assert np.isnan(out["spread"].iloc[0])


def test_group_statistics_include_initial_nav_peak():
    signal = frame([[1, 2, 3, 4]] * 3)
    target = frame([[0, 0, -0.1, -0.1], [0, 0, 0.2, 0.2], [0, 0, -0.3, -0.3]])
    out = evaluate_signal(signal, target, min_stocks=4, n_groups=2)
    assert out["spread"].tolist() == pytest.approx([-0.1, 0.2, -0.3])
    assert out["high_low_nav"].tolist() == pytest.approx([0.9, 1.08, 0.756])
    assert out["summary"]["high_low_max_drawdown"] == pytest.approx(-0.3)
    assert out["summary"]["valid_group_days"] == 3
    assert out["group_tests"].loc["high_minus_low", "n_obs"] == 3
    iid = hac_mean_test(pd.Series([1.0, 2.0, 3.0]), lag=0)
    assert iid["t_stat"] == pytest.approx(2 / np.sqrt((2 / 3) / 3))


def test_neutralization_removes_size_industry_and_optional_exposure():
    log_cap = np.array([1, 2, 3, 5, 2, 3, 4, 6.0])
    industry = frame([["X"] * 4 + ["Y"] * 4])
    exposure = frame([[0, 1, 0, 0, 1, 0, 0, 0]])
    data = frame(0.4 * log_cap + np.r_[np.zeros(4), np.ones(4)] + exposure.iloc[0] + np.array([0, 0, 0, 0, 0, 1, -1, 0]))
    out = preprocess_factor(data, float_cap=frame(np.exp(log_cap)), industry=industry,
                            exposures={"old_factor": exposure}, mad_limit=None, neutralize=True)
    x = out.iloc[0].to_numpy()
    assert np.isfinite(x).all()
    assert x.std() == pytest.approx(1)
    assert np.dot(x, log_cap) == pytest.approx(0, abs=1e-12)
    assert np.dot(x, exposure.iloc[0]) == pytest.approx(0, abs=1e-12)
    assert x[:4].sum() == pytest.approx(0, abs=1e-12)
    assert x[4:].sum() == pytest.approx(0, abs=1e-12)


def test_evaluate_neutral_and_raw_on_same_signal_universe():
    score = frame([np.arange(1.0, 9.0), np.arange(8.0, 0.0, -1)])
    target = frame([np.sin(np.arange(8))] * 2)
    cap = frame([[np.nan, 1, 1, 4, 5, 1, 8, 2]] * 2)
    industry = frame([["A"] * 4 + ["B"] * 4] * 2)
    out = evaluate_factor(score, target, min_stocks=4, n_groups=2, float_cap=cap, industry=industry)
    assert out["raw"]["daily"].paired_count.tolist() == [8, 8]
    assert out["matched_raw"]["daily"].paired_count.tolist() == [7, 7]
    assert out["neutral"]["daily"].paired_count.tolist() == [7, 7]
    assert out["status"]["neutral"] == "ok"
    assert evaluate_factor(score, target, min_stocks=4, n_groups=2)["status"]["neutral"] == "missing_float_cap_or_industry"


def test_market_regime_uses_only_current_and_past_benchmark_values():
    index = pd.bdate_range("2021-01-04", periods=5)
    benchmark = pd.Series([100.0, 95.0, 110.0, 85.0, 115.0], index=index)
    regimes = market_regimes(benchmark, lookback=2)
    assert regimes.isna().tolist() == [True, True, False, False, False]
    assert regimes.dropna().tolist() == ["bull", "bear", "sideways"]
    assert regimes.iloc[:4].equals(market_regimes(benchmark.iloc[:4], lookback=2))


def test_robustness_keeps_delayed_decay_and_cumulative_target_separate():
    signal = frame([np.arange(8)] * 3)
    immediate = signal.astype(float)
    later = -signal.astype(float)
    later.iloc[0, 0] = np.nan
    curve, half_life = delayed_prediction(signal, {1: immediate, 2: later}, min_stocks=4)
    assert curve["mean_rank_ic"].tolist() == pytest.approx([1, -1])
    assert curve["mean_paired_stocks"].tolist() == pytest.approx([23 / 3] * 2)
    assert half_life == 1
    out = evaluate_factor(signal, immediate, delayed_targets={1: immediate, 2: later},
                          alternate_targets={"T+2 cumulative": immediate.add(later)},
                          min_stocks=4, n_groups=2)
    assert out["robustness"]["half_life_days"] == 1
    assert out["robustness"]["alternate_targets"].index.tolist() == ["base", "T+2 cumulative"]
    assert out["robustness"]["alternate_targets"].loc["T+2 cumulative", "valid_ic_days"] == 0
