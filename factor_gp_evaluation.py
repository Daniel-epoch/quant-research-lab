"""Daily cross-sectional diagnostics and deterministic factor preprocessing."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy import stats

from factor_gp_search import daily_rank_ic as _paired_rank_ic


def _check_frame(frame: pd.DataFrame, name: str) -> None:
    if (
        not isinstance(frame, pd.DataFrame)
        or not isinstance(frame.index, pd.DatetimeIndex)
        or not frame.index.is_monotonic_increasing
        or not frame.index.is_unique
        or not frame.columns.is_unique
    ):
        raise ValueError(f"{name} needs a sorted, unique date index and unique asset columns.")


def _check_aligned(reference: pd.DataFrame, frame: pd.DataFrame, name: str) -> None:
    if not reference.index.equals(frame.index) or not reference.columns.equals(frame.columns):
        raise ValueError(f"{name} must be aligned with signal dates and asset columns in the same order.")


def _valid_signal(signal: pd.DataFrame, universe: pd.DataFrame | None) -> pd.DataFrame:
    _check_frame(signal, "signal")
    keep = np.isfinite(signal)
    if universe is not None:
        _check_aligned(signal, universe, "universe")
        keep &= universe.eq(True).fillna(False)
    return signal.where(keep)


def daily_rank_ic(
    signal: pd.DataFrame,
    target: pd.DataFrame,
    *,
    universe: pd.DataFrame | None = None,
    min_stocks: int = 10,
    min_stock_coverage: float = 0.8,
    backend: str = "reference",
    threads: int | None = None,
) -> pd.DataFrame:
    """Spearman correlation and coverage on exactly paired securities each day."""
    if min_stocks < 2 or not 0 <= min_stock_coverage <= 1:
        raise ValueError("Rank IC needs min_stocks >= 2 and coverage in [0, 1].")
    _check_frame(signal, "signal")
    _check_aligned(signal, target, "target")
    if universe is not None:
        _check_aligned(signal, universe, "universe")
        in_universe = universe.eq(True).fillna(False)
        universe_count = in_universe.sum(axis=1)
    else:
        in_universe = True
        universe_count = pd.Series(signal.shape[1], index=signal.index)
    factor_valid = np.isfinite(signal) & in_universe
    label_valid = np.isfinite(target) & in_universe
    paired = factor_valid & label_valid
    factor_count, label_count, paired_count = (
        mask.sum(axis=1) for mask in (factor_valid, label_valid, paired)
    )
    eligible = label_count.ge(min_stocks)
    ic = _paired_rank_ic(
        signal.where(factor_valid), target.where(label_valid), min_stocks, min_stock_coverage,
        backend=backend, threads=threads,
    )
    return pd.DataFrame({
        "rank_ic": ic,
        "universe_count": universe_count,
        "factor_count": factor_count,
        "label_count": label_count,
        "paired_count": paired_count,
        "factor_coverage": factor_count.div(universe_count.where(universe_count.gt(0))),
        "label_coverage": label_count.div(universe_count.where(universe_count.gt(0))),
        "paired_coverage": paired_count.div(label_count.where(label_count.gt(0))),
        "eligible": eligible,
    })


def quantile_groups(
    signal: pd.DataFrame,
    *,
    universe: pd.DataFrame | None = None,
    n_groups: int = 5,
    min_stocks: int = 10,
) -> pd.DataFrame:
    """Return group codes 1..n in ascending score order, with 0 for unassigned."""
    if not 2 <= n_groups <= min_stocks:
        raise ValueError("Require 2 <= n_groups <= min_stocks.")
    scores = _valid_signal(signal, universe)
    counts = scores.count(axis=1)
    spread = scores.max(axis=1).gt(scores.min(axis=1))
    midrank = scores.rank(axis=1, method="average").sub(0.5)
    percentile = midrank.div(counts.where(counts >= min_stocks), axis=0)
    groups = np.floor(percentile * n_groups).add(1)
    return groups.where(spread, axis=0).fillna(0).astype("int16")


def hac_mean_test(returns: pd.Series, *, lag: int | None = None) -> dict:
    """Newey–West mean test with Bartlett weights and an asymptotic normal p-value."""
    values = returns.to_numpy(dtype=float)
    valid = np.isfinite(values)
    n_obs = int(valid.sum())
    mean = float(values[valid].mean()) if n_obs else np.nan
    if lag is not None and lag < 0:
        raise ValueError("HAC lag needs to be nonnegative.")
    bandwidth = int(4 * (n_obs / 100) ** (2 / 9)) if lag is None else lag
    bandwidth = min(bandwidth, max(0, len(values) - 1))
    t_stat, p_value, standard_error = np.nan, np.nan, np.nan
    if n_obs >= 2:
        # Keep the time spacing of observed days when there are missing returns.
        centered = np.where(valid, values - mean, 0.0)
        variance = np.dot(centered, centered)
        for k in range(1, bandwidth + 1):
            variance += 2 * (1 - k / (bandwidth + 1)) * np.dot(centered[k:], centered[:-k])
        standard_error = np.sqrt(max(0, variance)) / n_obs
        if standard_error > 0:
            t_stat = mean / standard_error
            p_value = 2 * stats.norm.sf(abs(t_stat))
    return {"mean": mean, "n_obs": n_obs, "lag": bandwidth, "standard_error": standard_error,
            "t_stat": t_stat, "p_value": p_value}


def _ic_summary(daily: pd.DataFrame) -> dict:
    ic = daily["rank_ic"].dropna()
    std = ic.std(ddof=1)
    return {
        "mean_rank_ic": ic.mean(),
        "daily_ic_std": std,
        "daily_icir": ic.mean() / std if std > 1e-12 else np.nan,
        "positive_ic_share": ic.gt(0).mean(),
        "valid_ic_days": len(ic),
        "eligible_ic_days": int(daily["eligible"].sum()),
        "mean_paired_stocks": daily["paired_count"].mean(),
        "mean_factor_coverage": daily["factor_coverage"].mean(),
        "mean_label_coverage": daily["label_coverage"].mean(),
        "mean_paired_coverage": daily["paired_coverage"].mean(),
    }


def _group_returns(groups, target, universe, n_groups, min_stock_coverage, min_stocks):
    n = pd.DataFrame(index=groups.index)
    coverage = pd.DataFrame(index=groups.index)
    returns = pd.DataFrame(index=groups.index)
    for group in range(1, n_groups + 1):
        name = f"G{group}"
        members = groups.eq(group)
        labels = target.where(members)
        n[name] = members.sum(axis=1)
        coverage[name] = labels.count(axis=1).div(n[name].where(n[name].gt(0)))
        returns[name] = labels.mean(axis=1).where(coverage[name] >= min_stock_coverage)
    pool = target if universe is None else target.where(universe.eq(True).fillna(False))
    pool_average = pool.mean(axis=1).where(pool.count(axis=1).ge(min_stocks))
    return n, coverage, returns, pool_average


def evaluate_signal(
    signal: pd.DataFrame,
    target: pd.DataFrame,
    *,
    universe: pd.DataFrame | None = None,
    min_stocks: int = 10,
    min_stock_coverage: float = 0.8,
    n_groups: int = 5,
    hac_lag: int | None = None,
    ic_lags: int = 20,
    annualization_days: int = 252,
    backend: str = "reference",
    threads: int | None = None,
) -> dict:
    """Evaluate one directed factor without changing its sign or choosing a sample."""
    if ic_lags < 1 or annualization_days < 1:
        raise ValueError("IC lags and annualization days need to be positive.")
    daily = daily_rank_ic(signal, target, universe=universe, min_stocks=min_stocks,
                         min_stock_coverage=min_stock_coverage, backend=backend, threads=threads)
    groups = quantile_groups(signal, universe=universe, n_groups=n_groups, min_stocks=min_stocks)
    sizes, coverage, group_returns, pool = _group_returns(
        groups, target.where(np.isfinite(target)), universe, n_groups, min_stock_coverage, min_stocks,
    )
    comparable = group_returns.dropna(how="any")
    high, low = group_returns[f"G{n_groups}"], group_returns["G1"]
    spread = (high - low).rename("high_minus_low")
    high_excess = (high - pool).rename("high_minus_pool")
    tests = {grp: hac_mean_test(group_returns[grp] - pool, lag=hac_lag) for grp in group_returns}
    tests["high_minus_low"] = hac_mean_test(spread, lag=hac_lag)
    spread_vol = spread.std(ddof=1)
    nav = pd.Series(np.nan, index=signal.index, name="high_low_nav")
    observed_spread = spread.dropna()
    if (observed_spread <= -1).any():
        # A <= -100% return renders the remainder of the compounded spread undefined.
        first_invalid = observed_spread.le(-1).idxmax()
        observed_spread = observed_spread.loc[observed_spread.index < first_invalid]
        nav_status = "non_positive_gross_return"
    else:
        nav_status = "ok" if len(observed_spread) else "no_observations"
    nav.loc[observed_spread.index] = observed_spread.add(1).cumprod()
    drawdown = nav / nav.cummax().clip(lower=1) - 1
    summary = pd.Series(_ic_summary(daily) | {
        "mean_high_minus_low": spread.mean(),
        "mean_high_minus_pool": high_excess.mean(),
        "valid_group_days": len(comparable),
        "valid_high_low_days": int(spread.count()),
        "high_low_max_drawdown": drawdown.min(),
        "high_low_sharpe": spread.mean() / spread_vol * np.sqrt(annualization_days) if spread_vol > 0 else np.nan,
    })
    ic = daily["rank_ic"]
    ic_acf = {}
    for lag in range(1, ic_lags + 1):
        paired = pd.concat([ic, ic.shift(lag).rename("lagged")], axis=1).dropna()
        ic_acf[lag] = (paired.iloc[:, 0].corr(paired.iloc[:, 1])
                       if len(paired) >= 2 and paired.nunique().min() > 1 else np.nan)
    return {
        "summary": summary,
        "daily": daily,
        "daily_ic": ic,
        "monthly_ic": ic.resample("MS").agg(["mean", "count"]),
        "ic_autocorrelation": pd.Series(ic_acf, name="autocorrelation"),
        "group_sizes": sizes,
        "group_coverage": coverage,
        "group_returns": group_returns,
        "group_comparable_mean": comparable.mean(),
        "group_tests": pd.DataFrame.from_dict(tests, orient="index"),
        "pool_return": pool,
        "spread": spread,
        "high_excess": high_excess,
        "high_low_nav": nav,
        "high_low_nav_status": nav_status,
    }


def _zscore(frame: pd.DataFrame) -> pd.DataFrame:
    std = frame.std(axis=1, ddof=0)
    return frame.sub(frame.mean(axis=1), axis=0).div(std.where(std.gt(1e-12)), axis=0)


def _neutral_residual(signal, float_cap, industry, exposures):
    for name, frame in [("float_cap", float_cap), ("industry", industry), *exposures.items()]:
        _check_aligned(signal, frame, name)
    values = signal.to_numpy(dtype=float)
    size = float_cap.to_numpy(dtype=float)
    sectors = industry.to_numpy()
    extra = [frame.to_numpy(dtype=float) for frame in exposures.values()]
    result = np.full(values.shape, np.nan)
    for row in range(len(signal)):
        valid = np.isfinite(values[row]) & np.isfinite(size[row]) & (size[row] > 0)
        sector_not_missing = pd.notna(sectors[row]) & (sectors[row].astype(str) != "")
        valid &= sector_not_missing
        for value in extra:
            valid &= np.isfinite(value[row])
        if valid.sum() <= 1:
            continue
        sector_code, categories = pd.factorize(sectors[row, valid], sort=False)
        y = values[row, valid]
        x = np.column_stack([np.log(size[row, valid]), *[value[row, valid] for value in extra]])
        counts = np.bincount(sector_code, minlength=len(categories))
        # Removing industry means is equivalent to projecting out all industry dummies.
        y = y - (np.bincount(sector_code, weights=y) / counts)[sector_code]
        for col in range(x.shape[1]):
            x[:, col] -= (np.bincount(sector_code, weights=x[:, col]) / counts)[sector_code]
        scale = np.sqrt(np.sum(x**2, axis=0))
        active = scale > 0
        x = x[:, active] / scale[active]
        beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
        if valid.sum() > len(categories) + rank:
            result[row, valid] = y - x @ beta
    return pd.DataFrame(result, index=signal.index, columns=signal.columns)


def preprocess_factor(
    signal: pd.DataFrame,
    *,
    universe: pd.DataFrame | None = None,
    float_cap: pd.DataFrame | None = None,
    industry: pd.DataFrame | None = None,
    exposures: Mapping[str, pd.DataFrame] | None = None,
    mad_limit: float | None = 3.0,
    neutralize: bool = False,
) -> pd.DataFrame:
    """MAD winsorization, Z-score, optional neutralization/orthogonalization, final Z-score."""
    scores = _valid_signal(signal, universe)
    if mad_limit is not None:
        if mad_limit <= 0 or not np.isfinite(mad_limit):
            raise ValueError("MAD limit must be positive or None.")
        median = scores.median(axis=1)
        mad = scores.sub(median, axis=0).abs().median(axis=1)
        limit = mad_limit * 1.4826 * mad.where(mad.gt(0))
        scores = scores.clip(lower=median - limit, upper=median + limit, axis=0)
    scores = _zscore(scores)
    if neutralize:
        if float_cap is None or industry is None:
            raise ValueError("Neutralization requires aligned float_cap and industry.")
        scores = _zscore(_neutral_residual(scores, float_cap, industry, exposures or {}))
    elif exposures:
        raise ValueError("Optional exposures are applied with neutralize=True.")
    return scores


def market_regimes(benchmark_close: pd.Series, *, lookback: int = 60, threshold: float = 0.05) -> pd.Series:
    """Market state observed at the end of each signal date."""
    if lookback < 1 or threshold <= 0 or not np.isfinite(threshold):
        raise ValueError("Market-regime lookback and threshold must be positive.")
    if (
        not isinstance(benchmark_close.index, pd.DatetimeIndex)
        or not benchmark_close.index.is_unique
        or not benchmark_close.index.is_monotonic_increasing
    ):
        raise ValueError("Benchmark needs unique, sorted session dates.")
    close = benchmark_close.where(np.isfinite(benchmark_close) & benchmark_close.gt(0))
    change = close.div(close.shift(lookback)).sub(1)
    state = pd.Series(pd.NA, dtype="string", index=change.index, name="market_regime")
    state.loc[change.notna()] = "sideways"
    state.loc[change >= threshold] = "bull"
    state.loc[change <= -threshold] = "bear"
    return state


def plot_factor_evaluation(result: dict):
    """Create a four-panel diagnostic for one factor and sample."""
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, ax = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    ic, mean_returns, nav, monthly = (
        result[name] for name in ("daily_ic", "group_comparable_mean", "high_low_nav", "monthly_ic")
    )
    ax[0, 0].plot(ic.index, ic)
    ax[0, 0].set_title("Daily Rank IC")
    ax[0, 1].bar(mean_returns.index, mean_returns)
    ax[0, 1].set_title("Mean forward return by group, common days")
    ax[0, 1].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax[1, 0].plot(nav.dropna().index, nav.dropna())
    ax[1, 0].set_title("Research High-Low compounded NAV")
    ax[1, 1].plot(monthly.index, monthly["mean"], marker="o")
    ax[1, 1].set_title("Monthly mean Rank IC")
    for axis in (ax[0, 0], ax[0, 1], ax[1, 1]):
        axis.axhline(0, color="0.5", linewidth=0.8)
    ax[1, 0].axhline(1, color="0.5", linewidth=0.8)
    return fig


def delayed_prediction(signal, delayed_targets, *, universe=None, min_stocks=10, min_stock_coverage=0.8,
                       backend="reference", threads=None):
    """Use a common sample for delayed one-period targets and report first half-life crossing."""
    if not delayed_targets:
        return pd.DataFrame(), None
    common = _valid_signal(signal, universe).notna()
    for name, target in delayed_targets.items():
        if not isinstance(name, int) or name < 1:
            raise ValueError("Delayed target keys must be positive day numbers.")
        _check_aligned(signal, target, f"delayed target {name}")
        common &= np.isfinite(target)
    rows = {}
    for horizon, target in sorted(delayed_targets.items()):
        result = daily_rank_ic(signal, target, universe=common, min_stocks=min_stocks,
                               min_stock_coverage=min_stock_coverage, backend=backend, threads=threads)
        rows[horizon] = _ic_summary(result)
    curve = pd.DataFrame.from_dict(rows, orient="index").rename_axis("delay_day")
    baseline = curve.loc[1, "mean_rank_ic"] if 1 in curve.index else np.nan
    crossings = curve.index[(curve.index > 1) & curve["mean_rank_ic"].le(baseline / 2)]
    half_life = int(crossings[0] - 1) if baseline > 0 and len(crossings) else None
    return curve, half_life


def evaluate_factor(
    signal: pd.DataFrame,
    target: pd.DataFrame,
    *,
    universe: pd.DataFrame | None = None,
    direction: int = 1,
    min_stocks: int = 10,
    min_stock_coverage: float = 0.8,
    n_groups: int = 5,
    float_cap: pd.DataFrame | None = None,
    industry: pd.DataFrame | None = None,
    exposures: Mapping[str, pd.DataFrame] | None = None,
    benchmark_close: pd.Series | None = None,
    regime_lookback: int = 60,
    regime_threshold: float = 0.05,
    delayed_targets: Mapping[int, pd.DataFrame] | None = None,
    alternate_targets: Mapping[str, pd.DataFrame] | None = None,
    perturbations: Mapping[str, pd.DataFrame] | None = None,
    mad_limit: float = 3.0,
    hac_lag: int | None = None,
    ic_lags: int = 20,
    make_figures: bool = False,
    backend: str = "reference",
    threads: int | None = None,
) -> dict:
    """Evaluate a frozen direction, raw and neutralized variants, and robustness."""
    if direction not in (-1, 1):
        raise ValueError("direction must be -1 or 1.")
    oriented = direction * _valid_signal(signal, universe)
    score_options = dict(min_stocks=min_stocks, min_stock_coverage=min_stock_coverage,
                         backend=backend, threads=threads)
    options = dict(**score_options, n_groups=n_groups, hac_lag=hac_lag, ic_lags=ic_lags)
    raw = evaluate_signal(oriented, target, universe=universe, **options)
    original_summary = raw["summary"][["mean_rank_ic", "daily_icir"]] * direction
    out = {"raw": raw, "original_ic": original_summary, "matched_raw": None,
           "neutral": None, "heterogeneity": {}, "robustness": {}, "figures": {},
           "status": {}}
    status = out["status"]
    neutral = None
    if float_cap is None or industry is None:
        status["neutral"] = "missing_float_cap_or_industry"
    else:
        neutral = preprocess_factor(oriented, universe=universe, float_cap=float_cap,
                                    industry=industry, exposures=exposures,
                                    mad_limit=mad_limit, neutralize=True)
        mutual = np.isfinite(neutral) & np.isfinite(oriented)
        out["matched_raw"] = evaluate_signal(oriented, target, universe=mutual, **options)
        out["neutral"] = evaluate_signal(neutral, target, universe=mutual, **options)
        status["neutral"] = "ok" if mutual.to_numpy().any() else "no_valid_residuals"
    if make_figures:
        out["figures"]["raw"] = plot_factor_evaluation(out["matched_raw"] or raw)
        if out["neutral"] is not None:
            out["figures"]["neutral"] = plot_factor_evaluation(out["neutral"])

    evaluation_signal = neutral if status["neutral"] == "ok" else oriented
    evaluation_result = out["neutral"] if status["neutral"] == "ok" else raw
    if benchmark_close is None:
        status["market_regimes"] = "missing_benchmark"
    else:
        states = market_regimes(benchmark_close, lookback=regime_lookback,
                                threshold=regime_threshold).reindex(signal.index)
        rows = {}
        daily = evaluation_result["daily"]
        excess = evaluation_result["high_excess"]
        for state in ("bull", "sideways", "bear"):
            mask = states.eq(state).fillna(False)
            rows[state] = _ic_summary(daily.loc[mask]) | {
                "mean_high_minus_pool": excess.loc[mask].mean(), "state_days": int(mask.sum()),
            }
        out["heterogeneity"]["market"] = pd.DataFrame.from_dict(rows, orient="index")
        status["market_regimes"] = "ok" if states.notna().any() else "insufficient_benchmark_history"
    if float_cap is None:
        status["size_buckets"] = "missing_float_cap"
    else:
        _check_aligned(signal, float_cap, "float_cap")
        cap_groups = quantile_groups(float_cap.where(float_cap.gt(0)), universe=universe,
                                     n_groups=3, min_stocks=max(3, min_stocks))
        size_results = {}
        for size_group, name in enumerate(("small", "middle", "large"), start=1):
            result = evaluate_signal(evaluation_signal, target, universe=cap_groups.eq(size_group), **options)
            size_results[name] = result["summary"]
        out["heterogeneity"]["size"] = pd.DataFrame.from_dict(size_results, orient="index")
        status["size_buckets"] = "ok" if cap_groups.to_numpy().any() else "insufficient_size_cross_sections"

    alternatives = {"raw": oriented, "mad_zscore": preprocess_factor(oriented, universe=universe,
                                                                     mad_limit=mad_limit)}
    for name, variant in (perturbations or {}).items():
        _check_aligned(signal, variant, f"perturbed signal {name}")
        if name in alternatives:
            raise ValueError(f"Reserved perturbation name: {name}.")
        alternatives[name] = direction * _valid_signal(variant, universe)
    common = np.isfinite(target)
    for variant in alternatives.values():
        common &= np.isfinite(variant)
    out["robustness"]["perturbations"] = pd.DataFrame.from_dict({
        name: _ic_summary(daily_rank_ic(variant, target, universe=common, **score_options))
        for name, variant in alternatives.items()
    }, orient="index")
    curve, half_life = delayed_prediction(evaluation_signal, delayed_targets, universe=universe,
                                           **score_options)
    out["robustness"]["delay_ic"] = curve
    out["robustness"]["half_life_days"] = half_life
    status["delay_ic"] = (
        "ok" if curve["valid_ic_days"].gt(0).any() else "insufficient_pair_coverage"
    ) if len(curve) else "missing_delayed_targets"
    if alternate_targets:
        if "base" in alternate_targets:
            raise ValueError("Reserved alternate target name: base.")
        targets = {"base": target, **alternate_targets}
        common = _valid_signal(evaluation_signal, universe).notna()
        for name, other_target in targets.items():
            _check_aligned(signal, other_target, f"alternate target {name}")
            common &= np.isfinite(other_target)
        out["robustness"]["alternate_targets"] = pd.DataFrame.from_dict({
            name: _ic_summary(daily_rank_ic(evaluation_signal, other_target, universe=common,
                                            **score_options))
            for name, other_target in targets.items()
        }, orient="index")
    return out
