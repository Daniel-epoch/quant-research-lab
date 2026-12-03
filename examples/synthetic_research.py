"""Run a deterministic, synthetic research workflow from a clean checkout."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from factor_gp_data import Dates, LocalSource
from factor_gp_search import SearchConfig
from factor_gp_workflow import run
from run_factor_research import ResearchConfig


def synthetic_config(root: Path) -> ResearchConfig:
    """A fixture with an intentionally planted next-session return relationship."""
    sessions = pd.date_range("2024-01-02", periods=150, freq="B")
    codes = [str(code).zfill(6) for code in range(20)]
    rng = np.random.default_rng(33)
    shocks = rng.normal(size=(len(sessions), len(codes)))
    returns = rng.normal(0, .01, shocks.shape)
    returns[1:] -= .015 * shocks[:-1]
    data = pd.MultiIndex.from_product([sessions, codes], names=["date", "code"]).to_frame(index=False)
    data["adj_close"] = (20 * np.exp(returns.cumsum(axis=0))).ravel()
    data["amount"] = np.exp(17 + shocks).ravel()
    data["open"] = data["close"] = data["adj_close"]
    data["float_cap"] = np.tile(np.arange(20) + 20, len(sessions)) * 1e7
    data["industry"] = np.tile(np.repeat(["a", "b"], 10), len(sessions))
    data["trade_status"] = "tradable"
    data["price_limit_up"] = data["open"] * 1.1
    data["price_limit_down"] = data["open"] * .9

    fixtures = root / "fixtures"
    fixtures.mkdir()
    history, future, calendar, actions, benchmark = (
        fixtures / f"{name}.parquet" for name in ("development", "holdout", "calendar", "actions", "benchmark")
    )
    cutoff = sessions[109]
    data.loc[data["date"] <= cutoff].to_parquet(history, index=False)
    data.loc[data["date"] > cutoff].to_parquet(future, index=False)
    pd.DataFrame({"date": sessions}).to_parquet(calendar, index=False)
    pd.DataFrame({"date": sessions, "close": 100 + np.arange(len(sessions))}).to_parquet(benchmark, index=False)
    pd.DataFrame(columns=["effective_date", "asset_id", "cash_dividend", "split_ratio"]).to_parquet(actions, index=False)
    mapping = {c: c for c in data}
    return ResearchConfig(
        source=LocalSource([history], mapping),
        holdout_source=LocalSource([future], mapping),
        monitor_source=LocalSource([future], mapping),
        history_start=str(sessions[0].date()),
        search_dates=Dates(sessions[8], sessions[69]),
        validation_dates=Dates(sessions[70], cutoff),
        holdout_dates=Dates(sessions[110], sessions[135]),
        monitor_end=str(sessions[-1].date()),
        output=root / "results",
        calendar_path=calendar,
        benchmark_path=benchmark,
        corporate_actions_path=actions,
        regime_lookback=10,
        search=SearchConfig(
            generations=3, population_size=10, budget=20, max_depth=3,
            min_stocks=5, min_days=10, threads=2, backend="reference",
        ),
        group_count=3, pool_size=2, validation_budget=6, min_validation_days=10,
        delay_days=(1, 2, 3), trade_settings={"adv_window": 5},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("demo_output"),
                        help="new directory for generated fixtures and reports")
    root = parser.parse_args().output.resolve()
    if root.exists():
        parser.error("output already exists; choose a new directory")
    root.mkdir(parents=True, exist_ok=False)
    config = synthetic_config(root)
    for mode in ("search", "random", "evaluate"):
        run(config, mode)
    frozen = run(config, "freeze")
    heldout = run(config, "holdout")
    if heldout["status"] != "evaluated":
        raise RuntimeError(f"Synthetic holdout did not complete: {heldout['status']}")
    config.factor_ids = (frozen["factors"][0]["id"],)
    run(config, "register")
    run(config, "monitor")
    print(f"Synthetic demo completed with {len(frozen['factors'])} frozen factor(s).")
    print(f"Review synthetic artifacts in {config.output}. No real market data was used.")


if __name__ == "__main__":
    main()
