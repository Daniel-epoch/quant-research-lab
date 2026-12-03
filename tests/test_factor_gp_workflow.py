
import numpy as np
import pandas as pd
import pytest

from factor_gp_data import Dates, LocalSource, get_panel, split_rows
from factor_gp_library import make_weights, composite_scores, holdout_guard


def test_missing_session_and_label_boundary():
    dates = pd.date_range("2024-01-01", periods=7, freq="B")
    frame = pd.DataFrame({
        "code": ["000001"] * 6,
        "date": dates.delete(2),
        "adj_close": [10, 11, 12, 15, 18, 20],
        "amount": 100,
    })
    class Source:
        def load(self, columns, end):
            return frame.loc[:, [col for col in columns if col in frame]]
    panel = get_panel(Source(), dates, dates[-1])
    assert panel.labels(1).iloc[1, 0] != panel.labels(1).iloc[1, 0]
    subset = split_rows(panel.dates, Dates(dates[0], dates[4]), horizon=2)
    assert panel.dates[subset][-1] == dates[2]
    assert panel.features()["ret_1d"].iloc[3, 0] != panel.features()["ret_1d"].iloc[3, 0]


def test_input_paths_and_stock_codes(tmp_path):
    bars = pd.DataFrame({"DATE": ["2024-01-02"], "STKCD": [1], "PRICE": [10.],
                         "AMOUNT": [100.]})
    path = tmp_path / "quotes.parquet"
    bars.to_parquet(path)
    source = LocalSource([path], {"date": "DATE", "code": "STKCD",
                                 "adj_close": "PRICE", "amount": "AMOUNT"})
    panel = get_panel(source, pd.DatetimeIndex(["2024-01-02"]), "2024-01-02")
    assert list(panel.field("adj_close").columns) == ["000001"]
    repeated = LocalSource([path, path], source.mapping)
    with pytest.raises(ValueError, match="duplicate"):
        get_panel(repeated, panel.dates, "2024-01-02")


def test_stata_projection_without_optional_fields(tmp_path):
    path = tmp_path / "sample.dta"
    pd.DataFrame({"CODE": [1], "DATE": ["2024-01-02"], "CLOSE": [10.],
                  "AMOUNT": [100.]}).to_stata(path, write_index=False)
    source = LocalSource([path], dict(code="CODE", date="DATE", adj_close="CLOSE",
                                     amount="AMOUNT", eligible="NOT_PRESENT"))
    panel = get_panel(source, pd.DatetimeIndex(["2024-01-02"]), "2024-01-02")
    assert panel.field("eligible") is None
    assert panel.universe().iloc[0, 0]


def test_weights_and_sample_guard():
    dates = pd.date_range("2024-01-01", periods=40, freq="B")
    x = pd.DataFrame(np.tile([-1., 0., 1.], (40, 1)), index=dates)
    y = x * 0.01
    factors = {"a": x, "b": x * 2}
    weights = make_weights(factors, y, {"a": 1, "b": 2}, dates[:20], dates[20:])
    assert np.isclose(weights["equal"]["a"], .5)
    assert np.isclose(weights["icir"]["b"], 2 / 3)
    assert list(weights["ridge"]) == ["a", "b"]
    z = composite_scores(factors, weights["icir"])
    assert np.isclose(z.iloc[0, 0], -5 / 3)
    with pytest.raises(ValueError, match="after"):
        holdout_guard(Dates(dates[18], dates[30]), dates[19], [], [])

def test_workflow_end_to_end(tmp_path):
    from dataclasses import replace
    from run_factor_research import ResearchConfig
    from factor_gp_search import SearchConfig
    from factor_gp_workflow import run

    sessions = pd.date_range("2024-01-02", periods=150, freq="B")
    codes = [str(code).zfill(6) for code in range(20)]
    rng = np.random.default_rng(33)
    base = rng.normal(size=(len(sessions), len(codes)))
    returns = rng.normal(0, .01, base.shape)
    returns[1:] -= .015 * base[:-1]
    shape = base.shape
    data = pd.MultiIndex.from_product([sessions, codes], names=["date", "code"]).to_frame(index=False)
    data["adj_close"] = (20 * np.exp(returns.cumsum(axis=0))).ravel()
    data["amount"] = np.exp(17 + base).ravel()
    data["close"] = data["adj_close"]
    data["open"] = data["adj_close"]
    data["float_cap"] = (np.tile(np.arange(20), (shape[0], 1)) + 20).ravel() * 1e7
    data["industry"] = np.tile(np.repeat(["a", "b"], 10), shape[0])
    data["trade_status"] = "tradable"
    data["price_limit_up"] = data["open"] * 1.1
    data["price_limit_down"] = data["open"] * .9
    cutoff = sessions[109]
    history, future, calendar, actions, market = (tmp_path / f"{name}.parquet"
                                                   for name in ("dev", "new", "calendar", "actions", "benchmark"))
    data.loc[data["date"] <= cutoff].to_parquet(history)
    data.loc[data["date"] > cutoff].to_parquet(future)
    pd.DataFrame({"date": sessions}).to_parquet(calendar)
    pd.DataFrame({"date": sessions, "close": 100 + np.arange(len(sessions))}).to_parquet(market)
    pd.DataFrame(columns=["effective_date", "asset_id", "cash_dividend", "split_ratio"]).to_parquet(actions)
    mapping = {col: col for col in data}
    config = ResearchConfig(
        source=LocalSource([history], mapping), history_start=str(sessions[0].date()),
        holdout_source=LocalSource([future], mapping), monitor_source=LocalSource([future], mapping),
        search_dates=Dates(sessions[8], sessions[69]), validation_dates=Dates(sessions[70], cutoff),
        holdout_dates=Dates(sessions[110], sessions[135]), monitor_end=str(sessions[-1].date()),
        calendar_path=calendar, benchmark_path=market, regime_lookback=10,
        corporate_actions_path=actions, output=tmp_path / "results",
        search=SearchConfig(generations=3, population_size=10, budget=20, max_depth=3,
                            min_stocks=5, min_days=10, threads=2, backend="reference"),
        group_count=3, pool_size=2, validation_budget=6, min_validation_days=10,
        delay_days=(1, 2, 3), trade_settings={"adv_window": 5},
    )
    archive = run(config, "search")
    assert archive["sample"]["last_label_end"].startswith(str(sessions[69].date()))
    run(config, "random")
    evaluation = run(config, "evaluate")
    assert evaluation["shortlist"]
    frozen = run(config, "freeze")
    assert set(frozen["weights"]) >= {"equal", "icir", "ridge"}
    # Change only the isolated future file and repeat development stages.
    changed = data.loc[data["date"] > cutoff].copy()
    changed["amount"] *= 10
    changed["adj_close"] *= 2
    changed.to_parquet(future)
    other = replace(config, output=tmp_path / "replayed")
    assert run(other, "search") == archive
    run(other, "random")
    assert run(other, "evaluate")["shortlist"] == evaluation["shortlist"]
    assert run(other, "freeze")["manifest_id"] == frozen["manifest_id"]
    outcome = run(config, "holdout")
    assert outcome["status"] == "evaluated"
    assert all(x["trading"]["status"] == "complete" for x in outcome["composites"].values())
    with pytest.raises(FileExistsError):
        run(config, "holdout")
    config.factor_ids = (frozen["factors"][0]["id"],)
    assert len(run(config, "register")["versions"]) == 1
    assert run(config, "monitor")["updated_versions"] == 1
    assert run(config, "monitor")["updated_versions"] == 0

