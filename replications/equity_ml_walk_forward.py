"""Walk-forward cross-sectional return prediction and cost-aware monthly portfolios."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

COLUMNS = {
    "DATE": "date", "STKCD": "code", "ADJCLPR1": "adjusted", "CLPR": "close",
    "FULLSHR": "shares", "TRDSUM": "amount", "TRDVOL": "volume",
}
FEATURES = ["reversal", "mom3", "mom12_skip1", "vol6", "size", "liquidity"]


def market_panel(paths):
    """Reduce daily vendor data in batches and align observation dates to the market."""
    pieces, calendars = [], []
    for path in paths:
        with pq.ParquetFile(path) as stream:
            for batch in stream.iter_batches(batch_size=250_000, columns=list(COLUMNS)):
                raw = batch.to_pandas().rename(columns=COLUMNS)
                dates = raw["date"]
                if pd.api.types.is_numeric_dtype(dates):
                    dates = dates.astype("Int64").astype("string")
                raw["date"] = pd.to_datetime(dates, errors="raise").dt.normalize()
                raw["month"] = raw["date"].dt.to_period("M")
                raw["code"] = raw["code"].astype("string").str.strip().str.zfill(6)
                ordinary = raw["code"].str.fullmatch(r"(00[0-3]|30[01]|60[0135]|68[89])\d{3}", na=False)
                frame = raw.loc[ordinary].copy()
                if frame.empty:
                    continue
                calendars.append(frame.groupby("month")["date"].agg(["min", "max"]))
                for col in ("adjusted", "close", "shares", "amount", "volume"):
                    frame[col] = pd.to_numeric(frame[col], errors="coerce")
                frame = frame.loc[np.isfinite(frame["adjusted"]) & frame["adjusted"].gt(0)]
                if frame.duplicated(["date", "code"]).any():
                    raise ValueError(f"Duplicate stock-date records in {path.name}")
                frame = frame.sort_values("date", kind="stable")
                groups = frame.groupby(["month", "code"], observed=True)
                pieces.extend((groups.head(1), groups.tail(1)))
    if not pieces:
        raise ValueError("No ordinary A-share data found.")
    dates = pd.concat(calendars).groupby(level=0).agg({"min": "min", "max": "max"})
    months = pd.period_range(dates.index.min(), dates.index.max(), freq="M")
    if not months.equals(dates.index):
        raise ValueError("Input has missing market calendar months.")
    rows = pd.concat(pieces, ignore_index=True).drop_duplicates()
    if rows.duplicated(["date", "code"]).any():
        raise ValueError("Overlapping files have inconsistent stock-date records.")
    rows = rows.sort_values("date", kind="stable")
    grouped = rows.groupby(["month", "code"], observed=True)
    first, last = grouped.head(1).copy(), grouped.tail(1).copy()
    first = first.loc[first["date"].eq(first["month"].map(dates["min"]))]
    last["eligible"] = last["date"].eq(last["month"].map(dates["max"])) & last["volume"].gt(0)
    last["size"] = last["close"] * last["shares"]
    last["liquidity"] = last["amount"]
    first["trade"] = first["adjusted"].where(first["volume"].gt(0))
    # A stock missing on execution day is marked at its most recent actual close.
    codes = sorted(last["code"].unique())
    def wide(frame, column):
        return frame.pivot(index="month", columns="code", values=column).reindex(index=months, columns=codes)
    close = wide(last, "adjusted")
    execution = wide(first, "adjusted")
    mark = execution.combine_first(close.shift(1)).ffill()
    return dates, close.where(wide(last, "eligible").eq(True)), wide(last, "size"), wide(last, "liquidity"), wide(first, "trade"), mark


def synthetic_panel():
    rng = np.random.default_rng(9102)
    months = pd.period_range("2011-01", "2025-12", freq="M")
    codes = [f"S{i:03}" for i in range(160)]
    shape = (len(months), len(codes))
    size = rng.lognormal(21, 1, shape)
    liquidity = rng.lognormal(17, 1, shape)
    centered = np.log(liquidity) - 17
    noise = rng.normal(.008, .075, shape)
    noise[2:] += .014 * (centered[:-2] ** 2 - 1)
    prices = 30 * np.exp(np.cumsum(noise, axis=0))
    def frame(values):
        return pd.DataFrame(values, index=months, columns=codes)
    dates = pd.DataFrame({"min": months.to_timestamp(), "max": months.to_timestamp(how="end").normalize()}, index=months)
    return dates, frame(prices * 1.002), frame(size), frame(liquidity), frame(prices), frame(prices)


def features_and_target(close, size, liquidity, trade):
    monthly = close.pct_change(fill_method=None)
    values = [-monthly, close / close.shift(3) - 1, close.shift(1) / close.shift(12) - 1,
              monthly.rolling(6, min_periods=6).std(), size.where(size > 0),
              liquidity.rolling(3, min_periods=3).mean().where(lambda x: x > 0)]
    valid = close.notna()
    target = trade.shift(-2) / trade.shift(-1) - 1
    ranks = [x.replace([np.inf, -np.inf], np.nan).where(valid).rank(axis=1, pct=True) - .5 for x in values]
    return np.stack([r.to_numpy() for r in ranks], axis=2), target.to_numpy()


def rebalance(held, cash, selected, tradable, buy_rate, sell_rate):
    """Solve the self-financing budget after freezing shares that cannot trade."""
    old = held[tradable]
    free = cash + old.sum()
    choose = selected[tradable]
    if not choose.any():
        fees = sell_rate * old.sum()
        return np.where(tradable, 0., held), free - fees, old.sum(), fees
    weights = choose.astype(float) / choose.sum()
    low, high = 0., free
    for _ in range(45):
        midpoint = (low + high) / 2
        delta = weights * midpoint - old
        fees = buy_rate * np.maximum(delta, 0).sum() + sell_rate * np.maximum(-delta, 0).sum()
        if midpoint + fees <= free:
            low = midpoint
        else:
            high = midpoint
    target = weights * low
    delta = target - old
    fees = buy_rate * np.maximum(delta, 0).sum() + sell_rate * np.maximum(-delta, 0).sum()
    revised = held.copy()
    revised[tradable] = target
    residual = free - target.sum() - fees
    if residual < -1e-10 * max(1., free):
        raise RuntimeError("Trading exceeded the available cash.")
    return revised, max(0., residual), np.abs(delta).sum(), fees


def walk_forward(panel, first_oos):
    dates, close, size, liquidity, trade, mark = panel
    X, y = features_and_target(close, size, liquidity, trade)
    months = dates.index
    live = np.isfinite(X).all(axis=2)
    labeled = live & np.isfinite(y)
    first = dates.index.searchsorted(pd.Period(first_oos, "M"))
    if first < 36 or first >= len(months) - 2:
        raise ValueError("Require at least 36 prior months and an execution/exit pair after OOS starts.")
    names = ["momentum", "ridge", "boosted_trees", "equal_weight"]
    books = {(name, leg): (np.zeros(X.shape[1]), 1.) for name in names for leg in ("net", "gross")}
    market = mark.to_numpy()
    can_trade = trade.notna().to_numpy()
    rows, fits = [], []
    model_year = None
    for t in range(first, len(months) - 2):
        if model_year != months[t].year:
            cutoff = t - 2  # Target at t - 2 ends at the first session of t.
            valid = labeled[:cutoff + 1]
            xx, yy = X[:cutoff + 1][valid], y[:cutoff + 1][valid]
            models = {
                "ridge": Ridge(alpha=10.),
                "boosted_trees": HistGradientBoostingRegressor(
                    max_iter=90, learning_rate=.06, max_leaf_nodes=15,
                    min_samples_leaf=100, l2_regularization=1., early_stopping=False, random_state=19),
            }
            with threadpool_limits(limits=4):
                for model in models.values():
                    model.fit(xx, yy)
            historical_mean = float(yy.mean())
            model_year = months[t].year
            fits.append({"signal_month": str(months[t]), "last_training_label_month": str(months[cutoff]),
                         "last_label_exit_date": dates.iloc[cutoff + 2]["min"], "training_rows": len(yy)})
        active = np.flatnonzero(live[t])
        if len(active) < 10:
            raise ValueError(f"Too few eligible securities in {months[t]}.")
        scores = {"momentum": X[t, active, FEATURES.index("mom12_skip1")]}
        with threadpool_limits(limits=4):
            scores.update({name: model.predict(X[t, active]) for name, model in models.items()})
        for name in names:
            chosen = np.zeros(X.shape[1], dtype=bool)
            # Select at signal time. Failed buys are skipped at execution, without substitute names.
            if name == "equal_weight":
                chosen[active] = True
            else:
                rank = np.argsort(-scores[name], kind="stable")
                chosen[active[rank[:int(np.ceil(len(active) / 10))]]] = True
            execution = t + 1
            tradable = can_trade[execution]
            current, future = market[execution], market[execution + 1]
            observed = np.isfinite(y[t, active])
            row = {"signal_month": str(months[t]), "execution_date": dates.iloc[execution]["min"],
                   "exit_date": dates.iloc[execution + 1]["min"], "model": name,
                   "scored": len(active), "label_observations": int(observed.sum()),
                   "selected": int(chosen.sum()), "selected_tradeable": int((chosen & tradable).sum())}
            if name in scores and observed.sum() >= 3:
                actual = y[t, active][observed]
                predicted = scores[name][observed]
                row["rank_ic"] = pd.Series(predicted).rank().corr(pd.Series(actual).rank())
                if name in models:
                    row["sse"] = np.square(actual - predicted).sum()
                    row["baseline_sse"] = np.square(actual - historical_mean).sum()
            for leg, buy, sell in (("net", .001, .002), ("gross", 0., 0.)):
                shares, cash = books[name, leg]
                held = shares * np.nan_to_num(current, nan=0.)
                before = held.sum() + cash
                revised, cash, turnover, fee = rebalance(held, cash, chosen, tradable, buy, sell)
                shares = np.divide(revised, current, out=np.zeros_like(revised), where=np.isfinite(current))
                after = shares @ np.nan_to_num(future, nan=0.) + cash
                row[f"{leg}_return"] = after / before - 1
                if leg == "net":
                    row.update(turnover=turnover / before, fee=fee / before,
                               frozen_weight=held[~tradable].sum() / before)
                books[name, leg] = (shares, cash)
            rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(fits)


def summary(monthly):
    rows = []
    benchmark = monthly.loc[monthly["model"].eq("equal_weight")].set_index("signal_month")["net_return"]
    for name, group in monthly.groupby("model", sort=False):
        r = group.set_index("signal_month")["net_return"]
        wealth = (1 + r).cumprod()
        drawdown = wealth / wealth.cummax().clip(lower=1.) - 1
        rows.append({
            "model": name, "months": len(group), "mean_rank_ic": group["rank_ic"].mean(),
            "forecast_r2_oos": (1 - group["sse"].sum() / group["baseline_sse"].sum()
                                if name in {"ridge", "boosted_trees"} and group["baseline_sse"].sum() else np.nan),
            "gross_cagr": (1 + group["gross_return"]).prod() ** (12 / len(r)) - 1,
            "net_cagr": wealth.iloc[-1] ** (12 / len(r)) - 1,
            "net_sharpe_cash_zero": np.sqrt(12) * r.mean() / r.std() if r.std() > 0 else np.nan,
            "worst_drawdown": drawdown.min(), "mean_turnover": group["turnover"].mean(),
            "mean_fee": group["fee"].mean(), "mean_frozen_weight": group["frozen_weight"].mean(),
            "missing_label_share": 1 - group["label_observations"].sum() / group["scored"].sum(),
            "annualized_mean_active_return": 12 * (r - benchmark).mean(),
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--data-dir", type=Path, help="Directory containing RESSET daily Parquet files")
    parser.add_argument("--first-oos", default="2018-01", help="First out-of-sample signal month")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = sorted(args.data_dir.glob("*.parquet")) if args.data_dir else []
    if args.data_dir and not paths:
        parser.error("No .parquet files in --data-dir.")
    monthly, fits = walk_forward(synthetic_panel() if args.demo else market_panel(paths), args.first_oos)
    table = summary(monthly)
    args.output.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(args.output / "monthly.csv", index=False)
    fits.to_csv(args.output / "training_windows.csv", index=False)
    table.to_csv(args.output / "summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.3, 4.8), layout="constrained")
    for name, group in monthly.groupby("model", sort=False):
        ax.plot(group["exit_date"], (1 + group["net_return"]).cumprod(), label=name)
    ax.set(xlabel="Valuation date", ylabel="Growth of 1 after costs",
           title="Out-of-sample equity portfolios" + (" · synthetic inputs" if args.demo else " · RESSET A shares"))
    ax.legend()
    fig.savefig(args.output / "net_wealth.png", dpi=150)
    plt.close(fig)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
