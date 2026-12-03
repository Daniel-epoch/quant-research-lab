"""Teaching implementation of genetic-programming factor discovery.

Dependencies: numpy, pandas. Run: python genetic_factor_ga.py
The command-line demo is synthetic. Call run_ga(daily, trading_days) for real bars.
"""
from __future__ import annotations
# 让 Python 推迟求值类型注解。定义 Node 时，
# `Node` 这个类名还没有绑定到创建完成的类，
# 所以这条语句允许你直接在类定义内部引用 Node：

from dataclasses import dataclass
# 从 Python 标准库导入 dataclass 装饰器。
# 类定义上方的 @dataclass 会根据声明的字段生成 __init__ 等方法。
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


WINDOWS = (3, 5, 10, 20)
EPS = 1e-12


@dataclass
class Node:
    """One expression-tree node; children are sub-expressions."""
    op: str
    children: list["Node"]
    value: str | int | None = None

    def clone(self) -> "Node":
        return Node(self.op, [c.clone() for c in self.children], self.value)

    def __str__(self) -> str:
        if self.op == "feature":
            return str(self.value)
        if self.op == "window":
            return str(self.value)
        args = [str(c) for c in self.children]
        if self.op.startswith("ts_"):
            args.append(str(self.value))
        return f"{self.op}({', '.join(args)})"


BINARY = ("add", "sub", "mul")
ROLLING = ("ts_mean", "ts_std")


def children_nodes(node: Node):
    yield node
    for child in node.children:
        yield from children_nodes(child)


def depth(node: Node) -> int:
    return 1 + max((depth(c) for c in node.children), default=0)


def random_tree(features: list[str], max_depth: int, rng: random.Random) -> Node:
    if max_depth <= 1 or rng.random() < 0.25:
        return Node("feature", [], rng.choice(features))
    op = rng.choice(BINARY + ROLLING)
    if op in BINARY:
        return Node(op, [random_tree(features, max_depth - 1, rng),
                         random_tree(features, max_depth - 1, rng)])
    return Node(op, [random_tree(features, max_depth - 1, rng)],
                rng.choice(WINDOWS))


def safe_div(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    return a.div(b.where(b.abs() > EPS)).replace([np.inf, -np.inf], np.nan)


def evaluate(node: Node, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Evaluate a tree using only present/past data for each date."""
    if node.op == "feature":
        return data[str(node.value)]
    args = [evaluate(c, data) for c in node.children]
    x = args[0]
    if node.op == "neg": return -x
    if node.op == "abs": return x.abs()
    if node.op == "log": return np.log(x.abs().clip(lower=EPS))
    if node.op == "sqrt": return np.sqrt(x.abs())
    if node.op == "add": return args[0] + args[1]
    if node.op == "sub": return args[0] - args[1]
    if node.op == "mul": return args[0] * args[1]
    if node.op == "div": return safe_div(args[0], args[1])
    if node.op == "bigger": return pd.DataFrame(np.maximum(args[0], args[1]), index=x.index, columns=x.columns)
    if node.op == "smaller": return pd.DataFrame(np.minimum(args[0], args[1]), index=x.index, columns=x.columns)

    w = int(node.value)
    if node.op == "ts_delay": return x.shift(w)
    if node.op == "ts_pct": return safe_div(x, x.shift(w)) - 1.0
    if node.op == "ts_mean": return x.rolling(w, min_periods=w).mean()
    if node.op == "ts_median": return x.rolling(w, min_periods=w).median()
    if node.op == "ts_std": return x.rolling(w, min_periods=w).std(ddof=1)
    if node.op == "ts_skew": return x.rolling(w, min_periods=w).skew()
    if node.op == "ts_kurt": return x.rolling(w, min_periods=w).kurt()
    if node.op == "ts_count": return x.rolling(w, min_periods=w).apply(lambda z: pd.Series(z).nunique(), raw=True)
    if node.op == "ts_max": return x.rolling(w, min_periods=w).max()
    if node.op == "ts_min": return x.rolling(w, min_periods=w).min()
    if node.op == "ts_rank":
        return x.rolling(w, min_periods=w).apply(lambda z: pd.Series(z).rank(pct=True).iloc[-1], raw=True)
    if node.op == "ts_argmax": return x.rolling(w, min_periods=w).apply(lambda z: float(np.argmax(z)), raw=True)
    if node.op == "ts_argmin": return x.rolling(w, min_periods=w).apply(lambda z: float(np.argmin(z)), raw=True)
    if node.op == "ts_autocorr":
        return x.rolling(w, min_periods=w).apply(lambda z: pd.Series(z).autocorr(lag=1), raw=False)
    if node.op == "ts_corr":
        y = args[1]
        return x.rolling(w, min_periods=w).corr(y)
    raise ValueError(f"Unknown operator: {node.op}")


def prepare_daily_data(daily, trading_days):
    """Turn daily bars into date x stock matrices on the full market calendar."""
    daily = daily[["CODE", "QDATE", "adj_close", "amount"]].copy()
    daily["QDATE"] = pd.to_datetime(daily["QDATE"].astype(str), errors="raise").dt.normalize()
    calendar = pd.DatetimeIndex(
        pd.to_datetime(pd.Index(trading_days).astype(str), errors="raise")
    ).normalize().sort_values()
    if calendar.hasnans or not calendar.is_unique:
        raise ValueError("trading_days must contain distinct, valid market dates.")
    if not daily["QDATE"].isin(calendar).all() or daily["CODE"].isna().any():
        raise ValueError("Each row needs a stock code and a date in trading_days.")

    wide = daily.pivot(index="QDATE", columns="CODE", values=["adj_close", "amount"])
    close = wide["adj_close"].reindex(calendar).astype(float)
    amount = wide["amount"].reindex(calendar).astype(float)
    close = close.where(np.isfinite(close) & close.gt(0))
    amount = amount.where(np.isfinite(amount) & amount.ge(0))
    # Data vendors may fill suspended days with a stale close and zero turnover.
    close = close.mask(amount.eq(0))
    features = {
        "ret_1d": safe_div(close, close.shift(1)).sub(1),
        "log_amount": np.log1p(amount.where(amount.gt(0))),
    }
    target = safe_div(close.shift(-1), close).sub(1)
    return features, target


def make_simulated_data(seed=7, n_stocks=50, n_days=660):
    """Simulated bars with an explicitly planted next-day signal."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2017-01-02", periods=n_days)
    stocks = [f"S{i:03d}" for i in range(n_stocks)]
    signal = rng.normal(size=(n_days, n_stocks))
    log_returns = rng.normal(0, 0.02, size=signal.shape)
    log_returns[1:] -= 0.012 * signal[:-1]
    daily = pd.MultiIndex.from_product([dates, stocks], names=["QDATE", "CODE"]).to_frame(index=False)
    daily["adj_close"] = (20 * np.exp(log_returns.cumsum(axis=0))).ravel()
    daily["amount"] = np.exp(16 + signal).ravel()
    return daily, dates


def rank_ic_summary(factor, target, min_stocks=10, min_stock_coverage=0.8):
    """Rank only paired observations. One Spearman IC per date."""
    from factor_gp_search import daily_rank_ic
    rank_ic = daily_rank_ic(factor, target, min_stocks, min_stock_coverage, backend="reference")
    eligible = np.isfinite(target).sum(axis=1).ge(min_stocks)
    mean_ic, std_ic = rank_ic.mean(), rank_ic.std(ddof=1)
    return {
        "mean_ic": float(mean_ic),
        "icir": float(mean_ic / std_ic) if std_ic > EPS else np.nan,
        "n_days": int(rank_ic.count()),
        "eligible_days": int(eligible.sum()),
    }


def tournament(population: list[Node], scores: dict[str, float], rng: random.Random, k: int = 4) -> Node:
    contestants = rng.sample(population, k=min(k, len(population)))
    return max(contestants, key=lambda n: scores[str(n)]).clone()
# - `rng.sample`：**无放回随机抽样**，从整个种群里随机抽出 `k` 个个体，作为参赛者
# - `min(k, len(population))` 防御：如果种群总数比k还小，就取全部，避免sample报错

def crossover(a: Node, b: Node, rng: random.Random, max_depth: int) -> Node:
    """Replace a random subtree in a with a random subtree from b."""
    child = a.clone()
    candidates_a = list(children_nodes(child))
    candidates_b = list(children_nodes(b))
    target, donor = rng.choice(candidates_a), rng.choice(candidates_b)
    replacement = donor.clone()
    if target is child:
        child = replacement
    else:
        for parent in children_nodes(child):
            for j, c in enumerate(parent.children):
                if c is target:
                    parent.children[j] = replacement
                    break
    return child if depth(child) <= max_depth else a.clone()


def mutate(tree: Node, features: list[str], rng: random.Random, max_depth: int) -> Node:
    child = tree.clone()
    nodes = list(children_nodes(child))
    target = rng.choice(nodes)
    replacement = random_tree(features, min(3, max_depth), rng)
    if target is child:
        child = replacement
    else:
        for parent in children_nodes(child):
            for j, c in enumerate(parent.children):
                if c is target:
                    parent.children[j] = replacement
                    break
    return child if depth(child) <= max_depth else tree.clone()


def run_ga(daily, trading_days, generations=10, population_size=24, seed=123,
           max_depth=10, train_fraction=0.7, min_stocks=10):
    """Return the training candidate archive and evaluate the frozen winner."""
    if generations < 1 or population_size < 3 or max_depth < 1 or not 0 < train_fraction < 1:
        raise ValueError("Use positive generations/depth, at least 3 trees, and 0 < train_fraction < 1.")
    rng = random.Random(seed)
    data, target = prepare_daily_data(daily, trading_days)
    features = list(data)
    split = int(len(target) * train_fraction)
    # A common start for all candidates, including nested rolling operators.
    warmup = 1 + (max_depth - 1) * (max(WINDOWS) - 1)
    training = slice(warmup, split - 1)  # Drop the label that would end on the first test date.
    testing = slice(split, -1)        # The last date has no next-day price.
    train_target, test_target = target.iloc[training], target.iloc[testing]
    if min(len(train_target), len(test_target)) < 20:
        raise ValueError("Provide more dates so training and test each have 20+ days after warmup.")

    population = [Node("feature", [], name) for name in features]
    population += [random_tree(features, max_depth, rng)
                   for _ in range(population_size - len(population))]
    archive = {}
    for generation in range(generations):
        scores = {}
        for tree in population:
            key = str(tree)
            if key not in archive:
                factor = evaluate(tree, data)
                metrics = rank_ic_summary(factor.iloc[training], train_target, min_stocks)
                enough_days = metrics["n_days"] >= max(20, 0.8 * metrics["eligible_days"])
                fitness = abs(metrics["icir"]) if enough_days and np.isfinite(metrics["icir"]) else -np.inf
                archive[key] = (fitness, metrics, tree)
            scores[key] = archive[key][0]

        ranked = sorted(population, key=lambda tree: scores[str(tree)], reverse=True)
        best = ranked[0]
        fitness, metrics, _ = archive[str(best)]
        print(f"gen={generation + 1:02d} fitness={fitness:.4f} "
              f"train_ICIR={metrics['icir']:+.4f} unique_evaluated={len(archive)} formula={best}")
        if generation + 1 == generations:
            break

        new_population = [best.clone()]
        while len(new_population) < population_size:
            child = tournament(population, scores, rng)
            if rng.random() < 0.7:
                donor = tournament(population, scores, rng)
                child = crossover(child, donor, rng, max_depth)
            if rng.random() < 0.25:
                child = mutate(child, features, rng, max_depth)
            new_population.append(child)
        population = new_population

    fitness, train_metrics, best_tree = max(archive.values(), key=lambda entry: entry[0])
    if not np.isfinite(fitness):
        raise ValueError("No formula met the training coverage and ICIR requirements.")
    direction = 1 if train_metrics["mean_ic"] >= 0 else -1
    signal = direction * evaluate(best_tree, data)
    test_metrics = rank_ic_summary(signal.iloc[testing], test_target, min_stocks)
    print(f"selected={best_tree} direction={direction:+d}")
    print(f"test_rank_IC={test_metrics['mean_ic']:+.4f} test_ICIR={test_metrics['icir']:+.4f} "
          f"valid_days={test_metrics['n_days']}/{test_metrics['eligible_days']}")
    candidates = pd.DataFrame([
        {
            "formula": formula,
            "tree": tree,
            "fitness": score,
            "train_mean_ic": metrics["mean_ic"],
            "train_icir": metrics["icir"],
            "train_valid_days": metrics["n_days"],
            "train_eligible_days": metrics["eligible_days"],
            "passed_training": np.isfinite(score),
            "direction": (1 if metrics["mean_ic"] >= 0 else -1) if np.isfinite(score) else None,
        }
        for formula, (score, metrics, tree) in archive.items()
    ]).sort_values("fitness", ascending=False, kind="stable", ignore_index=True)
    candidates["direction"] = candidates["direction"].astype("Int8")
    return {
        "formula": str(best_tree),
        "tree": best_tree,
        "direction": direction,
        "train": train_metrics,
        "test": test_metrics,
        "signal": signal,
        "candidates": candidates,
        "train_first_signal": train_target.index[0],
        "train_last_signal": train_target.index[-1],
        "test_first_signal": test_target.index[0],
    }




def factor_metrics(signal, target, test_start, n_groups=5, min_stocks=10):
    """Compatibility entry point for single-factor diagnostics."""
    from factor_gp_evaluation import evaluate_signal, plot_factor_evaluation
    if not signal.index.equals(target.index) or not signal.columns.equals(target.columns):
        raise ValueError("Signal and target must have identical dates and security codes.")
    selected = signal.index >= pd.Timestamp(test_start)
    result = evaluate_signal(signal.loc[selected], target.loc[selected], n_groups=n_groups,
                             min_stocks=min_stocks)
    result["figure"] = plot_factor_evaluation(result)
    return result


if __name__ == "__main__":
    daily, trading_days = make_simulated_data()
    result = run_ga(daily, trading_days)

    _, target = prepare_daily_data(daily, trading_days)

    metrics = factor_metrics(
        signal=result["signal"],                # 已按训练期确定的方向调整
        target=target,
        test_start=result["test_first_signal"],
        n_groups=5,
        min_stocks=10,                          # 与 run_ga() 的设置一致
    )

    print(metrics["summary"].round(4).to_string())
    print(metrics["group_returns"].dropna().head().to_string())
    plt.show()
