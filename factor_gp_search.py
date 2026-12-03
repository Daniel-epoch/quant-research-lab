"""Deterministic genetic-programming search and paired cross-sectional Rank IC."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd

from genetic_factor_ga import Node, children_nodes, crossover, depth, evaluate

try:
    import numba
except ImportError:
    numba = None


@dataclass(frozen=True)
class SearchConfig:
    generations: int = 150
    population_size: int = 128
    max_depth: int = 5
    seed: int = 123
    budget: int = 5000
    method: str = "gp"
    windows: tuple[int, ...] = (3, 5, 10, 20)
    min_stocks: int = 10
    min_stock_coverage: float = 0.8
    min_day_coverage: float = 0.8
    min_days: int = 20
    threads: int = 16
    cache_mb: int = 256
    backend: str = "numba"


def tree_to_dict(tree: Node) -> dict:
    return {
        "op": tree.op, "value": tree.value,
        "children": [tree_to_dict(child) for child in tree.children],
    }


def tree_from_dict(data: dict) -> Node:
    return Node(data["op"], [tree_from_dict(child) for child in data["children"]], data["value"])


def _tree_key(tree: Node) -> tuple:
    return tree.op, tree.value, tuple(_tree_key(child) for child in tree.children)


def structural_id(tree: Node) -> str:
    return sha256(json.dumps(_tree_key(tree), ensure_ascii=False).encode()).hexdigest()


def _check_axes(x: pd.DataFrame, y: pd.DataFrame) -> None:
    if (not y.index.equals(x.index) or not y.columns.equals(x.columns)
            or not y.index.is_unique or not y.columns.is_unique):
        raise ValueError("factor and target must have identical, unique date and stock axes")


def _reference_ic(factor, target, min_stocks, min_stock_coverage):
    paired = np.isfinite(factor) & np.isfinite(target)
    counts = paired.sum(axis=1)
    available = np.isfinite(target).sum(axis=1)
    # Pandas ranks only the paired observations, with average ranks for ties.
    x = factor.where(paired).rank(axis=1)
    y = target.where(paired).rank(axis=1)
    x = x.sub(x.mean(axis=1), axis=0)
    y = y.sub(y.mean(axis=1), axis=0)
    denom = (x.pow(2).sum(axis=1) * y.pow(2).sum(axis=1)).pow(0.5)
    return (x * y).sum(axis=1).div(denom.where(denom > 0)).where(
        (counts >= min_stocks) & (counts >= min_stock_coverage * available)
    )


if numba is not None:
    @numba.njit(cache=True, parallel=True)
    def _paired_ic_rows(factor, target, return_order, available, min_stocks, coverage):
        result = np.full(factor.shape[0], np.nan)
        for t in numba.prange(factor.shape[0]):
            n = 0
            columns = np.empty(available[t], dtype=np.int32)
            values = np.empty(available[t], dtype=np.float64)
            # Compact on the label's sorted order, retaining only paired stocks.
            for pos in range(available[t]):
                col = return_order[t, pos]
                if np.isfinite(factor[t, col]):
                    columns[n] = col
                    values[n] = factor[t, col]
                    n += 1
            if n < min_stocks or n < coverage * available[t]:
                continue

            order = np.argsort(values[:n])
            x_rank = np.empty(n)
            center = (n + 1) * 0.5
            start = 0
            while start < n:
                end = start + 1
                while end < n and values[order[end]] == values[order[start]]:
                    end += 1
                average = (start + end + 1) * 0.5 - center
                for pos in range(start, end):
                    x_rank[order[pos]] = average
                start = end

            xx = 0.
            yy = 0.
            xy = 0.
            start = 0
            while start < n:
                end = start + 1
                while end < n and target[t, columns[end]] == target[t, columns[start]]:
                    end += 1
                y_rank = (start + end + 1) * 0.5 - center
                for pos in range(start, end):
                    x = x_rank[pos]
                    xx += x * x
                    yy += y_rank * y_rank
                    xy += x * y_rank
                start = end
            if xx > 0 and yy > 0:
                result[t] = xy / np.sqrt(xx * yy)
        return result


class _RankScorer:
    """Prepare target ranks once so each new formula sorts only its own values."""

    def __init__(self, target, min_stocks, coverage, backend, threads):
        self.target = target
        self.min_stocks = min_stocks
        self.coverage = coverage
        self.backend = backend
        self.threads = threads
        self.values = np.ascontiguousarray(target.to_numpy(dtype=np.float64))
        finite = np.isfinite(self.values)
        self.available = finite.sum(axis=1)
        self.eligible_days = int((self.available >= min_stocks).sum())
        if backend == "numba":
            if numba is None:
                raise ImportError("Install numba or choose backend='reference'.")
            # Force nonfinite values to the end. A tied return's rank is computed
            # after we remove the candidate-specific unpaired stocks.
            self.return_order = np.argsort(
                np.where(finite, self.values, np.inf), axis=1
            ).astype(np.int32)
        elif backend != "reference":
            raise ValueError("backend must be 'reference' or 'numba'")

    def ic(self, factor: pd.DataFrame) -> pd.Series:
        _check_axes(factor, self.target)
        if self.backend == "reference":
            return _reference_ic(
                factor, self.target, self.min_stocks, self.coverage
            ).rename("rank_ic")
        values = np.ascontiguousarray(factor.to_numpy(dtype=np.float64))
        previous_threads = numba.get_num_threads()
        threads = min(self.threads or previous_threads, numba.config.NUMBA_NUM_THREADS)
        numba.set_num_threads(threads)
        try:
            result = _paired_ic_rows(
                values, self.values, self.return_order, self.available,
                self.min_stocks, self.coverage,
            )
        finally:
            numba.set_num_threads(previous_threads)
        return pd.Series(result, index=factor.index, name="rank_ic")


def daily_rank_ic(factor, target, min_stocks=10, min_stock_coverage=.8, *,
                  backend="reference", threads=None):
    """One paired Spearman correlation per date, with strict panel alignment."""
    if min_stocks < 2 or not 0 <= min_stock_coverage <= 1:
        raise ValueError("invalid Rank IC coverage configuration")
    _check_axes(factor, target)
    return _RankScorer(target, min_stocks, min_stock_coverage, backend, threads).ic(factor)


class _Evaluator:
    """Evaluate recurring subtrees once and bound the retained panel bytes."""

    def __init__(self, features, cache_mb, backend="reference", threads=None):
        self.features = features
        self.capacity = cache_mb * 1024 ** 2
        self.cache = OrderedDict()
        self.size = 0
        self.backend = backend
        self.threads = threads

    def release_cache(self):
        self.cache.clear()
        self.size = 0
        self.capacity = 0

    def __call__(self, tree):
        if tree.op == "feature":
            return self.features[tree.value]
        if tree.op not in {"add", "sub", "mul", "ts_mean", "ts_std"}:
            # Retain the legacy evaluator for explicit user-provided operators.
            return evaluate(tree, self.features)
        key = _tree_key(tree)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key][0]

        x = self(tree.children[0])
        if tree.op in {"ts_mean", "ts_std"}:
            w = int(tree.value)
            rolling = x.rolling(w, min_periods=w)
            apply = rolling.mean if tree.op == "ts_mean" else rolling.std
            # The Pandas Numba engine uses the same fixed-window algorithm
            # while distributing independent stock columns over CPU threads.
            if self.backend == "numba" and x.size >= 500_000:
                previous_threads = numba.get_num_threads()
                numba.set_num_threads(min(self.threads or previous_threads,
                                          numba.config.NUMBA_NUM_THREADS))
                try:
                    output = apply(engine="numba", engine_kwargs={"parallel": True})
                finally:
                    numba.set_num_threads(previous_threads)
            else:
                output = apply()
        else:
            y = self(tree.children[1])
            op = {"add": np.add, "sub": np.subtract, "mul": np.multiply}[tree.op]
            a, b = x.to_numpy(copy=False), y.to_numpy(copy=False)
            output = pd.DataFrame(op(a, b), index=x.index, columns=x.columns)
        size = output.shape[0] * output.shape[1] * np.dtype(np.float64).itemsize
        if size <= self.capacity:
            while self.size + size > self.capacity:
                _, (_, old_size) = self.cache.popitem(last=False)
                self.size -= old_size
            self.cache[key] = output, size
            self.size += size
        return output


def evaluate_tree(tree, features):
    """Calculate an archived expression against labeled date × stock panels."""
    if not features:
        raise ValueError("provide at least one feature")
    first = next(iter(features.values()))
    for data in features.values():
        _check_axes(data, first)
    if not first.index.is_monotonic_increasing:
        raise ValueError("feature dates must be sorted")
    return _Evaluator(features, 0)(tree)


def _random_tree(features, max_depth, windows, rng):
    if max_depth < 2 or rng.random() < .25:
        return Node("feature", [], rng.choice(features))
    op = rng.choice(("add", "sub", "mul", "ts_mean", "ts_std"))
    first = _random_tree(features, max_depth - 1, windows, rng)
    if op in {"add", "sub", "mul"}:
        return Node(op, [first, _random_tree(features, max_depth - 1, windows, rng)])
    return Node(op, [first], rng.choice(windows))


def _mutate(tree, features, config, rng):
    child = tree.clone()
    target = rng.choice(list(children_nodes(child)))
    replacement = _random_tree(features, min(3, config.max_depth), config.windows, rng)
    if target is child:
        return replacement
    for parent in children_nodes(child):
        for position, current in enumerate(parent.children):
            if current is target:
                parent.children[position] = replacement
                return child if depth(child) <= config.max_depth else tree
    return child


def _next_population(population, archive, features, config, rng):
    def select(candidates):
        return max(candidates, key=lambda tree: (
            archive[_tree_key(tree)]["fitness"]
            if archive[_tree_key(tree)]["fitness"] is not None else -np.inf
        ))

    def breed():
        child = select(rng.sample(population, k=min(4, len(population))))
        if rng.random() < .7:
            parent = select(rng.sample(population, k=min(4, len(population))))
            child = crossover(child, parent, rng, config.max_depth)
        if rng.random() < .25:
            child = _mutate(child, features, config, rng)
        return child

    children = [select(population)] if config.method == "gp" else []
    seen = set()
    attempts = 0
    while len(children) < config.population_size and attempts < 64:
        if attempts < 12 and config.method == "gp":
            child = breed()
        else:
            child = _random_tree(features, config.max_depth, config.windows, rng)
        key = _tree_key(child)
        if key in archive or key in seen:
            attempts += 1
            continue
        children.append(child)
        seen.add(key)
        attempts = 0
    return children


def _fingerprint(features, target):
    digest = sha256()
    for axis in (target.index, target.columns):
        digest.update(pd.util.hash_pandas_object(axis, index=False).to_numpy().tobytes())
    for name, panel in (*features.items(), ("target", target)):
        digest.update(json.dumps((name, panel.shape), ensure_ascii=False).encode())
        values = panel.to_numpy(dtype=np.float64, copy=False)
        for start in range(0, len(values), 32):
            digest.update(np.ascontiguousarray(values[start:start + 32]).data)
    return digest.hexdigest()


def _save_checkpoint(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False, suffix=".json.tmp"
    ) as out:
        temporary = Path(out.name)
        try:
            json.dump(result, out, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        except BaseException:
            out.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _score_tree(evaluator, scorer, tree, take_factor, log):
    try:
        return scorer.ic(evaluator(tree).iloc[take_factor])
    except MemoryError:
        # Leave the exception scope before retrying so the failed stack can
        # release its partially computed matrices.
        pass
    evaluator.release_cache()
    if log is not None:
        log("Memory pressure: subtree cache disabled, retrying formula once")
    return scorer.ic(evaluator(tree).iloc[take_factor])


def search_factors(features, target, *, train_start, train_end, archive_path,
                   config=SearchConfig(), provenance=None, resume=False,
                   label_end_dates=None, log=print):
    """Score only the search period, checkpointing completed generations."""
    if (not features or config.population_size < 2 or config.budget < 1
            or config.generations < 1 or config.max_depth < 1 or config.threads < 1
            or config.cache_mb < 0 or config.min_days < 2 or config.min_stocks < 2
            or not config.windows or any(w < 2 for w in config.windows)
            or not 0 <= config.min_day_coverage <= 1 or not 0 <= config.min_stock_coverage <= 1
            or config.method not in {"gp", "random"}):
        raise ValueError("invalid genetic search configuration")
    for name, panel in features.items():
        if not isinstance(name, str) or not name:
            raise ValueError("feature names must be nonempty strings")
        _check_axes(panel, target)
    dates = target.index
    if not isinstance(dates, pd.DatetimeIndex) or not dates.is_monotonic_increasing:
        raise ValueError("target dates must be a sorted DatetimeIndex")
    train_start, train_end = pd.Timestamp(train_start), pd.Timestamp(train_end)
    if pd.isna(train_start) or pd.isna(train_end) or train_start > train_end:
        raise ValueError("train_start and train_end must be valid and ordered")
    if label_end_dates is None:
        ends = pd.Series(dates, index=dates).shift(-1)
    elif isinstance(label_end_dates, pd.Series):
        if not label_end_dates.index.equals(dates):
            raise ValueError("label_end_dates must align with the target dates")
        ends = pd.to_datetime(label_end_dates)
    else:
        ends = pd.Series(pd.to_datetime(label_end_dates), index=dates)
    selected = (dates >= train_start) & (dates <= train_end) & ends.le(train_end).to_numpy()
    if np.any(selected & ends.le(dates).to_numpy()):
        raise ValueError("every scored label must end after its signal date")
    if selected.sum() < config.min_days:
        raise ValueError("training span has fewer aligned labels than min_days")
    positions = np.flatnonzero(selected)
    last_observation = positions[-1] + 1
    # Keep the caller's history start. Restarting floating-point rolling sums
    # mid-series can break ties and change ranks even with an adequate lookback.
    start_data = {name: panel.iloc[:last_observation] for name, panel in features.items()}
    contiguous = len(positions) == positions[-1] - positions[0] + 1
    train_target = target.iloc[positions[0]:last_observation] if contiguous else target.iloc[positions]
    take_factor = slice(positions[0], None) if contiguous else positions
    scorer = _RankScorer(train_target, config.min_stocks, config.min_stock_coverage,
                         config.backend, config.threads)
    if scorer.eligible_days < config.min_days:
        raise ValueError("training target has too few dates with sufficient finite labels")
    options = json.loads(json.dumps(asdict(config)))
    details = {
        "schema_version": 1,
        "config": options,
        "provenance": json.loads(json.dumps(provenance or {}, ensure_ascii=False)),
        "sample": {
            "train_start": train_start.isoformat(),
            "train_end": train_end.isoformat(),
            "first_signal": train_target.index[0].isoformat(),
            "last_signal": train_target.index[-1].isoformat(),
            "last_label_end": ends.loc[train_target.index].max().isoformat(),
            "first_feature_date": start_data[next(iter(features))].index[0].isoformat(),
        },
        "versions": {
            "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "numba": getattr(numba, "__version__", None),
            "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "legacy_source_sha256": sha256(
                Path(__file__).with_name("genetic_factor_ga.py").read_bytes()
            ).hexdigest(),
        },
        "data_sha256": _fingerprint(start_data, train_target),
    }
    path = Path(archive_path)
    rng = random.Random(config.seed)
    generation = 0
    history = []
    names = list(features)
    archive = {}
    if resume:
        previous = json.loads(path.read_text(encoding="utf-8"))
        if any(previous.get(key) != value for key, value in details.items()):
            raise ValueError("checkpoint does not match search configuration, code or training data")
        if previous["complete"]:
            return previous
        checkpoint = previous["checkpoint"]
        generation = checkpoint["generation"]
        state = checkpoint["random_state"]
        rng.setstate((state[0], tuple(state[1]), state[2]))
        population = [tree_from_dict(item) for item in checkpoint["population"]]
        history = previous["history"]
        order_by_id = {row["id"]: row for row in previous["candidates"]}
        archive = {
            _tree_key(tree_from_dict(order_by_id[identifier]["tree"])): order_by_id[identifier]
            for identifier in checkpoint["candidate_order"]
        }
    else:
        if path.exists():
            raise FileExistsError(f"Archive already exists: {path}. Use resume or a new path.")
        population = [Node("feature", [], name) for name in names[:config.population_size]]
        population += [_random_tree(names, config.max_depth, config.windows, rng)
                       for _ in range(config.population_size - len(population))]

    evaluator = _Evaluator(start_data, config.cache_mb, config.backend, config.threads)
    for generation in range(generation, config.generations):
        started = perf_counter()
        previous_count = len(archive)
        for tree in population:
            key = _tree_key(tree)
            if key in archive:
                continue
            ic = _score_tree(evaluator, scorer, tree, take_factor, log)
            mean, std = ic.mean(), ic.std()
            n_days = int(ic.count())
            ratio = mean / std if std > 1e-12 else np.nan
            passed = np.isfinite(ratio) and n_days >= max(
                config.min_days, config.min_day_coverage * scorer.eligible_days
            )
            archive[key] = {
                "id": structural_id(tree), "formula": str(tree), "tree": tree_to_dict(tree),
                "fitness": float(abs(ratio)) if passed else None,
                "train": {
                    "mean_ic": float(mean) if np.isfinite(mean) else None,
                    "icir": float(ratio) if np.isfinite(ratio) else None,
                    "n_days": n_days, "eligible_days": scorer.eligible_days,
                },
                "direction": (1 if mean >= 0 else -1) if passed else None,
                "passed_training": bool(passed),
            }
            if len(archive) == config.budget:
                break
        stop_reason = None
        if len(archive) >= config.budget:
            stop_reason = "budget"
        elif generation + 1 == config.generations:
            stop_reason = "generations"
        ranked = sorted(archive.values(), key=lambda row: (
            row["fitness"] if row["fitness"] is not None else -np.inf
        ), reverse=True)
        count = len(ranked)
        passed_count = sum(row["passed_training"] for row in ranked)
        history.append({
            "generation": generation + 1, "added": count - previous_count,
            "scored": count, "passed_training": passed_count,
            "best_fitness": ranked[0]["fitness"],
        })
        if stop_reason is None:
            population = _next_population(population, archive, names, config, rng)
            if len(population) == (1 if config.method == "gp" else 0):
                stop_reason = "no_novel_candidates"
        completed = stop_reason is not None
        result = dict(
            details, candidates=ranked, history=history, complete=completed,
            winner_id=ranked[0]["id"] if passed_count else None,
            stop_reason=stop_reason,
            checkpoint=None if completed else {
                "generation": generation + 1, "population": [tree_to_dict(t) for t in population],
                "random_state": json.loads(json.dumps(rng.getstate())),
                "candidate_order": [row["id"] for row in archive.values()],
            },
        )
        _save_checkpoint(path, result)
        if log is not None:
            log(f"generation={generation + 1} unique={count} added={count - previous_count} "
                f"passed={passed_count} best_fitness={ranked[0]['fitness']} "
                f"seconds={perf_counter() - started:.2f}")
        if completed:
            return result
