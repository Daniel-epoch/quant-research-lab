"""Benchmark a fixed expression pool against the reference backend."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import random
from threading import Event, Thread
from time import perf_counter

import numpy as np
import psutil

from factor_gp_data import split_rows
from factor_gp_search import _Evaluator, _RankScorer, _random_tree, structural_id
from factor_gp_workflow import load_panel
from run_factor_research import CONFIG


def benchmark(config, *, count, backend, threads):
    panel, calendar_kind = load_panel(config, config.source, config.search_dates.end)
    features = panel.features(config.extra_features)
    rows = split_rows(panel.dates, config.search_dates)
    target = panel.labels().iloc[rows]
    features = {name: values.iloc[:rows.stop] for name, values in features.items()}
    del panel
    rng = random.Random(234)
    trees = {}
    attempts = 0
    while len(trees) < count and attempts < 100 * count:
        tree = _random_tree(list(features), config.search.max_depth, config.search.windows, rng)
        trees.setdefault(structural_id(tree), tree)
        attempts += 1
    if len(trees) < count:
        raise ValueError("Increase the formula space or reduce the benchmark count.")
    gc.collect()

    process = psutil.Process()
    finished = Event()
    rss = [process.memory_info().rss]
    def sample_rss():
        while not finished.wait(.05):
            rss[0] = max(rss[0], process.memory_info().rss)
    meter = Thread(target=sample_rss, daemon=True)
    meter.start()
    try:
        start = perf_counter()
        scorer = _RankScorer(target, config.search.min_stocks,
                             config.search.min_stock_coverage, backend, threads)
        evaluator = _Evaluator(features, config.search.cache_mb, backend, threads)
        first = next(iter(trees.values()))
        scorer.ic(evaluator(first).iloc[rows])
        warm = perf_counter()
        rank_ics = np.stack([scorer.ic(evaluator(tree).iloc[rows]).to_numpy() for tree in trees.values()])
        duration = perf_counter() - warm
    finally:
        finished.set()
        meter.join()
    print(f"backend={backend} threads={threads} formulas={count} dates={len(target)} "
          f"stocks={target.shape[1]} calendar={calendar_kind}")
    print(f"setup_and_warmup_s={warm - start:.2f} scoring_s={duration:.2f} "
          f"peak_rss_gib={rss[0] / 2**30:.2f}")
    return rank_ics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("numba", "reference"), default="numba")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.count < 1 or args.threads < 1:
        parser.error("Count and threads must be positive.")
    results = benchmark(CONFIG, count=args.count, backend=args.backend, threads=args.threads)
    if args.compare:
        reference = np.load(args.compare, allow_pickle=False)
        np.testing.assert_allclose(results, reference, rtol=0, atol=1e-8, equal_nan=True)
        differences = np.abs(results - reference)
        print(f"Rank IC match; max absolute difference={np.nanmax(differences):.3g}")
    if args.save:
        np.save(args.save, results, allow_pickle=False)


if __name__ == "__main__":
    main()
