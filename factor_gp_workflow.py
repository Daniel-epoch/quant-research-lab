"""Orchestration for versioned factor research."""
from dataclasses import asdict, replace
import gc
import hashlib
from pathlib import Path
import platform

import numpy as np
import pandas as pd

from factor_gp_data import Dates, date_index, fingerprint, get_panel, json_hash, read_local, split_rows
from factor_gp_evaluation import evaluate_factor, evaluate_signal, market_regimes, preprocess_factor
from factor_gp_library import (
    composite_scores, holdout_guard, json_ready, make_weights, read_json,
    register_factors, seal, verify_seal, write_json,
)
from factor_gp_search import SearchConfig, daily_rank_ic, evaluate_tree, search_factors, structural_id, tree_from_dict
from genetic_factor_ga import Node


CONFIG_KEYS = (
    "extra_features", "neutral_exposures", "validation_budget", "pool_size",
    "max_factor_correlation", "min_validation_icir", "min_validation_days", "mad_limit",
    "neutralize_library", "group_count", "regime_lookback", "regime_threshold",
    "allowed_states", "delay_days", "trade_settings", "history_start",
)


class HistoryAndNew:
    def __init__(self, history, current, cutoff):
        self.history, self.current, self.cutoff = history, current, cutoff

    def load(self, columns, end):
        old = self.history.load(columns, self.cutoff)
        new = self.current.load(columns, end)
        return pd.concat([old, new.loc[date_index(new["date"]) > self.cutoff]], ignore_index=True)

    def manifest(self):
        return self.history.manifest() + self.current.manifest()


def load_panel(config, source, end, *, evaluation=False, require_calendar=False):
    if config.calendar_path is None:
        if require_calendar:
            raise ValueError("Supply an exchange calendar for holdout and monitoring.")
        dates = None
        kind = "inferred_vendor_dates"
    else:
        frame = read_local(config.calendar_path, [config.calendar_column], config.calendar_column, end)
        dates = date_index(frame[config.calendar_column]).sort_values()
        kind = "provided_exchange_calendar"
    fields = (*config.extra_features, *(config.neutral_exposures if evaluation else ()))
    return get_panel(source, dates, end, fields, evaluation, start=config.history_start), kind


def benchmark(config, dates):
    if config.benchmark_path is None:
        return None
    data = read_local(config.benchmark_path, [config.benchmark_date, config.benchmark_close],
                      config.benchmark_date, dates[-1])
    data.index = date_index(data[config.benchmark_date])
    if not data.index.is_unique:
        raise ValueError("Benchmark has duplicate dates.")
    return pd.to_numeric(data[config.benchmark_close], errors="raise").reindex(dates)


def manifest(config):
    root = Path(__file__).resolve().parent
    code_files = sorted(root.glob("factor_gp_*.py")) + [
        root / "genetic_factor_ga.py", root / "backtest_framework/engine.py",
        root / "backtest_framework/ledger.py", root / "backtest_framework/data.py",
        root / "backtest_framework/models.py"]
    return {
        "source": config.source.manifest(),
        "mapping": source_mapping(config.source),
        "calendar": fingerprint(config.calendar_path) if config.calendar_path else None,
        "benchmark": fingerprint(config.benchmark_path) if config.benchmark_path else None,
        "corporate_actions": fingerprint(config.corporate_actions_path) if config.corporate_actions_path else None,
        "development_calendar": history_inputs(config, config.validation_dates.end),
        "code": {p.relative_to(root).as_posix(): fingerprint(p)["sha256"] for p in code_files},
        "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
    }


def history_inputs(config, cutoff):
    """Detect changes to the historical prefix even when auxiliary files are extended."""
    hashes = {}
    specs = {
        "calendar": (config.calendar_path, config.calendar_column, [config.calendar_column]),
        "benchmark": (config.benchmark_path, config.benchmark_date,
                      [config.benchmark_date, config.benchmark_close]),
        "actions": (config.corporate_actions_path, "effective_date", None),
    }
    for key, (path, date_col, columns) in specs.items():
        if path is None:
            hashes[key] = None
            continue
        frame = read_local(path, columns, date_col, cutoff)
        dates = date_index(frame[date_col])
        view = frame.loc[dates <= cutoff].reset_index(drop=True)
        values = pd.util.hash_pandas_object(view, index=False).to_numpy()
        digest = hashlib.sha256(repr(list(view.columns)).encode())
        digest.update(values.tobytes())
        hashes[key] = digest.hexdigest()
    return hashes


def source_mapping(source):
    return {"columns": getattr(source, "mapping", None),
            "supplements": [source_mapping(item) for item in getattr(source, "supplementary", ())]}


def settings(config):
    return json_ready({**{key: getattr(config, key) for key in CONFIG_KEYS}, "search": asdict(config.search),
                       "search_dates": config.search_dates.as_dict(),
                       "validation_dates": config.validation_dates.as_dict(),
                       "calendar_column": config.calendar_column, "benchmark_date": config.benchmark_date,
                       "benchmark_close": config.benchmark_close})


def verify_inputs(config, saved, extension=False):
    current = manifest(config)
    keys = ("source", "mapping", "code", "python", "pandas", "numpy") if extension else current.keys()
    for key in keys:
        if current[key] != saved[key]:
            raise ValueError(f"Development provenance changed: {key}")
    if extension:
        for key, digest in saved["development_calendar"].items():
            if digest is not None and current["development_calendar"][key] != digest:
                raise ValueError(f"Historical auxiliary data changed: {key}")


def ic_stats(ic):
    values = ic.dropna()
    std = values.std()
    return {"mean_rank_ic": values.mean(), "daily_icir": values.mean() / std if std > 1e-12 else np.nan,
            "positive_ic_share": values.gt(0).mean(), "valid_days": len(values)}


def stats_options(config):
    return dict(min_stocks=config.search.min_stocks, min_stock_coverage=config.search.min_stock_coverage)


def evaluation_options(config):
    return dict(**stats_options(config), backend=config.search.backend, threads=config.search.threads)


def rank_ic(config, factor, target):
    return daily_rank_ic(factor, target, **stats_options(config),
                         backend=config.search.backend, threads=config.search.threads)


def perturb(tree, scale):
    value = max(2, round(tree.value * scale)) if tree.op in {"ts_mean", "ts_std"} else tree.value
    return Node(tree.op, [perturb(child, scale) for child in tree.children], value)


def factor_values(tree, features, dates):
    index = next(iter(features.values())).index
    last = index.get_loc(dates[-1]) + 1
    # Use the same historical prefix in search and replay. Restarting rolling
    # sums at a later row can split floating point ties and change ranks.
    return evaluate_tree(tree, {k: panel.iloc[:last] for k, panel in features.items()}).loc[dates]


def context_for(config, panel, period):
    dates = panel.dates[split_rows(panel.dates, period)]
    universe = panel.universe().loc[dates]
    market = benchmark(config, panel.dates)
    if set(config.allowed_states) != {"bull", "sideways", "bear"}:
        if market is None:
            raise ValueError("Market state filtering requires a benchmark.")
        states = market_regimes(market, lookback=config.regime_lookback, threshold=config.regime_threshold)
        universe = universe.mul(states.loc[dates].isin(config.allowed_states), axis=0)
    cap, industry = panel.size(), panel.field("industry")
    return dict(dates=dates, universe=universe, benchmark_close=market,
                float_cap=cap.loc[dates] if cap is not None else None,
                industry=industry.loc[dates] if industry is not None else None,
                exposures={k: panel.field(k).loc[dates] for k in config.neutral_exposures if panel.field(k) is not None})


def processed(config, values, ctx):
    if config.neutralize_library and set(ctx["exposures"]) != set(config.neutral_exposures):
        raise ValueError("Missing configured orthogonalization fields.")
    return preprocess_factor(values, universe=ctx["universe"], float_cap=ctx["float_cap"],
                             industry=ctx["industry"], exposures=ctx["exposures"] if config.neutralize_library else None,
                             mad_limit=config.mad_limit, neutralize=config.neutralize_library)


def archive_run(config, filename, options, resume):
    panel, kind = load_panel(config, config.source, config.search_dates.end)
    split_rows(panel.dates, config.search_dates)
    out = search_factors(panel.features(config.extra_features), panel.labels(),
                         train_start=config.search_dates.start, train_end=config.search_dates.end,
                         archive_path=config.output / filename, config=options, resume=resume,
                         provenance={"development": manifest(config), "calendar_kind": kind,
                                     "history_start": config.history_start, "features": list(config.extra_features)})
    print(f"{filename}: {len(out['candidates'])} formulas ({out['stop_reason']})")
    return out


def aligned_candidate(item):
    return {k: item[k] for k in ("id", "formula", "tree", "direction", "train")}


def screen(config, candidates, features, ctx, labels):
    passed = [item for item in candidates if item["passed_training"]][:config.validation_budget]
    slots = {item["id"]: item for item in passed}
    minimum = max(config.min_validation_days, config.search.min_day_coverage *
                  labels.count(axis=1).ge(config.search.min_stocks).sum())
    rows = []
    for item in passed:
        values = item["direction"] * factor_values(tree_from_dict(item["tree"]), features, ctx["dates"])
        rows.append({"id": item["id"], "formula": item["formula"], **ic_stats(rank_ic(config, values, labels))})
    rows.sort(key=lambda row: (-(row["daily_icir"] if np.isfinite(row["daily_icir"]) else -np.inf), row["id"]))
    selected, kept = [], {}
    for row in rows:
        if row["valid_days"] < minimum or not row["daily_icir"] > config.min_validation_icir:
            row["status"] = "validation_threshold"
            continue
        if len(selected) == config.pool_size:
            row["status"] = "pool_limit"
            continue
        item = slots[row["id"]]
        current = factor_values(tree_from_dict(item["tree"]), features, ctx["dates"]).where(ctx["universe"])
        for key, prior in kept.items():
            corr = rank_ic(config, current, prior)
            if corr.count() >= config.min_validation_days and abs(corr.mean()) >= config.max_factor_correlation:
                row.update(status="rank_redundant", compared_with=key, abs_rank_correlation=abs(corr.mean()))
                break
        else:
            row["status"] = "shortlisted"
            selected.append(aligned_candidate(item))
            kept[item["id"]] = current
    return rows, selected


def store_evaluation(path, report):
    from matplotlib import pyplot as plt
    path.mkdir(parents=True, exist_ok=True)
    summary = {"status": report.get("status", {}), "variants": {},
               "original_ic": report.get("original_ic", pd.Series(dtype=float)).to_dict(),
               "half_life_days": report.get("robustness", {}).get("half_life_days")}
    for variant in ("raw", "matched_raw", "neutral"):
        if report.get(variant) is None:
            continue
        metrics = report[variant]
        summary["variants"][variant] = metrics["summary"].to_dict()
        summary["variants"][variant]["high_low_nav_status"] = metrics["high_low_nav_status"]
        for name in ("daily", "monthly_ic", "ic_autocorrelation", "group_sizes", "group_coverage",
                     "group_returns", "group_tests", "high_low_nav", "spread", "high_excess"):
            table = metrics[name]
            if isinstance(table, pd.Series):
                table = table.to_frame()
            table.to_parquet(path / f"{variant}_{name}.parquet")
    for branch in ("heterogeneity", "robustness"):
        for name, table in report.get(branch, {}).items():
            if isinstance(table, pd.DataFrame) and not table.empty:
                table.to_parquet(path / f"{branch}_{name}.parquet")
    for name, fig in report.get("figures", {}).items():
        try:
            fig.savefig(path / f"{name}_diagnostics.png", dpi=140)
        finally:
            plt.close(fig)
    write_json(path / "summary.json", summary)
    return summary

def trade_report(config, panel, period, values, path, universe):
    from factor_gp_data import stock_codes
    from factor_gp_trading import TradingConfig, simulate_trading

    options = TradingConfig(**({"n_groups": config.group_count, "min_stocks": config.search.min_stocks}
                               | config.trade_settings))
    actions = None
    if config.corporate_actions_path is not None:
        actions = read_local(config.corporate_actions_path)
        if "asset_id" in actions:
            actions["asset_id"] = stock_codes(actions["asset_id"])
    optional = {}
    if set(config.allowed_states) != {"bull", "sideways", "bear"}:
        market = benchmark(config, panel.dates)
        states = market_regimes(market, lookback=config.regime_lookback, threshold=config.regime_threshold)
        optional["market_enabled"] = states.isin(config.allowed_states).where(states.notna())
    result = simulate_trading(
        values.reindex(panel.dates), open_prices=panel.field("open"), close_prices=panel.field("close"),
        amount=panel.field("amount"), status=panel.field("trade_status"),
        price_limit_up=panel.field("price_limit_up"), price_limit_down=panel.field("price_limit_down"),
        corporate_actions=actions, universe=universe.reindex(panel.dates, fill_value=False),
        config=options, start_date=period.start, end_date=period.end, **optional,
    )
    path.mkdir(parents=True, exist_ok=True)
    report = {}
    for key, value in result.items():
        if isinstance(value, pd.DataFrame):
            value.to_parquet(path / f"trade_{key}.parquet")
        elif not isinstance(value, pd.Series):
            report[key] = value
    write_json(path / "trading.json", report)
    return report


def deep_evaluate(config, panel, features, period, candidates, path):
    ctx = context_for(config, panel, period)
    dates = ctx["dates"]
    target = panel.labels().loc[dates].where(ctx["universe"])
    delayed = {}
    for horizon in config.delay_days:
        if len(dates) >= horizon:
            values = panel.labels(horizon, delayed=True).loc[dates]
            if horizon > 1:
                values.iloc[-(horizon - 1):] = np.nan
            delayed[horizon] = values
    cumulative = panel.labels(2).loc[dates].where(ctx["universe"])
    cumulative.iloc[-1:] = np.nan
    reports = {}
    for candidate in candidates:
        identifier, sign = candidate["id"], candidate["direction"]
        tree = tree_from_dict(candidate["tree"])
        raw = factor_values(tree, features, dates)
        variants = {}
        for name, scale in (("shorter_windows", .8), ("longer_windows", 1.2)):
            altered = perturb(tree, scale)
            if structural_id(altered) != identifier:
                variants[name] = factor_values(altered, features, dates)
        results = evaluate_factor(
            raw, target, direction=sign, **evaluation_options(config), n_groups=config.group_count,
            **{k: v for k, v in ctx.items() if k != "dates"},
            regime_lookback=config.regime_lookback, regime_threshold=config.regime_threshold,
            delayed_targets=delayed, perturbations=variants, mad_limit=config.mad_limit, make_figures=True,
        )
        destination = path / identifier
        report = store_evaluation(destination, results)
        report["cumulative_t2"] = ic_stats(rank_ic(config, sign * raw, cumulative))
        if config.neutralize_library and results["status"].get("neutral") != "ok":
            report["trading"] = {"status": "pending", "missing": ["required_neutral_signal"]}
        else:
            scores = processed(config, sign * raw, ctx)
            report["trading"] = trade_report(config, panel, period, scores, destination, ctx["universe"])
        write_json(destination / "summary.json", report)
        reports[identifier] = report
        del raw, results, variants
        gc.collect()
    return reports


def compare_baselines(config, panel, features, ctx, labels, selected):
    train = panel.dates[split_rows(panel.dates, config.search_dates)]
    target = panel.labels().loc[train]
    nodes = [Node("feature", [], name) for name in ("log_amount", "ret_1d")]
    nodes.append(Node("ts_std", [nodes[0]], 10))
    candidates = {row["id"]: (tree_from_dict(row["tree"]), row["direction"]) for row in selected}
    for node in nodes:
        prior = rank_ic(config, factor_values(node, features, train), target).mean()
        candidates[f"baseline:{node}"] = (node, -1 if prior < 0 else 1)
    common = np.isfinite(labels)
    for node, _ in candidates.values():
        common &= np.isfinite(factor_values(node, features, ctx["dates"]))
    return {key: ic_stats(rank_ic(config, sign * factor_values(node, features, ctx["dates"]), labels.where(common)))
            for key, (node, sign) in candidates.items()}


def evaluate_development(config):
    archive = read_json(config.output / "archive.json")
    verify_inputs(config, archive["provenance"]["development"])
    if (not archive["complete"] or archive["sample"]["train_start"] != config.search_dates.start.isoformat()
            or archive["sample"]["train_end"] != config.search_dates.end.isoformat()
            or archive["config"] != json_ready(asdict(config.search))
            or archive["provenance"]["features"] != list(config.extra_features)
            or archive["provenance"]["history_start"] != config.history_start):
        raise ValueError("Complete a matching search before evaluating.")
    panel, calendar_kind = load_panel(config, config.source, config.validation_dates.end, evaluation=True)
    features = panel.features(config.extra_features)
    ctx = context_for(config, panel, config.validation_dates)
    labels = panel.labels().loc[ctx["dates"]].where(ctx["universe"])
    screening, shortlisted = screen(config, archive["candidates"], features, ctx, labels)
    result = {
        "archive_id": json_hash(archive), "development": archive["provenance"]["development"],
        "settings": settings(config), "calendar_kind": calendar_kind,
        "universe_kind": "vendor_mask" if panel.field("eligible") is not None else "price_amount_proxy",
        "screening": screening, "shortlist": shortlisted,
        "baseline_comparison": compare_baselines(config, panel, features, ctx, labels, shortlisted),
    }
    control_path = config.output / "archive_random.json"
    if control_path.exists():
        control = read_json(control_path)
        matched_budget = len(archive["candidates"])
        if (not control["complete"] or control["data_sha256"] != archive["data_sha256"]
                or control["sample"] != archive["sample"]
                or control["config"] != dict(archive["config"], method="random", budget=matched_budget)):
            raise ValueError("Complete a random control with the same search parameters and sample.")
        random_rows, _ = screen(config, control["candidates"], features, ctx, labels)
        result["random_control"] = {
            "actual_count": len(control["candidates"]), "gp_count": matched_budget,
            "equal_budget": len(control["candidates"]) == matched_budget,
            "screening": random_rows,
        }
    result["evaluation"] = deep_evaluate(config, panel, features, config.validation_dates, shortlisted,
                                         config.output / "validation")
    write_json(config.output / "validation.json", result)
    print(f"Validation: {len(screening)} screened, {len(shortlisted)} shortlisted.")
    return result


def compute_scores(config, panel, period, factors):
    features = panel.features(config.extra_features)
    ctx = context_for(config, panel, period)
    result = {}
    for item in factors:
        raw = factor_values(tree_from_dict(item["tree"]), features, ctx["dates"])
        result[item["id"]] = processed(config, item["direction"] * raw, ctx)
    return result, ctx


def compare_composites(config, panel, period, scores, ctx, weights, path):
    target = panel.labels().loc[ctx["dates"]]
    common = ctx["universe"].copy()
    for matrix in scores.values():
        common &= np.isfinite(matrix)
    outputs = {}
    for method in ("equal", "icir", "ridge"):
        signal = composite_scores(scores, weights[method]).where(common)
        output = evaluate_signal(signal, target, universe=common, n_groups=config.group_count,
                                 **evaluation_options(config))
        outputs[method] = store_evaluation(path / method, {"raw": output})
        outputs[method]["trading"] = trade_report(config, panel, period, signal, path / method, common)
    return outputs


def freeze_research(config):
    validation = read_json(config.output / "validation.json")
    verify_inputs(config, validation["development"])
    archive = read_json(config.output / "archive.json")
    if json_hash(archive) != validation["archive_id"]:
        raise ValueError("Candidate archive changed after validation.")
    entries = {entry["id"]: aligned_candidate(entry) for entry in archive["candidates"]}
    if any(entries.get(candidate["id"]) != candidate for candidate in validation["shortlist"]):
        raise ValueError("Validation shortlist does not match the archived formulas.")
    if validation["settings"] != settings(config):
        raise ValueError("Configuration changed. Evaluate again before freezing.")
    if (config.output / "frozen.json").exists():
        raise FileExistsError("This output directory already has a frozen manifest.")
    factors = [item for item in validation["shortlist"] if not config.factor_ids or item["id"] in config.factor_ids]
    if not factors or config.factor_ids and set(config.factor_ids) != {item["id"] for item in factors}:
        raise ValueError("Freeze factors from the validation shortlist.")
    panel, _ = load_panel(config, config.source, config.validation_dates.end, evaluation=True)
    training, first = compute_scores(config, panel, config.search_dates, factors)
    validation_scores, last = compute_scores(config, panel, config.validation_dates, factors)
    scores = {key: pd.concat([value, validation_scores[key]]) for key, value in training.items()}
    target = panel.labels().loc[first["dates"].append(last["dates"])]
    common = np.isfinite(target.loc[last["dates"]]) & last["universe"]
    for value in validation_scores.values():
        common &= np.isfinite(value)
    measured = {
        key: ic_stats(rank_ic(config, value, target.loc[last["dates"]].where(common)))["daily_icir"]
        for key, value in validation_scores.items()
    }
    weights = make_weights(scores, target, measured, first["dates"], last["dates"])
    composites = compare_composites(config, panel, config.validation_dates, validation_scores, last,
                                   weights, config.output / "validation_composites")
    frozen = seal({
        "schema_version": 1, "settings": validation["settings"], "development": validation["development"],
        "archive_id": validation["archive_id"], "validation_id": json_hash(validation),
        "factors": factors, "weights": weights, "composites": composites,
    })
    write_json(config.output / "frozen.json", frozen)
    print(f"Frozen {len(factors)} factors: {frozen['manifest_id']}")
    return frozen


def check_frozen(config, frozen):
    verify_seal(frozen)
    if frozen["settings"] != settings(config):
        raise ValueError("Current configuration differs from the frozen settings.")
    verify_inputs(config, frozen["development"], extension=True)


def holdout(config):
    if config.holdout_dates is None or config.holdout_source is None:
        result = {"status": "pending_missing_final_holdout"}
        print(result["status"])
        return result
    if (config.output / "holdout.json").exists():
        raise FileExistsError("The frozen run already has a final holdout report.")
    frozen = read_json(config.output / "frozen.json")
    check_frozen(config, frozen)
    files = config.holdout_source.manifest()
    development = frozen["development"]["source"]
    period = config.holdout_dates
    holdout_guard(period, config.validation_dates.end, [x["path"] for x in development], [x["path"] for x in files])
    if {x["sha256"] for x in files} & {x["sha256"] for x in development}:
        raise ValueError("A holdout input is a duplicate of a development input.")
    source = HistoryAndNew(config.source, config.holdout_source, config.validation_dates.end)
    panel, kind = load_panel(config, source, period.end, evaluation=True, require_calendar=True)
    if not panel.rows["date"].between(period.start, period.end).any():
        raise ValueError("No bars in the configured holdout interval.")
    scores, ctx = compute_scores(config, panel, period, frozen["factors"])
    path = config.output / "holdout"
    result = {
        "status": "evaluated", "manifest_id": frozen["manifest_id"], "period": period.as_dict(),
        "source": files, "mapping": source_mapping(config.holdout_source), "calendar_kind": kind,
        "evaluation_inputs": manifest(config),
        "factors": deep_evaluate(config, panel, panel.features(config.extra_features), period, frozen["factors"], path),
        "composites": compare_composites(config, panel, period, scores, ctx, frozen["weights"], path / "composites"),
    }
    write_json(config.output / "holdout.json", result)
    return result


def restore_settings(config, frozen):
    values = dict(frozen["settings"])
    values["search"] = SearchConfig(**values["search"])
    for key in ("search_dates", "validation_dates"):
        values[key] = Dates(**values[key])
    return replace(config, **values)


def monitor(config):
    from factor_gp_evaluation import daily_rank_ic as with_coverage, quantile_groups
    if config.monitor_source is None or config.monitor_end is None:
        raise ValueError("Set the monitoring source and last date.")
    if config.monitor_window < 2:
        raise ValueError("Monitoring window must be at least two sessions.")
    library = read_json(config.output / "library.json")["versions"]
    end = pd.Timestamp(config.monitor_end)
    updated = 0
    for key, item in library.items():
        frozen = item["manifest"]
        options = restore_settings(config, frozen)
        check_frozen(options, frozen)
        source = HistoryAndNew(config.source, config.monitor_source, options.validation_dates.end)
        panel, _ = load_panel(options, source, end, evaluation=True, require_calendar=True)
        new_dates = panel.dates[panel.dates > options.validation_dates.end]
        if len(new_dates) < 2:
            raise ValueError("Monitoring needs at least two market dates after development.")
        period = Dates(new_dates[0], end)
        output = config.output / "monitor" / json_hash(key)
        path = output / "daily.parquet"
        existing = pd.read_parquet(path) if path.exists() else pd.DataFrame()
        if not existing.empty and existing.index[-1] >= new_dates[-2]:
            continue
        factor = item["factor"]
        full, ctx = compute_scores(options, panel, period, [factor])
        signal = full[factor["id"]]
        labels = panel.labels().loc[ctx["dates"]]
        new = signal.index if existing.empty else signal.index[signal.index > existing.index[-1]]
        daily = with_coverage(signal.loc[new], labels.loc[new], universe=ctx["universe"].loc[new],
                              **evaluation_options(options))
        if ctx["float_cap"] is not None:
            log_size = np.log(ctx["float_cap"].where(ctx["float_cap"].gt(0)))
            daily["size_exposure"] = signal.loc[new].corrwith(log_size.loc[new], axis=1)
        groups = quantile_groups(signal, universe=ctx["universe"], n_groups=options.group_count,
                                 min_stocks=options.search.min_stocks)
        high = groups.eq(options.group_count)
        weights = high.div(high.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
        daily["target_turnover"] = weights.sub(weights.shift(1, fill_value=0)).abs().sum(axis=1).loc[new]
        files = config.monitor_source.manifest()
        daily["source_id"] = json_hash(files)
        if not existing.empty:
            daily = pd.concat([existing, daily.loc[daily.index > existing.index[-1]]])
        roll = daily["rank_ic"].rolling(config.monitor_window, min_periods=min(config.monitor_window, 20))
        daily["rolling_rank_ic"] = roll.mean()
        daily["rolling_icir"] = roll.mean() / roll.std().where(roll.std().gt(1e-12))
        trade_result = trade_report(options, panel, period, signal, output, ctx["universe"])
        output.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.parquet")
        daily.to_parquet(tmp)
        tmp.replace(path)
        latest = daily.iloc[-1]
        write_json(output / "monitor.json", {
            "factor_version": key, "last_date": daily.index[-1], "rows": len(daily),
            "sources": files, "trading": trade_result, "latest": latest.to_dict(),
            "alerts": {
                "low_icir": latest["rolling_icir"] < config.monitor_icir_floor,
                "low_coverage": latest["factor_coverage"] < config.monitor_coverage_floor,
            },
        })
        updated += 1
    return {"version_count": len(library), "updated_versions": updated}


def run(config, mode, *, resume=False):
    if not pd.Timestamp(config.history_start) <= config.search_dates.start <= config.search_dates.end < config.validation_dates.start:
        raise ValueError("Require ordered history, search and validation dates.")
    if (config.pool_size < 1 or config.validation_budget is not None and config.validation_budget < 1
            or not 0 < config.max_factor_correlation <= 1
            or not 2 <= config.group_count <= config.search.min_stocks or 1 not in config.delay_days
            or min(config.delay_days) < 1 or not set(config.allowed_states) <= {"bull", "sideways", "bear"}
            or not config.allowed_states):
        raise ValueError("Invalid validation or diagnostic settings.")
    if mode == "search":
        return archive_run(config, "archive.json", config.search, resume)
    if mode == "random":
        archive = read_json(config.output / "archive.json")
        if not archive["complete"] or archive["config"] != json_ready(asdict(config.search)):
            raise ValueError("Complete a matching GP search before its random control.")
        options = replace(config.search, method="random", budget=len(archive["candidates"]))
        return archive_run(config, "archive_random.json", options, resume)
    if mode == "evaluate":
        return evaluate_development(config)
    if mode == "freeze":
        return freeze_research(config)
    if mode == "holdout":
        return holdout(config)
    if mode == "register":
        frozen = read_json(config.output / "frozen.json")
        check_frozen(config, frozen)
        return register_factors(config.output / "library.json", frozen, config.factor_ids)
    if mode == "monitor":
        return monitor(config)
    raise ValueError(f"Unknown mode {mode}.")

