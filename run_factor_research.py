"""Edit CONFIG, then run python run_factor_research.py MODE."""
from dataclasses import dataclass, field
from pathlib import Path

from factor_gp_data import Dates, LocalSource
from factor_gp_search import SearchConfig
from factor_gp_workflow import run


@dataclass
class ResearchConfig:
    source: LocalSource
    output: Path
    history_start: str
    search_dates: Dates
    validation_dates: Dates
    calendar_path: Path | None = None
    calendar_column: str = "date"
    benchmark_path: Path | None = None
    benchmark_date: str = "date"
    benchmark_close: str = "close"
    holdout_source: LocalSource | None = None
    holdout_dates: Dates | None = None
    search: SearchConfig = field(default_factory=SearchConfig)
    extra_features: tuple = ()
    neutral_exposures: tuple = ()
    validation_budget: int | None = 100
    pool_size: int = 10
    max_factor_correlation: float = 0.90
    min_validation_icir: float = 0.0
    min_validation_days: int = 20
    mad_limit: float = 3.0
    neutralize_library: bool = True
    group_count: int = 5
    regime_lookback: int = 60
    regime_threshold: float = .05
    allowed_states: tuple = ("bull", "sideways", "bear")
    delay_days: tuple = (1, 2, 3, 5, 10, 20)
    trade_settings: dict = field(default_factory=dict)
    corporate_actions_path: Path | None = None
    factor_ids: tuple = ()
    monitor_source: LocalSource | None = None
    monitor_end: str | None = None
    monitor_window: int = 60
    monitor_icir_floor: float = 0.0
    monitor_coverage_floor: float = 0.8


DATA = Path(__file__).resolve().parent / "DATA"
CONFIG = ResearchConfig(
    source=LocalSource(
        [p for years in ("2011to2015", "2016to2020", "2021to2025")
         for p in sorted(DATA.glob(years + "*.parquet"))],
        {"code": "STKCD", "date": "DATE", "adj_close": "ADJCLPR1", "amount": "TRDSUM",
         "open": "OPPR", "close": "CLPR", "float_shares": "LSTTRDSHR", "industry": "CSRCICCD1"},
        # supplementary=[LocalSource([Path("exposures.parquet")], {...})],
    ),
    output=DATA.parent / "factor_runs" / "resset_daily_example",
    history_start="2011-01-04",
    search_dates=Dates("2011-05-03", "2019-12-31"),
    validation_dates=Dates("2020-01-02", "2024-12-31"),
    search=SearchConfig(
        budget=5_000, generations=150, population_size=128, max_depth=5,
        windows=(3, 5, 10, 20), seed=123, threads=16, cache_mb=256,
        min_stocks=10, min_stock_coverage=0.8, min_day_coverage=0.8,
    ),
    validation_budget=100,
    pool_size=10,
    # trade_settings={"initial_cash": 1_000_000, "participation": 0.01,
    #                 "capital_scenarios": (5_000_000, 10_000_000)},
    # calendar_path=Path("exchange_calendar.parquet"),
    # benchmark_path=Path("broad_market_index.parquet"),
    # holdout_source=LocalSource([...], {...}),
    # holdout_dates=Dates("YYYY-MM-DD", "YYYY-MM-DD"),
    # corporate_actions_path=Path("actions.parquet"),
    # factor_ids=("approved-factor-id",),
    # monitor_source=LocalSource([...], {...}),
    # monitor_end="YYYY-MM-DD",
)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("search", "random", "evaluate", "freeze", "holdout", "register", "monitor"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run(CONFIG, args.mode, resume=args.resume)


if __name__ == "__main__":
    main()
