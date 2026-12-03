# Quant Research Lab

A Python portfolio project for **cross-sectional equity factor research** and **event-driven, multi-asset backtesting**. The two modules share an accounting layer but can be explored independently. All examples use deterministic synthetic data; this repository contains no vendor files or claims of live trading performance.

## Quick start

Python 3.12 is the tested interpreter. From the repository root:

```bash
python -m pip install -r requirements.txt
python -m backtest_framework.example
python examples/synthetic_research.py --output demo_output
python -m pytest -q
```

The engine example prints daily valuations and summary metrics. The research demo writes its fixtures and artifacts to a **new** directory. Use a different output path if you re-run it. The designed signal in the fixture is deliberate; its scores illustrate the workflow, not expected market returns.

## Verification

The synthetic demo and the standalone engine example were run on Windows with Python 3.12. The test suite passed 36 tests. A pandas/Numba type-cast warning occurred in the test that compares optimized rolling calculations to the reference backend; the equivalence assertions passed.

## 1. Genetic programming factor research

Searches a space of expression trees, ranks factors by paired cross-sectional Spearman IC, and compares genetic search with an equal-budget random control. It separates search, validation, and a later holdout. The validation step screens for coverage and redundancy. The freeze step seals selected factor versions and fitted portfolio weights. Holdout, factor registration, and monitoring use those versions rather than re-selecting factors. The engine is used as the accounting foundation for the factor trading simulation.

- Start with [the synthetic research driver](examples/synthetic_research.py) and [research notes](docs/factor-research.md).
- The [configuration](run_factor_research.py) shows how to map your own Parquet or Stata data. The real-data template deliberately matches no bundled files.
- See [the end-to-end regression test](tests/test_factor_gp_workflow.py) for a future-file isolation check: changing the holdout input leaves the search archive, validation shortlist, and frozen identity unchanged. The test also checks the one-time holdout safeguard.

## 2. Event-driven backtest engine

Models stocks, bond price or total-return proxies, and linear futures in a CNY account. Signals are generated after the close; target orders are considered at the next open. The open market view blocks access to closing fields. The ledger tracks fills, cash, valuation, cash distributions/splits where configured, and futures variation margin. See [the engine guide](docs/backtest-engine.md) and [the engine tests](tests/test_backtest_framework.py).

**Scope.** Daily research simulation, not a live execution system. No order-book queue, market impact calibration, live feeds, or option execution in the multi-asset engine. Data availability, security history, and transaction assumptions must be verified for real-market use.

```text
backtest_framework/             Engine, market views, account ledger, toy example
factor_gp_*.py                  Input, search, evaluation, trading, and workflow
genetic_factor_ga.py             Expression trees and genetic operators
examples/synthetic_research.py  Self-contained research demo
tests/                         Engine, temporal isolation, rank IC, and ledger checks
docs/                          Research and engine details
```
