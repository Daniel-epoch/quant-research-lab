# Quant research replications

Two independent Python projects with deterministic examples, reproducible commands and tests. Each command writes tables and a figure. The versions in requirements.txt were verified with Python 3.12.

~~~bash
python -m pip install -r requirements.txt
python good_deal_bounds.py --output results/good_deal
python equity_ml_walk_forward.py --demo --output results/equity_demo
python -m unittest discover -s tests -v
~~~

## Good-deal bounds for held-out option strikes

A one-period implementation of [Cochrane and Saá-Requejo (2000)](https://doi.org/10.1086/262112), extended to bid/ask constraints. Use one valuation timestamp, one expiry and one settlement convention. The terminal state is the settlement price of the underlying, and the target is a European option payoff.

Let p be the physical state-probability vector, q the pricing probabilities, D the discount factor and F the traded forward price. The model imposes q ≥ 0, sum(q) = 1 and q′S = F. Each observed option imposes bid ≤ D q′g ≤ ask. With horizon Sharpe cap h, the second-moment restriction is sum(q²/p) ≤ 1 + h² because the stochastic discount factor is m = Dq/p. The minimum feasible cap follows from minimizing this second moment over the quote constraints. No annualization is applied. The zero-state-price boundary is included in the optimization.

The synthetic example uses four quotes on an 81-state grid and prices seven held-out puts. The minimum feasible cap is **0.2354**. At strike ≈99.24 the nonnegative-state-price interval is **[6.279, 7.754]** and the cap of 0.25 narrows it to **[7.158, 7.499]**. The generating price is **7.355**. These are diagnostics on a synthetic chain. The choice of physical probabilities and the grid's tail support directly affect the result. A quote set can be infeasible under the specified grid.

For observed quotes, supply a reference option chain and the corresponding state distribution:

~~~bash
python good_deal_bounds.py --quotes calibration.csv --states scenarios.csv --holdout holdout.csv --forward 100 --discount 0.99 --kind put --caps 0.25 0.5 1.0 --output results/observed
~~~

The forward and discount in this example are placeholders. Both option files use columns **strike,kind,bid,ask**, with kind equal to call or put. The state file uses **state,probability** and probabilities sum to one. Holdout is optional and reports whether each quote interval intersects the model interval. With neither holdout nor explicit strikes, targets default to moneyness 0.7 through 1.3. Select quotes with consistent settlement conventions, for example European SPXW PM-settled contracts on the same date and expiry. One possible input source is the [HistoricalData.net SPX sample](https://historicaldata.net/options.html). Outputs are bounds.csv, setup.csv and bounds.png.

## Walk-forward machine learning on A shares

A method replication inspired by [Gu, Kelly and Xiu (2020)](https://doi.org/10.1093/rfs/hhaa009). It compares regularized linear forecasts and gradient-boosted trees in a six-feature Chinese equity study. The original paper studies a different market and a larger characteristic set. Features are cross-sectional ranks of one-month reversal, three-month momentum, 12-month momentum skipping the latest month, six-month return volatility, market capitalization and three-month turnover value.

The model sees data through the signal month's last trading close. Target returns run from the first session close of the following month to the first session close of the month after that. The models refit once per calendar year on all earlier labels whose exit price is available by the first scored month-end. Fixed hyperparameters are used throughout. The code saves each refit's label cutoff and row count. Rank IC uses observed forward labels, and forecast R² compares forecast SSE against the contemporaneously available expanding training mean. Portfolio selection and the equal-weight comparator use the same ex-ante eligible universe.

The three signals hold their highest-scoring decile. They rebalance to equal weights among selected tradable names at the execution close, and holdings drift between monthly executions. Untradable positions stay in the account and use the latest observed mark until a mark is available. The code solves the budget with 10 bp for purchases and 20 bp for sales. Reported turnover is total buy plus sell notional divided by pre-trade NAV. The synthetic signal is deliberately embedded in the fixture. The local RESSET run uses the same code path after panel construction.

~~~bash
python equity_ml_walk_forward.py --data-dir /path/to/resset/parquet --first-oos 2018-01 --output results/equity_resset
~~~

The directory should contain consistent non-overlapping daily extracts with **DATE, STKCD, ADJCLPR1, CLPR, FULLSHR, TRDSUM, TRDVOL**. The panel uses a Shenzhen/Shanghai A-share code-prefix screen. Vendor inputs need a consistent adjustment basis across files. Partial calendar coverage, survivorship in the vendor extract and missing delisting proceeds can affect estimates. Trading uses a close-price research proxy, a positive-volume availability screen and fractional shares. It omits limit-up/down blocking, settlement restrictions, market impact and delisting proceeds. The equal-weight comparator controls for the eligible universe. Sector and size attribution is outside the reported metrics.

Outputs are monthly.csv, training_windows.csv, summary.csv and net_wealth.png. The repository provides the code and synthetic mode. The local vendor data and real-market outputs are kept separately.
