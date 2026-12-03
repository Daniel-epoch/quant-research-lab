import numpy as np
import pandas as pd

from .models import MetricsConfig


def performance(valuation, trips, initial_cash, config: MetricsConfig):
    equity = valuation.equity.to_numpy(dtype=float)
    all_equity = np.r_[initial_cash, equity]
    returns = pd.Series(all_equity[1:] / all_equity[:-1] - 1)
    deviation = returns.std(ddof=1) if len(returns) > 1 else 0.0
    rf = (1 + config.risk_free_rate) ** (1 / config.annualization_days) - 1
    peak = np.maximum.accumulate(all_equity)
    positive = all_equity[-1] > 0
    return {
        "total_return": float(all_equity[-1] / initial_cash - 1),
        "annualized_return": float((all_equity[-1] / initial_cash) ** (config.annualization_days / len(equity)) - 1) if positive else float("nan"),
        "annualized_volatility": float(deviation * config.annualization_days ** 0.5),
        "sharpe": float((returns.mean() - rf) / deviation * config.annualization_days ** 0.5) if deviation > 1e-15 else 0.0,
        "max_drawdown": float((all_equity / peak - 1).min()),
        "win_rate": float((trips.net_pnl > 0).mean()) if not trips.empty else float("nan"),
        "closed_fifo_pairs": len(trips),
    }
