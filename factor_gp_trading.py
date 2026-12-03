"""Daily long-only opening-auction simulation for evaluated factor signals."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from numbers import Integral
from types import SimpleNamespace

import numpy as np
import pandas as pd

from backtest_framework.ledger import Account
from backtest_framework.models import BacktestConfig, Instrument, money
from factor_gp_evaluation import quantile_groups


@dataclass(frozen=True)
class TradingConfig:
    initial_cash: float = 1_000_000.0
    n_groups: int = 5
    min_stocks: int = 10
    rebalance_every: int = 1
    adv_window: int = 20
    participation: float = 0.01
    commission_rate: float = 0.0003
    minimum_commission: float = 5.0
    sell_tax_rate: float = 0.001
    sell_tax_schedule: tuple[tuple[str, float], ...] = (("2023-08-28", 0.0005),)
    slippage_bps: float = 5.0
    lot_size: int = 100
    lot_overrides: tuple[tuple[str, int, int], ...] = ()
    capital_scenarios: tuple[float, ...] = ()

    def __post_init__(self):
        if self.n_groups < 2 or self.min_stocks < self.n_groups:
            raise ValueError("Require 2 <= n_groups <= min_stocks.")
        if any(not isinstance(value, Integral) or value < 1
               for value in (self.rebalance_every, self.adv_window, self.lot_size)):
            raise ValueError("Rebalance frequency, ADV window and lot size must be positive.")
        override_codes = [code for code, _, _ in self.lot_overrides]
        if len(set(override_codes)) != len(override_codes) or any(
            not isinstance(minimum, Integral) or not isinstance(step, Integral)
            or step < 1 or minimum < step or minimum % step
            for _, minimum, step in self.lot_overrides
        ):
            raise ValueError("Each lot override needs a distinct code, minimum and valid share step.")
        if not 0 < self.participation <= 1:
            raise ValueError("Participation must be between zero and one.")
        if not isfinite(self.slippage_bps) or not 0 <= self.slippage_bps < 10_000:
            raise ValueError("Slippage must be below 10,000 basis points.")
        if any(not isfinite(cash) or cash <= 0 for cash in (self.initial_cash, *self.capital_scenarios)):
            raise ValueError("Each capital scenario must be finite and positive.")
        rates = (self.commission_rate, self.minimum_commission, self.sell_tax_rate)
        if any(not isfinite(value) or value < 0 for value in rates):
            raise ValueError("Fees must be finite and nonnegative.")
        if any(not isfinite(rate) or rate < 0 for _, rate in self.sell_tax_schedule):
            raise ValueError("Sell tax schedule rates must be finite and nonnegative.")
        dates = pd.DatetimeIndex([date for date, _ in self.sell_tax_schedule])
        if dates.hasnans or dates.has_duplicates or not dates.is_monotonic_increasing:
            raise ValueError("Sell tax dates must be valid, unique and increasing.")


class _StockAccount(Account):
    def __init__(self, cash, instruments):
        super().__init__(cash, instruments)
        self.sell_tax_rate = 0.0

    def fee(self, quantity, price, aid, config):
        commission = super().fee(quantity, price, aid, config)
        tax = money(abs(quantity) * price * self.sell_tax_rate) if quantity < 0 else 0.0
        return money(commission + tax)

    def rebalance_margin(self, when, event):
        # The long-only account has no derivatives or margin allocations.
        self.margin_call = self.free_cash < 0


def _prepare_actions(actions, dates, codes):
    if actions.empty:
        return {}, []
    required = {"effective_date", "asset_id", "cash_dividend", "split_ratio"}
    missing = sorted(required - set(actions))
    if missing:
        return {}, [f"corporate_actions.{name}" for name in missing]
    actions = actions.copy()
    actions["effective_date"] = pd.to_datetime(actions["effective_date"]).dt.normalize()
    actions = actions.loc[actions["asset_id"].isin(codes)]
    if actions["effective_date"].isna().any():
        raise ValueError("A corporate action for a security in scope has no effective date.")
    actions = actions.loc[actions["effective_date"].between(dates[0], dates[-1])]
    if not actions["effective_date"].isin(dates).all():
        raise ValueError("A corporate-action effective date is missing from the trading calendar.")
    if actions.duplicated(["effective_date", "asset_id"]).any():
        raise ValueError("Combine same-day corporate actions per security before simulation.")
    for name in ("cash_dividend", "split_ratio"):
        actions[name] = pd.to_numeric(actions[name], errors="raise")
    if (not np.isfinite(actions[["cash_dividend", "split_ratio"]]).all().all()
            or actions["cash_dividend"].lt(0).any() or actions["split_ratio"].le(0).any()):
        raise ValueError("Corporate actions require nonnegative dividends and positive split ratios.")
    if "payment_date" not in actions:
        actions["payment_date"] = pd.NaT
    actions["payment_date"] = pd.to_datetime(actions["payment_date"]).dt.normalize()
    pays_cash = actions["cash_dividend"].gt(0)
    if actions.loc[pays_cash, "payment_date"].isna().any():
        return {}, ["corporate_actions.payment_date"]
    if (actions.loc[pays_cash, "payment_date"] < actions.loc[pays_cash, "effective_date"]).any():
        raise ValueError("Cash payment date precedes dividend entitlement.")
    # Cash credited on a non-session is available at the next market open.
    actions["pay_position"] = dates.searchsorted(actions["payment_date"], side="left")
    events = {date: list(group.itertuples(index=False))
              for date, group in actions.groupby("effective_date", sort=False)}
    return events, []


def _is_price(value):
    return isfinite(value) and value > 0


def _top_groups(signal, universe, config):
    selected = {}
    signal_dates = signal.index[:-1:config.rebalance_every]
    # Use the same grouping as factor evaluation. Chunk ranks to bound workspace.
    for start in range(0, len(signal_dates), 128):
        dates = signal_dates[start:start + 128]
        eligible = universe.loc[dates] if universe is not None else None
        groups = quantile_groups(signal.loc[dates], universe=eligible, n_groups=config.n_groups,
                                 min_stocks=config.min_stocks)
        for date, row in groups.iterrows():
            selected[date] = tuple(row.index[row.eq(config.n_groups)])
    return selected


def _order_quantity(instrument, quantity, held, minimum):
    if quantity < 0 and abs(quantity) >= held:
        return -held
    quantity = instrument.quantity(quantity)
    return quantity if abs(quantity) >= minimum else 0.


def _simulate(top_groups, opens, closes, adv, statuses, up, down, actions, disabled, cash, config):
    dates, codes = opens.index, opens.columns
    code_idx = {code: index for index, code in enumerate(codes)}
    lot_overrides = {code: (minimum, step) for code, minimum, step in config.lot_overrides}
    lot_rules = {code: lot_overrides.get(code, (config.lot_size, config.lot_size)) for code in codes}
    instruments = {code: Instrument(code, "stock", lot_size=lot_rules[code][1]) for code in codes}
    account = _StockAccount(cash, instruments)
    fees = BacktestConfig(commission_rate=config.commission_rate, minimum_commission=config.minimum_commission)
    opens, closes, adv, up, down = (
        frame.to_numpy(dtype=np.float64, na_value=np.nan, copy=False) for frame in (opens, closes, adv, up, down)
    )
    statuses = statuses.to_numpy(copy=False)
    tax_schedule = [(pd.Timestamp(date), rate) for date, rate in config.sell_tax_schedule]
    targets = {}
    signal_date = None
    dividends = defaultdict(list)
    receivable = 0.0
    orders, fills, rejections, daily, holdings = [], [], [], [], []
    held_codes = set()
    previous_group = set()
    previous_equity = cash
    gross_nav = 1.0
    for i, date in enumerate(dates):
        tax_rate = config.sell_tax_rate
        for first_date, rate in tax_schedule:
            if date >= first_date:
                tax_rate = rate
        account.sell_tax_rate = tax_rate
        open_actions = {}
        for event in actions.get(date, ()):
            code = event.asset_id
            open_actions[code] = event
            shares = account.position(code)
            if event.cash_dividend and shares:
                payable = money(shares * event.cash_dividend)
                receivable = money(receivable + payable)
                dividends[event.pay_position].append((code, payable))
                if code in account.marks:
                    account.marks[code] -= event.cash_dividend
            if event.split_ratio != 1:
                post_split_shares = shares * event.split_ratio
                if not np.isclose(post_split_shares, round(post_split_shares), rtol=0, atol=1e-8):
                    raise ValueError(f"Fractional-shares settlement data needed for {code} on {date.date()}.")
                account.corporate_action(
                    date, SimpleNamespace(asset_id=code, cash_dividend=0., split_ratio=event.split_ratio)
                )
                if code in targets:
                    targets[code] *= event.split_ratio
        for code, payable in dividends.pop(i, ()):
            account.post(date, code, "cash_dividend", payable)
            receivable = money(receivable - payable)

        positions = account.positions
        request_amount = 0.0
        filled_amount = 0.0
        daily_fees = 0.0
        daily_slippage = 0.0
        trade_names = sorted(targets, key=lambda code: (targets[code] >= positions[code], code))
        for code in trade_names:
            j = code_idx[code]
            instrument = instruments[code]
            minimum = lot_rules[code][0]
            held = positions[code]
            requested = _order_quantity(instrument, targets[code] - held, held, minimum)
            if not requested:
                continue
            buy = requested > 0
            op, upper, lower = opens[i, j], up[i, j], down[i, j]
            trade_status = statuses[i, j]
            if not pd.isna(trade_status) and trade_status == "no_limit":
                upper = lower = np.nan
            close_for_size = closes[i - 1, j]
            if code in open_actions:
                event = open_actions[code]
                close_for_size = (close_for_size - event.cash_dividend) / event.split_ratio
            amount = abs(requested) * (close_for_size if _is_price(close_for_size) else account.marks.get(code, 0.))
            request_amount += amount
            common = {"date": date, "signal_date": signal_date, "asset_id": code}
            orders.append({**common, "target_quantity": targets[code], "requested_quantity": requested,
                           "reference_notional": amount})
            if pd.isna(trade_status):
                reason = "execution_data_unavailable"
            elif trade_status in {"suspended", "expired"}:
                reason = trade_status
            elif not _is_price(op):
                reason = "open_unavailable"
            elif trade_status != "no_limit" and (
                not _is_price(upper) or not _is_price(lower) or upper < lower or not lower <= op <= upper
            ):
                reason = "limits_unavailable"
            elif buy and (trade_status == "limit_up" or (_is_price(upper) and op >= upper)):
                reason = "limit_up"
            elif not buy and (trade_status == "limit_down" or (_is_price(lower) and op <= lower)):
                reason = "limit_down"
            elif not _is_price(adv[i - 1, j]):
                reason = "adv_unavailable"
            else:
                reason = None
            if reason is not None:
                rejections.append({**common, "reason": reason, "unfilled_quantity": requested})
                continue

            price = instrument.price(op * (1 + np.sign(requested) * config.slippage_bps / 10_000))
            price = min(price, upper) if buy and _is_price(upper) else price
            price = max(price, lower) if not buy and _is_price(lower) else price
            volume_limit = config.participation * adv[i - 1, j] / price
            quantity = _order_quantity(instrument, np.sign(requested) * min(abs(requested), volume_limit), held, minimum)
            if quantity != requested:
                reason = "liquidity"
            if not buy and abs(quantity) > account.sellable(code, date):
                quantity = _order_quantity(instrument, -account.sellable(code, date), held, minimum)
                reason = "t_plus_one"
            if buy:
                # Proceeds from the same opening batch are available only after sells execute.
                cash_limit = max(0, account.free_cash - fees.minimum_commission) / price
                commission_limit = account.free_cash / (price * (1 + fees.commission_rate))
                affordable = instrument.quantity(min(cash_limit, commission_limit))
                if quantity > affordable:
                    quantity = affordable
                    reason = "cash"
                while quantity > 0 and money(quantity * price) + account.fee(quantity, price, code, fees) > account.free_cash:
                    quantity -= instrument.lot_size
                    reason = "cash"
                if quantity < minimum:
                    quantity = 0
            elif quantity and account.free_cash + money(-quantity * price) < account.fee(quantity, price, code, fees):
                quantity = 0
                reason = "cash"
            if quantity:
                commission = money(max(fees.minimum_commission, abs(quantity) * price * fees.commission_rate))
                charge = account.trade(date, code, quantity, price, fees)
                if positions[code]:
                    held_codes.add(code)
                else:
                    held_codes.discard(code)
                notional = abs(quantity) * price
                slippage = quantity * (price - op)
                daily_fees += charge
                daily_slippage += slippage
                filled_amount += notional
                fills.append({**common, "quantity": quantity, "open": op, "price": price, "notional": notional,
                              "commission": commission, "sell_tax": money(charge - commission),
                              "slippage_cost": slippage})
            if quantity != requested:
                rejections.append({**common, "reason": reason, "unfilled_quantity": requested - quantity})

        # Preserve the last mark for a suspended position. Expired holdings without
        # a liquidation mark stay visible as unresolved instead of assuming recovery.
        stale = 0
        unresolved = 0
        for code in sorted(held_codes):
            j = code_idx[code]
            trade_status = statuses[i, j]
            if not pd.isna(trade_status) and trade_status not in {"suspended", "expired"} and _is_price(closes[i, j]):
                account.marks[code] = closes[i, j]
                account.valuation_dates[code] = date
            else:
                stale += 1
                if pd.isna(trade_status) or trade_status != "suspended":
                    unresolved += 1
            holdings.append({"date": date, "asset_id": code, "quantity": positions[code],
                             "price_mark": account.marks[code], "mark_date": account.valuation_dates.get(code)})
        equity = money(account.equity + receivable)
        if equity <= 0:
            raise ValueError(f"Trading simulation equity is nonpositive on {date.date()}.")
        net_return = equity / previous_equity - 1
        gross_return = net_return + (daily_fees + daily_slippage) / previous_equity
        gross_nav *= 1 + gross_return
        selected = set(top_groups.get(date, ()))
        signal_turnover = (
            1 - len(selected.intersection(previous_group)) / max(len(selected), len(previous_group))
            if selected else np.nan
        )
        daily.append({
            "date": date, "equity": equity, "cash": account.free_cash, "stock_value": account.spot_market_value,
            "dividend_receivable": receivable, "net_return": net_return, "gross_return": gross_return,
            "net_nav": equity / cash, "gross_nav": gross_nav, "commission_and_tax": daily_fees,
            "slippage_cost": daily_slippage, "target_turnover": request_amount / previous_equity,
            "actual_turnover": filled_amount / previous_equity, "signal_turnover": signal_turnover,
            "stale_positions": stale,
            "unresolved_positions": unresolved,
        })
        previous_equity = equity
        targets = {}
        # Quantity is fixed at the signal close. Execution uses the subsequent
        # market-session open, including when a previously submitted trade failed.
        signal_date = date
        if date in disabled:
            targets = {code: 0.0 for code in held_codes}
            previous_group = set()
            continue
        if not selected:
            continue
        previous_group = selected
        targets = {code: 0.0 for code in held_codes}
        for code in sorted(selected):
            price = closes[i, code_idx[code]]
            if _is_price(price):
                targets[code] = instruments[code].quantity(equity / (len(selected) * price))
            else:
                targets[code] = positions[code]
                rejections.append({"date": dates[i + 1], "signal_date": date, "asset_id": code,
                                   "reason": "signal_close_unavailable", "unfilled_quantity": None})

    daily = pd.DataFrame(daily).set_index("date")
    orders = pd.DataFrame(orders, columns=["date", "signal_date", "asset_id", "target_quantity",
                                           "requested_quantity", "reference_notional"])
    fills = pd.DataFrame(fills, columns=["date", "signal_date", "asset_id", "quantity", "open", "price",
                                        "notional", "commission", "sell_tax", "slippage_cost"])
    rejected = pd.DataFrame(rejections, columns=["date", "signal_date", "asset_id", "reason", "unfilled_quantity"])
    quantity_requested = orders["requested_quantity"].abs().sum()
    unavailable = rejected.reason.isin(
        ["execution_data_unavailable", "limits_unavailable", "open_unavailable", "signal_close_unavailable"]
    )
    summary = {
        "initial_cash": float(cash),
        "net_total_return": float(daily.net_nav.iloc[-1] - 1),
        "gross_total_return": float(daily.gross_nav.iloc[-1] - 1),
        "max_drawdown": float((daily.net_nav / daily.net_nav.cummax().clip(lower=1) - 1).min()),
        "mean_signal_turnover": float(daily["signal_turnover"].mean()),
        "mean_target_turnover": float(daily["target_turnover"].mean()),
        "mean_actual_turnover": float(daily["actual_turnover"].mean()),
        "commission": float(fills.commission.sum()),
        "sell_tax": float(fills.sell_tax.sum()),
        "slippage_cost": float(fills.slippage_cost.sum()),
        "filled_share_fraction": float(fills.quantity.abs().sum() / quantity_requested) if quantity_requested else None,
        "filled_order_fraction": float(len(fills) / len(orders)) if len(orders) else None,
        "orders": len(orders), "fills": len(fills), "rejections": len(rejected),
        "missing_execution_records": int(unavailable.sum()),
        "unresolved_position_days": int(daily.unresolved_positions.sum()),
    }
    return {
        "status": "partial" if summary["missing_execution_records"] or summary["unresolved_position_days"] else "complete",
        "summary": summary, "daily": daily, "orders": orders, "fills": fills, "rejections": rejected,
        "positions": pd.DataFrame(holdings, columns=["date", "asset_id", "quantity", "price_mark", "mark_date"]),
        "cash_ledger": pd.DataFrame(account.cash_ledger, columns=["date", "asset_id", "event", "amount", "free_cash", "margin_cash"]),
    }


def simulate_trading(
    signal, *, open_prices=None, close_prices=None, amount=None, status=None,
    price_limit_up=None, price_limit_down=None, corporate_actions=None,
    universe=None, config=None, start_date=None, end_date=None, market_enabled=None,
):
    """Simulate equal-weight top-group targets derived at each signal close.

    Date-by-stock matrices align exactly. Supply raw open/close prices, traded
    amounts in CNY, and opening statuses known at execution. Use `no_limit` for
    a confirmed limit exemption. An empty corporate-action frame declares no
    events. A dividend needs its executable payment date. Board-specific
    lot_overrides entries are (stock code, minimum order, quantity step).
    """
    config = TradingConfig() if config is None else config
    inputs = dict(
        open_prices=open_prices, close_prices=close_prices, amount=amount, status=status,
        price_limit_up=price_limit_up, price_limit_down=price_limit_down,
    )
    missing = [key for key, value in inputs.items() if value is None]
    if corporate_actions is None:
        missing.append("corporate_actions")
    if missing:
        return {"status": "pending", "missing": missing}
    dates, codes = signal.index, signal.columns
    if (not isinstance(dates, pd.DatetimeIndex) or dates.hasnans or dates.has_duplicates
            or not dates.is_monotonic_increasing or codes.has_duplicates or codes.hasnans):
        raise ValueError("Trading requires unique security codes and sorted, unique trading dates.")
    for name, frame in {**inputs, "universe": universe}.items():
        if frame is not None and (not dates.equals(frame.index) or not codes.equals(frame.columns)):
            raise ValueError(f"{name} must have exactly the same dates and security codes as signal.")
    if market_enabled is not None and not dates.equals(market_enabled.index):
        raise ValueError("market_enabled must align with signal dates.")
    if not len(dates):
        return {"status": "pending", "missing": ["at_least_two_simulation_sessions"]}
    first = pd.Timestamp(start_date) if start_date is not None else dates[0]
    last = pd.Timestamp(end_date) if end_date is not None else dates[-1]
    selected_dates = dates[(dates >= first) & (dates <= last)]
    if len(selected_dates) < 2:
        return {"status": "pending", "missing": ["at_least_two_simulation_sessions"]}
    status = status.loc[selected_dates]
    valid_status = {"tradable", "suspended", "limit_up", "limit_down", "expired", "no_limit"}
    if any(value not in valid_status for value in pd.unique(status.to_numpy().ravel()) if pd.notna(value)):
        raise ValueError("Unsupported execution-time status.")
    events, missing = _prepare_actions(corporate_actions, selected_dates, codes)
    if missing:
        return {"status": "pending", "missing": missing}
    top_groups = _top_groups(signal.loc[selected_dates], universe, config)
    disabled = set()
    if market_enabled is not None:
        market = market_enabled.loc[selected_dates]
        disabled = set(market.index[market.eq(False).fillna(False)])
        enabled = set(market.index[market.eq(True).fillna(False)])
        top_groups = {date: names for date, names in top_groups.items() if date in enabled}
    first_amount_position = max(0, dates.get_loc(selected_dates[0]) - config.adv_window + 1)
    amount = amount.iloc[first_amount_position:dates.get_loc(selected_dates[-1]) + 1]
    adv = amount.where(np.isfinite(amount) & amount.ge(0)).rolling(config.adv_window).mean()
    market = (frame.loc[selected_dates] for frame in (open_prices, close_prices, adv, status,
                                                       price_limit_up, price_limit_down))
    args = (top_groups, *market, events, disabled)
    result = _simulate(*args, config.initial_cash, config)
    sensitivity = [{"status": result["status"], **result["summary"]}]
    for cash in config.capital_scenarios:
        if cash != config.initial_cash:
            scenario = _simulate(*args, cash, config)
            sensitivity.append({"status": scenario["status"], **scenario["summary"]})
    result["capital_sensitivity"] = pd.DataFrame(sensitivity)
    return result
