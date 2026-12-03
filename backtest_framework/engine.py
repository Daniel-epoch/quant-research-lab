"""Daily event loop: close signal -> next open execution -> close valuation."""
from __future__ import annotations

from dataclasses import asdict
from types import MappingProxyType
import hashlib
import platform
from typing import Mapping

import pandas as pd

from .data import MarketData
from .ledger import Account
from .metrics import performance
from .models import AccountView, BacktestConfig, BacktestError, BacktestResult, Instrument, Order, RollRule, Strategy, VERSION


class BacktestEngine:
    def __init__(self, data: MarketData, instruments: Mapping[str, Instrument], config: BacktestConfig | None = None, roll_rules: list[RollRule] | None = None):
        if dict(instruments) != data.instruments:
            raise BacktestError("engine instruments must equal MarketData instruments")
        self.data = data
        self.instruments = dict(instruments)
        self.config = config or BacktestConfig()
        self.roll_rules = {pd.Timestamp(r.execution_date): r for r in (roll_rules or [])}
        self._ran = False

    def run(self, strategy: Strategy) -> BacktestResult:
        if self._ran:
            raise BacktestError("BacktestEngine instances are single-use")
        self._ran = True
        account = Account(self.config.initial_cash, self.instruments)
        pending: list[Order] = []
        orders, fills, rejects, valuations, positions, asset_rows, actions, rolls = [], [], [], [], [], [], [], []
        previous_asset = {}
        for current in self.data.dates:
            current = pd.Timestamp(current)
            self._apply_actions(current, account, actions)
            self._apply_roll(current, pending, rolls, account)
            pending, day_fills, day_rejects = self._execute(current, pending, account)
            fills.extend(day_fills); rejects.extend(day_rejects)
            account.settle(current, self.data.view(current, phase="close"))
            equity = account.equity
            valuation = {"date": current, "free_cash": account.free_cash, "margin_cash": account.margin_cash, "margin_used": account.margin_used, "available_cash": account.available_cash, "spot_market_value": account.spot_market_value, "equity": equity, "fees": account.fees, "realized_pnl": account.realized_pnl, "futures_settlement_pnl": account.futures_settlement_pnl, "margin_call": account.margin_call}
            valuations.append(valuation)
            for aid, qty in account.positions.items():
                positions.append({"date": current, "asset_id": aid, "quantity": qty, "valuation_date": account.valuation_dates.get(aid), "stale_days": (current - account.valuation_dates[aid]).days if aid in account.valuation_dates else None})
            rows = account.asset_rows(current, previous_asset)
            asset_rows.extend(rows)
            previous_asset = {row["asset_id"]: row["cumulative_pnl"] for row in rows}
            submitted = self._strategy_orders(strategy, current, account)
            pending.extend(submitted)
            for order in submitted:
                order_id = order.order_id or f"{order.asset_id}:{order.created_at.isoformat()}:{order.quantity}"
                orders.append({"date": current, "order_id": order_id, "asset_id": order.asset_id, "target_quantity": order.quantity, "reason": order.reason, "status": "submitted"})
        for order in pending:
            rejects.append({"date": pd.NaT, "order_id": order.order_id, "asset_id": order.asset_id, "target_quantity": order.quantity, "reason": "end_of_data_pending", "status": "pending"})
        fills_df = pd.DataFrame(fills)
        asset_df = pd.DataFrame(asset_rows)
        trips_df = pd.DataFrame(account.round_trips)
        valuation_df = pd.DataFrame(valuations)
        result = BacktestResult(pd.DataFrame(orders), fills_df, pd.DataFrame(rejects), valuation_df, pd.DataFrame(positions), performance(valuation_df, trips_df, self.config.initial_cash, self.config.metrics or __import__("backtest_framework.models", fromlist=["MetricsConfig"]).MetricsConfig(self.config.annualization_days, self.config.risk_free_rate)), {"framework_version": VERSION, "python_version": platform.python_version(), "pandas_version": pd.__version__, "calendar_id": self.config.calendar_id, "seed": self.config.seed, "config": asdict(self.config), "input_hash": hashlib.sha256(self.data.frame.to_csv(index=False).encode()).hexdigest(), "source_hashes": self.data.source_hashes}, pd.DataFrame(account.cash_ledger), pd.DataFrame(account.margin_ledger), pd.DataFrame(actions), asset_df, trips_df, pd.DataFrame(rolls))
        return result

    def _strategy_orders(self, strategy, current, account):
        output = strategy.on_close(self.data.view(current, phase="close"), account.snapshot()) or []
        if isinstance(output, Mapping):
            output = [Order(aid, qty, current, reason="target_mapping") for aid, qty in output.items()]
        for order in output:
            if not isinstance(order, Order) or order.created_at != current:
                raise BacktestError("strategies must return Order targets created at current close")
            if order.asset_id not in self.instruments:
                raise BacktestError(f"unknown target asset: {order.asset_id}")
        return output

    def _execute(self, current, pending, account):
        view = self.data.view(current, phase="open")
        fills, rejects, deferred = [], [], []
        # Negative target deltas first, including futures close before a new exposure.
        for order in sorted(pending, key=lambda x: (account.position(x.asset_id) + x.quantity >= 0, x.asset_id)):
            inst = self.instruments[order.asset_id]
            try:
                bar = view.bar(order.asset_id)
                open_price = float(bar.open)
            except BacktestError:
                deferred.append(order); continue
            old = account.position(order.asset_id)
            target = inst.quantity(order.quantity, odd_sell=order.quantity < 0)
            delta = inst.quantity(target - old, odd_sell=target - old < 0)
            if not delta:
                continue
            status = bar.status
            if status == "suspended":
                deferred.append(order); continue
            if status == "expired":
                rejects.append(self._reject(current, order, "expired")); continue
            if (delta > 0 and status == "limit_up") or (delta < 0 and status == "limit_down"):
                rejects.append(self._reject(current, order, status)); continue
            if delta > 0 and pd.notna(bar.price_limit_up) and open_price >= bar.price_limit_up:
                rejects.append(self._reject(current, order, "limit_up")); continue
            if delta < 0 and pd.notna(bar.price_limit_down) and open_price <= bar.price_limit_down:
                rejects.append(self._reject(current, order, "limit_down")); continue
            if delta < 0 and inst.asset_class != "future" and abs(delta) > account.sellable(order.asset_id, current):
                rejects.append(self._reject(current, order, "t_plus_one_or_sellable")); continue
            slip = self.config.slippage_bps / 10_000 * (1 if delta > 0 else -1)
            price = inst.price(open_price * (1 + slip))
            fee = account.fee(delta, price, order.asset_id, self.config)
            if account.margin_call and inst.asset_class == "future" and (old == 0 or old * delta > 0):
                rejects.append(self._reject(current, order, "margin_call")); continue
            required = abs(delta) * price * inst.multiplier * inst.initial_margin_rate if inst.asset_class == "future" else max(0, delta * price * inst.multiplier)
            if required + fee > account.available_cash and delta > 0:
                if self.config.insufficient_funds == "pro_rata_resize":
                    scale = max(0, account.available_cash / (required + fee)) if required + fee else 1
                    delta = inst.quantity(delta * scale, odd_sell=False)
                    fee = account.fee(delta, price, order.asset_id, self.config)
                    required = abs(delta) * price * inst.multiplier * inst.initial_margin_rate if inst.asset_class == "future" else max(0, delta * price * inst.multiplier)
                if not delta or required + fee > account.available_cash:
                    rejects.append(self._reject(current, order, "insufficient_funds")); continue
            account.trade(current, order.asset_id, delta, price, self.config)
            fills.append({"date": current, "order_id": order.order_id, "asset_id": order.asset_id, "quantity": delta, "target_quantity": target, "raw_price": open_price, "price": price, "slippage_bps": self.config.slippage_bps, "fee": fee, "status": "filled"})
        return deferred, fills, rejects

    @staticmethod
    def _reject(current, order, reason):
        return {"date": current, "order_id": order.order_id, "asset_id": order.asset_id, "target_quantity": order.quantity, "reason": reason, "status": "rejected"}

    def _apply_actions(self, current, account, actions):
        for event in self.data.corporate_actions[self.data.corporate_actions.effective_date == current].itertuples():
            account.corporate_action(current, event)
            actions.append({"date": current, "asset_id": event.asset_id, "event": "corporate_action", "cash_dividend": event.cash_dividend, "split_ratio": event.split_ratio})

    def _apply_roll(self, current, pending, rolls, account):
        rule = self.roll_rules.get(current)
        if rule is None:
            return
        old = self.instruments[rule.old_contract]
        new = self.instruments[rule.new_contract]
        old_qty = account.position(old.asset_id)
        new_target = old_qty * rule.quantity_mapping
        if old_qty:
            pending.append(Order(old.asset_id, 0, current, "roll_close"))
            pending.append(Order(new.asset_id, new_target, current, "roll_open"))
        rolls.append({"date": current, "old_contract": old.asset_id, "new_contract": new.asset_id, "old_quantity": old_qty, "new_target": new_target, "quantity_mapping": rule.quantity_mapping, "status": "submitted"})
