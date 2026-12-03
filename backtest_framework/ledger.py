"""Cash movements, pooled margin and FIFO trade attribution."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from .models import AccountView, BacktestConfig, Instrument, money


@dataclass
class Lot:
    quantity: float
    price: float
    basis: float
    fee_per_unit: float
    opened_at: object


class Account:
    def __init__(self, initial_cash: float, instruments: dict[str, Instrument]):
        self.free_cash = money(initial_cash)
        self.margin_cash = 0.0
        self.margin_used = 0.0
        self.margin_call = False
        self.instruments = instruments
        self.positions = {aid: 0.0 for aid in instruments}
        self.lots = {aid: [] for aid in instruments}
        self.marks = {}
        self.valuation_dates = {}
        self.margin_by_asset = {aid: 0.0 for aid in instruments}
        self.maintenance_by_asset = {aid: 0.0 for aid in instruments}
        self.fees = 0.0
        self.futures_settlement_pnl = 0.0
        self.realized_pnl = 0.0
        self.economic_cash = {aid: 0.0 for aid in instruments}
        self.realized_by_asset = {aid: 0.0 for aid in instruments}
        self.fees_by_asset = {aid: 0.0 for aid in instruments}
        self.turnover_by_asset = {aid: 0.0 for aid in instruments}
        self.cash_ledger = []
        self.margin_ledger = []
        self.round_trips = []

    @property
    def available_cash(self):
        # Orders are not reserved overnight: each opening batch is rechecked at open.
        return self.free_cash

    @property
    def spot_market_value(self):
        return money(sum(q * self.marks[aid] * self.instruments[aid].multiplier for aid, q in self.positions.items() if q and self.instruments[aid].asset_class != "future"))

    @property
    def equity(self):
        return money(self.free_cash + self.margin_cash + self.spot_market_value)

    def position(self, asset_id):
        return self.positions.get(asset_id, 0.0)

    def snapshot(self):
        return AccountView(self.free_cash, self.margin_cash, self.margin_used, self.equity, self.margin_call, MappingProxyType(dict(self.positions)))

    def post(self, when, aid, event, amount, *, economic=True):
        amount = money(amount)
        self.free_cash = money(self.free_cash + amount)
        if economic:
            self.economic_cash[aid] = money(self.economic_cash[aid] + amount)
        self.cash_ledger.append({"date": when, "asset_id": aid, "event": event, "amount": amount, "free_cash": self.free_cash, "margin_cash": self.margin_cash})

    def sellable(self, aid, when):
        inst = self.instruments[aid]
        return sum(lot.quantity for lot in self.lots[aid] if lot.quantity > 0 and (not inst.t_plus_one or lot.opened_at < when))

    def fee(self, quantity, price, aid, config: BacktestConfig):
        inst = self.instruments[aid]
        return money(max(config.minimum_commission, abs(quantity) * (price * inst.multiplier * config.commission_rate + config.commission_per_unit))) if quantity else 0.0

    def trade(self, when, aid, quantity, price, config):
        inst = self.instruments[aid]
        fee = self.fee(quantity, price, aid, config)
        self.post(when, aid, "fee", -fee)
        self.fees = money(self.fees + fee)
        self.fees_by_asset[aid] = money(self.fees_by_asset[aid] + fee)
        self.turnover_by_asset[aid] += abs(quantity * price * inst.multiplier)
        if inst.asset_class != "future":
            self.post(when, aid, "spot_trade", -quantity * price * inst.multiplier)
        remaining = quantity
        lots = self.lots[aid]
        while remaining and lots and lots[0].quantity * remaining < 0:
            lot = lots[0]
            closed = min(abs(remaining), abs(lot.quantity))
            signed_closed = closed if lot.quantity > 0 else -closed
            gross = money((price - lot.price) * signed_closed * inst.multiplier)
            if inst.asset_class == "future":
                mtm = money((price - lot.basis) * signed_closed * inst.multiplier)
                self.post(when, aid, "future_close_mtm", mtm)
                self.futures_settlement_pnl = money(self.futures_settlement_pnl + mtm)
            entry_fee = money(closed * lot.fee_per_unit)
            exit_fee = money(closed * fee / abs(quantity))
            net = money(gross - entry_fee - exit_fee)
            self.realized_pnl = money(self.realized_pnl + net)
            self.realized_by_asset[aid] = money(self.realized_by_asset[aid] + net)
            self.round_trips.append({"asset_id": aid, "opened_at": lot.opened_at, "closed_at": when, "quantity": closed, "direction": 1 if signed_closed > 0 else -1, "entry_price": lot.price, "exit_price": price, "gross_pnl": gross, "entry_fee": entry_fee, "exit_fee": exit_fee, "net_pnl": net})
            lot.quantity -= signed_closed
            remaining += signed_closed
            if abs(lot.quantity) < 1e-10:
                lots.pop(0)
        if abs(remaining) > 1e-10:
            lots.append(Lot(remaining, price, price, fee / abs(quantity), when))
        self.positions[aid] = sum(lot.quantity for lot in lots)
        self.marks[aid] = price
        self.rebalance_margin(when, "trade_margin")
        return fee

    def rebalance_margin(self, when, event):
        for aid, inst in self.instruments.items():
            if inst.asset_class != "future":
                continue
            notional = abs(self.positions[aid]) * self.marks.get(aid, 0) * inst.multiplier
            self.margin_by_asset[aid] = money(notional * inst.initial_margin_rate)
            maintenance = inst.initial_margin_rate if inst.maintenance_margin_rate is None else inst.maintenance_margin_rate
            self.maintenance_by_asset[aid] = money(notional * maintenance)
        self.margin_used = money(sum(self.margin_by_asset.values()))
        total_cash = money(self.free_cash + self.margin_cash)
        allocated = money(min(self.margin_used, max(0, total_cash)))
        change = money(allocated - self.margin_cash)
        self.margin_cash = allocated
        self.post(when, "__account__", "margin_transfer", -change, economic=False)
        self.margin_call = self.free_cash < 0 or self.margin_cash + 0.001 < sum(self.maintenance_by_asset.values())
        self.margin_ledger.append({"date": when, "event": event, "change": change, "margin_cash": self.margin_cash, "margin_used": self.margin_used, "maintenance_required": money(sum(self.maintenance_by_asset.values())), "margin_call": self.margin_call, "requirements": dict(self.margin_by_asset)})

    def settle(self, when, view):
        # First credit every contract's P&L, then allocate margin once for the account.
        for aid, qty in self.positions.items():
            if not qty:
                continue
            bar = view.last_bar(aid)
            inst = self.instruments[aid]
            if bar.status == "suspended":
                continue
            price = bar.settlement if inst.asset_class == "future" else bar.close
            if price is None:
                continue
            self.marks[aid] = price
            self.valuation_dates[aid] = bar.date
            if inst.asset_class == "future":
                pnl = money(sum((price - lot.basis) * lot.quantity * inst.multiplier for lot in self.lots[aid]))
                self.post(when, aid, "future_daily_mtm", pnl)
                self.futures_settlement_pnl = money(self.futures_settlement_pnl + pnl)
                for lot in self.lots[aid]:
                    lot.basis = price
        self.rebalance_margin(when, "settlement_margin")

    def corporate_action(self, when, event):
        aid = event.asset_id
        quantity = self.positions[aid]
        if not quantity:
            return
        inst = self.instruments[aid]
        if event.cash_dividend:
            self.post(when, aid, "cash_dividend", quantity * event.cash_dividend * inst.multiplier)
        if event.split_ratio != 1:
            for lot in self.lots[aid]:
                lot.quantity *= event.split_ratio
                lot.price /= event.split_ratio
                lot.basis /= event.split_ratio
                lot.fee_per_unit /= event.split_ratio
            self.positions[aid] *= event.split_ratio
        if aid in self.marks:
            self.marks[aid] = (self.marks[aid] - event.cash_dividend) / event.split_ratio

    def asset_rows(self, when, previous):
        rows = []
        for aid, inst in self.instruments.items():
            qty = self.positions[aid]
            value = money(qty * self.marks.get(aid, 0) * inst.multiplier) if inst.asset_class != "future" else 0.0
            cumulative = money(value + self.economic_cash[aid])
            realized = self.realized_by_asset[aid]
            rows.append({"date": when, "asset_id": aid, "quantity": qty, "market_value": value, "cumulative_pnl": cumulative, "daily_pnl": money(cumulative - previous.get(aid, 0)), "realized_pnl": realized, "remaining_pnl": money(cumulative - realized), "fees": self.fees_by_asset[aid], "turnover": self.turnover_by_asset[aid]})
        return rows
