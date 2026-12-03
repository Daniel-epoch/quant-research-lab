"""Public configuration and deterministic order/position types."""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP
from math import isfinite
from typing import Any, Mapping, Protocol

import pandas as pd

VERSION = "0.1.0"


class BacktestError(ValueError):
    pass


class LookaheadError(BacktestError):
    pass


def money(value: float, precision: int = 2) -> float:
    return float(Decimal(str(value)).quantize(Decimal(10) ** -precision, rounding=ROUND_HALF_UP))


def floor_step(value: float, step: float) -> float:
    return float((Decimal(str(abs(value))) / Decimal(str(step))).to_integral_value(rounding=ROUND_DOWN) * Decimal(str(step))) * (1 if value >= 0 else -1)


@dataclass(frozen=True)
class Instrument:
    asset_id: str
    asset_class: str
    currency: str = "CNY"
    multiplier: float = 1.0
    lot_size: int | None = None
    quantity_precision: int = 0
    price_tick: float = 0.01
    cash_precision: int = 2
    initial_margin_rate: float = 0.0
    maintenance_margin_rate: float | None = None
    is_total_return: bool = False
    allow_odd_lot_sell: bool = True
    t_plus_one: bool = True
    expiry: str | None = None
    roll_group: str | None = None
    is_continuous: bool = False
    daily_limit_rate: float | None = None

    def __post_init__(self):
        if self.asset_class not in {"stock", "bond", "future", "option"}:
            raise BacktestError("unknown asset_class")
        if self.currency != "CNY":
            raise BacktestError("non-CNY assets require an FX adapter; v1 supports CNY only")
        if self.asset_class == "option":
            raise BacktestError("option execution is not implemented in v1")
        if self.lot_size is None:
            object.__setattr__(self, "lot_size", 100 if self.asset_class == "stock" else 1)
        if not self.asset_id or self.lot_size < 1 or self.quantity_precision < 0:
            raise BacktestError("invalid asset id or trading unit")
        if not all(isfinite(v) and v > 0 for v in (self.multiplier, self.price_tick)):
            raise BacktestError("multiplier and tick must be finite and positive")
        if self.cash_precision != 2:
            raise BacktestError("CNY account cash_precision must be 2")
        if self.asset_class == "future":
            maintenance = self.initial_margin_rate if self.maintenance_margin_rate is None else self.maintenance_margin_rate
            if not 0 < maintenance <= self.initial_margin_rate <= 1 or self.quantity_precision != 0 or self.lot_size != 1:
                raise BacktestError("futures require integer hands and 0 < maintenance <= initial <= 1")
        if self.daily_limit_rate is not None and not 0 < self.daily_limit_rate < 1:
            raise BacktestError("invalid daily limit rate")
        if self.expiry is not None:
            pd.Timestamp(self.expiry)

    def price(self, raw: float) -> float:
        return float((Decimal(str(raw)) / Decimal(str(self.price_tick))).to_integral_value(rounding=ROUND_HALF_UP) * Decimal(str(self.price_tick)))

    def quantity(self, value: float, *, odd_sell: bool = False) -> float:
        step = 10 ** -self.quantity_precision if odd_sell and self.allow_odd_lot_sell else self.lot_size
        return floor_step(value, step)


@dataclass(frozen=True)
class MetricsConfig:
    annualization_days: int = 252
    risk_free_rate: float = 0.0


@dataclass(frozen=True)
class RollRule:
    execution_date: str
    old_contract: str
    new_contract: str
    quantity_mapping: float
    roll_group: str = ""

    def __post_init__(self):
        if self.old_contract == self.new_contract or not isfinite(self.quantity_mapping) or self.quantity_mapping <= 0:
            raise BacktestError("roll requires distinct contracts and a positive explicit quantity_mapping")
        pd.Timestamp(self.execution_date)


@dataclass(frozen=True)
class BacktestConfig:
    initial_cash: float = 1_000_000.0
    insufficient_funds: str = "reject"
    allow_auto_liquidation: bool = False
    annualization_days: int = 252
    risk_free_rate: float = 0.0
    calendar_id: str = "provided-bars"
    seed: int = 0
    framework_version: str = VERSION
    commission_rate: float = 0.0003
    commission_per_unit: float = 0.0
    minimum_commission: float = 0.0
    slippage_bps: float = 0.0
    cash_interest_rate: float = 0.0
    max_gross_leverage: float | None = None
    max_asset_weight: float | None = None
    max_position: float | None = None
    metrics: MetricsConfig | None = None

    def __post_init__(self):
        if self.insufficient_funds not in {"reject", "pro_rata_resize"}:
            raise BacktestError("unknown insufficient_funds policy")
        if not isfinite(self.initial_cash) or self.initial_cash <= 0:
            raise BacktestError("initial_cash must be positive")
        for value in (self.commission_rate, self.commission_per_unit, self.minimum_commission, self.slippage_bps):
            if not isfinite(value) or value < 0:
                raise BacktestError("cost parameters must be finite and nonnegative")
        if self.slippage_bps >= 10_000:
            raise BacktestError("slippage must be below 10000 bps")
        if self.cash_interest_rate != 0:
            raise BacktestError("cash interest is not implemented; use zero")
        if self.annualization_days <= 0:
            raise BacktestError("annualization_days must be positive")
        for limit in (self.max_gross_leverage, self.max_asset_weight, self.max_position):
            if limit is not None and (not isfinite(limit) or limit <= 0):
                raise BacktestError("risk limits must be positive")


@dataclass(frozen=True)
class Order:
    """Target quantity, not trade delta. Omitted assets retain their holdings."""
    asset_id: str
    quantity: float
    created_at: pd.Timestamp
    reason: str = "strategy"
    order_id: str = ""

    def __post_init__(self):
        object.__setattr__(self, "created_at", pd.Timestamp(self.created_at))
        if not isfinite(self.quantity):
            raise BacktestError("target quantity must be finite")


TargetPosition = Order


@dataclass(frozen=True)
class AccountView:
    free_cash: float
    margin_cash: float
    margin_used: float
    equity: float
    margin_call: bool
    positions: Mapping[str, float]

    @property
    def available_cash(self):
        return self.free_cash

    def position(self, asset_id: str) -> float:
        return self.positions.get(asset_id, 0.0)


class Strategy(Protocol):
    def on_close(self, view: Any, account: AccountView) -> list[Order] | Mapping[str, float]: ...


@dataclass
class BacktestResult:
    orders: pd.DataFrame
    fills: pd.DataFrame
    rejections: pd.DataFrame
    daily_valuation: pd.DataFrame
    positions: pd.DataFrame
    metrics: dict[str, float]
    metadata: dict[str, Any]
    cash_ledger: pd.DataFrame = field(default_factory=pd.DataFrame)
    margin_ledger: pd.DataFrame = field(default_factory=pd.DataFrame)
    actions: pd.DataFrame = field(default_factory=pd.DataFrame)
    asset_pnl: pd.DataFrame = field(default_factory=pd.DataFrame)
    round_trips: pd.DataFrame = field(default_factory=pd.DataFrame)
    rolls: pd.DataFrame = field(default_factory=pd.DataFrame)
    benchmark: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def portfolio_metrics(self):
        return self.metrics
