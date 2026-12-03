"""Validated point-in-time market snapshots and explicit asset session calendars."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from .models import BacktestError, Instrument, LookaheadError


@dataclass(frozen=True)
class Bar:
    date: pd.Timestamp
    asset_id: str
    open: float | None = None
    high: float | None = None
    low: float | None = None
    close: float | None = None
    settlement: float | None = None
    pre_settlement: float | None = None
    volume: float | None = None
    is_trading: bool = True
    price_limit_up: float | None = None
    price_limit_down: float | None = None
    status: str = "tradable"
    phase: str = "close"

    def __getattribute__(self, name):
        if name in {"high", "low", "close", "settlement", "volume"} and object.__getattribute__(self, "phase") == "open":
            raise LookaheadError(f"{name} is unavailable before the close")
        return object.__getattribute__(self, name)


class MarketView:
    """Owns only a truncated snapshot; never retains the full MarketData object."""
    def __init__(self, frame: pd.DataFrame, current, phase: str):
        self.current, self.phase = pd.Timestamp(current), phase
        self._frame = frame.loc[frame.date <= self.current].copy(deep=True)
        if phase == "open":
            self._frame.loc[self._frame.date == self.current, ["high", "low", "close", "settlement", "volume"]] = np.nan

    def history(self, asset_id: str | None = None) -> pd.DataFrame:
        rows = self._frame if asset_id is None else self._frame[self._frame.asset_id == asset_id]
        return rows.copy(deep=True)

    def get(self, when) -> pd.DataFrame:
        when = pd.Timestamp(when)
        if when > self.current or (when == self.current and self.phase == "open"):
            raise LookaheadError(f"complete bar for {when.date()} is not yet visible")
        return self._frame[self._frame.date == when].copy(deep=True)

    def _bar(self, asset_id, last):
        rows = self._frame[self._frame.asset_id == asset_id]
        if not last:
            rows = rows[rows.date == self.current]
        if rows.empty:
            raise BacktestError(f"no visible bar: {asset_id}, {self.current.date()}")
        row = rows.iloc[-1].to_dict()
        phase = self.phase if row["date"] == self.current else "close"
        return Bar(**{k: (None if pd.isna(row[k]) else row[k]) for k in Bar.__dataclass_fields__ if k != "phase"}, phase=phase)

    def bar(self, asset_id):
        return self._bar(asset_id, False)

    def last_bar(self, asset_id):
        return self._bar(asset_id, True)


class MarketData:
    def __init__(self, bars, instruments: Mapping[str, Instrument], corporate_actions=None, source_hashes=None, calendar=None, asset_sessions=None):
        required = {"date", "asset_id", "open", "high", "low", "close", "volume"}
        if not required.issubset(bars.columns) or bars.empty:
            raise BacktestError(f"nonempty bars require {sorted(required)}")
        frame = bars.copy(deep=True)
        frame.date = pd.to_datetime(frame.date)
        if frame.date.isna().any() or frame.asset_id.isna().any():
            raise BacktestError("missing date or asset_id")
        if frame.duplicated(["date", "asset_id"]).any():
            raise BacktestError("duplicate date + asset_id")
        if not frame.sort_values(["date", "asset_id"]).reset_index(drop=True).equals(frame.reset_index(drop=True)):
            raise BacktestError("bars must be sorted by date and asset_id")
        if set(frame.asset_id) != set(instruments) or any(k != v.asset_id for k, v in instruments.items()):
            raise BacktestError("instrument keys and bar asset ids must match")
        defaults = {"settlement": np.nan, "pre_settlement": np.nan, "is_trading": True, "status": "tradable", "price_limit_up": np.nan, "price_limit_down": np.nan}
        for key, value in defaults.items():
            if key not in frame:
                frame[key] = value
        if not frame.status.isin({"tradable", "suspended", "limit_up", "limit_down", "expired"}).all():
            raise BacktestError("unknown trading status")
        if not frame.is_trading.map(lambda x: isinstance(x, (bool, np.bool_))).all():
            raise BacktestError("is_trading must contain booleans")
        frame.loc[~frame.is_trading & (frame.status != "expired"), "status"] = "suspended"
        for key in ("open", "high", "low", "close", "volume", "settlement", "pre_settlement", "price_limit_up", "price_limit_down"):
            frame[key] = pd.to_numeric(frame[key], errors="raise")
            values = frame[key].dropna()
            if not np.isfinite(values).all() or (values < 0).any():
                raise BacktestError(f"invalid numeric values in {key}")
        for aid, inst in instruments.items():
            rows = frame[frame.asset_id == aid]
            active = rows[~rows.status.isin(["suspended", "expired"])]
            prices = ["open", "high", "low", "close"]
            if active[prices].isna().any().any() or (active[prices] <= 0).any().any():
                raise BacktestError(f"active bars require positive OHLC: {aid}")
            if (active.high < active[["open", "close", "low"]].max(axis=1)).any() or (active.low > active[["open", "close"]].min(axis=1)).any():
                raise BacktestError(f"inconsistent OHLC: {aid}")
            if inst.asset_class == "future":
                if active[["settlement", "pre_settlement"]].isna().any().any() or (active[["settlement", "pre_settlement"]] <= 0).any().any():
                    raise BacktestError(f"future {aid} requires positive settlement and pre_settlement")
                if len(active) > 1 and not np.allclose(active.pre_settlement.iloc[1:], active.settlement.iloc[:-1], atol=inst.price_tick / 2, rtol=0):
                    raise BacktestError(f"pre_settlement does not match previous observed settlement: {aid}")
                if inst.daily_limit_rate is not None:
                    for idx, row in active.iterrows():
                        for col, factor in (("price_limit_up", 1 + inst.daily_limit_rate), ("price_limit_down", 1 - inst.daily_limit_rate)):
                            limit = inst.price(row.pre_settlement * factor)
                            if pd.notna(row[col]) and abs(row[col] - limit) > inst.price_tick / 2:
                                raise BacktestError(f"limit inconsistent with pre_settlement: {aid}")
                            frame.loc[idx, col] = limit
        self.instruments = dict(instruments)
        self._frame = frame.reset_index(drop=True)
        self.dates = pd.DatetimeIndex(sorted(frame.date.unique()) if calendar is None else pd.to_datetime(list(calendar)))
        if self.dates.has_duplicates or not self.dates.is_monotonic_increasing or not set(frame.date).issubset(self.dates):
            raise BacktestError("calendar must be sorted, unique, and cover input bars")
        self.sessions = {}
        for aid in instruments:
            observed = set(frame.loc[frame.asset_id == aid, "date"])
            sessions = observed if asset_sessions is None else set(pd.to_datetime(asset_sessions[aid]))
            if not sessions.issubset(set(self.dates)) or observed != sessions:
                raise BacktestError(f"every scheduled session needs a bar (or suspended row): {aid}")
            self.sessions[aid] = sessions
        self.corporate_actions = self._actions(corporate_actions)
        self.source_hashes = dict(source_hashes or {})

    def _actions(self, actions):
        if actions is None or actions.empty:
            return pd.DataFrame(columns=["effective_date", "asset_id", "cash_dividend", "split_ratio", "adjustment_factor"])
        actions = actions.copy(deep=True)
        if not {"effective_date", "asset_id"}.issubset(actions):
            raise BacktestError("corporate actions require effective_date and asset_id")
        actions.effective_date = pd.to_datetime(actions.effective_date)
        if actions.duplicated(["effective_date", "asset_id"]).any():
            raise BacktestError("combine same-day corporate actions per asset")
        for key, default in (("cash_dividend", 0.0), ("split_ratio", 1.0), ("adjustment_factor", 1.0)):
            actions[key] = pd.to_numeric(actions[key], errors="raise").fillna(default) if key in actions else default
        if not np.isfinite(actions[["cash_dividend", "split_ratio", "adjustment_factor"]]).all().all() or (actions.split_ratio <= 0).any() or (actions.cash_dividend < 0).any():
            raise BacktestError("invalid corporate action")
        for row in actions.itertuples():
            if row.asset_id not in self.instruments or row.effective_date not in self.dates:
                raise BacktestError("corporate action outside asset/calendar")
            inst = self.instruments[row.asset_id]
            if inst.asset_class == "future" or inst.is_total_return:
                raise BacktestError("corporate actions cannot be applied to futures or total-return proxies")
            if row.adjustment_factor != 1 and row.split_ratio == 1 and row.cash_dividend == 0:
                raise BacktestError("adjustment_factor alone is not a cash/quantity event")
        return actions.sort_values(["effective_date", "asset_id"]).reset_index(drop=True)

    @property
    def frame(self):
        return self._frame.copy(deep=True)

    @classmethod
    def from_records(cls, records, instruments, **kwargs):
        return cls(pd.DataFrame(records), instruments, **kwargs)

    @classmethod
    def from_csv(cls, path, instruments, **kwargs):
        path = Path(path)
        if not path.is_absolute():
            raise BacktestError("provide an explicit absolute input path")
        return cls(pd.read_csv(path), instruments, source_hashes={str(path): hashlib.sha256(path.read_bytes()).hexdigest()}, **kwargs)

    def view(self, current, *, phase):
        if phase not in {"open", "close"}:
            raise BacktestError("phase must be open or close")
        return MarketView(self._frame, current, phase)
