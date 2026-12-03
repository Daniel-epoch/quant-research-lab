
"""Point-in-time inputs and calendar-aligned panels for daily factor research."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def date_index(values) -> pd.DatetimeIndex:
    index = pd.Index(values)
    if isinstance(index, pd.DatetimeIndex):
        return index.normalize()
    if pd.api.types.is_numeric_dtype(index):
        index = index.astype(str)
    return pd.DatetimeIndex(pd.to_datetime(index, errors="raise")).normalize()


@dataclass(frozen=True)
class Dates:
    start: str | pd.Timestamp
    end: str | pd.Timestamp

    def __post_init__(self):
        start, end = date_index([self.start, self.end])
        if pd.isna(start) or pd.isna(end) or start > end:
            raise ValueError("Invalid date interval.")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    def as_dict(self):
        return {"start": self.start.date().isoformat(), "end": self.end.date().isoformat()}


def split_rows(calendar, period: Dates, horizon: int = 1):
    """Score dates whose complete forward label belongs to the period."""
    if not calendar.is_unique or not calendar.is_monotonic_increasing or horizon < 0:
        raise ValueError("Expected an ordered unique calendar and a nonnegative horizon.")
    start, end = calendar.searchsorted([period.start, period.end], side="left")
    if start == len(calendar) or end == len(calendar) or calendar[start] != period.start or calendar[end] != period.end:
        raise ValueError("Interval endpoints must be present in the market calendar.")
    if end - horizon < start:
        raise ValueError("The interval is shorter than the forward-return horizon.")
    return slice(int(start), int(end - horizon + 1))


def read_local(path, columns=None, date_col=None, end=None):
    path = Path(path)
    if path.suffix.lower() in {".parquet", ".parqiet"}:
        with pq.ParquetFile(path) as parquet:
            selected = None if columns is None else [name for name in columns if name in parquet.schema_arrow.names]
        # Row-group predicate pushdown when the vendor uses ISO dates or timestamps.
        filters = None
        if date_col is not None and end is not None:
            import pyarrow.types as at
            schema = pq.read_schema(path)
            dtype = schema.field(date_col).type
            if at.is_date(dtype) or at.is_timestamp(dtype):
                # A strict upper bound includes all times on the final trading date.
                upper = (pd.Timestamp(end) + pd.Timedelta(days=1)).to_pydatetime()
                filters = [(date_col, "<", upper.date() if at.is_date(dtype) else upper)]
        return pd.read_parquet(path, columns=selected, filters=filters)
    if path.suffix.lower() == ".dta":
        with pd.io.stata.StataReader(path, convert_categoricals=False) as reader:
            available = reader.variable_labels()
            selected = None if columns is None else [name for name in columns if name in available]
            return reader.read(columns=selected)
    raise ValueError(f"Unsupported input format: {path}")


class DataSource(Protocol):
    def load(self, columns: Sequence[str], end: pd.Timestamp) -> pd.DataFrame: ...
    def manifest(self) -> list[dict]: ...


def fingerprint(path):
    path = Path(path).resolve(strict=True)
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest}


@dataclass
class LocalSource:
    paths: Sequence[Path | str]
    mapping: dict[str, str]
    supplementary: Sequence["LocalSource"] = ()

    def load(self, columns, end):
        if not self.paths:
            raise ValueError("No local sources configured.")
        wanted = {canonical: raw for canonical, raw in self.mapping.items() if canonical in columns}
        if set(("code", "date")) - wanted.keys():
            raise ValueError("Map the date and code columns.")
        blocks = []
        for path in self.paths:
            block = read_local(path, list(wanted.values()), wanted["date"], end)
            block = block.rename(columns={v: k for k, v in wanted.items()})
            if not {"code", "date"}.issubset(block.columns):
                raise ValueError(f"Missing code/date in {path}")
            block["date"] = date_index(block["date"])
            if block["date"].isna().any():
                raise ValueError(f"Missing trading date in {path}")
            blocks.append(block.loc[block["date"].le(end)])
        frame = pd.concat(blocks, ignore_index=True, copy=False)
        for extra in self.supplementary:
            wanted = ["code", "date", *(name for name in columns if name not in frame)]
            if len(wanted) > 2:
                supplement = extra.load(wanted, end)
                if len(supplement.columns) <= 2:
                    continue
                frame["code"] = stock_codes(frame["code"])
                supplement["code"] = stock_codes(supplement["code"])
                frame = frame.merge(supplement, on=["code", "date"], how="left", validate="one_to_one")
        return frame

    def manifest(self):
        return [fingerprint(path) for path in self.paths] + [
            entry for extra in self.supplementary for entry in extra.manifest()
        ]


def stock_codes(series):
    result = series.astype("string").str.strip().str.upper()
    result = result.str.replace(r"^(\d+)\.0$", r"\1", regex=True)
    digits = result.str.fullmatch(r"\d{1,6}", na=False)
    return result.where(~digits, result.str.zfill(6))


QUOTE_FIELDS = ("code", "date", "adj_close", "amount", "eligible")
EVALUATION_FIELDS = (
    "float_cap", "float_shares", "close", "industry", "open", "trade_status",
    "price_limit_up", "price_limit_down"
)


@dataclass
class Panel:
    rows: pd.DataFrame
    dates: pd.DatetimeIndex
    codes: pd.Index
    _fields: dict = field(default_factory=dict)

    def field(self, name):
        if name not in self.rows:
            return None
        if name not in self._fields:
            self._fields[name] = self.rows.pivot(index="date", columns="code", values=name).reindex(
                index=self.dates, columns=self.codes
            )
        return self._fields[name]

    def prices(self):
        prices = self.field("adj_close").astype("float64")
        amount = self.field("amount")
        return prices.where(np.isfinite(prices) & prices.gt(0) & ~amount.eq(0))

    def universe(self):
        configured = self.field("eligible")
        close, amount = self.field("adj_close"), self.field("amount")
        observable = np.isfinite(close) & close.gt(0) & np.isfinite(amount) & amount.gt(0)
        if configured is None:
            return observable
        return configured.eq(True) & observable

    def features(self, extra=()):
        close = self.prices()
        amount = self.field("amount").astype("float64")
        result = {"ret_1d": close.div(close.shift(1)).sub(1),
                  "log_amount": np.log1p(amount.where(np.isfinite(amount) & amount.gt(0)))}
        for name in extra:
            matrix = self.field(name)
            if matrix is None:
                raise ValueError(f"Missing configured feature {name}.")
            result[name] = matrix.astype("float64").where(np.isfinite(matrix.astype("float64")))
        return result

    def labels(self, horizon=1, delayed=False):
        if horizon < 1:
            raise ValueError("horizon must be positive")
        close = self.prices()
        previous = close.shift(-(horizon - 1)) if delayed else close
        result = close.shift(-horizon).div(previous).sub(1)
        result = result.where(close.notna())
        return result.where(np.isfinite(result) & self.universe())

    def size(self):
        cap = self.field("float_cap")
        if cap is not None:
            return cap
        close, shares = self.field("close"), self.field("float_shares")
        return close * shares if close is not None and shares is not None else None


def get_panel(source: DataSource, calendar, end, extra=(), for_evaluation=False, start=None):
    end = pd.Timestamp(end).normalize()
    fields = list(dict.fromkeys([*QUOTE_FIELDS, *(EVALUATION_FIELDS if for_evaluation else ()), *extra]))
    data = source.load(fields, end)
    missing = set(QUOTE_FIELDS[:4]) - set(data.columns)
    if missing:
        raise ValueError(f"Missing required input fields: {sorted(missing)}")
    data = data.assign(date=date_index(data["date"]))
    if data["date"].isna().any():
        raise ValueError("Missing trading date in source.")
    dates = date_index(calendar) if calendar is not None else pd.DatetimeIndex(data["date"].unique()).sort_values()
    if dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing or end not in dates:
        raise ValueError("Provide a sorted, unique market calendar including the interval endpoint.")
    lower = pd.Timestamp(start) if start is not None else dates[0]
    dates = dates[(dates >= lower) & (dates <= end)]
    if dates.empty:
        raise ValueError("No market sessions in configured interval.")
    data = data.loc[data["date"].between(dates[0], end)].copy()
    data["code"] = stock_codes(data["code"])
    if data["date"].isna().any() or data["code"].isna().any() or data["code"].eq("").any():
        raise ValueError("Missing date or security key.")
    if not data["date"].isin(dates).all() or data.duplicated(["date", "code"]).any():
        raise ValueError("Input contains duplicate security/date keys or off-calendar dates.")
    if data.empty:
        raise ValueError("No bars in configured calendar.")
    if "eligible" in data and not data["eligible"].dropna().isin([True, False]).all():
        raise ValueError("eligible must be a Boolean or 0/1 point-in-time mask.")
    for name in ("adj_close", "amount", "float_cap", "float_shares", "open", "close",
                 "price_limit_up", "price_limit_down"):
        if name in data:
            data[name] = pd.to_numeric(data[name], errors="raise")
    if "eligible" in data:
        data["eligible"] = data["eligible"].astype("boolean")
    if "industry" in data:
        # Equivalent labels with less object memory in the wide classification panel.
        valid = data["industry"].notna() & data["industry"].astype("string").str.strip().ne("").fillna(False)
        codes, _ = pd.factorize(data["industry"].where(valid))
        data["industry"] = pd.Series(codes, index=data.index).where(valid)
    return Panel(data, dates, pd.Index(data["code"].unique()).sort_values())


def json_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=True, allow_nan=False).encode()).hexdigest()
