import pandas as pd
import pytest

from backtest_framework import BacktestConfig, BacktestEngine, Instrument, LookaheadError, MarketData, Order


def stock_instrument():
    return Instrument("S", "stock", lot_size=100, price_tick=0.01)


def bars(prices=(10, 11, 12), **extra):
    dates = pd.date_range("2024-01-02", periods=len(prices), freq="B")
    return [{"date": d, "asset_id": "S", "open": p, "high": p, "low": p, "close": p, "volume": 1000, **extra} for d, p in zip(dates, prices)]


class BuyOnce:
    def on_close(self, view, account):
        if not account.position("S"):
            return [Order("S", 100, view.current)]
        return []


def test_stock_buy_uses_next_open_and_close_valuation():
    instruments = {"S": stock_instrument()}
    result = BacktestEngine(MarketData.from_records(bars((10, 11, 12)), instruments), instruments, BacktestConfig(initial_cash=2000)).run(BuyOnce())
    assert result.fills.iloc[0].price == 11
    assert result.daily_valuation.iloc[-1].equity == pytest.approx(2100 - result.fills.iloc[0].fee)


def test_open_view_hides_close_and_future_access():
    instruments = {"S": stock_instrument()}
    data = MarketData.from_records(bars(), instruments)
    view = data.view(pd.Timestamp("2024-01-02"), phase="open")
    with pytest.raises(LookaheadError):
        _ = view.bar("S").close
    with pytest.raises(LookaheadError):
        view.get("2024-01-03")


def test_future_requires_settlement_and_marks_to_market():
    inst = Instrument("F", "future", multiplier=10, lot_size=1, price_tick=1, initial_margin_rate=0.1)
    rows = [{"date": d, "asset_id": "F", "open": p, "high": p, "low": p, "close": p, "settlement": s, "pre_settlement": ps, "volume": 1} for d, p, s, ps in zip(pd.date_range("2024-01-02", periods=3, freq="B"), [100, 105, 106], [101, 104, 107], [100, 101, 104])]
    class F:
        def on_close(self, view, account):
            return [Order("F", 1, view.current)] if not account.position("F") else []
    result = BacktestEngine(MarketData.from_records(rows, {"F": inst}), {"F": inst}, BacktestConfig(initial_cash=1000)).run(F())
    assert result.fills.iloc[0].price == 105
    assert result.daily_valuation.iloc[-1].futures_settlement_pnl == pytest.approx(20)
    assert result.daily_valuation.iloc[-1].margin_used == pytest.approx(107)


def test_missing_future_settlement_fails():
    inst = Instrument("F", "future", multiplier=10, initial_margin_rate=0.1)
    rows = [{"date": pd.Timestamp("2024-01-02"), "asset_id": "F", "open": 1, "high": 1, "low": 1, "close": 1, "settlement": None, "pre_settlement": 1, "volume": 1}]
    with pytest.raises(ValueError):
        MarketData.from_records(rows, {"F": inst})


def test_a_share_rounding_and_insufficient_funds_are_audited():
    instruments = {"S": stock_instrument()}
    class TooMuch:
        def on_close(self, view, account):
            return [Order("S", 999, view.current)] if not account.position("S") else []
    result = BacktestEngine(MarketData.from_records(bars((10, 10)), instruments), instruments, BacktestConfig(initial_cash=500)).run(TooMuch())
    assert result.fills.empty
    assert result.rejections.iloc[0].reason == "insufficient_funds"


def test_same_input_is_reproducible():
    instruments = {"S": stock_instrument()}
    data = MarketData.from_records(bars(), instruments)
    config = BacktestConfig(initial_cash=2000)
    a = BacktestEngine(data, instruments, config).run(BuyOnce())
    b = BacktestEngine(data, instruments, config).run(BuyOnce())
    pd.testing.assert_frame_equal(a.daily_valuation, b.daily_valuation)
    assert a.metadata == b.metadata


def test_two_futures_keep_margin_by_asset_separate():
    dates = pd.date_range("2024-01-02", periods=2, freq="B")
    instruments = {
        "F1": Instrument("F1", "future", multiplier=10, price_tick=1, initial_margin_rate=0.1),
        "F2": Instrument("F2", "future", multiplier=20, price_tick=1, initial_margin_rate=0.1),
    }
    records = []
    for aid, prices, settlements, pres in [("F1", [100, 101], [100, 101], [100, 100]), ("F2", [50, 51], [50, 51], [50, 50])]:
        records.extend({"date": d, "asset_id": aid, "open": p, "high": p, "low": p, "close": p, "settlement": s, "pre_settlement": ps, "volume": 1} for d, p, s, ps in zip(dates, prices, settlements, pres))
    class Two:
        def on_close(self, view, account):
            return [Order("F1", 1, view.current), Order("F2", 1, view.current)] if not account.position("F1") else []
    result = BacktestEngine(MarketData.from_records(sorted(records, key=lambda x: (x["date"], x["asset_id"])), instruments), instruments, BacktestConfig(initial_cash=1000)).run(Two())
    assert result.daily_valuation.iloc[-1].margin_used == pytest.approx(203.0)


def test_missing_asset_date_uses_last_valuation_bar():
    instruments = {"S": stock_instrument()}
    records = bars((10, 11))
    records.append({"date": pd.Timestamp("2024-01-04"), "asset_id": "S", "open": 12, "high": 12, "low": 12, "close": 12, "volume": 1})
    data = MarketData.from_records(records, instruments)
    assert data.view(pd.Timestamp("2024-01-04"), phase="close").last_bar("S").close == 12
