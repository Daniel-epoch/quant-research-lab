import pandas as pd

from . import BacktestConfig, BacktestEngine, Instrument, MarketData, Order


class BuyAndHold:
    def __init__(self, asset_id: str, quantity: int):
        self.asset_id, self.quantity = asset_id, quantity
        self.done = False

    def on_close(self, view, account):
        if self.done:
            return []
        self.done = True
        return [Order(self.asset_id, self.quantity, view.current)]


def main() -> None:
    instruments = {"ETF": Instrument("ETF", "stock", lot_size=100, price_tick=0.01)}
    rows = [{"date": d, "asset_id": "ETF", "open": p, "high": p, "low": p, "close": p, "volume": 1_000_000} for d, p in zip(pd.date_range("2024-01-02", periods=3, freq="B"), [3.00, 3.10, 3.20])]
    result = BacktestEngine(MarketData.from_records(rows, instruments), instruments, BacktestConfig(initial_cash=10_000)).run(BuyAndHold("ETF", 100))
    print(result.daily_valuation.to_string(index=False))
    print(result.metrics)


if __name__ == "__main__":
    main()
