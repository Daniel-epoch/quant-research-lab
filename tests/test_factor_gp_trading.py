import numpy as np
import pandas as pd
import pytest

from factor_gp_trading import TradingConfig, simulate_trading


def inputs():
    dates = pd.bdate_range("2025-01-02", periods=4)
    signal = pd.DataFrame([[2, 1], [1, 2], [1, 2], [2, 1]], dates, ["A", "B"])
    open_prices = pd.DataFrame([[10, 20], [10, 20], [12, 22], [12, 20]], dates, signal.columns)
    close_prices = pd.DataFrame([[10, 20], [11, 20], [12, 20], [12, 19]], dates, signal.columns)
    amount = pd.DataFrame(10_000_000., dates, signal.columns)
    status = pd.DataFrame("tradable", dates, signal.columns)
    price_limit_up = pd.DataFrame(30., dates, signal.columns)
    price_limit_down = pd.DataFrame(5., dates, signal.columns)
    price_limit_up.loc[dates[2], "B"] = 22
    return signal, dict(
        open_prices=open_prices,
        close_prices=close_prices,
        amount=amount,
        status=status,
        price_limit_up=price_limit_up,
        price_limit_down=price_limit_down,
        corporate_actions=pd.DataFrame(),
    )


def config(**updates):
    values = dict(
        initial_cash=10_000., n_groups=2, min_stocks=2, adv_window=1,
        participation=0.01, commission_rate=0., minimum_commission=0.,
        sell_tax_rate=0., sell_tax_schedule=(), slippage_bps=0.,
    )
    values.update(updates)
    return TradingConfig(**values)


def test_dataframe_contract_and_missing_inputs():
    signal, market = inputs()
    result = simulate_trading(signal, open_prices=market["open_prices"])
    assert result["status"] == "pending"
    assert "corporate_actions" in result["missing"]
    market["amount"] = market["amount"].rename(columns={"B": "C"})
    with pytest.raises(ValueError, match="amount"):
        simulate_trading(signal, config=config(), **market)


def test_open_fill_limits_accounting_and_turnover():
    signal, market = inputs()
    result = simulate_trading(signal, config=config(), **market)
    days = signal.index
    assert result["status"] == "complete"
    assert result["daily"].loc[days[0], "cash"] == 10_000
    assert result["fills"]["date"].tolist() == list(days[1:])
    assert result["fills"]["quantity"].tolist() == [1000, -1000, 600]
    assert result["rejections"]["reason"].tolist() == ["limit_up"]
    assert result["daily"].loc[days[1], "equity"] == 11_000
    assert result["daily"].loc[days[2], "cash"] == 12_000
    assert result["daily"].loc[days[3], "equity"] == 11_400
    assert result["daily"]["signal_turnover"].dropna().tolist() == [1., 1., 0.]
    assert np.isclose(result["summary"]["net_total_return"], .14)
    assert np.isclose(result["summary"]["gross_total_return"], .14)


def test_market_switch_liquidates_at_the_following_open():
    signal, market = inputs()
    dates = signal.index
    state = pd.Series([True, False, False, False], index=dates)
    result = simulate_trading(signal, config=config(), market_enabled=state, **market)
    assert result["fills"]["asset_id"].tolist() == ["A", "A"]
    assert result["fills"]["date"].tolist() == [dates[1], dates[2]]
    assert result["fills"]["quantity"].tolist() == [1000, -1000]
    assert result["daily"].loc[dates[2], "stock_value"] == 0


def test_dividend_entitlement_and_participation_use_prior_information():
    signal, market = inputs()
    signal.loc[:, "A"] = 2
    signal.loc[:, "B"] = 1
    days = signal.index
    market["open_prices"].loc[days[2]:, "A"] = 10
    market["close_prices"].loc[days[2]:, "A"] = 10
    market["amount"].loc[days[0], "A"] = 400_000
    market["corporate_actions"] = pd.DataFrame([{
        "effective_date": days[2],
        "payment_date": days[3],
        "asset_id": "A",
        "cash_dividend": 1.,
        "split_ratio": 1.,
    }])
    result = simulate_trading(signal, config=config(), **market)
    assert result["fills"]["quantity"].iloc[0] == 400
    assert result["rejections"]["reason"].iloc[0] == "liquidity"
    assert result["daily"].loc[days[2], "dividend_receivable"] == 400
    assert result["daily"].loc[days[3], "dividend_receivable"] == 0
    assert (result["cash_ledger"].event == "cash_dividend").sum() == 1
    assert result["cash_ledger"].loc[result["cash_ledger"].event == "cash_dividend", "amount"].iloc[0] == 400


def test_short_history_cannot_use_forthcoming_amount():
    signal, market = inputs()
    result = simulate_trading(signal, config=config(adv_window=2), **market)
    assert result["rejections"]["reason"].iloc[0] == "adv_unavailable"
    assert signal.index[1] not in result["fills"].date.tolist()


def test_actual_charges_are_applied_at_fill_price():
    signal, market = inputs()
    result = simulate_trading(signal, config=config(
        initial_cash=10_030,
        minimum_commission=2.,
        commission_rate=.001,
        sell_tax_rate=.0005,
        slippage_bps=10.,
        capital_scenarios=(20_000,),
    ), **market)
    fills = result["fills"]
    assert fills.price.tolist()[:2] == [10.01, 11.99]
    assert fills.commission.tolist()[:2] == [10.01, 11.99]
    assert fills.sell_tax.tolist()[:2] == [0., 6.]
    assert fills.loc[fills.quantity.lt(0), "date"].iloc[0] > fills.date.iloc[0]
    assert np.isclose(fills.slippage_cost.iloc[0], 10.)
    assert np.isclose(fills.slippage_cost.iloc[1], 10.)
    assert result["daily"].cash.ge(0).all()
    assert len(result["capital_sensitivity"]) == 2


def test_open_exemptions_and_missing_prices():
    signal, market = inputs()
    date = signal.index[1]
    market["price_limit_up"].loc[date, "A"] = np.nan
    market["price_limit_down"].loc[date, "A"] = np.nan
    result = simulate_trading(signal, config=config(), **market)
    assert result["status"] == "partial"
    assert result["rejections"].reason.iloc[0] == "limits_unavailable"
    market["status"].loc[date, "A"] = "no_limit"
    result = simulate_trading(signal, config=config(), **market)
    assert result["status"] == "complete"
    assert result["fills"].quantity.iloc[0] == 1000


def test_start_date_uses_prior_adv_and_excludes_earlier_signals():
    signal, market = inputs()
    dates = signal.index
    market["price_limit_up"].loc[dates[2], "B"] = 30
    result = simulate_trading(signal, start_date=dates[1], end_date=dates[2], config=config(adv_window=2), **market)
    assert result["orders"]["signal_date"].tolist() == [dates[1]]
    assert result["fills"]["date"].tolist() == [dates[2]]
    assert result["fills"]["quantity"].tolist() == [400]


def test_corporate_split_updates_the_lot_and_pending_share_counts():
    signal, market = inputs()
    dates = signal.index
    market["open_prices"].loc[dates[2], "A"] = 6
    market["close_prices"].loc[dates[2], "A"] = 6
    market["corporate_actions"] = pd.DataFrame([{
        "effective_date": dates[2], "asset_id": "A", "cash_dividend": 0., "split_ratio": 2.,
    }])
    result = simulate_trading(signal, config=config(), **market)
    assert result["fills"]["quantity"].tolist()[:2] == [1000, -2000]
    assert result["daily"].loc[dates[2], "cash"] == 12_000
    assert result["orders"].loc[result["orders"].date.eq(dates[2]), "reference_notional"].iloc[0] == 11_000


def test_board_order_minimum_and_share_step_can_be_configured():
    signal, market = inputs()
    result = simulate_trading(signal, config=config(
        initial_cash=10_310., lot_overrides=(("A", 200, 1),),
    ), **market)
    assert result["fills"].quantity.iloc[0] == 1031
    assert result["fills"].quantity.iloc[1] == -1031


def test_suspended_sell_keeps_stale_valuation_then_reissues_from_new_signal():
    signal, market = inputs()
    days = signal.index
    market["status"].loc[days[2], "A"] = "suspended"
    market["close_prices"].loc[days[2], "A"] = np.nan
    result = simulate_trading(signal, config=config(), **market)
    assert result["daily"].loc[days[2], "equity"] == 11_000
    assert result["daily"].loc[days[2], "stale_positions"] == 1
    assert result["rejections"].reason.tolist() == ["suspended", "limit_up"]
    assert result["fills"].quantity.tolist() == [1000, -1000, 500]
    assert result["fills"]["signal_date"].iloc[1] == days[2]
