# 多资产回测框架

`backtest_framework` 是研究级日频、多资产、事件驱动回测核心。首版支持股票、债券价格/总回报代理和线性期货，使用人民币账户；期货必须提供 `settlement` 与 `pre_settlement`。`Order.quantity` 是目标持仓数量，不是增量订单；省略资产表示保持原持仓。

运行示例：

```powershell
python -m backtest_framework.example
pytest -q tests/test_backtest_framework.py
```

事件时序为：收盘生成订单，次日开盘成交；股票和债券按收盘估值，期货按结算价逐日盯市。`MarketView` 在 `on_open` 隐藏当日收盘字段并在访问时抛出 `LookaheadError`，而 `pre_settlement` 可用于开盘限价审计。停牌订单顺延，涨跌停订单拒绝，期货保证金不足进入 `margin_call` 并拒绝新增风险敞口。期权首版 fail-fast。
