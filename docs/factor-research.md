# 日频遗传规划因子研究

在 [run_factor_research.py](../run_factor_research.py) 的 `CONFIG` 中修改数据路径、字段映射、日期和参数。建议每组参数使用自己的 `output`，这样可以保留旧档案并重现结果。

```powershell
python run_factor_research.py search
python run_factor_research.py search --resume
python run_factor_research.py random
python run_factor_research.py evaluate
python run_factor_research.py freeze
python run_factor_research.py holdout
python run_factor_research.py register
python run_factor_research.py monitor
```

- `search` 写入 `archive.json`。预算是不同公式的数量，代数设上限。档案只保存结构、方向、评分和恢复状态。搜索只读搜索期及此前的行情；训练评分不会访问验证期或最终留出行情。
- `random` 使用同一配置单独运行随机搜索。对照时核对日志的实际评分数。
- `evaluate` 生成 `validation.json`。可在 `validation_budget` 设定进入验证的训练候选数量，`None` 表示全部。验证分数、覆盖和截面秩相关用于筛选。入围因子的诊断和交易结果位于 `validation/<id>/`。
- `freeze` 为入围或指定的 `factor_ids` 拟合三种组合权重，并写入带校验指纹的 `frozen.json`。用于选因子及权重的验证期指标属于开发结果。
- `holdout` 使用你配置的独立留出文件与日期。冻结后运行，结束后生成一次 `holdout.json`。已有历史开发结果不会被移作独立 OOS。
- `register` 按你明确填写的 `factor_ids` 登记已冻结因子。配置中留空时无法登记。
- `monitor` 读取你手动更新的本地数据，追加已实现的诊断日期并沿用冻结版本。交易部分从监控起点重放以维护持仓连续性。

## 数据

输入支持本地 Parquet 和 Stata。用 `LocalSource(paths, mapping, supplementary=...)` 映射字段，补充表通过证券和交易日一对一合并。未来可实现 `DataSource.load()` 和 `DataSource.manifest()` 接入其他来源。

| 逻辑字段 | 定义 |
|---|---|
| `code`, `date` | 稳定证券标识和交易日，每对唯一。 |
| `adj_close`, `amount` | 同一复权口径的收盘价，当日成交额（元）。 |
| `eligible` | 当日已知的历史股票池布尔字段。没提供时使用正价格和成交额作为诊断口径。 |
| `float_cap`, `industry` | 当日已知的流通市值、行业。也可提供收盘价和流通股数，由入口计算市值。选用行业字段前核对数据库的历史分类口径。 |
| `open`, `close` | 原始开盘价和收盘价，用于模拟交易和记账。 |
| `trade_status`, `price_limit_up`, `price_limit_down` | 开盘时可知的状态及限价。状态取 `tradable/suspended/limit_up/limit_down/expired/no_limit`，其中 `no_limit` 代表已确认无涨跌停限制。 |
| 公司行为文件 | `effective_date, asset_id, cash_dividend, split_ratio`，现金分红另需 `payment_date`。确认模拟区间没有事件时，可传显式空表。 |

最终留出和监控要求提供独立交易日历。开发示例可使用数据商出现的日期，报告会标出日历来源。本仓库可直接运行的示例为纯合成数据；真实数据配置模板仅供参考。缺少历史行业、市值、指数、成交状态或公司行为时，各模块会给出对应状态。行业、市值字段的可用性以使用者提供的数据定义为准。最终留出可设置任意晚于验证期且未看过结果的区段。

## 输出与运行

`summary.json` 汇总各期指标，日度、分组和成交明细使用 Parquet，四图使用 PNG。High–Low 诊断使用收盘至次日收盘收益。成交模拟使用原始开盘价、可用现金和事前 ADV，费用配置在 `trade_settings`。日度 IC 自相关与延后收益半衰期单独报告。

CPU 默认使用 NumPy、Numba 和 PyArrow。评价与绘图依赖 pandas、SciPy、Matplotlib。可用 `SearchConfig(backend="reference")` 回到 Pandas 评分。Windows 上建议先用较小的档案预算验证字段、日期和依赖，采用同一批公式比较线程数再运行完整搜索。

性能基准读取同一个入口里的数据和训练区间。它固定表达式及其顺序，报告预热、评分用时和进程峰值内存。不同后端应分开运行，避免同时竞争 CPU 和内存。

```powershell
python benchmark_factor_research.py --backend reference --count 100 --save reference_ic.npy
python benchmark_factor_research.py --threads 8 --count 100 --compare reference_ic.npy
python benchmark_factor_research.py --threads 16 --count 100 --compare reference_ic.npy
python benchmark_factor_research.py --threads 32 --count 100 --compare reference_ic.npy
```
