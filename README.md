# O1 · 爆品早知道 —— 新品冷启动潜力预测与合规审核决策

SHEIN AI 创新挑战赛 2026 · 运营赛道 O1 赛题 · 参赛队 Teses。

给每个商品同时输出两列：**潜力分 `score`**（0–1，用于分层排序取 Top-K）与 **审核决策 `decision`**（`放行` / `驳回`，按赛题代价矩阵最小化期望误判损失）。

- 成绩：单批 B05 客观总分 **0.3154 ± 0.0029**，双批 B04–B05 **0.2843 ± 0.0026**（5 个种子均值 ± sd）
- 方案报告：`report/submission.pdf`
- 提交快照：tag `v1.0-submission`（评审对应的就是这份代码与这份结果文件）

---

## 快速复现

### 1. 环境

官方固定环境：Python 3.9，仅 CPU，无网络。六个库的精确版本：

| 库 | 版本 |
|---|---|
| numpy | 1.26.4 |
| pandas | 2.2.3 |
| scipy | 1.13.1 |
| scikit-learn | 1.5.2 |
| lightgbm | 4.5.0 |
| xgboost | 2.1.4 |

仓库里没有 `requirements.txt`：赛题限定只能用标准库加这六个库，装上表内版本即可，不要引入其它依赖。

### 2. 准备数据目录

数据由赛题方提供，**不随本仓库分发**。`--data-dir` 需包含下列文件（代码只读，不写）：

```
<data-dir>/
├─ train.csv              训练集
├─ test.csv               待预测商品（公开集场景即赛题的 test_public.csv）
├─ shop.csv               店铺静态表
├─ shop_hist_monthly.csv  店铺月度历史
└─ category_trend.csv     类目趋势（需求指数 + 供给压力）
```

把赛题包里的 `test_public.csv` 改名为 `test.csv` 即可构成公开集 data-dir；赛题包自带的 `make_local_datadir.py --mode public` 会顺带按测试批次裁剪历史表，推荐用它生成。

### 3. 运行

```bash
python team_pkg/predict.py --data-dir <data-dir> --out submission.csv
```

`predict.py` 会把自身所在目录插入 `sys.path`，因此在仓库根目录执行即可，不需要额外设置 `PYTHONPATH`，也不需要安装成包。

### 4. 预期输出

- 文件：三列 `item_id,score,decision`，UTF-8（无 BOM），行数与 `test.csv` 严格一致（公开集 3000 行）
- `score ∈ [0,1]` 且截断到四位小数；`decision` 只取 `放行` / `驳回`
- 本机实测（Python 3.9.13 + 上表版本，公开集 3000 行）：**19 秒**，峰值内存 **193 MB**
- 确定性：连续两次运行输出逐字节相同。本仓库提交的 `submission.csv` 的 SHA256 为

```
9FC80F61BCBE7C3662F31623C79961744F872BF6074F094DC9A38DB12E50E837
```

> 跨平台（Windows → Linux）浮点末位可能有差：分数已 `round(4)` 截断，决策阈值带 `1e-6` 死区。若你算出的哈希不同，请先比对 `score` 的差值是否只在 1e-4 量级。

---

## 仓库结构

```
team_pkg/            可运行代码包，12 个文件，不含数据、不含缓存、不含开发期工具
├─ predict.py        唯一提交入口：读 data-dir → 写 --out
├─ o1kit/io/schema.py  数据入口单点：读表、原始列解析、批次语义
├─ features/         特征块（商品 / 店铺 / 类目）
├─ model/rank.py     排序头：潜力分（5 种子 ensemble 在内部完成）
├─ model/decision.py 决策头：地板作 offset + 五分类期望代价最小化
└─ decision/floor.py 全托管放行地板（消融对照路径也在这一处）
submission.csv       公开测试集结果文件（3000 行，哈希见上）
submission.csv.sha256
ledger.jsonl         实验台账：每次实验一行，含假设名、批次、种子、总分
copilot/             附加题：可跑 demo + 证据链 + 合规说明
report/submission.pdf 方案报告
```

设计上每个东西只有一个归属：评分口径用官方 `evaluate.py`（不重写）、地板规则只在 `decision/floor.py`、原始列解析只在 `o1kit/io/schema.py`、提交入口只有 `predict.py`。

## 运行约束（代码已按此实现）

- 只读 `--data-dir`，只写 `--out`，不落任何缓存
- 无网络、无检索、不调用任何外部服务
- 单线程（`num_threads=1`）、`deterministic=True`、`force_row_wise=True`，种子固定
- 输出编码在进程启动时强制为 UTF-8，容器 locale 是纯 ASCII 也能正常退出
- 仅依赖标准库 + 上表六个库

## 实验台账

`ledger.jsonl` 每行一个实验，关键字段：`kind`（实验类型）、`valid`（是否为有效计分记录）、`name`（按假设命名的配置，如 `e6_final_s20261209_b05`）、`total`（客观总分）、`dec`（决策增量）。统计"当前最优"时必须同时按 `kind` 与 `valid` 双重过滤，否则会把诊断记录和作废批次算进去。

## 附加题 Copilot

`copilot/` 是与提交路径完全隔离的独立模块：`predict.py` 不 import 它，它也不在 `team_pkg/` 里。用法与证据链见 `copilot/README.md`。
