# Case C · RSI Autoresearch：Agent 自动实验的两个完整战役

> **口径声明**：本页所有数字为项目自报的实验记录（append-only 日志导出），非第三方审计、非实盘业绩；
> 指标定义与评估边界见 [回测方法与评估边界](https://spa3k.github.io/quantpilot/research/methodology.html)。
> 每个数字都标注了可核对的证据文件；复现命令**已实测通过**（见 §6）。

## 1. 研究问题

在**固定评估协议**下，让 agent 每晚自动执行「提出修改 → 训练 → 评估 → 保留或回滚」，
能否稳定改进单股方向预测模型？更难的两个子问题：

1. **怎么防止 agent 自欺**——验证集上的提升往往是多重试验偏差（试 100 次总有一次涨）；
2. **什么时候承认「没有可做的实验」**——而不是为做实验而实验。

灵感来自 [karpathy/autoresearch](https://github.com/karpathy/autoresearch)：
固定协议 + 单一优化指标 + agent 自主决定改什么。

## 2. 实验设计：用协议而不是自觉防自欺

**RSI 双循环**：模型循环（改 `train.py` 超参）与因子循环（在 `factors_extra.py` 加因子组）
共用同一套评估协议与裁决规则——每一步都要有数据背书，不接受"感觉更好"。

| 机制 | 规则 | 针对的失败模式 |
|---|---|---|
| 固定评估协议 | `evaluate.py` 对 agent 不可修改 | 挑着指标报喜 |
| 时间切分 | train/val/test 按时间切（战役一 517/111/111），窗口只用 ≤ 当前 bar | 未来数据泄漏 |
| 单变量改动 | 一次只改一处（一个超参 / 一组语义因子） | 无法归因 |
| val 入围 + test 确认 | 因子：val-only 10 种子 ≥ **+1pp** 才进 test 30 种子（种子不相交） | 验证集多重试验偏差 |
| 消融三臂 | 同数据跑 `base` / `base+新组` / `仅新组`，增益不能被"与旧因子重复信息"解释 | 冗余因子冒充增量 |
| keep 铁律 | `conf_acc` 升 **且** `dir_ret`（方向感知收益）不降，否则回滚 | 牺牲方向收益换准确率 |
| 关闭清单 | discard 的组名+理由永久记录，禁止换皮重试（换窗口/换口径重测同语义组=违规） | 重复踩坑、变相 p-hacking |

**评估指标**：`acc` 整体准确率 · `conf_n` 高信心样本数（score>0.55 或 <0.45）·
`conf_acc` 高信心子集准确率（**主优化目标**）· `conf_avg_fwd_ret` 高信心子集平均前瞻收益 ·
`dir_ret` 高信心子集按预测方向交易的方向感知收益（keep 判据）。

## 3. 战役一：小米单股（2026-10-28 → 11-06，round3→round57）

首个完整跑通的战役，日志 51 轮（round7~10 无日志）。

| 项 | 起点（round0 基线） | 终局（round57，数据末根 2026-11-05） |
|---|---|---|
| val 高信心准确率 | 75.00% | **80.00%（15 样本）** |
| test 高信心准确率 | 57.14%（n=7） | **54.17%（n=24）** |
| 高信心子集前瞻收益 | +0.306% | −0.785% |
| 方向感知收益 `dir_ret` | — | **+0.096%** |
| test 整体准确率 | — | 55.86% |

**怎么读这组数（不挑好的说）**：val 侧 +5pp，但 test 高信心准确率从 57.14%(n=7) 落到
54.17%(n=24)——**样本量从 7 扩到 24 后准确率没有同步提升**，说明 val 的提升没有完整迁移到 test。
这正是本项目方法学第 5 条（小样本陷阱：val 仅 111 样本，conf n≈11–15，3 个样本 ≈ 4pp 摆动）的现实演示。
终局 `dir_ret=+0.096%` 为正但接近零——**该模型不构成可交易的 edge**，价值在过程与协议本身。

**裁决统计**（两套口径，对账见 §7）：

- README 人工盘点：**KEEP 15 · ROLLBACK 6**（KEEP = 阻尼规则 6 + 参数 4 + 数据滚动刷新 5）
- 证据 CSV 机器复算（行首前缀法）：**KEEP 13 · ROLLBACK 15 · NOTE 43 · 提案轮 90**

**收官理由（诚实的负结果）**：自 round33（第 7 条阻尼规则落地）后 **24 轮无模型净提升**，
其间仅 2 次数据滚动刷新带来的 KEEP；agent 的候选池被关闭清单耗尽后，
按「只执行有据方向、不为做实验而实验」的规则连续登记空轮，11-06 主动收官。
收官时 `pytest` **7 passed**，基线在日志中三次逐位复现。

## 4. 战役二：Tesla 单股（2026-11-24 → 12-25，round3→round234）

协议 v2 上线后的长战役（日志 630 行），同样以负结果收官：

| 项 | 起点基线 | 终局参照（round231 十种子，数据末根 2026-12-24） |
|---|---|---|
| val 高信心准确率 | 53.64%（单种子） | 54.330%（10 种子均值，逐种子 50.59–57.14%） |
| test 高信心准确率 | 48.67%（n=113） | —（口径换为 10 种子 val 参照） |
| 方向感知收益 | +0.226% | — |
| 数据窗口 | — | 2001 根，2019-01-10 ~ 2026-12-24 |

- verdict 列（行首前缀法）：**DISCARD 5**（因子组被门禁拒）· **KEEP 1** · NOTE 241（含大量登记/只读核验轮）· 提案轮 383
- **收官理由**：连续 24 轮无净提升 + 整周 0 个因子实验轮（54 次改动全是状态 docstring 记录）
  → 判定空转，12-25 主动暂停。空转本身入档，不粉饰。

## 5. 失败案例集（这部分比成功案例值钱）

全部可在证据 CSV 中按行核对：

| 改动 | 结果 | 裁决 | 为什么重要 |
|---|---|---|---|
| `max_depth=6/num_leaves=31`（round2） | test_conf 44.44% vs 基线 57.14% | ROLLBACK | 最早的超参试错，当日回滚 |
| bagging 多种子平均 | 概率向 0.5 收缩 → 高信心样本减少且准确率降 | ROLLBACK | 集成不必然更好，方向性结论 |
| rank-pct 分位特征 | val 54.93/test 48.65 vs 基线 58.82/56.25，连续 5 轮无提升 | ROLLBACK | 特征工程噪声的系统性排除 |
| MLP(128,64) | **val 60.19% 赢**但 test_conf 52.29% 输 | ROLLBACK | 教科书级 val 过拟合案例 |
| 选择性集成 | val 赢 test 输，MLP 主导了信心选择 | ROLLBACK | 与上一条同款失败，二次确认 |
| 时间衰减样本权重 / colsample / horizon / reg | 各自 val 表现不佳或双指标不过 | ROLLBACK ×8 | round1–10 早期模型结构探索全部回滚 |
| Tesla：某改动 val +2.4pp | 但 `dir_ret` 从 +0.192% 塌到 +0.006%（高信心翻倍=置信度虚增） | DISCARD | **keep 铁律双指标判的实际触发** |
| Tesla：某改动首 5 种子 test +1.69pp | seed5–9 增益归零（4 升 5 降 = 抛硬币） | DISCARD | 独立 30/10 种子确认拦截选择性报告 |
| Tesla：波动率结构组 | delta +0.970pp，**差 0.03pp** 不过 +1pp 门 | DISCARD | 门禁不豁免、不"差不多就算过" |

> 方法学沉淀（战役一，全文见 [`autoresearch/README.md`](../../autoresearch/README.md)）：
> ①选择性校准有效、全局概率变换无效；②阻尼必须双指标判；③落地 = val 入围 + 独立 30 种子双门预注册；
> ④数据滚动刷新日 keep（±7pp 属窗口噪声带）；⑤小样本陷阱——单次 val 赢不作数。

## 6. 可复现入口（已实测）

复现三件套全部在仓库内：

| 件 | 位置 |
|---|---|
| 固定数据样例 | [`autoresearch/evidence/frozen_xiaomi_20261105.csv`](../../autoresearch/evidence/frozen_xiaomi_20261105.csv)（739×20 特征 + 标签 + 前瞻收益，与战役缓存逐位一致） |
| 战役终版代码 | [`autoresearch/campaigns/xiaomi_01810/`](../../autoresearch/campaigns/xiaomi_01810/)（LGBM max_bin=63 + DampenedModel 七条阻尼规则，md5 见其 README） |
| 预期结果 | [`frozen_xiaomi_20261105.meta.json`](../../autoresearch/evidence/frozen_xiaomi_20261105.meta.json) 的 `expected_metrics` |

```bash
git clone https://github.com/SPA3K/quantpilot.git && cd quantpilot
uv sync                                   # 依赖见 pyproject.toml（lightgbm/numpy）
python autoresearch/campaigns/xiaomi_01810/reproduce_frozen.py
```

**2026-12-28 实测输出**（四项全中，逐位复现）：

```
val_conf_acc=80.00% (15样本)     ✅ expected 80.00%
test_conf_acc=54.17% (24样本)    ✅ expected 54.17%
test_conf_avg_fwd_ret=-0.7852%   ✅ expected -0.785%
test_dir_ret=+0.0962%            ✅ expected +0.096%
```

> 复现原理：脚本把 `train.load_data` 替换为冻结样例读入器，其余训练路径与战役当年**逐字相同**
> （含七条阻尼规则的分位数计算），因此指标可逐位对照。
> 逐位一致的前提是同版本 LightGBM/numpy；小版本差异可能带来 ±1 个样本翻转（届时看数量级与方向）。
> 框架本身的流程复现（当前数据、真实拉取）另走 `python autoresearch/train.py`。

## 7. 计数对账（审计演示）

README 存档写 **KEEP 15 · ROLLBACK 6**，证据 CSV 机器复算是 **KEEP 13 · ROLLBACK 15**——
两套都对，范围不同，差异已逐行核清（明细见 [`autoresearch/evidence/README.md`](../../autoresearch/evidence/README.md)）：

- **KEEP 15 = 前缀 13 + 2**：`round44 keep(…)`（小写、位于行中）+ round23 R1-k（无独立裁决行，由次轮「round23落地后」证实）；
- **ROLLBACK 15 = 盘点的 6 + 8 + 1**：README 只盘点阻尼/权重族 6 项，日志另有 round1–10 早期模型/超参回滚 8 条 + colsample 重复记录 1 行。

**主动标注已知不一致**，比藏起来更可信——这也是本页存在的理由。

## 8. 边界与诚实声明

- 终局 `test_conf 54.17%(n=24)`、`dir_ret +0.096%`：**弱信号、样本小、接近零**，不构成可交易 edge；
- 战役二整月 val 仅 +0.69pp（53.64%→54.330% 十种子），落在小样本噪声带内；
- 全部为项目自报的阶段性实验记录，无第三方审计、无实盘；
- 数据源为腾讯公开日线接口（前复权），证券池为单股，**不涉及组合级回测口径**（组合口径见方法论页）；
- 逐轮完整日志按体积策略留在本地，公开的是逐行镜像 CSV（仅超长理由截断），需要原文可在 Issue 索取对应轮次。

## 9. 证据文件索引

| 文件 | 内容 |
|---|---|
| [`autoresearch/evidence/xiaomi_01810.csv`](../../autoresearch/evidence/xiaomi_01810.csv) | 战役一逐轮证据（161 行） |
| [`autoresearch/evidence/tesla_TSLA.csv`](../../autoresearch/evidence/tesla_TSLA.csv) | 战役二逐轮证据（630 行） |
| [`autoresearch/evidence/frozen_xiaomi_20261105.csv`](../../autoresearch/evidence/frozen_xiaomi_20261105.csv) | 冻结数据样例（739 行 × 20 特征） |
| [`autoresearch/README.md`](../../autoresearch/README.md) | 框架说明、协议 v2、首期战役存档 |
| [`autoresearch/program.md`](../../autoresearch/program.md) | Agent 每轮指令与关闭清单 |
| [回测方法与评估边界](https://spa3k.github.io/quantpilot/research/methodology.html) | 数据/切分/成本/偏差检查项 |
