# Autoresearch 证据链（公开导出）

本目录是两个 autoresearch 战役的**逐轮证据导出**，供研究报告与外部审阅者逐条核对。

| 文件 | 战役 | 行数 | 来源 |
|---|---|---|---|
| `xiaomi_01810.csv` | 小米单股首期战役（2026-10-28 → 11-06，round3→57） | 161 | `xiaomi_autoresearch/experiments.log` |
| `tesla_TSLA.csv` | Tesla 单股战役（2026-11-24 → 12-25，round3→234） | 630 | `tesla_autoresearch/experiments.log` |

## 列说明

`campaign` · `ts`（时间戳）· `round`（从行内 `roundN` 提取，提案/NOTE 行才有）· `verdict`
· `val` / `test_conf` / `fwd` / `dir_ret`（该行尾部的指标字段，没有则空）
· `change`（改动与理由全文，**超过 400 字符截断**并标注——完整版在本地 append-only 日志）

`verdict` 取值（行首前缀法，可复算）：

- `KEEP` / `ROLLBACK` / `DISCARD` —— 行首显式裁决
- `NOTE` —— 行首 `NOTE:` 登记轮（无新实验/只读核验/备料）
- `experiment` —— 提案、扫描、基线复现等无显式裁决的行

## 计数与对账（已知差异，主动标注）

按本 CSV 的 `verdict` 列复算：**xiaomi = KEEP 13 · ROLLBACK 15 · NOTE 43 · experiment 90**；
而 [`autoresearch/README.md`](../README.md) 首期战役存档写的是 **KEEP 15 · ROLLBACK 6**。差异已逐行核对：

- **KEEP 15 = 前缀 13 + 2**：`round44 keep(数据滚动刷新…)`（小写、位于行中，非行首前缀）+
  round23 `R1(vol_ratio极端区)阻尼k 0.5->0.3`（无独立裁决行，由次轮日志「round23落地后」证实已采纳）。
- **ROLLBACK 15 = README 的 6 + 8 + 1**：README 只盘点了阻尼/权重族 6 项（evw3、时间衰减权重、
  边际看跌阻尼、colsample、round24/30 的 R2-k）；日志另有 round1–10 的早期模型/超参回滚 8 条
  （max_depth×2、horizon、reg、bagging、rank-pct 特征、MLP、选择性集成）+ colsample 重复记录 1 行。

两套口径都对，范围不同——以本 CSV 为**机器可复算口径**，README 为**人工盘点口径**。

## 再生成

```bash
# 本地（*_autoresearch/ 未入库，仅维护者可跑）
python build_evidence.py   # 读两份 append-only 日志 → 本目录 CSV
```

> 完整日志按项目策略留在本地（`*.log` 与 `*_autoresearch/` 在 .gitignore：体积大、含逐轮过程文件）。
> CSV 是其逐行镜像（仅超长理由截断），需要完整原文可在 Issue 中索取对应轮次。
