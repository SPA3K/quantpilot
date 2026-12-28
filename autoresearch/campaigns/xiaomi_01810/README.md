# 战役存档：小米单股（01810.HK）首期 autoresearch 终版代码

首期战役（2026-10-28 → 11-06，round3→round57）收官时的工作区代码快照，
供复现 [`../../evidence/frozen_xiaomi_20261105.csv`](../../evidence/frozen_xiaomi_20261105.csv)
中的终局指标（val=80.00%(15) / test_conf=54.17%(24) / fwd=-0.785% / dir_ret=+0.096%）。

| 文件 | md5 | 说明 |
|---|---|---|
| `train.py` | `8cc9999cd69fb68b34e17e9220357594` | 终版：LGBM(max_bin=63, 无早停) + DampenedModel 七条阻尼规则（含 round23 R1-k、round22 R3 带宽、round25/26/33 新规则） |
| `evaluate.py` | `309cee252344059db9614dd81bf00134` | 战役版固定评估协议（与仓库 `autoresearch/evaluate.py` 独立演化，含 hk01810 数据源与事件日历） |

> 与框架版的区别：仓库根 `autoresearch/` 是**通用框架**（干净基线 + 协议）；
> 战役实际运行在本地工作区 `*_autoresearch/`（.gitignore 排除，体积与数据策略），
> 本目录是其**收官快照**，仅用于研究复现，不参与框架维护。

## 复现

```bash
cd autoresearch/campaigns/xiaomi_01810
python reproduce_frozen.py    # 注入冻结样例 → 训练 → 打印四项指标并对照预期
```

预期输出与 `../../evidence/frozen_xiaomi_20261105.meta.json` 的 `expected_metrics` 一致。
依赖：仓库根 `uv sync`（lightgbm/numpy 版本需与战役时一致才逐位复现；小版本差异可能带来 ±1 个样本的翻转）。
