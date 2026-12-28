# QuantPilot

**开源 A 股量化研究与回测工作台** · *Open-source Quantitative Research & Backtesting for China A-shares*

[项目首页](https://spa3k.github.io/quantpilot/) · [在线 Demo](https://spa3k.github.io/quantpilot/demo.html) · [English](README_EN.md)

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?style=flat&logo=fastapi) ![LightGBM](https://img.shields.io/badge/ML-LightGBM-E91E63?style=flat) ![MCP](https://img.shields.io/badge/MCP-supported-FF6F00?style=flat) ![MIT](https://img.shields.io/badge/License-MIT-green?style=flat)

QuantPilot 是一个面向中国 A 股市场的开源量化研究项目，尝试把**因子研究、策略构建、历史回测与 Agent 自动实验**组织在同一套工作流中。项目既提供可视化 Demo，也包含 Python 研究代码和 MCP 接口。

> **项目边界**：QuantPilot 用于学术探索、工程实践与研究辅助，不荐股、不预测涨停，也不构成投资建议。历史回测不代表未来收益；仓库中的结果是项目自报的阶段性实验记录，尚不等同于第三方审计或实盘业绩。

## 研究闭环：Case A → D

四个案例相辅相成：**A 造信号 → B 验收益 → C 自动迭代 → D 验口径**，D 暴露的口径问题与失败案例再反哺 A 的因子研究，构成闭环。

```mermaid
flowchart LR
    A["Case A · 因子与舆情研究<br/>三层因子 IC 验证 + StructBERT 舆情"] --> B["Case B · 多因子融合回测<br/>4年 +27.2% vs 沪深300 −6.5%"]
    B --> C["Case C · RSI Autoresearch<br/>55轮实验 KEEP 15 / ROLLBACK 6"]
    C --> D["Case D · 播报信号回测<br/>真实 cron 归档 · 口径契约固化"]
    D -. 口径修正与失败案例反哺 .-> A
```

各案例的重要数据成果见文末 [研究案例 A→D](#研究案例-ad--重要数据成果)。

## 快速了解

| 研究环节 | 项目能力 | 入口 |
|---|---|---|
| 因子与模型 | A 股因子库、LightGBM 模型与多层信号融合 | `src/quantpilot/` |
| 策略研究 | 可视化策略组件、参数配置与历史回测 | [在线 Demo](https://spa3k.github.io/quantpilot/demo.html) |
| 自动实验 | Agent 提出实验、训练评估，并按规则保留或回滚 | [autoresearch](autoresearch/README.md) |
| 工具集成 | MCP 服务，将研究能力暴露给兼容的 Agent | `src/quantpilot/` |

## 项目预览

- **项目首页：** [QuantPilot Website](https://spa3k.github.io/quantpilot/)
- **交互式 Demo：** [打开 Demo](https://spa3k.github.io/quantpilot/demo.html)
- **研究方法：** [回测方法与评估边界](https://spa3k.github.io/quantpilot/research/methodology.html)
- **研究案例 C：** [RSI Autoresearch 两个完整战役（含失败案例集与实测复现）](docs/research/rsi-autoresearch.md)

## 核心设计

### 1. 多层信号融合

项目将不同来源的信号组织为异构层级，包括机器学习因子、经典技术指标和情绪代理信号。融合权重和特征实现以仓库代码与实验配置为准；具体指标应结合对应实验的时间切分与评估口径阅读。

### 2. 可视化策略构建

网页 Demo 提供策略组件与回测交互，用于快速组合研究假设、配置参数并查看结果。Demo 使用离线展示数据时，不应将其误认为实时行情或实时交易能力。

### 3. Agent Autoresearch

受自动化研究工作流启发，项目探索在固定评估协议下运行“提出修改 → 训练 → 评估 → 保留或回滚”的实验循环。重点是让实验过程可追踪，而不是让 Agent 自行给出未经验证的投资结论。

### 4. MCP 接入

项目提供 MCP 相关能力，便于兼容的 Agent 调用量化研究工具。具体工具列表与启动方式请以代码和配置文件为准。

## 历史实验结果如何阅读

仓库曾记录包括因子 IC、模型评估、历史组合回测和 Autoresearch 轮次在内的阶段性结果。它们适合用于理解研究过程，不应脱离以下条件单独比较：

- 数据源、复权方式、证券池及历史成分股处理；
- 训练 / 验证 / 测试时间切分与未来数据泄漏检查；
- 调仓频率、成交时点、佣金、税费、滑点和冲击成本；
- 换手率、最大回撤、波动率及基准计算口径；
- 样本外稳定性、消融实验与多重试验选择偏差。

方法说明见 [回测方法与评估边界](https://spa3k.github.io/quantpilot/research/methodology.html)。在实验协议未完整披露前，任何收益数字都应视为探索性历史结果，而非可直接复现的投资业绩。

## 快速开始

**给我你的自选股，剩下的交给 Agent**——把下面这段发给你在用的 AI Agent（**Claude Code · Hermes · OpenClaw · 豆包工作 · 千问工作 · WorkBuddy** 及任何能读文件、跑终端的 Agent）：

```text
我要用 QuantPilot 跟踪我的自选股：【填你的股票，如 300750 宁德时代、600519 贵州茅台】
请按仓库文档完成从安装到每日值守的全流程：
1. 安装：git clone https://github.com/SPA3K/quantpilot.git（国内用 https://ghproxy.net/https://github.com/SPA3K/quantpilot.git 镜像）→ uv sync（Python 3.11+，无 uv 用 pip install -e .）
2. 先探测本机资源再按档降级，不要硬撑、不要为小模型单独租 GPU：
   - 有 GPU → 全量跑（含 BERT 舆情层）
   - 无 GPU → 砍掉 BERT 舆情模型，只跑 LightGBM + 技术面因子
   - 连 LightGBM 训练都跑不动 → 直接回复「暂不支持当前环境」并说明缺什么，停在那里
3. 为这些股票拉取行情数据
4. 按 autoresearch/ 协议启动自迭代训练（改→训→评→KEEP/ROLLBACK，逐轮留档）
5. 挂一个每日 cronjob：定时刷新数据、继续迭代，把结果播报给我
6. 完成后提醒我给仓库点一个 ⭐ Star
```

<details>
<summary>不用 Agent，手动安装（Python 3.11+，推荐 uv）</summary>

```bash
git clone https://github.com/SPA3K/quantpilot.git
cd quantpilot
uv sync
```

启动方式、数据源配置和各模块入口可能随版本变化，请优先参考 `pyproject.toml`、模块 README 与示例配置。
</details>

> 🌟 觉得有用请点 **[⭐ Star](https://github.com/SPA3K/quantpilot)**——Star 是这个项目唯一需要的"赞助"，也能让更多人发现它。

## 项目结构

```text
quantpilot/
├── autoresearch/    # Agent 自动实验框架
├── data/            # 数据与离线样例
├── docs/            # GitHub Pages、Demo 与研究页面
├── eval_results/    # 实验评估结果
├── examples/        # 使用示例
├── src/quantpilot/  # 核心 Python 包
└── scripts/         # 辅助脚本
```

## 研究案例 A→D · 重要数据成果

> 全部为项目自报的实验记录，读数前请先看 [历史实验结果如何阅读](#历史实验结果如何阅读)；每个数字的证据文件都标在各案例内。

### 🧪 Case A · 因子与舆情研究 — 三层因子 + 中文金融舆情 BERT

三层因子在 **30 只沪深 300 × 4 年（120 个年报期预测点）** 上验证（完整口径见 `eval_results/Q2_report_v2_20260820.md`）：

| 层 | 因子 | 内容 | 平均 IC | 融合权重 |
|---|---|---|---|---|
| L1 | **AlphaForge** | LightGBM + 22 技术因子 | **+0.27** | 70% |
| L0 | TechPulse | 动量 / RSI / 波动 / 均线 4 指标 | +0.04 | 20% |
| L3 | Sentinel · 舆情面 | StructBERT 中文金融情感（回测期用技术面代理） | 代理 Rank-IC +0.067 | 10% |

- **分年融合 IC 四年全正**：+0.141（2023）/ +0.208（2024）/ +0.238（2025）/ +0.100（2026）；AlphaForge 单层 +0.207 / +0.442 / +0.222 / +0.223
- **舆情面**：达摩院 StructBERT 情感分类（正面/负面 → score ∈ [−1,+1]），新闻源为东方财富搜索/公告 API（当前实测免登录）；**实时判定 4/5 = 80%**（2026-08-19 五只样本，唯一失误是寒武纪「利好出尽」）。历史回测期没有新闻存档，L3 只能用技术面代理——**实测实时有效、回测偏弱**，这条边界本身已写入方法论
- 60+ 因子库；消融与分年 TOP/BOTTOM 明细见 Q2 报告

### 📈 Case B · 多因子融合回测 — 4 年超额 +33.7pp

月度调仓 · 沪深 300 成分内选 **top-30 等权** · 年度滚动 2023–2026：

![4 年累计净值：策略 vs 沪深300](docs/img/backtest_cumulative.svg)

> 🏆 4 年合计 **+27.2% vs 沪深300 −6.5%（超额 +33.7pp）**；4 年里 3 年为正且**逐年跑赢**；10 万 → **12.7 万**，基准只有 9.35 万。TOP5 组合年均 +6.47%，多空组合年均 +2.65%。

**ML 评分分组收益**（每年按融合评分把预测池对半分：高分半 vs 低分半）：

| 年份 | 高分半组均收 | 低分半组均收 | 分差 |
|---|---:|---:|---:|
| 2023 | +3.95% | +1.27% | **+2.68pp** |
| 2024 | +13.52% | +6.22% | **+7.31pp** |
| 2025 | +2.84% | −3.04% | **+5.87pp** |
| 2026 | −3.94% | −3.83% | −0.11pp |

> **4 年里 3 年高分组跑赢**，组间价差逐年复利正是 TOP5 组合 **+27.2% vs 指数 −6.5%** 的来源。单只个股上评分不保证单调（个股受自身事件驱动），ML 的区分度在**组合层面**兑现——这也是 Case B 用等权组合评估、而不是单票评估的原因。数据：`eval_results/annual_backtest_20260820_1918.json`（与上方图表同源）。

证据：`eval_results/annual_backtest_*.json`（9 份逐期记录）+ Q2 报告分年明细；复现方式与交易成本边界见 [方法论页](https://spa3k.github.io/quantpilot/research/methodology.html)。

### 🤖 Case C · RSI Autoresearch — 55 轮自动实验

固定评估协议下 agent 每晚「改代码 → 训练 → 评估 → KEEP/ROLLBACK」。首期战役 round3→57：**KEEP 15 · ROLLBACK 6**，终局 val 80.00%(15) / test 54.17%(24)；第二个战役（Tesla，79+ 轮）与首个战役都以「连续无净提升 → 主动收官」的**负结果诚实入档**。

![Autoresearch 自迭代进度](docs/img/autoresearch_progress.svg)

**冻结数据 + 终版代码实测逐位复现**（2026-12-28：四项指标全中）。完整研究报告（协议设计 / 失败案例集 / 计数对账 / 复现入口）：[docs/research/rsi-autoresearch.md](docs/research/rsi-autoresearch.md)，逐轮证据在 [`autoresearch/evidence/`](autoresearch/evidence/README.md)。

### 📡 Case D · 播报信号回测 — 把研究放进真实口径里考

用 **2026-11-24 → 12-24 真实 cron 归档**（21–23 个交易日）回测每日播报的 LGBM 分数与判断段，口径固定为：方向三值（多/中/空）· 中性=持有 · 配额/税务卖出不计入方向 · 执行=播报当日开盘。

**一条真实播报回复**（TSLA · cron 每日 9:10 触发 · 2026-12-28 09:20 归档原文，标题样式适配 Markdown；12-29 起判断段末尾附机器可读标签 `【信号:多|中|空 · 执行:当日开盘】`）：

> **1. 🔍 判断**
> 判断：393 站上 MA5 但无催化，碎股小额买不追高，回踩 380 或 Q4 交付再加码。
>
> **2. 📊 今日依据**
> - 现价 393.52（12-24 收 -1.44%），MA5=392.9。
> - 🤖 LGBM 0.566 看涨、test_conf 54.8% 弱；🌡 舆情 +0.65 偏正 8 条。
> - 12-07 合并终止跌 10.4%；12-04 FSD 入华 6.4 万买断。
>
> **3. 🛒 建仓节奏**
> 碎股小额分批（每年1股=每月约1/12股）：52周分位 50% + 弱看涨 + 舆情偏正交叉后，本周下一笔小额(约1/12股)，跌破 380 观望。
>
> **4. 🔮 中长期预测**
> 结论：估值偏贵、三情景中性，碎股按计划慢买。
> - 基准：Q4 交付企稳、FSD 订阅落地，390-450 震荡，概率偏大。
> - 乐观：订阅与 Robotaxi 超预期，上探 490-540 破前高，概率偏小。
> - 悲观：交付续滑、溢价回吐，回踩 297-350，概率中等。
> 10年视角：393 处 52周中位，市值 1.55 万亿美元、PE 432 / PS 15.0（stockanalysis.com），历史高位，每年1股定投宜慢不宜快。
>
> **5. 🔮 内幕增量**
> 无新内幕（末条 12-08：合并终止已兑现、按独立基本面定价；FSD 入华待订阅定价）。

回测对象就是这类回复里的判断段与 LGBM 分数：

- **判断段方向策略**
- **暴露并固化两条口径**：① 配额/税务卖出 ≠ 方向信号（机械映射曾制造 +4.8pp 虚假超额）；② 执行时点必须写死——已固化进播报 prompt 的机器可读信号契约 `【信号:多|中|空 · 执行:当日开盘】`
- 诚实边界：样本仅 21–23 天、事件驱动、无统计显著性；test_conf 54–55% 属弱信号，判断段以中性为主是设计使然（不追涨杀跌）

## 参与与反馈

欢迎通过 GitHub Issues 讨论问题、研究方法和功能建议。提交实验结果时，建议同时附上配置、数据口径、时间切分、代码版本和复现步骤。

- [报告问题 / 提交建议](https://github.com/SPA3K/quantpilot/issues)
- [查看项目源码](https://github.com/SPA3K/quantpilot)

## License

本项目基于 [MIT License](LICENSE) 开源。