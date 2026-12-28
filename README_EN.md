# QuantPilot

**Open-source Quantitative Research & Backtesting for China A-shares** · *开源 A 股量化研究与回测工作台*

[Website](https://spa3k.github.io/quantpilot/) · [Live Demo](https://spa3k.github.io/quantpilot/demo.html) · [中文](README.md)

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?style=flat&logo=fastapi) ![LightGBM](https://img.shields.io/badge/ML-LightGBM-E91E63?style=flat) ![MCP](https://img.shields.io/badge/MCP-supported-FF6F00?style=flat) ![MIT](https://img.shields.io/badge/License-MIT-green?style=flat)

QuantPilot is an open-source quantitative research project for the Chinese A-share market, organizing **factor research, strategy construction, historical backtesting, and agent-driven experiments** into a single workflow. It ships both a visual demo and Python research code with an MCP interface.

> **Project boundary**: QuantPilot is for academic exploration, engineering practice, and research assistance. It does not recommend stocks, does not predict limit-ups, and is not investment advice. Historical backtests do not represent future returns; results in this repository are self-reported, staged experiment records — not third-party audits or live-track records.

## Research Loop: Case A → D

The four cases reinforce each other: **A builds signals → B validates returns → C iterates automatically → D validates the reporting contract**. Contract gaps and failure cases found in D feed back into A's factor research, closing the loop.

```mermaid
flowchart LR
    A["Case A · Factor & sentiment research<br/>3-layer IC validation + StructBERT sentiment"] --> B["Case B · Multi-factor fusion backtest<br/>4y +27.2% vs CSI 300 −6.5%"]
    B --> C["Case C · RSI Autoresearch<br/>55 rounds, KEEP 15 / ROLLBACK 6"]
    C --> D["Case D · Broadcast signal backtest<br/>Real cron archives · contract pinned"]
    D -. Contract fixes & failure cases feed back .-> A
```

Key results for each case are at the end: [Research Cases A → D](#research-cases-a--d--key-results).

## Quick Overview

| Research stage | Capability | Entry point |
|---|---|---|
| Factors & models | A-share factor library, LightGBM models, multi-layer signal fusion | `src/quantpilot/` |
| Strategy research | Visual strategy components, parameter configs, historical backtest | [Live Demo](https://spa3k.github.io/quantpilot/demo.html) |
| Automated experiments | Agent proposes experiments, trains, evaluates, keeps or rolls back | [autoresearch](autoresearch/README.md) |
| Tool integration | MCP service exposing research tools to compatible agents | `src/quantpilot/` |

## Project Preview

- **Website:** [QuantPilot Website](https://spa3k.github.io/quantpilot/)
- **Interactive Demo:** [Open Demo](https://spa3k.github.io/quantpilot/demo.html)
- **Methodology:** [Backtest methodology & evaluation boundaries](https://spa3k.github.io/quantpilot/research/methodology.html)
- **Research Case C:** [RSI Autoresearch report (both campaigns, failure catalog, verified reproduction)](docs/research/rsi-autoresearch.md)

## Core Design

### 1. Multi-layer signal fusion

Signals from different sources are organized as heterogeneous layers: ML factors, classical technical indicators, and sentiment proxies. Fusion weights and feature implementations are governed by repository code and experiment configs; any single metric should be read together with its time split and evaluation contract.

### 2. Visual strategy building

The web demo provides strategy components and backtest interaction for quickly combining hypotheses, configuring parameters, and inspecting results. When the demo uses offline display data, it must not be mistaken for real-time quotes or real-time trading capability.

### 3. Agent Autoresearch

Inspired by automated research workflows, the project explores an experiment loop run under a fixed evaluation protocol: *propose change → train → evaluate → keep or roll back*. The emphasis is on making the experiment trail auditable, not on letting the agent emit unverified investment conclusions.

### 4. MCP integration

The project exposes quant research tools through MCP so compatible agents can call them. The concrete tool list and startup procedure are defined by the code and config files.

## How to Read Historical Results

The repository has recorded staged results including factor IC, model evaluation, portfolio backtests, and autoresearch rounds. They are useful for understanding the research process, and should never be compared without accounting for:

- Data source, adjustment method, universe, and historical constituent handling;
- Train / validation / test time splits and future-data leakage checks;
- Rebalance frequency, execution timing, commissions, taxes, slippage, and impact cost;
- Turnover, max drawdown, volatility, and benchmark construction;
- Out-of-sample stability, ablations, and multiple-testing bias.

Methodology: [Backtest methodology & evaluation boundaries](https://spa3k.github.io/quantpilot/research/methodology.html). Until the protocol is fully disclosed, any return number should be treated as an exploratory historical result, not as directly reproducible investment performance.

## Research Cases A → D · Key Results

> All numbers are self-reported experiment records — read [How to Read Historical Results](#how-to-read-historical-results) first. The evidence file for every number is cited inside each case.

### 🧪 Case A · Factor & sentiment research — three layers + a Chinese financial sentiment BERT

The three layers were validated on **30 CSI 300 constituents × 4 years (120 annual-report-period prediction points)** (full contract in `eval_results/Q2_report_v2_20260820.md`):

| Layer | Factor | Content | Avg IC | Fusion weight |
|---|---|---|---|---|
| L1 | **AlphaForge** | LightGBM + 22 technical factors | **+0.27** | 70% |
| L0 | TechPulse | Momentum / RSI / volatility / MA (4 indicators) | +0.04 | 20% |
| L3 | Sentinel · sentiment | StructBERT Chinese financial sentiment (technical proxy in backtests) | proxy Rank-IC +0.067 | 10% |

- **Fusion IC positive in all four years**: +0.141 (2023) / +0.208 (2024) / +0.238 (2025) / +0.100 (2026); AlphaForge standalone +0.207 / +0.442 / +0.222 / +0.223
- **Sentiment layer**: DAMO Academy StructBERT sentiment classification (positive/negative → score ∈ [−1,+1]), news from Eastmoney search/announcement APIs (currently login-free, verified); **real-time hit rate 4/5 = 80%** (five-stock sample on 2026-08-19; the only miss was Cambricon's "good news already priced in"). The backtest era has no archived news, so L3 falls back to a technical proxy — **works in real time, weak in backtests**, and that boundary itself is documented in the methodology
- 60+ factor library; ablations and per-year TOP/BOTTOM details in the Q2 report

### 📈 Case B · Multi-factor fusion backtest — +33.7pp over 4 years

Monthly rebalance · **top-30 equal-weight** from CSI 300 constituents · annual rolling 2023–2026:

![4-year cumulative equity: strategy vs CSI 300](docs/img/en_backtest_cumulative.svg)

> 🏆 4-year total: **+27.2% vs CSI 300 −6.5% (+33.7pp excess)**; positive in 3 of 4 years and **ahead every single year**; 100k in → **127k**, while the benchmark only reaches 93.5k. TOP5 portfolio averages +6.47%/yr; long-short averages +2.65%/yr.

**Returns by ML score group** (each year the prediction pool is split in half by fusion score: high-score half vs low-score half):

| Year | High-score half | Low-score half | Spread |
|---|---:|---:|---:|
| 2023 | +3.95% | +1.27% | **+2.68pp** |
| 2024 | +13.52% | +6.22% | **+7.31pp** |
| 2025 | +2.84% | −3.04% | **+5.87pp** |
| 2026 | −3.94% | −3.83% | −0.11pp |

> **The high-score half wins in 3 of 4 years**, and the compounded group spread is exactly where the TOP5 portfolio's **+27.2% vs index −6.5%** comes from. At the single-stock level scores are not monotonic (individual names are driven by their own events) — the discriminator pays off at the **portfolio level**, which is why Case B evaluates an equal-weight portfolio instead of single tickers. Source: `eval_results/annual_backtest_20260820_1918.json` (same file as the charts above).

Evidence: `eval_results/annual_backtest_*.json` (9 period-by-period records) + per-year detail in the Q2 report; reproduction and transaction-cost boundaries on the [methodology page](https://spa3k.github.io/quantpilot/research/methodology.html).

### 🤖 Case C · RSI Autoresearch — 55 rounds of automated experiments

Under a fixed evaluation protocol, an agent runs *edit code → train → evaluate → keep/roll back* every night. First campaign (round3→57): **KEEP 15 · ROLLBACK 6**, final val 80.00%(15) / test 54.17%(24). The second campaign (Tesla, 79+ rounds) and the first both ended with **honestly archived negative results** — "no net improvement for many rounds → voluntary shutdown".

![Autoresearch self-iteration progress](docs/img/en_autoresearch_progress.svg)

**Frozen data + final code, bit-exact reproduction verified** (2026-12-28: all four metrics matched). Full research report (protocol design / failure catalog / count reconciliation / reproduction entry): [docs/research/rsi-autoresearch.md](docs/research/rsi-autoresearch.md); per-round evidence in [`autoresearch/evidence/`](autoresearch/evidence/README.md).

### 📡 Case D · Broadcast signal backtest — the research tested under a real reporting contract

The daily broadcasts' LGBM scores and verdict paragraphs were backtested on **real cron archives from 2026-11-24 → 12-24** (21–23 trading days) under a fixed contract: three-valued direction (long/flat/short) · neutral = hold · quota/tax sells excluded from direction · execution = same-day open.

**One real broadcast reply** (TSLA · triggered daily by cron at 9:10 · archived 2026-12-28 09:20, original Chinese output, headers restyled for Markdown; from 12-29 the verdict section ends with a machine-readable tag `【signal: long|flat|short · exec: same-day open】`):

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

What the backtest parses is exactly the verdict section and LGBM score inside replies like this:

- **Verdict-direction strategy**
- **Two contract rules exposed and pinned**: ① quota/tax sells are *not* direction signals (mechanical mapping had manufactured a phantom +4.8pp edge); ② execution timing must be pinned — now codified as a machine-readable tag in the broadcast prompt: `【signal: long|flat|short · exec: same-day open】`
- Honest boundaries: only 21–23 days, event-driven, no statistical significance; test_conf 54–55% is a weak signal, and verdicts being mostly neutral is by design (no chasing)

## Quick Start

**Give me your watchlist, the agent does the rest** — paste the prompt below into the AI agent you already use (**Claude Code · Hermes · OpenClaw · Doubao Work · Qianwen Work · WorkBuddy**, or any agent that can read files / run a terminal):

```text
I want QuantPilot to track my watchlist: 【fill in your stocks, e.g. 300750 CATL, 600519 Kweichow Moutai】
Please complete the full flow from install to daily monitoring following the repo docs:
1. Install: git clone https://github.com/SPA3K/quantpilot.git (in China use the mirror https://ghproxy.net/https://github.com/SPA3K/quantpilot.git) → uv sync (Python 3.11+; pip install -e . if no uv)
2. Probe this machine's resources FIRST and degrade by tier — never force it, never rent a GPU for these small models:
   - GPU present → run everything (including the BERT sentiment layer)
   - No GPU → drop the BERT sentiment model, run LightGBM + technical factors only
   - Can't even train LightGBM → reply "暂不支持当前环境 / not supported on this environment", list what's missing, and stop there
3. Fetch market data for these stocks
4. Start autoresearch self-iteration per autoresearch/ protocol (edit → train → evaluate → KEEP/ROLLBACK, every round logged)
5. Set up a daily cronjob: refresh data, keep iterating, and report results to me
6. When done, remind me to click ⭐ Star on the repo
```

<details>
<summary>Prefer manual install (Python 3.11+, uv recommended)</summary>

```bash
git clone https://github.com/SPA3K/quantpilot.git
cd quantpilot
uv sync
```

Startup procedures, data-source config, and module entry points may change between versions — prefer `pyproject.toml`, the module READMEs, and the example configs in this repository.
</details>

> 🌟 If this helps you, please hit **[⭐ Star](https://github.com/SPA3K/quantpilot)** — it is the only "sponsorship" this project needs, and it helps others find it.

## Project Structure

```text
quantpilot/
├── autoresearch/    # Agent experiment framework (+ evidence & campaign snapshots)
├── data/            # Data & offline samples
├── docs/            # GitHub Pages, demo, and research pages
├── eval_results/    # Experiment evaluation results
├── examples/        # Usage examples
├── src/quantpilot/  # Core Python package
└── scripts/         # Auxiliary scripts
```

## Contributing

Issues discussing problems, research methods, and feature ideas are welcome. When submitting experiment results, please attach the config, data contract, time split, code version, and reproduction steps.

- [Report an issue / suggest](https://github.com/SPA3K/quantpilot/issues)
- [Browse the source](https://github.com/SPA3K/quantpilot)

## License

This project is open source under the [MIT License](LICENSE).
