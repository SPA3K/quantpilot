# QuantPilot

**开源 A 股量化研究与回测工作台** · *Open-source Quantitative Research & Backtesting for China A-shares*

[项目首页](https://spa3k.github.io/quantpilot/) · [在线 Demo](https://spa3k.github.io/quantpilot/demo.html) · [English](README_EN.md)

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?style=flat&logo=fastapi) ![LightGBM](https://img.shields.io/badge/ML-LightGBM-E91E63?style=flat) ![MCP](https://img.shields.io/badge/MCP-supported-FF6F00?style=flat) ![MIT](https://img.shields.io/badge/License-MIT-green?style=flat)

QuantPilot 是一个面向中国 A 股市场的开源量化研究项目，尝试把**因子研究、策略构建、历史回测与 Agent 自动实验**组织在同一套工作流中。项目既提供可视化 Demo，也包含 Python 研究代码和 MCP 接口。

> **项目边界**：QuantPilot 用于学术探索、工程实践与研究辅助，不荐股、不预测涨停，也不构成投资建议。历史回测不代表未来收益；仓库中的结果是项目自报的阶段性实验记录，尚不等同于第三方审计或实盘业绩。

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

项目使用 Python 3.11+。推荐通过 `uv` 管理环境：

```bash
git clone https://github.com/SPA3K/quantpilot.git
cd quantpilot
uv sync
```

启动方式、数据源配置和各模块入口可能随版本变化，请优先参考仓库中的 `pyproject.toml`、模块 README 与示例配置。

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

## 参与与反馈

欢迎通过 GitHub Issues 讨论问题、研究方法和功能建议。提交实验结果时，建议同时附上配置、数据口径、时间切分、代码版本和复现步骤。

- [报告问题 / 提交建议](https://github.com/SPA3K/quantpilot/issues)
- [查看项目源码](https://github.com/SPA3K/quantpilot)

## License

本项目基于 [MIT License](LICENSE) 开源。