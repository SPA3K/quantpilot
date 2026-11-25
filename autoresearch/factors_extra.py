#!/usr/bin/env python3
"""因子扩展插件模板（autoresearch 协议 v2）——复制本文件即可开启因子挖掘。

契约（evaluate.build_rows 每根 bar 调用一次）：
    def add_factors(c, v, d, i, dates, closes, vols) -> dict

参数（全部只读）：
    c / v    截至当前 bar 的收盘价 / 成交量列表
    d        当前 bar 日期 'YYYY-MM-DD'
    i        当前 bar 在全序列中的下标
    dates / closes / vols   全序列（任何窗口必须只取 <= i，禁止未来函数）

返回 {特征名: 数值}；所有行必须返回**同一批键**，缺数据给中性值 0。
特征名不能以 '_' 开头、不能叫 'label'（会被静默丢弃）。

⚠️ 协议：
1. 一次只加一组语义因子；重建缓存后先 val-only 10 种子筛选，≥ +1pp 才进 test 确认。
2. keep 铁律不变（conf_acc 升且 dir_ret 不降）；过门候选必须做**消融三臂**：
   base / base+新组 / 仅新组 —— 增益不能用"与旧因子重复信息"解释。
3. discard → 组名+理由写进 program.md 关闭清单，禁止换皮重试。

用法：取消下方注释、实现自己的因子组，保存后首次运行会自动重建缓存。
"""

# def add_factors(c, v, d, i, dates, closes, vols):
#     if len(c) < 60:
#         return {"my_factor": 0.0}
#     # 示例：ATR14 归一化（真实现需 high/low，这里仅示意窗口纪律 <= i）
#     return {"my_factor": 0.0}
