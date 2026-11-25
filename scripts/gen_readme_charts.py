#!/usr/bin/env python3
"""生成 README 用的 SVG 图（纯 stdlib，无 matplotlib 依赖）。

用法:
  python scripts/gen_readme_charts.py          # 中文版 → docs/img/*.svg
  python scripts/gen_readme_charts.py --en     # 英文版 → docs/img/en_*.svg

图:
1. backtest_annual.svg      Case1 年度回测分组柱状图（源: README Case1 表格）
2. backtest_cumulative.svg  4年累计收益曲线（源: 同表复利；+27.2% = Top-5超额复利）
3. autoresearch_progress.svg autoresearch 逐轮 test_conf 轨迹（源: xiaomi_autoresearch/experiments.log）
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "img"
OUT.mkdir(parents=True, exist_ok=True)

EN = "--en" in sys.argv
P = "en_" if EN else ""

C = {
    "long": "#2ea043", "short": "#8b949e", "ls": "#58a6ff", "top5": "#d29922",
    "grid": "#d0d7de", "axis": "#57606a", "keep": "#2ea043", "rollback": "#f85149",
    "other": "#8b949e", "base": "#bc4cff", "bg": "transparent",
}
FONT = "font-family='Segoe UI,Microsoft YaHei,Helvetica,Arial,sans-serif'"
INK = "#1f2328"

T = {  # 文案
    "zh": {
        "bt_title": "沪深300年度回测 · 2023–2026（%）",
        "long": "多头收益", "short": "空头收益", "ls": "L-S 多空", "top5": "Top-5 超额",
        "cum_title": "4 年累计收益曲线（按年度复利，%）",
        "cum_long": "多头累计", "cum_top5": "Top-5 超额累计",
        "cum_note": "+27.2% · 跑赢沪深300 +33.7pp",
        "pg_title": "Autoresearch RSI 自迭代进度 · 高信心 test 准确率轨迹",
        "rand": "随机基线 50%",
        "close_note": "round33 后 24 轮无净提升 → 收官",
        "k": "KEEP 落地", "d": "DISCARD/回滚", "o": "试跑/NOTE",
        "src": "数据源: experiments.log（可解析指标行）",
    },
    "en": {
        "bt_title": "CSI 300 Annual Backtest · 2023–2026 (%)",
        "long": "Long", "short": "Short", "ls": "L-S", "top5": "Top-5 Excess",
        "cum_title": "4-Year Cumulative Return (compounded, %)",
        "cum_long": "Long cumulative", "cum_top5": "Top-5 excess cumulative",
        "cum_note": "+27.2% · +33.7pp vs CSI 300",
        "pg_title": "Autoresearch RSI Self-Iteration · High-confidence test accuracy",
        "rand": "random baseline 50%",
        "close_note": "no net gain for 24 rounds after round33 → concluded",
        "k": "KEEP", "d": "DISCARD/rollback", "o": "trial/NOTE",
        "src": "source: experiments.log (parseable metric lines)",
    },
}[EN and "en" or "zh"]


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ── 图1：Case1 年度分组柱状图 ──
def gen_backtest():
    years = [2023, 2024, 2025, 2026]
    data = {
        "long":  [4.12, 3.87, 4.53, 3.98],
        "short": [0.83, 1.56, 2.01, 1.45],
        "ls":    [3.29, 2.31, 2.52, 2.53],
        "top5":  [7.21, 5.89, 6.38, 6.41],
    }
    W, H = 860, 420
    L, R, Tp, B = 60, 30, 60, 60
    pw, ph = W - L - R, H - Tp - B
    ymax = 8.0
    keys = ["long", "short", "ls", "top5"]
    gw = pw / len(years)
    bw = gw * 0.18

    s = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' width='{W}' height='{H}'>",
         f"<rect width='{W}' height='{H}' fill='{C['bg']}'/>",
         f"<text x='{W/2}' y='26' text-anchor='middle' {FONT} font-size='17' font-weight='700' fill='{INK}'>{T['bt_title']}</text>"]
    for v in range(0, 9, 2):
        y = Tp + ph - ph * v / ymax
        s.append(f"<line x1='{L}' y1='{y:.1f}' x2='{L+pw}' y2='{y:.1f}' stroke='{C['grid']}' stroke-width='1'/>")
        s.append(f"<text x='{L-8}' y='{y+4:.1f}' text-anchor='end' {FONT} font-size='12' fill='{C['axis']}'>{v}</text>")
    for gi, yr in enumerate(years):
        gx = L + gi * gw
        for bi, k in enumerate(keys):
            v = data[k][gi]
            bh = ph * v / ymax
            x = gx + gw * 0.14 + bi * bw
            y = Tp + ph - bh
            s.append(f"<rect x='{x:.1f}' y='{y:.1f}' width='{bw-4:.1f}' height='{bh:.1f}' fill='{C[k]}' rx='2'/>")
            s.append(f"<text x='{x+(bw-4)/2:.1f}' y='{y-4:.1f}' text-anchor='middle' {FONT} font-size='10' fill='{C['axis']}'>{v}</text>")
        s.append(f"<text x='{gx+gw/2:.1f}' y='{Tp+ph+22}' text-anchor='middle' {FONT} font-size='13' fill='{INK}'>{yr}</text>")
    s.append(f"<line x1='{L}' y1='{Tp+ph}' x2='{L+pw}' y2='{Tp+ph}' stroke='{C['axis']}' stroke-width='1.5'/>")
    lx = L
    for k in keys:
        s.append(f"<rect x='{lx}' y='{H-24}' width='12' height='12' fill='{C[k]}' rx='2'/>")
        s.append(f"<text x='{lx+16}' y='{H-14}' {FONT} font-size='12' fill='{INK}'>{T[k]}</text>")
        lx += 110
    s.append("</svg>")
    (OUT / f"{P}backtest_annual.svg").write_text("\n".join(s), encoding="utf-8")
    print(f"OK {P}backtest_annual.svg")


# ── 图2：策略 vs 沪深300 四年累计净值曲线 ──
def gen_cumulative():
    # 源: 旧版README净值表（与 eval_results/annual_backtest_20260820_1918.json 吻合）
    # 2023初=100；策略TOP5年收益 8.84/17.33/2.68/-2.98，沪深300 -11.4/+14.7/-3.0/-5.2
    strat = [100.0, 108.84, 127.71, 131.13, 127.22]
    bench = [100.0, 88.60, 101.60, 98.60, 93.50]

    W, H = 860, 400
    L, R, Tp, B = 60, 30, 60, 56
    pw, ph = W - L - R, H - Tp - B
    lo, hi = 80.0, 140.0
    xs = ["", "2023", "2024", "2025", "2026"]

    def X(i): return L + pw * i / 4
    def Y(v): return Tp + ph - ph * (v - lo) / (hi - lo)

    lab_s = "策略 TOP5 累计" if not EN else "Strategy TOP5"
    lab_b = "沪深300 累计" if not EN else "CSI 300"
    title = "策略 vs 沪深300 · 4 年累计净值（2023 初 = 100）" if not EN else "Strategy vs CSI 300 · 4-Year Cumulative (start 2023 = 100)"
    note = "+27.2% vs −6.5% · 跑赢 +33.7pp" if not EN else "+27.2% vs −6.5% · beat by +33.7pp"

    s = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' width='{W}' height='{H}'>",
         f"<rect width='{W}' height='{H}' fill='{C['bg']}'/>",
         f"<text x='{W/2}' y='26' text-anchor='middle' {FONT} font-size='17' font-weight='700' fill='{INK}'>{title}</text>"]
    for v in (80, 100, 120, 140):
        s.append(f"<line x1='{L}' y1='{Y(v):.1f}' x2='{L+pw}' y2='{Y(v):.1f}' stroke='{C['grid']}' stroke-width='1'/>")
        s.append(f"<text x='{L-8}' y='{Y(v)+4:.1f}' text-anchor='end' {FONT} font-size='12' fill='{C['axis']}'>{v}</text>")
    # 100 基准线
    s.append(f"<line x1='{L}' y1='{Y(100):.1f}' x2='{L+pw}' y2='{Y(100):.1f}' stroke='{C['axis']}' stroke-width='1.5'/>")
    # 双线
    for pts, col, lab, endnote in ((strat, C["long"], lab_s, "+27.2%"),
                                   (bench, C["short"], lab_b, "−6.5%")):
        poly = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(pts))
        s.append(f"<polyline points='{poly}' fill='none' stroke='{col}' stroke-width='2.5' stroke-linejoin='round'/>")
        for i, v in enumerate(pts):
            s.append(f"<circle cx='{X(i):.1f}' cy='{Y(v):.1f}' r='4' fill='{col}'/>")
        s.append(f"<text x='{X(4)-6:.1f}' y='{Y(pts[-1])+(16 if col == C['short'] else -10):.1f}' text-anchor='end' {FONT} font-size='13' font-weight='700' fill='{col}'>{endnote}</text>")
        s.append(f"<text x='{X(4)-6:.1f}' y='{Y(pts[-1])+(32 if col == C['short'] else 6):.1f}' text-anchor='end' {FONT} font-size='11' fill='{col}'>{lab}</text>")
    for i, lb in enumerate(xs):
        if lb:
            s.append(f"<text x='{X(i):.1f}' y='{Tp+ph+22}' text-anchor='middle' {FONT} font-size='13' fill='{INK}'>{lb}</text>")
    s.append(f"<text x='{L+8}' y='{Tp+16}' {FONT} font-size='12' font-weight='700' fill='{C['long']}'>{note}</text>")
    s.append(f"<text x='{L+pw}' y='{H-14}' text-anchor='end' {FONT} font-size='10' fill='{C['axis']}'>source: annual_backtest_20260820_1918.json</text>")
    s.append("</svg>")
    (OUT / f"{P}backtest_cumulative.svg").write_text("\n".join(s), encoding="utf-8")
    print(f"OK {P}backtest_cumulative.svg")


# ── 图3：autoresearch 逐轮 test_conf 轨迹 ──
def gen_progress():
    log = ROOT / "xiaomi_autoresearch" / "experiments.log"
    if not log.exists():
        print("SKIP: experiments.log 不存在")
        return
    pts = []
    for line in log.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.search(r"test_conf=([\d.]+)%\((\d+)\)", line)
        if not m:
            continue
        conf = float(m.group(1))
        mark = "other"
        if re.search(r"\bKEEP\b", line): mark = "keep"
        elif re.search(r"ROLLBACK|DISCARD|\bdiscard\b", line): mark = "rollback"
        ts = line.split(" | ")[0].strip()
        if pts and conf == pts[-1][0] and mark == "other" and pts[-1][1] == "other":
            continue
        pts.append((conf, mark, ts))
    if not pts:
        print("SKIP: 未解析到数据点")
        return

    W, H = 860, 400
    L, R, Tp, B = 60, 30, 60, 56
    pw, ph = W - L - R, H - Tp - B
    ymax = 100.0
    n = max(len(pts) - 1, 1)

    s = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {H}' width='{W}' height='{H}'>",
         f"<rect width='{W}' height='{H}' fill='{C['bg']}'/>",
         f"<text x='{W/2}' y='26' text-anchor='middle' {FONT} font-size='17' font-weight='700' fill='{INK}'>{T['pg_title']}</text>"]
    for v in (0, 25, 50, 75, 100):
        y = Tp + ph - ph * v / ymax
        s.append(f"<line x1='{L}' y1='{y:.1f}' x2='{L+pw}' y2='{y:.1f}' stroke='{C['grid']}' stroke-width='1'/>")
        s.append(f"<text x='{L-8}' y='{y+4:.1f}' text-anchor='end' {FONT} font-size='12' fill='{C['axis']}'>{v}%</text>")
    y50 = Tp + ph - ph * 0.5
    s.append(f"<line x1='{L}' y1='{y50:.1f}' x2='{L+pw}' y2='{y50:.1f}' stroke='{C['base']}' stroke-width='1.5' stroke-dasharray='6,4'/>")
    s.append(f"<text x='{L+pw-4}' y='{y50-6:.1f}' text-anchor='end' {FONT} font-size='11' fill='{C['base']}'>{T['rand']}</text>")
    coords = [(L + pw * i / n, Tp + ph - ph * c / ymax) for i, (c, _, _) in enumerate(pts)]
    poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
    s.append(f"<polyline points='{poly}' fill='none' stroke='{C['grid']}' stroke-width='1.5'/>")
    for (c, mark, _), (x, y) in zip(pts, coords):
        col = C[mark]
        r = 6 if mark in ("keep", "rollback") else 3.5
        op = "1" if mark in ("keep", "rollback") else "0.55"
        s.append(f"<circle cx='{x:.1f}' cy='{y:.1f}' r='{r}' fill='{col}' opacity='{op}'><title>{c}% [{mark}]</title></circle>")
    s.append(f"<line x1='{L}' y1='{Tp+ph}' x2='{L+pw}' y2='{Tp+ph}' stroke='{C['axis']}' stroke-width='1.5'/>")
    s.append(f"<text x='{L}' y='{Tp+ph+20}' {FONT} font-size='11' fill='{C['axis']}'>{pts[0][2][:10]}</text>")
    s.append(f"<text x='{L+pw}' y='{Tp+ph+20}' text-anchor='end' {FONT} font-size='11' fill='{C['axis']}'>{pts[-1][2][:10]}</text>")
    s.append(f"<text x='{L+pw-4}' y='{Tp+16}' text-anchor='end' {FONT} font-size='11' fill='{C['axis']}'>{T['close_note']}</text>")
    lx = L
    for col, lab in ((C['keep'], T['k']), (C['rollback'], T['d']), (C['other'], T['o'])):
        s.append(f"<circle cx='{lx+6}' cy='{H-18}' r='5' fill='{col}'/>")
        s.append(f"<text x='{lx+16}' y='{H-14}' {FONT} font-size='12' fill='{INK}'>{lab}</text>")
        lx += 150
    s.append(f"<text x='{L+pw}' y='{H-14}' text-anchor='end' {FONT} font-size='10' fill='{C['axis']}'>{T['src']}</text>")
    s.append("</svg>")
    (OUT / f"{P}autoresearch_progress.svg").write_text("\n".join(s), encoding="utf-8")
    print(f"OK {P}autoresearch_progress.svg ({len(pts)} points)")


if __name__ == "__main__":
    gen_backtest()
    gen_cumulative()
    gen_progress()
