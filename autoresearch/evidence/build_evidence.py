#!/usr/bin/env python3
"""从本地 append-only 战役日志导出公开证据 CSV。

用法（仅维护者，*_autoresearch/ 不入库）：
    python autoresearch/evidence/build_evidence.py

产出：
    xiaomi_01810.csv / tesla_TSLA.csv   逐轮证据（change 超 400 字符截断）
计数口径与 README 盘点的对账说明见本目录 README.md。
"""
import csv, io, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SOURCES = [
    ("xiaomi-01810", REPO / "xiaomi_autoresearch" / "experiments.log", "xiaomi_01810.csv"),
    ("tesla-TSLA", REPO / "tesla_autoresearch" / "experiments.log", "tesla_TSLA.csv"),
]
METRIC_RE = re.compile(r"^(val|test_conf|fwd|dir_ret)=")
VERDICT_RE = re.compile(r"^\s*(KEEP\s*[:：]?|ROLLBACK|DISCARD)\b", re.I)
ROUND_RE = re.compile(r"\bround(\d+)\b", re.I)
MAXC = 400
COLS = ["campaign", "ts", "round", "verdict", "val", "test_conf", "fwd", "dir_ret", "change"]


def parse(path, campaign):
    rows = []
    for line in io.open(path, encoding="utf-8", errors="replace"):
        line = line.rstrip("\r\n")
        if not line.strip():
            continue
        fields = line.split(" | ")
        ts = fields[0]
        n = 0
        for f in reversed(fields):
            if METRIC_RE.match(f.strip()):
                n += 1
            else:
                break
        metrics = dict((f.split("=", 1)[0], f.split("=", 1)[1]) for f in fields[len(fields) - n:])
        mid = " | ".join(fields[1:len(fields) - n]) if n else " | ".join(fields[1:])
        vm = VERDICT_RE.match(mid)
        if vm:
            verdict = vm.group(1).strip().rstrip("：:").upper()
        elif mid.upper().startswith("NOTE"):
            verdict = "NOTE"
        else:
            verdict = "experiment"
        rm = ROUND_RE.search(mid)
        change = mid if len(mid) <= MAXC else mid[:MAXC] + " …[截断,完整见本地 append-only 日志]"
        rows.append({
            "campaign": campaign, "ts": ts, "round": rm.group(1) if rm else "",
            "verdict": verdict, "val": metrics.get("val", ""),
            "test_conf": metrics.get("test_conf", ""), "fwd": metrics.get("fwd", ""),
            "dir_ret": metrics.get("dir_ret", ""), "change": change,
        })
    return rows


def main():
    for campaign, src, out_name in SOURCES:
        if not src.exists():
            print(f"skip（日志不存在）: {src}")
            continue
        rows = parse(src, campaign)
        out = HERE / out_name
        with io.open(out, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS, quoting=csv.QUOTE_ALL)
            w.writeheader()
            w.writerows(rows)
        from collections import Counter
        c = Counter(r["verdict"] for r in rows)
        print(f"{out_name}: {len(rows)} rows {out.stat().st_size // 1024}KB | {dict(c)}")


if __name__ == "__main__":
    sys.exit(main())
