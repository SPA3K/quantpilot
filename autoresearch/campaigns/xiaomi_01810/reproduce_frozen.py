#!/usr/bin/env python3
"""用冻结样例复现小米首期战役终局指标（round57 基线，2026-11-06 收官）。

做法：读 ../../evidence/frozen_xiaomi_20261105.csv（与 data_cache.pkl 同内容的公开导出），
monkeypatch 注入 train.load_data，然后调用战役终版 train.train_and_eval()——
训练路径与当年逐字相同，只换数据入口。

用法： python reproduce_frozen.py
"""
import sys, csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train  # 战役终版（含 DampenedModel 与七条阻尼规则）

FROZEN = HERE.parents[1] / "evidence" / "frozen_xiaomi_20261105.csv"
EXPECTED = {"val": "80.00%", "test_conf": "54.17%", "fwd": "-0.785%", "dir_ret": "+0.096%"}


def load_frozen(horizon=1):
    splits = {"train": [], "val": [], "test": []}
    features = None
    with open(FROZEN, encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        header = next(r)
        features = header[5:]                     # 列: split,row,date,y,fwd,<20特征>
        for row in r:
            sp = row[0]
            x = [float(v) for v in row[5:]]
            y = float(row[3])
            fwd = float(row[4]) if row[4] else None
            splits[sp].append((x, y, fwd))

    def arr(key, with_fwd=False):
        rows = splits[key]
        X = np.array([t[0] for t in rows])
        y = np.array([t[1] for t in rows])
        if with_fwd:
            fwd = np.array([t[2] for t in rows])
            return X, y, fwd
        return X, y

    X_tr, y_tr = arr("train")
    X_va, y_va = arr("val")
    X_te, y_te, fwd_te = arr("test", with_fwd=True)
    meta = {"X_test": X_te, "y_test": y_te, "fwd_test": fwd_te,
            "features": features, "horizon": horizon}
    print(f"冻结样例: train={len(y_tr)} val={len(y_va)} test={len(y_te)} features={len(features)}")
    return X_tr, y_tr, X_va, y_va, X_te, y_te, features, meta


train.load_data = load_frozen
model, features, val_m, test_m, dir_ret = train.train_and_eval()

got = {
    "val": f"{val_m['conf_acc']:.2%}",
    "test_conf": f"{test_m['conf_acc']:.2%}",
    "fwd": f"{test_m['conf_avg_fwd_ret']:+.3%}",
    "dir_ret": f"{dir_ret:+.3%}",
}
print("\n== 对照预期（evidence/frozen_xiaomi_20261105.meta.json）==")
ok = True
for k, exp in EXPECTED.items():
    hit = got[k] == exp
    ok &= hit
    print(f"  {'✅' if hit else '❌'} {k}: got={got[k]} expected={exp}")
print("\nRESULT:", "逐位复现成功" if ok else "存在差异（检查 lightgbm/numpy 版本）")
sys.exit(0 if ok else 1)
