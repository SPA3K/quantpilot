# -*- coding: utf-8 -*-
"""
QuantPilot L1 LightGBM 重训（2021-2026）
- 特征与 ~/.hermes/scripts/ml_etf_signal.py 的 compute_features 逐位对齐
  （本地parquet无 turn/amount 列 → turn_5/turn_20=1.0, vwap_dev=0.0，与推理一致）
- 标签: 未来20日收益的月度截面百分位排名
- 切分: train 2021-2023 | valid 2024 | test 2025-2026
- 输出: models/trained/lgb_cs_2021_2026.pkl + 与旧模型(2008_2022)的测试期IC对比
"""
import sys, os, pickle, warnings, datetime
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from pathlib import Path
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr

HOME = Path.home()
DAILY = HOME / "workspace" / "quantpilot" / "data" / "ml" / "daily"
MODEL_DIR = HOME / "workspace" / "quantpilot" / "models" / "trained"
OUT_PATH = MODEL_DIR / "lgb_cs_2021_2026.pkl"
OLD_PATH = MODEL_DIR / "lgb_cs_2008_2022.pkl"

FEATURE_COLS = [
    'ret_1', 'ret_5', 'ret_10', 'ret_20',
    'mom_5', 'mom_10', 'mom_20', 'mom_60',
    'vol_5', 'vol_20', 'vol_60',
    'rsi_14', 'ma5_dev', 'ma10_dev', 'ma20_dev', 'ma60_dev',
    'boll_pct', 'vol_ratio_5_20', 'vol_ratio_5_60',
    'turn_5', 'turn_20', 'vwap_dev',
]

def vector_features(df: pd.DataFrame) -> pd.DataFrame:
    """与 ml_etf_signal.compute_features 完全一致的向量化版本（单行→全序列）"""
    df = df.sort_values("date")
    c = df["close"].astype(float)
    v = df["volume"].astype(float)
    ret = c.pct_change()
    out = pd.DataFrame(index=df.index)
    out["ret_1"] = ret
    out["ret_5"] = c.pct_change(5)
    out["ret_10"] = c.pct_change(10)
    out["ret_20"] = c.pct_change(20)
    out["mom_5"] = c / c.shift(5) - 1
    out["mom_10"] = c / c.shift(10) - 1
    out["mom_20"] = c / c.shift(20) - 1
    out["mom_60"] = c / c.shift(60) - 1
    out["vol_5"] = ret.rolling(5).std(ddof=0)
    out["vol_20"] = ret.rolling(20).std(ddof=0)
    out["vol_60"] = ret.rolling(60).std(ddof=0)
    gain = ret.where(ret > 0, 0.0)
    loss = (-ret).where(ret < 0, 0.0)
    ag = gain.rolling(14).mean()
    al = loss.rolling(14).mean()
    out["rsi_14"] = 100 - 100 / (1 + ag / (al + 1e-10))
    for n in (5, 10, 20, 60):
        out[f"ma{n}_dev"] = c / c.rolling(n).mean() - 1
    ma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std(ddof=0)
    out["boll_pct"] = np.where(std20 > 0, (c - ma20) / (2 * std20), 0.0)
    out["vol_ratio_5_20"] = v.rolling(5).mean() / v.rolling(20).mean()
    out["vol_ratio_5_60"] = v.rolling(5).mean() / v.rolling(60).mean()
    out["turn_5"] = 1.0      # 推理端本地parquet无turn列 → 恒1
    out["turn_20"] = 1.0
    out["vwap_dev"] = 0.0    # 推理端本地parquet无amount列 → 恒0
    out["fwd20"] = c.shift(-20) / c - 1
    out["date"] = df["date"].values
    return out

def main():
    files = sorted(DAILY.glob("*.parquet"))
    print(f"loading {len(files)} parquet files ...")
    panels, bad = [], 0
    for i, f in enumerate(files):
        try:
            df = pd.read_parquet(f)
            if df.empty or len(df) < 120:
                continue
            ft = vector_features(df)
            ft["code"] = f.stem
            panels.append(ft)
        except Exception:
            bad += 1
        if (i + 1) % 1000 == 0:
            print(f"  {i+1}/{len(files)} (bad={bad})")
    panel = pd.concat(panels, ignore_index=True)
    print(f"panel rows={len(panel):,} stocks={panel['code'].nunique()} (bad={bad})")

    # 月度截面百分位标签
    panel["ym"] = pd.to_datetime(panel["date"]).dt.to_period("M")
    panel["label"] = panel.groupby("ym")["fwd20"].rank(pct=True)
    panel = panel.dropna(subset=FEATURE_COLS + ["label", "fwd20"])
    print(f"usable rows={len(panel):,}")

    dt = pd.to_datetime(panel["date"])
    train = panel[dt < "2024-01-01"]
    valid = panel[(dt >= "2024-01-01") & (dt < "2025-01-01")]
    test = panel[dt >= "2025-01-01"]
    print(f"train={len(train):,} valid={len(valid):,} test={len(test):,}")

    import os
    # [2026-11-05] CUDA版LightGBM已部署(双环境) -> 默认GPU训练，失败自动回退CPU
    # 可用环境变量 QP_LGBM_DEVICE=cpu 强制CPU
    device = os.environ.get("QP_LGBM_DEVICE", "cuda")
    model = LGBMRegressor(
        n_estimators=400, learning_rate=0.05, num_leaves=15,
        min_child_samples=30, reg_alpha=1.0, reg_lambda=5.0,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1,
        device=device,
    )
    fit_kwargs = dict(
        X=train[FEATURE_COLS], y=train["label"],
        eval_set=[(valid[FEATURE_COLS], valid["label"])],
        callbacks=[__import__("lightgbm").early_stopping(50, verbose=False)],
    )
    try:
        model.fit(**fit_kwargs)
        print(f"[LGBM device={device}] fit OK")
    except Exception as e:
        print(f"[LGBM device={device}] FAILED ({e}) -> fallback to CPU")
        model.set_params(device="cpu")
        model.fit(**fit_kwargs)
        print("[LGBM device=cpu] fit OK (fallback)")

    # 测试期月度IC
    def monthly_ic(pred_col):
        t = test.copy()
        t["pred"] = pred_col
        t["ym"] = pd.to_datetime(t["date"]).dt.to_period("M")
        ics = t.groupby("ym").apply(
            lambda g: spearmanr(g["pred"], g["fwd20"])[0] if len(g) > 30 else np.nan,
            include_groups=False,
        )
        return ics.dropna()

    ic_new = monthly_ic(model.predict(test[FEATURE_COLS]))
    print(f"\nNEW model (2021-2026) test IC: mean={ic_new.mean():.4f} "
          f"std={ic_new.std():.4f} IR={ic_new.mean()/max(ic_new.std(),1e-9):.2f} "
          f"win%={(ic_new>0).mean():.0%} months={len(ic_new)}")

    # 旧模型对比（同一特征约定）
    if OLD_PATH.exists():
        with open(OLD_PATH, "rb") as f:
            old = pickle.load(f)
        old_model = old["model"] if isinstance(old, dict) else old
        ic_old = monthly_ic(old_model.predict(test[FEATURE_COLS]))
        print(f"OLD model (2008-2022) test IC: mean={ic_old.mean():.4f} "
              f"IR={ic_old.mean()/max(ic_old.std(),1e-9):.2f} "
              f"win%={(ic_old>0).mean():.0%}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "wb") as f:
        pickle.dump({
            "model": model,
            "feature_cols": FEATURE_COLS,
            "trained_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "train_range": "2021-01-01~2023-12-31",
            "test_ic_mean": float(ic_new.mean()),
            "note": "features aligned with ml_etf_signal.py (turn=1, vwap_dev=0)",
        }, f)
    print(f"saved -> {OUT_PATH}")

if __name__ == "__main__":
    main()
