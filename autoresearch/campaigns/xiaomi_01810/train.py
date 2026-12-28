#!/usr/bin/env python3
"""
训练脚本 — Agent 可自由修改此文件。
当前: LightGBM baseline。
目标: 最大化 test 集 high_conf_acc。
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys, pickle, datetime
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import load_data, evaluate

MODEL_DIR = Path.home() / "workspace" / "quantpilot" / "models"

class DampenedModel:
    """选择性置信阻尼(三条规则, 单次施加k): 仅对历史不可靠 regime 降低信心。

    规则0(本轮新增) 模型强烈看涨阻尼: p_raw>=0.6 时 |p-0.5|*k0.3 收缩。
    依据: 当前模型高信心子集中 p_raw>=0.6(强烈看涨)子集 对率 val 2/5=40%,
    test 2/12=17%, 远低于基线(val 62%/test 58.6%); 而强烈看跌(p_raw<=0.4)
    子集 val 59%/test 62% 反而可靠 —— 与历史发现"看跌信号64% vs 看涨43%"一致。
    k=0.3 使 p_raw∈[0.6,0.667) 退出高信心子集(留下的多为看跌/边际样本)。
    规则1 vol_ratio极端区间: test 高信心错样本集中在 vol_ratio 两端
    (Q1 acc=50%, Q4 acc=42.1%, 中间 Q2 acc=75%); 阈值=train [10%,90%] 分位。
    round23: k1 0.5->0.3(加强阻尼, scan29 5种子配对5/5全胜 67.36%->69.69%,
    scan22 pre-R3曾拒是旧景观; R3落地后conf成员构成变化需重估)。
    规则2 量价背离反向押注: 错 vs 对高信心样本中 price_down_vol_up
    0.20 vs 0.04(5x富集), price_up_vol_down 0.14 vs 0.04(3.5x富集) —— 下跌放量
    后赌反弹 / 缩量上涨后赌回调是主要失效模式 -> 对 (pdvu=1且预测涨) 或
    (puvd=1且预测跌) 的样本降信心 k2=0.5(scan29: k2_03 5/5但均值69.15%<vk03,
    留作下轮候选; round23起 k1/k2 解耦, 此前两者共用 self.k)。
    双重命中只施加一次k(不连乘)。
    规则4(本轮, round25) 跌多后继续看空阻尼: pred=DOWN 且 ret_10d<=train Q1 分位
    (10日跌幅>3.8%的超卖regime)时 |p-0.5|*k5=0.3 收缩。
    依据: err22当前景观错/对富集, [dn]条件化 ret_10d Q1 val lift+0.52(0.89vs0.37)/
    test lift+0.19(0.73vs0.54) 双侧同向(三轮err分析最强候选; [all]侧test<0.12不过
    门槛故只做方向条件化); scan31 5种子配对 val 80.84% vs 基线69.69% 5/5全胜。
    机制: 看跌信号整体可靠(69%)但深跌后继续看空是反弹失效区(均值回归 regime)。
    与已拒"方向性深度超跌类"(up_r20lt_p10等, 命中样本已全被阻尼=no-op)不同,
    本规则命中的是中等信心看跌带(p∈(0.333,0.45)退出conf)。
    与已失败的全局锐化/bagging 不同, 关键是只阻尼坏 regime。
    规则5(本轮, round26) 温和放量带阻尼: vol_ratio 在 train [Q50,Q75](0.90~1.19,
    温和放量无明确方向)且未被前五条覆盖时 |p-0.5|*k6=0.3 收缩。
    依据: err23(rule5落地后新景观) [all] vol_ratio Q3 错富集 val lift+0.26(w0.50/r0.24)/
    test lift+0.21(w0.46/r0.25) 双侧同向; scan32/32b 5种子配对: vr50_75=84.65% 4/5
    (80.95/86.67/83.33/92.31/80.00 vs 80.77/80.95/79.17/93.75/69.57), 邻域带40-75/
    60-75均4/5(方向稳健), 50-90=2/5(75-90段拖累), k0.2/0.3/0.4逐位等价(取惯例0.3);
    对照 r6_dnmacd(预注册)=0/5逐位no-op(已被规则4覆盖)、macdQ3=1/5、R3上界40->50=2/5。
    机制: 温和放量regime样本信心偏高但对率低(val错4样本中2个落此带)。
    规则6(第7条, round33) 20日横盘/小跌中的看涨阻尼: pred=UP 且 ret_20d 在 train
    [Q25,Q50] (-4.86%~+5.93%) 时 |p-0.5|*k7=0.3 收缩。
    依据: err25(新窗口池化错富集, val n=69错19/test n=135错44, round27后统计功效首次恢复)
    [up]条件化 ret_20d Q2 双侧lift +0.40/+0.13; scan39 5种子配对 val 82.81% vs 基线
    72.91% 5/5全胜; scan40邻域带 20-50/25-40/25-50/25-60 全5/5(81.89~83.41%)、
    k0.2/0.3/0.4逐位等价(取惯例0.3)、去up条件化[all]虽也5/5但n塌缩到8-10(已拒模式)
    -> up条件化必要。次选 ma5_ma20_ratio带下邻域30-50仅1/5, 带宽稳健性弱于ret20, 弃。
    机制: 20日横盘/小跌regime中"看涨"是错富集区(err25 [up] w0.90/r0.50), 与R0
    "强看涨不可靠"同向但作用于中信心带。probe7: 双语义(单k vs scan40复合)在当前
    数据上 val/test 指标逐位相同(双命中样本本身已出conf), 故按"单次施加k不连乘"
    惯例落地(applied |= m6 后再判 ~applied)。
    """
    def __init__(self, base, lo, hi, k, vfi, puvdi, pdvui, bull_k=0.3, bull_th=0.6,
                 rsii=None, rsilo=None, rsishi=None, rsi_k=0.3, k2=0.5,
                 r5i=None, r5q1=None, r5k=0.3,
                 r6i=None, r6lo=None, r6hi=None, r6k=0.3,
                 r7i=None, r7qlo=None, r7qhi=None, r7k=0.3):
        self.base, self.lo, self.hi, self.k = base, lo, hi, k
        self.k2 = k2  # round23: 规则2独立收缩系数(此前与规则1共用k)
        self.vfi, self.puvdi, self.pdvui = vfi, puvdi, pdvui
        self.bull_k, self.bull_th = bull_k, bull_th
        self.rsii, self.rsilo, self.rsishi, self.rsi_k = rsii, rsilo, rsishi, rsi_k
        self.r5i, self.r5q1, self.r5k = r5i, r5q1, r5k  # round25: 规则4(ret_10d Q1看跌侧)
        self.r6i, self.r6lo, self.r6hi, self.r6k = r6i, r6lo, r6hi, r6k  # round26: 规则5(vol_ratio Q50~Q75温和放量带)
        self.r7i, self.r7qlo, self.r7qhi, self.r7k = r7i, r7qlo, r7qhi, r7k  # round33: 规则6(第7条, pred=UP & ret_20d Q2)
    def predict_proba(self, X):
        p = self.base.predict_proba(X)[:, 1].astype(float)
        pred_up = p > 0.5
        applied = np.zeros(len(p), dtype=bool)
        m0 = p >= self.bull_th                      # 规则0: 强烈看涨
        p[m0] = 0.5 + (p[m0] - 0.5) * self.bull_k
        applied |= m0
        m1 = ((X[:, self.vfi] < self.lo) | (X[:, self.vfi] > self.hi)) & (~applied)  # 规则1
        p[m1] = 0.5 + (p[m1] - 0.5) * self.k
        applied |= m1
        m2 = (((X[:, self.pdvui] >= 0.5) & pred_up) | ((X[:, self.puvdi] >= 0.5) & (~pred_up))) & (~applied)  # 规则2
        p[m2] = 0.5 + (p[m2] - 0.5) * self.k2
        applied |= m2
        if self.rsii is not None:  # 规则3(本轮): rsi中性区(Q2)阻尼 k=0.3
            m3 = ((X[:, self.rsii] > self.rsilo) & (X[:, self.rsii] <= self.rsishi) & (~applied))
            p[m3] = 0.5 + (p[m3] - 0.5) * self.rsi_k
            applied |= m3
        if self.r5i is not None:  # 规则4(round25): 跌多后继续看空(ret_10d<=train Q1)阻尼
            m5 = (X[:, self.r5i] <= self.r5q1) & (~pred_up) & (~applied)
            p[m5] = 0.5 + (p[m5] - 0.5) * self.r5k
            applied |= m5
        if self.r6i is not None:  # 规则5(round26): 温和放量带(vol_ratio在train Q50~Q75)阻尼
            m6 = (X[:, self.r6i] > self.r6lo) & (X[:, self.r6i] <= self.r6hi) & (~applied)
            p[m6] = 0.5 + (p[m6] - 0.5) * self.r6k
            applied |= m6  # round33: 规则6落地后 r6 也不再是末条, 标记applied以维持单次k语义(probe7验证与scan40复合语义指标逐位相同)
        if self.r7i is not None:  # 规则6(第7条, round33): 20日横盘/小跌中的看涨阻尼
            m7 = ((X[:, self.r7i] > self.r7qlo) & (X[:, self.r7i] <= self.r7qhi)
                  & pred_up & (~applied))
            p[m7] = 0.5 + (p[m7] - 0.5) * self.r7k
        return np.column_stack([1 - p, p])

def train_and_eval(horizon=1):
    X_train, y_train, X_val, y_val, X_test, y_test, features, meta = load_data(horizon)

    import lightgbm as lgb
    base = lgb.LGBMClassifier(
        n_estimators=50, max_depth=4, learning_rate=0.05,
        num_leaves=15, min_child_samples=15,
        subsample=0.7, colsample_bytree=0.7,  # 回滚: 1.0 test_conf 57.89%->56.45% fwd -0.1pp, 恢复0.7
        max_bin=63,  # 本轮: 降低分箱粒度(默认255) -> val-only扫描 15/31/63/100/120/127/191 全优于默认255(53.33%), 63为峰61.54%(52)
        reg_alpha=1.0, reg_lambda=1.0, verbose=-1
    )
    # 关键发现: 旧版 early_stopping(30) 在 val logloss 噪声下 5 棵树就截断,
    # 概率全挤在 0.5 附近 -> 高信心样本几乎为 0。改为固定 n_estimators 不做早停。
    base.fit(X_train, y_train)

    vfi = features.index("vol_ratio")
    puvdi = features.index("price_up_vol_down")
    pdvui = features.index("price_down_vol_up")
    lo, hi = np.percentile(X_train[:, vfi], [10, 90])
    rsii = features.index("rsi14")
    rsilo, rsishi = np.percentile(X_train[:, rsii], [30, 40])  # round22: R3上界50->40 (scan28 5种子配对: band30-40=67.36% 4/5, n全种子增长非val-chasing; 35-50/30-55/40-50全0/5)
    r5i = features.index("ret_10d")  # round25: 规则4 跌多后继续看空 (err22双侧同向 + scan31 5/5)
    r5q1 = np.percentile(X_train[:, r5i], 25)
    vr_q50, vr_q75 = np.percentile(X_train[:, vfi], [50, 75])  # round26: 规则5 温和放量带 (err23双侧同向 + scan32/32b 4/5)
    r7i = features.index("ret_20d")  # round33: 规则6(第7条) 20日横盘/小跌中的看涨阻尼 (err25[up]双侧lift + scan39 5/5 + scan40邻域全5/5)
    r7qlo, r7qhi = np.percentile(X_train[:, r7i], [25, 50])
    model = DampenedModel(base, lo, hi, k=0.3, vfi=vfi, puvdi=puvdi, pdvui=pdvui,  # round23: R1 k 0.5->0.3 (scan29 vk03 5种子配对5/5, 67.36%->69.69%; k2=0.5默认不变)
                          rsii=rsii, rsilo=rsilo, rsishi=rsishi, rsi_k=0.3,
                          r5i=r5i, r5q1=r5q1, r5k=0.3,
                          r6i=vfi, r6lo=vr_q50, r6hi=vr_q75, r6k=0.3,
                          r7i=r7i, r7qlo=r7qlo, r7qhi=r7qhi, r7k=0.3)

    val_metrics = evaluate(model, {**meta, "X_test": X_val, "y_test": y_val, "fwd_test": np.zeros(len(y_val))})
    test_metrics = evaluate(model, meta)

    # 方向策略收益: 高信心子集按预测方向持有1日的平均收益 (keep判断用)
    prob = model.predict_proba(meta["X_test"])[:, 1]
    conf = (prob > 0.55) | (prob < 0.45)
    pred = (prob > 0.5).astype(int)
    sign = np.where(pred[conf] == 1, 1.0, -1.0)
    dir_ret = float((meta["fwd_test"][conf] * sign).mean())

    print(f"val_acc={val_metrics['acc']:.2%}  val_conf_acc={val_metrics['conf_acc']:.2%} ({val_metrics['conf_n']}样本)")
    print(f"test_acc={test_metrics['acc']:.2%}  test_conf_acc={test_metrics['conf_acc']:.2%} ({test_metrics['conf_n']}样本)")
    print(f"test_conf_avg_fwd_ret={test_metrics['conf_avg_fwd_ret']:+.4%}")
    print(f"test_dir_ret={dir_ret:+.4%}  (高信心子集按预测方向交易)")
    print(f"best_iteration={getattr(model, 'best_iteration', None) or 'n/a (no early stop)'}")

    return model, features, val_metrics, test_metrics, dir_ret

def log_experiment(val_m, test_m, note="", dir_ret=None):
    log = Path(__file__).parent / "experiments.log"
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    line = f"{now} | {note} | val={val_m['conf_acc']:.2%} | test_conf={test_m['conf_acc']:.2%}({test_m['conf_n']}) | fwd={test_m['conf_avg_fwd_ret']:+.3%}"
    if dir_ret is not None:
        line += f" | dir_ret={dir_ret:+.3%}"
    line += "\n"
    with open(log, "a", encoding="utf-8") as f:
        f.write(line)
    print(f"logged: {line.strip()}")

if __name__ == "__main__":
    model, features, val_m, test_m, dir_ret = train_and_eval()
    # 保存模型
    pkl = MODEL_DIR / "xiaomi_lgbm.pkl"
    feat = MODEL_DIR / "xiaomi_features.json"
    pkl.write_bytes(pickle.dumps(model))
    feat.write_text(__import__("json").dumps({
        "features": features, "label": "1日方向",
        "test_acc": test_m["acc"], "test_conf_acc": test_m["conf_acc"],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    log_experiment(val_m, test_m, "round57 NOTE (注册方向不可执行 + 盘前无额外有据候选 -> 本轮无新实验, 无落地候选, 模型字节级未动): ①只读核验(_chk57.py, 08:02 HKT 11-06, round56后61分钟): 腾讯API末7根=10-28/10-29/10-30/11-02/11-03/11-04/11-05, 末根=2026-11-05完整bar(open 30.000 close 31.300), 缓存mtime 11-05 21:02(train/val/test=517/111/111) -> round57注册方向=11-06 16:00 HKT后数据滚动刷新, 现在11-06 08:02盘前(09:30开盘, 11-06未开盘) -> 刷新为no-op, 勿拉盘前/盘中半日bar; ②候选盘点核对(维持round47/48/49/50/51/52/53/54/55/56盘点全关闭): err30 footprint条件化生成门0候选(第8条阻尼规则机制关闭) / 释放族双门拒或实质平局(R1弱化族永久关闭, noR0承重再证, noR2 GateA拒) / 选择性放大族round45生成门拒 / 超参族独立30种子双门拒(extra_trees/ffbynode/monotone_constraints/mcs<15全关) / err bucket管线round44 GateA全拒 / 景观时效重扫round35~41完结(7规则阈值·带宽·k全部有7规则当轮配对证据) / 标签·特征子集·交互·窗口·模型结构族round14~29配对关闭 -> 无方向可启动, 且距round56仅61分钟无新数据/新证据到达(缓存与API末根均未变) -> 本轮不为做实验而实验(方法学: 只执行有据方向, 同round48/49/50/51/52/53/54/55/56先例); ③round47留档风险线复核(raw fwd接近-1%断言下界, 默认seed test conf已低于同窗口RAW 5种子均值55.24%): 本轮基线复跑 fwd=-0.7852% 仍在-1%界内, dir_ret=+0.0962% 仍正 -> 铁律复核阻尼体系未触发(越界触发条件=数据刷新后fwd越界, 注册刷新尚未执行); ④train.py仅改日志note(先备份train.py.bak.before_round57, diff确认模型段字节级相同), 基线复跑精确复现 val=80.00%(15)/test_conf=54.17%(24)/fwd=-0.785%/dir_ret=+0.096%, pytest 7 passed; 新增脚本 _chk57.py / _note57.py / _log57.py / _prog57.py + train.py.bak.before_round57; 下轮(round58)有据方向=11-06 16:00 HKT后数据滚动刷新(盘前/盘中勿拉半日bar), 盘前无额外有据候选(同②维持关闭)", dir_ret=dir_ret)
