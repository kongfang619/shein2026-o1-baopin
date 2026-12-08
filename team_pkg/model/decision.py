# -*- coding: utf-8 -*-
"""决策头：以单字段地板为 offset，默认用五分类模型算期望代价；规则版保留为消融。

判决结构
--------
地板（fulfillment_mode = 全托管 → 放行）由 decision/floor.py 唯一实现。
在本模块里地板是 offset 与先验，两个判决路径都在此之上做修正：

  mode="model"（默认，2026-12-07 起）
      只用零属性池也拿得到的信号训五分类，取期望代价较小的一侧：
          放行 ⟺ 12·pS + 8·pA > 3·pC + 4·pD
      即 margin = E[cost|放行] − E[cost|驳回] < 0。B 档两侧同价，在期望里消掉，
      所以判别式只剩四项。阈值不调（b=0）：实测 CV 调优的 +0.0158 小于跨种子 sd 0.0188，
      不算可靠收益，因此宁可保留零参数。
      三个种子的决策增量 0.1469 / 0.1605 / 0.1841，均值 0.1638；规则版是 0.1175。

  mode="rule"（消融，报告用）
      地板分组 + 冻结触发表，只有三条触发在非全托管侧生效。
      它把决策增量从 0.0294 提到 0.1175，是 2026-12-07 下午的主要成果，
      后被上面的模型路径超过，因此降级为对照，不再作为提交路径。

                决策增量   平均误判损失（B05）
  地板             0.0000   1.3953
  规则版           0.1175   1.3009
  模型路径（3种子）0.1638   1.25~1.28

为什么之前判断"天花板 0.11"是错的：那个探针的特征集与超参偏弱（只拿到 0.1072），
换成本模块这套特征 + 300 轮 + 五分类后能到 0.16，见知识库 n10 的订正。

行为保证：build_decision 不打印、不写盘、不读环境、不读排序分、与行序无关。
"""
import numpy as np
import pandas as pd
import lightgbm as lgb

from decision.floor import COST_ALLOW, COST_REJECT, FLOOR_MODE, TIE_EPS, floor_allow
from features import decision_only
from o1kit.io.schema import read_csv

TIERS = ("S", "A", "B", "C", "D")
TIER_INDEX = {t: i for i, t in enumerate(TIERS)}

SEED = 20261209
N_MODELS = 5
ROUNDS = 300

NUM_COLS = ["price_log", "cum_sku", "hit_rate", "gmv_band", "onsale_n", "follow_n",
            "score_n", "demand_log", "demand_delta", "supply_log", "shop_batch_n",
            "cate_batch_n", "is_fashion_shop", "is_old_shop", "is_mid_price_shop"]
CAT_COLS = ["mode", "shop_level", "supplier_layer", "hit_b", "cum_b", "gmv_b",
            "fol_b", "sale_b", "score_n_b", "pm_b"]

TAU = 0.45
MIN_CELL = 40
TRIGGER_FEATS = ("hit_b", "fol_b", "shop_level")

# 规则消融用的冻结触发表（由 experiments/决策线/refit_triggers.py 在 B01–B05 上拟合后冻结）。
# 只在 mode="rule" 时使用；键 (特征名, 分档值) → {"全托管"|"非全托管": g}
TRIGGERS = {
    ("fol_b", "b00-b01"): {"全托管": 1.910351, "非全托管": -3.398627},
    ("fol_b", "b02-b03"): {"全托管": 1.709865, "非全托管": -3.369549},
    ("fol_b", "b04-b05"): {"全托管": 1.702332, "非全托管": -2.71034},
    ("fol_b", "b06-b07"): {"全托管": 1.882075, "非全托管": -2.318584},
    ("fol_b", "b08-b09"): {"全托管": 1.494903, "非全托管": 0.405983},
    ("hit_b", "0-5"): {"全托管": 0.777977, "非全托管": -2.805616},
    ("hit_b", "20-40"): {"全托管": 1.285193, "非全托管": 1.04698},
    ("hit_b", "40+"): {"全托管": 2.658432, "非全托管": 1.921951},
    ("hit_b", "5-20"): {"全托管": 0.392241, "非全托管": -0.64},
    ("hit_b", "无历史"): {"全托管": 1.972889, "非全托管": -2.887034},
    ("shop_level", "头部商家"): {"全托管": 1.789232, "非全托管": 2.148472},
    ("shop_level", "尾部商家"): {"全托管": 1.548019, "非全托管": -2.864385},
    ("shop_level", "未知"): {"全托管": 2.11828, "非全托管": -3.497976},
    ("shop_level", "腰部商家"): {"全托管": 1.459453, "非全托管": -0.664773},
}


def _group(mode):
    return np.where(np.asarray(mode, dtype=object) == FLOOR_MODE, "全托管", "非全托管")


def _params(seed):
    return {
        "objective": "multiclass",
        "num_class": len(TIERS),
        "metric": "multi_logloss",
        "learning_rate": 0.05,
        "num_leaves": 15,
        "min_data_in_leaf": 80,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 5.0,
        "max_bin": 127,
        "seed": int(seed),
        "deterministic": True,
        "force_row_wise": True,
        "num_threads": 1,
        "verbose": -1,
    }


def _matrix(f_tr, f_te):
    """train/test 共用同一套类别编码；各自独立编码会让 code 错位，是最容易伪造结果的 bug"""
    num_tr = f_tr[NUM_COLS].astype("float64").to_numpy()
    num_te = f_te[NUM_COLS].astype("float64").to_numpy()
    c_tr, c_te = [], []
    for c in CAT_COLS:
        both = pd.concat([f_tr[c], f_te[c]], ignore_index=True).astype(str)
        codes = pd.Categorical(both).codes.astype("float64")
        c_tr.append(codes[:len(f_tr)])
        c_te.append(codes[len(f_tr):])
    return np.column_stack([num_tr] + c_tr), np.column_stack([num_te] + c_te)


def predict_proba(train_df, test_df, tables, n_models=N_MODELS, seed=SEED):
    """五分类概率（多种子平均，只降方差）；不读排序分，不碰属性文本"""
    f_tr = decision_only.build(train_df, tables)
    f_te = decision_only.build(test_df, tables)
    X_tr, X_te = _matrix(f_tr, f_te)
    y = train_df["tier"].map(TIER_INDEX).to_numpy()
    acc = np.zeros((len(X_te), len(TIERS)))
    for k in range(int(n_models)):
        booster = lgb.train(_params(seed + 1000 * k), lgb.Dataset(X_tr, label=y),
                            num_boost_round=ROUNDS)
        p = np.clip(booster.predict(X_te), 1e-6, 1.0)
        acc += p / p.sum(axis=1, keepdims=True)
    return acc / n_models


def decide_from_proba(proba):
    """期望代价较小的一侧；差值落在死区内固定放行，保证跨平台两次运行一致"""
    margin = proba @ COST_ALLOW - proba @ COST_REJECT
    allow = margin < -TIE_EPS
    return np.where(np.abs(margin) < TIE_EPS, True, allow)


def _train_of(df, tables, train_df):
    return read_csv(tables.data_dir, "train.csv") if train_df is None else train_df


def discrim(tier_slice):
    """12*pS + 8*pA - 3*pC - 4*pD：放行相对驳回的期望代价节省（>0 该格应放行）"""
    t = np.asarray(tier_slice)
    return (12.0 * (t == "S").mean() + 8.0 * (t == "A").mean()
            - 3.0 * (t == "C").mean() - 4.0 * (t == "D").mean())


def fit_triggers(feat, tier):
    """规则消融用：在训练集上拟合触发表"""
    grp = _group(feat["mode"].astype(str).to_numpy())
    tier = np.asarray(tier)
    out = {}
    for f in TRIGGER_FEATS:
        vals = feat[f].astype(str).to_numpy()
        for v in sorted(set(vals.tolist())):
            per = {}
            for m in ("全托管", "非全托管"):
                msk = (vals == v) & (grp == m)
                if int(msk.sum()) < MIN_CELL:
                    continue
                per[m] = round(float(discrim(tier[msk])), 6)
            if per:
                out[(f, v)] = per
    return out


def _decide_rule(df, tables, triggers):
    tab = TRIGGERS if triggers is None else triggers
    feat = decision_only.build(df, tables)
    mode = feat["mode"].astype(str).to_numpy()
    grp = _group(mode)
    allow = floor_allow(mode).copy()
    cols = {f: feat[f].astype(str).to_numpy() for f in TRIGGER_FEATS}
    for i in range(len(feat)):
        at_floor = grp[i] == FLOOR_MODE
        for f in TRIGGER_FEATS:
            per = tab.get((f, cols[f][i]))
            if per is None:
                continue
            g = per.get(grp[i])
            if g is None:
                continue
            if at_floor and g < -TAU:
                allow[i] = False
            elif (not at_floor) and g > TAU:
                allow[i] = True
    return allow


def build_decision(df, tables, train_df=None, mode="model", triggers=None, seed=None):
    """返回 allow 布尔数组。

    df       : 待预测商品表
    tables   : o1kit.io.schema.Tables
    train_df : 训练集；None 时从 tables.data_dir 读 train.csv（与排序头同源）
    mode     : "model"（默认，提交路径）| "rule"（消融对照）
    triggers : 只对 mode="rule" 生效；None 用本模块冻结的 TRIGGERS
    seed     : 只对 mode="model" 生效；None 用 SEED。扫描种子方差时显式传入
    """
    if mode == "rule":
        return _decide_rule(df, tables, triggers)
    if mode != "model":
        raise ValueError("mode 只支持 'model' 或 'rule'，收到 %r" % (mode,))
    base = SEED if seed is None else int(seed)
    proba = predict_proba(_train_of(df, tables, train_df), df, tables, seed=base)
    return decide_from_proba(proba)


def per_item_cost(tier, allow):
    """诊断用：逐件代价（不参与评分，评分只走官方 evaluate.py）"""
    ti = np.array([TIER_INDEX[t] for t in tier])
    a = np.asarray(allow, dtype=bool)
    return np.where(a, COST_ALLOW[ti], COST_REJECT[ti])
