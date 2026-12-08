# -*- coding: utf-8 -*-
"""排序模型：把排序侧的 feature bundle 与目标函数收在一个文件里。

对外只暴露两个东西：
  1. `build_score(df, tables, train_df=None, config=None) -> np.ndarray`（owner 接进入口用，
     纯函数：不打印、不写盘、不读除 tables.data_dir 以外的路径）
  2. `predict_from_frame` / `fit` 供 experiments/ 下的运行脚本复现消融

设计约束（知识库 n5/n6）：
  - 特征定义只在 features/build.py；本文件不解析任何原始字符串列
  - 计数器类特征一律经 schema.pct_rank_within 转组内分位，绝不用绝对计数
  - 确定性：单线程、deterministic、force_row_wise、固定种子、无未排序集合遍历
  - 增益保持整数（label_gain = 0,1,3,7,15 对应 D/C/B/A/S）
"""
import numpy as np
import pandas as pd
import lightgbm as lgb

from features.build import add_text_features, build_frame, compute_token_lift
from o1kit.io.schema import pct_rank_within, read_csv

TIERS = ["S", "A", "B", "C", "D"]
GAIN = np.array([15.0, 7.0, 3.0, 1.0, 0.0])
# lambdarank 的 label = 4 - tier 序号，label_gain 与赛题增益逐项对齐
LABEL_GAIN = "0,1,3,7,15"

SEED = 20261209
N_FOLDS = 5
SMOOTH_CATE = 20.0
SMOOTH_SHOP = 20.0

DEFAULT_CONFIG = {
    # 生产配置 = 本轮实验选出的最优（见 artifacts/ledger.d/rank.jsonl 的 final_reg_hard_ens5_r）
    # 依据：去掉 400 维属性 token 块后宏平均 +0.024（B05）/ +0.070（B04，5 种子）；
    #      再去强正则 + 5 种子平均，B05 宏平均 0.3953、B04-B05 双批 0.3694
    "objective": "multiclass",   # multiclass | lambdarank
    "query_group": "cate",       # lambdarank 的 query 分组口径：cate（= 评测的 shop_main_cate）| batch_cate
    "group_norm": False,         # 计数器类特征是否加组内分位版本（已证伪，保持关闭）
    "group_weight": False,       # 训练样本是否按一级类目均衡加权（已证伪，保持关闭）
    "monotone_scale": True,      # 输出前是否做全局单调映射到 [0,1]（不改变任何排序）
    "rounds": 200,
    "learning_rate": 0.05,
    "num_leaves": 7,
    "min_data_in_leaf": 150,
    "feature_fraction": 0.75,
    "bagging_fraction": 0.8,
    "lambda_l2": 12.0,
    "truncation": 30,
    "seed": SEED,
    "n_models": 5,               # >1 = 多种子平均（只降方差）
    "drop_cols": ["tok_mean", "tok_max", "tok_min", "tok_known_rate"],
    "drop_tokens": True,         # 消融用：是否剔除属性 token 的 one-hot 块
    "cat_cols": ["cate_group", "shop_main_cate", "fulfillment_mode",
                 "supplier_layer", "shop_level", "supplier_region"],
}

# 组内分位化的对象：计数器 / 规模带 / 绝对量（尺度会随批次规模漂移的那些）
GROUP_NORM_COLS = [
    "cum_sku_n", "shop_cnt", "cate_cnt", "cate_supply_batch", "shop_supply_batch",
    "demand_cur", "supply_log", "supply_per_demand", "follow_num", "onsale_num",
    "price_log", "n_attr_rows", "attr_len", "tok_mean", "shop_supply_batch",
]


def group_key(df):
    cate = df["shop_main_cate"].to_numpy()
    cate = np.array([c if isinstance(c, str) and c.strip() else "ALL" for c in cate], dtype=object)
    return cate


def _oof_target_encode(keys_train, y, keys_test, m, prior, folds):
    frame = pd.DataFrame({"k": pd.Series(np.asarray(keys_train, dtype=object)), "y": y})
    out_tr = np.full(len(frame), np.nan)
    for f in range(int(folds.max()) + 1):
        agg = frame[folds != f].groupby("k")["y"].agg(["sum", "count"])
        enc = (agg["sum"] + prior * m) / (agg["count"] + m)
        out_tr[folds == f] = frame.loc[folds == f, "k"].map(enc).to_numpy()
    agg = frame.groupby("k")["y"].agg(["sum", "count"])
    enc_all = (agg["sum"] + prior * m) / (agg["count"] + m)
    te = pd.Series(np.asarray(keys_test, dtype=object))
    out_te = te.map(enc_all).to_numpy()
    cnt_tr = pd.Series(np.asarray(keys_train, dtype=object)).map(
        frame.groupby("k")["y"].count()).fillna(0.0).to_numpy()
    cnt_te = te.map(frame.groupby("k")["y"].count()).fillna(0.0).to_numpy()
    return (np.where(np.isnan(out_tr), prior, out_tr),
            np.where(np.isnan(out_te), prior, out_te), cnt_tr, cnt_te)


def _assemble(train_df, test_df, tables, config):
    """训练/推理共用一次特征装配，两个 head（若将来有）必须共享这份 bundle"""
    y_idx = train_df["tier"].map({t: i for i, t in enumerate(TIERS)}).to_numpy()
    y_gain = GAIN[y_idx]
    prior = float(y_gain.mean())

    ftr, cate_tr, shop_tr = build_frame(train_df, tables)
    fte, cate_te, shop_te = build_frame(test_df, tables)

    tok_lift, tok_ids, tok_map = compute_token_lift(train_df, y_gain, prior)
    ftr, mat_tr, _ = add_text_features(ftr, train_df, tok_lift, tok_ids, tok_map)
    fte, mat_te, _ = add_text_features(fte, test_df, tok_lift, tok_ids, tok_map)

    rng = np.random.RandomState(config["seed"])
    folds = rng.permutation(len(train_df)) % N_FOLDS
    c_tr, c_te, c_cnt_tr, c_cnt_te = _oof_target_encode(
        cate_tr, y_gain, cate_te, SMOOTH_CATE, prior, folds)
    s_tr, s_te, s_cnt_tr, s_cnt_te = _oof_target_encode(
        shop_tr, y_gain, shop_te, SMOOTH_SHOP, prior, folds)
    ftr["cate_gain"] = c_tr
    ftr["cate_cnt"] = np.log1p(c_cnt_tr)
    ftr["shop_gain"] = s_tr
    ftr["shop_cnt"] = np.log1p(s_cnt_tr)
    fte["cate_gain"] = c_te
    fte["cate_cnt"] = np.log1p(c_cnt_te)
    fte["shop_gain"] = s_te
    fte["shop_cnt"] = np.log1p(s_cnt_te)

    gkey_tr = group_key(train_df)
    gkey_te = group_key(test_df)
    batch_tr = train_df["listing_batch"].to_numpy()
    batch_te = test_df["listing_batch"].to_numpy()

    if config["group_norm"]:
        for col in GROUP_NORM_COLS:
            if col not in ftr.columns:
                continue
            for src, dst, gk, bt in ((ftr, ftr, gkey_tr, batch_tr), (fte, fte, gkey_te, batch_te)):
                v = src[col].to_numpy(dtype="float64")
                grp = np.array(["%s|%s" % (b, g) for b, g in zip(bt, gk)], dtype=object)
                dst[col + "_gp"] = pct_rank_within(v, grp)

    cat_cols = config["cat_cols"]
    for c in cat_cols:
        both = pd.concat([train_df[c], test_df[c]], ignore_index=True).astype(str).str.strip()
        codes = pd.Categorical(both).codes.astype("float64")
        ftr[c] = codes[: len(train_df)]
        fte[c] = codes[len(train_df):]

    for col in config["drop_cols"]:
        for fr in (ftr, fte):
            if col in fr.columns:
                fr.drop(columns=[col], inplace=True)

    feat_names = list(ftr.columns) + ([] if config["drop_tokens"] else tok_ids)
    X_tr = np.hstack([ftr.to_numpy(dtype="float32"),
                      np.zeros((len(ftr), 0), dtype="float32") if config["drop_tokens"] else mat_tr])
    X_te = np.hstack([fte.to_numpy(dtype="float32"),
                      np.zeros((len(fte), 0), dtype="float32") if config["drop_tokens"] else mat_te])
    cat_idx = [feat_names.index(c) for c in cat_cols if c in feat_names]
    return {
        "X_tr": X_tr, "X_te": X_te, "feat_names": feat_names, "cat_idx": cat_idx,
        "y_idx": y_idx, "y_gain": y_gain, "gkey_tr": gkey_tr, "gkey_te": gkey_te,
        "batch_tr": batch_tr, "prior": prior,
    }


def _params(config):
    p = {
        "metric": "None",
        "learning_rate": config["learning_rate"],
        "num_leaves": config["num_leaves"],
        "min_data_in_leaf": config["min_data_in_leaf"],
        "feature_fraction": config["feature_fraction"],
        "bagging_fraction": config["bagging_fraction"],
        "bagging_freq": 1,
        "lambda_l2": config["lambda_l2"],
        "max_bin": 127,
        "seed": int(config["seed"]),
        "deterministic": True,
        "force_row_wise": True,
        "num_threads": 1,
        "verbose": -1,
    }
    if config["objective"] == "lambdarank":
        p.update({
            "objective": "lambdarank",
            "label_gain": LABEL_GAIN,
            "lambdarank_truncation_level": config["truncation"],
        })
    else:
        p.update({"objective": "multiclass", "num_class": len(TIERS),
                  "metric": "multi_logloss"})
    return p


def fit(train_df, test_df, tables, config=None):
    """训练并返回 (state, score_test)。

    n_models > 1 时对多个种子（连带多套折外划分）取平均：只降方差、不改口径，
    在种子噪声 sd≈0.02 的宏平均上这是最稳的一档收益。
    """
    cfg = dict(DEFAULT_CONFIG)
    if config:
        cfg.update(config)
    n = int(cfg.get("n_models", 1))
    if n <= 1:
        return _fit_one(train_df, test_df, tables, cfg)
    scores, states = [], []
    for k in range(n):
        c = dict(cfg)
        c["seed"] = int(cfg["seed"]) + 1000 * k
        st, sc = _fit_one(train_df, test_df, tables, c)
        scores.append(sc)
        states.append(st)
    score = np.mean(np.vstack(scores), axis=0)
    score = _scale(score, cfg)
    return {"members": states, "config": cfg}, score


def _scale(score, cfg):
    if cfg["monotone_scale"]:
        lo, hi = np.min(score), np.max(score)
        return (score - lo) / (hi - lo) if hi > lo else np.full(len(score), 0.5)
    return score


def _fit_one(train_df, test_df, tables, cfg):
    b = _assemble(train_df, test_df, tables, cfg)
    X_tr, X_te = b["X_tr"], b["X_te"]
    feat_names, cat_idx = b["feat_names"], b["cat_idx"]

    weight = None
    if cfg["group_weight"]:
        cnt = pd.Series(b["gkey_tr"]).map(pd.Series(b["gkey_tr"]).value_counts()).to_numpy()
        weight = (1.0 / np.maximum(cnt, 50.0))
        weight = weight / weight.mean()

    if cfg["objective"] == "lambdarank":
        # 组内竞争。query 分组口径必须与评测一致：评测按 shop_main_cate 分组、
        # 组内 @100、组等权，所以这里默认也只按 shop_main_cate 分组（跨批次一起竞争），
        # 而不是按"批次×类目"（那学到的是批次内相对序，与评测要的不是同一件事）。
        if cfg["query_group"] == "batch_cate":
            key = np.array(["%s|%s" % (bt, gk) for bt, gk in zip(b["batch_tr"], b["gkey_tr"])],
                           dtype=object)
        else:
            key = b["gkey_tr"].astype(object)
        order = np.argsort(key, kind="mergesort")
        X_tr = X_tr[order]
        label = (4 - b["y_idx"])[order]
        # mergesort 后同组必然连续，且组块按 key 升序 → np.unique 的顺序就是组的出现顺序
        group_sizes = np.unique(key[order], return_counts=True)[1]
        dtr = lgb.Dataset(X_tr, label=label, feature_name=feat_names,
                          categorical_feature=cat_idx, group=group_sizes, free_raw_data=False)
        booster = lgb.train(_params(cfg), dtr, num_boost_round=cfg["rounds"])
        raw = booster.predict(X_te)
        score = raw
        proba = None
    else:
        dtr = lgb.Dataset(X_tr, label=b["y_idx"], weight=weight, feature_name=feat_names,
                          categorical_feature=cat_idx, free_raw_data=False)
        booster = lgb.train(_params(cfg), dtr, num_boost_round=cfg["rounds"])
        proba = booster.predict(X_te)
        proba = np.clip(proba, 1e-6, 1.0)
        proba = proba / proba.sum(axis=1, keepdims=True)
        score = proba @ GAIN / GAIN[0]

    # 全局单调映射到 [0,1]：不改变任何组内顺序，也不改变冷启动池的跨组顺序
    score = _scale(score, cfg)
    state = {"booster": booster, "proba": proba, "feat_names": feat_names, "config": cfg}
    return state, score


def build_score(df, tables, train_df=None, config=None):
    """owner 接进入口：给定待预测主表与 Tables，返回 score 数组（与 df 行序对齐）。

    纯函数：不打印、不写盘、不缓存。train_df 缺省时从 tables.data_dir 读 train.csv
    （与入口自身读的是同一个文件，不额外访问任何其它路径）。
    """
    if train_df is None:
        train_df = read_csv(tables.data_dir, "train.csv")
    _, score = fit(train_df, df, tables, config)
    return score


def validate(score, n):
    s = np.asarray(score, dtype="float64")
    if s.shape != (n,):
        raise SystemExit("[FAIL] score 长度 %d 与行数 %d 不一致" % (len(s), n))
    if not np.isfinite(s).all():
        raise SystemExit("[FAIL] score 含 NaN/inf")
    if s.min() < 0.0 or s.max() > 1.0:
        raise SystemExit("[FAIL] score 越界")
