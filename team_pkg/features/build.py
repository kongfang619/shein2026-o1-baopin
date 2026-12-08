# -*- coding: utf-8 -*-
"""排序侧特征块：结构化特征 + 属性文本 token 统计。

逻辑逐行搬自冻结的 predict.py（阶段 0 基线的 build_frame / add_text_features /
fit_predict 内的 token 统计段），搬出是为了让排序模型能被单独消融：
predict.py 冻结期内仍保留内联副本，最终 owner 把 predict.py 切到 import 本模块后
必须重跑一次逐字节哈希比对（本条挂在 artifacts/ledger.d/rank.jsonl 的记录里）。

batch 语义一律由 o1kit.io.schema 提供，本模块不解析任何原始字符串列。
"""
import numpy as np
import pandas as pd

from o1kit.io.schema import (
    batch_index,
    log1p_count_within,
    parse_score_band,
    parse_size_band,
    pct_rank_within,
    split_tokens,
    to_num,
)

SMOOTH_TOK = 15.0
TOKEN_MIN_COUNT = 40
TOKEN_CAP = 400


def build_frame(df, tables):
    """把主表 + 历史快照 + 类目趋势拼成特征表；返回 (frame, cate_codes, shop_ids)"""
    out = pd.DataFrame(index=range(len(df)))
    df = df.reset_index(drop=True)
    cur_batch = batch_index(df["listing_batch"]).to_numpy()

    mode = df["fulfillment_mode"].to_numpy()
    out["is_full"] = (mode == "全托管").astype("float64")
    out["is_semi"] = (mode == "半托管").astype("float64")

    n_rows = to_num(df["n_attr_rows"]).to_numpy()
    out["has_attr"] = (n_rows >= 0).astype("float64")
    out["n_attr_rows"] = np.where(n_rows >= 0, n_rows, np.nan)
    n_types = to_num(df["n_attr_types"]).to_numpy()
    out["n_attr_types"] = np.where(n_types >= 0, n_types, np.nan)

    price = to_num(df["price"]).to_numpy()
    out["price_log"] = np.where(price > 0, np.log1p(price), np.nan)
    out["price_missing"] = (~np.isfinite(out["price_log"])).astype("float64")

    out["is_complete"] = to_num(df["is_complete"]).to_numpy()
    for c in ["is_old_shop", "is_fashion_shop", "is_quality_shop", "is_mid_price_shop"]:
        out[c] = to_num(df[c]).to_numpy()

    out["score_band_num"] = parse_score_band(df["score_band"])
    out["onsale_num"] = parse_size_band(df["onsale_band"])
    out["follow_num"] = parse_size_band(df["follow_band"])
    out["onsale_missing"] = (~np.isfinite(out["onsale_num"])).astype("float64")

    # 店铺历史快照：batch == 上架批次 即"进入本批次之前"
    shop_ids = df["shop_id"].to_numpy()
    cum, hit, gmv, no_hist = tables.hist_at(shop_ids, cur_batch)
    out["cum_sku_n"] = cum
    out["hit_mid"] = hit
    out["gmv_n"] = gmv
    out["no_hist"] = no_hist

    reg = tables.register_batch(shop_ids)
    out["shop_age"] = cur_batch - reg
    out["shop_is_new"] = (cur_batch <= reg).astype("float64")

    # 类目趋势：demand_index 为批次前快照，supply_count 为本批次当期供给
    cate = df["cate_code"].to_numpy()
    d_cur = tables.demand(cate, cur_batch)
    d_prev = tables.demand(cate, cur_batch - 1)
    s_cur = tables.supply(cate, cur_batch)
    out["demand_cur"] = np.log1p(d_cur)
    out["demand_prev"] = np.log1p(d_prev)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["demand_delta"] = d_cur / np.where(d_prev > 0, d_prev, np.nan)
    out["supply_log"] = np.log1p(s_cur)

    out["demand_rank"] = pct_rank_within(d_cur, cur_batch)
    out["supply_rank"] = pct_rank_within(s_cur, cur_batch)
    out["supply_per_demand"] = np.log1p(np.where(d_cur > 0, s_cur / np.maximum(d_cur, 1.0), np.nan))

    bc = pd.DataFrame({"cate": cate, "shop": shop_ids, "b": cur_batch})
    out["cate_supply_batch"] = log1p_count_within(bc, ["cate", "b"])
    out["shop_supply_batch"] = log1p_count_within(bc, ["shop", "b"])

    out["n_attr_tokens"] = df["attr_vals"].map(lambda s: len(split_tokens(s))).to_numpy()
    out["attr_len"] = df["attr_vals"].str.len().to_numpy()
    return out, cate, shop_ids


def compute_token_lift(train_df, y_gain, prior):
    """属性 token 的平滑增益均值 + 词表（顺序完全确定，不依赖 set 遍历顺序）"""
    tok_cnt, tok_sum = {}, {}
    for s, g in zip(train_df["attr_vals"].to_numpy(), y_gain):
        for t in sorted(set(split_tokens(s))):
            tok_cnt[t] = tok_cnt.get(t, 0) + 1
            tok_sum[t] = tok_sum.get(t, 0.0) + g
    tok_lift = {
        t: (tok_sum[t] + prior * SMOOTH_TOK) / (tok_cnt[t] + SMOOTH_TOK) for t in tok_cnt
    }
    top_tokens = [
        t for t, c in sorted(tok_cnt.items(), key=lambda kv: (-kv[1], kv[0])) if c >= TOKEN_MIN_COUNT
    ]
    top_tokens = top_tokens[:TOKEN_CAP]
    tok_ids = ["tok_%d" % i for i in range(len(top_tokens))]
    tok_count_map = {t: i for i, t in enumerate(top_tokens)}
    return tok_lift, tok_ids, tok_count_map


def add_text_features(out, df, tok_lift, tok_ids, tok_count_map):
    """把 token 增益统计摊到每件商品上；返回稀疏 one-hot 矩阵 (n, len(tok_ids))"""
    toks = [split_tokens(s) for s in df["attr_vals"].to_numpy()]
    n = len(toks)
    mean_l, max_l, min_l = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for i, ts in enumerate(toks):
        if not ts:
            continue
        vals = [tok_lift[t] for t in ts if t in tok_lift]
        if vals:
            mean_l[i] = float(np.mean(vals))
            max_l[i] = float(np.max(vals))
            min_l[i] = float(np.min(vals))
    out["tok_mean"] = mean_l
    out["tok_max"] = max_l
    out["tok_min"] = min_l
    out["tok_known_rate"] = [
        (sum(1 for t in ts if t in tok_lift) / len(ts)) if ts else np.nan for ts in toks
    ]
    mat = np.zeros((n, len(tok_ids)), dtype="float32")
    for i, ts in enumerate(toks):
        for t in ts:
            j = tok_count_map.get(t)
            if j is not None:
                mat[i, j] = 1.0
    return out, mat, tok_ids
