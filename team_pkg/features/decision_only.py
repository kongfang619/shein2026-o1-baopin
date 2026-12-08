# -*- coding: utf-8 -*-
"""决策头专用特征块：只用"零属性池里也拿得到"的信号。

零属性池（半托管 4224 + 自运营 3844）的 attr_vals 全空、n_attr_rows=-1，
所以这里刻意不碰任何属性文本，也不碰排序头的输出——两个头必须能独立消融。

所有分档用固定边界（不按当前批次的秩切），保证行序无关。
"""
import numpy as np
import pandas as pd

from o1kit.io.schema import batch_index, to_num

HIT_EDGES = [-2, -0.5, 4.9, 19.9, 39.9, 1e9]
HIT_LABELS = ["无历史", "0-5", "5-20", "20-40", "40+"]
FOLLOW_LABELS = ["无", "b00-b01", "b02-b03", "b04-b05", "b06-b07", "b08-b09"]


def _band_num(s):
    v = pd.to_numeric(s.str.strip().str.replace("b", "", regex=False), errors="coerce")
    return v.fillna(-1).to_numpy()


def build(df, tables):
    """返回决策头特征表（index 与 df 对齐，行序不变）"""
    df = df.reset_index(drop=True)
    out = pd.DataFrame(index=range(len(df)))

    # 合作模式：地板唯一的直接输入
    out["mode"] = df["fulfillment_mode"].astype(str).to_numpy()

    # 价格及其缺失模式（新品无比价 = 缺价）
    price = to_num(df["price"]).to_numpy()
    out["price_missing"] = np.isfinite(price) & (price > 0)
    out["price_log"] = np.where(out["price_missing"], np.log1p(price), np.nan)
    out["pm_b"] = np.where(out["price_missing"], "有价", "缺价")

    # 店铺历史快照：batch == 上架批次 即"进入本批之前"
    b = batch_index(df["listing_batch"]).to_numpy()
    cum, hit, gmv, no_hist = tables.hist_at(df["shop_id"].to_numpy(), b)
    out["cum_sku"] = cum
    out["hit_rate"] = hit
    out["gmv_band"] = gmv
    out["hit_b"] = pd.cut(pd.Series(np.where(np.isnan(hit), -1, hit)), HIT_EDGES,
                          labels=HIT_LABELS).astype(str).to_numpy()
    out["cum_b"] = pd.cut(pd.Series(np.where(np.isnan(cum), -1, cum)),
                          [-2, -0.5, 0.5, 1.5, 3.5, 8.5, 1e9],
                          labels=["无", "0", "1", "2-3", "4-8", "9+"]).astype(str).to_numpy()
    out["gmv_b"] = pd.cut(pd.Series(np.where(np.isnan(gmv), -1, gmv)),
                          [-2, -0.5, 4.5, 7.5, 9.5, 1e9],
                          labels=["无", "0-4", "5-7", "8-9", "10"]).astype(str).to_numpy()

    # 店铺 band（评分 / 在售 / 关注）
    out["onsale_n"] = _band_num(df["onsale_band"])
    out["follow_n"] = _band_num(df["follow_band"])
    out["fol_b"] = pd.cut(pd.Series(out["follow_n"]), [-2, -0.5, 1.5, 3.5, 5.5, 7.5, 9.5],
                          labels=FOLLOW_LABELS).astype(str).to_numpy()
    out["sale_b"] = pd.cut(pd.Series(out["onsale_n"]), [-2, -0.5, 1.5, 3.5, 5.5, 7.5, 9.5],
                           labels=FOLLOW_LABELS).astype(str).to_numpy()
    sn = pd.to_numeric(df["score_band"].str.strip().str.split("-").str[0], errors="coerce")
    out["score_n"] = sn.fillna(-1).to_numpy()
    out["score_n_b"] = pd.cut(pd.Series(out["score_n"]), [-2, -0.5, 3.99, 4.49, 5.49, 1e9],
                              labels=["无", "<4.0", "4.0-4.5", "4.5-5.0", "5.0+"]).astype(str).to_numpy()

    # 画像旗标
    out["shop_level"] = df["shop_level"].astype(str).to_numpy()
    out["supplier_layer"] = df["supplier_layer"].astype(str).to_numpy()
    for c in ["is_fashion_shop", "is_old_shop", "is_mid_price_shop"]:
        out[c] = to_num(df[c]).to_numpy()

    # 类目趋势与当期供给（demand 为批次前，supply 为当期，语义由 schema 固化）
    cate = df["cate_code"].to_numpy()
    out["demand_log"] = np.log1p(tables.demand(cate, b))
    prev = tables.demand(cate, b - 1)
    out["demand_delta"] = tables.demand(cate, b) / np.where(prev > 0, prev, np.nan)
    out["supply_log"] = np.log1p(tables.supply(cate, b))

    # 同批次聚合：转组内分位，避免推理时样本量变化导致尺度漂移
    df["_b"] = b
    shop_n = df.groupby(["shop_id", "_b"])["_b"].transform("size")
    cate_n = df.groupby(["cate_code", "_b"])["_b"].transform("size")
    out["shop_batch_n"] = np.log1p(shop_n.to_numpy())
    out["cate_batch_n"] = np.log1p(cate_n.to_numpy())
    return out
