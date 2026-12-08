# -*- coding: utf-8 -*-
"""数据入口单点：读取、原始字符串列解析、batch 语义、同批次聚合。

下游模块一律不得自己再 parse 原始字符串列，也不得绕开这里直接按 batch 取历史表。

batch 语义（赛题 README §0，三套语义必须区分，混用即时间穿越）：
  1. shop_hist_monthly.batch = m  表示"进入批次 m 之前"的状态
     对 listing_batch=Bk 的商品，只能取 batch == Bk 那一行
  2. category_trend.demand_index.batch = m  由 m-1 批次整批结算算出，不含本批次销量
     对 Bk 取 batch == Bk 即"进入本批之前"；batch == Bk-1 用于算增速
  3. category_trend.supply_count.batch = m  是批次 m 的**当期**供给压力，含本批次商品
     对 Bk 取 batch == Bk，这是唯一被允许的"当期"字段，不得用来反推动销

确定性约束：本模块禁止任何未排序的集合遍历（set 的字符串遍历顺序随
PYTHONHASHSEED 变化），所有 dict 只做 O(1) 查表、不参与迭代产出顺序。
"""
import os

import numpy as np
import pandas as pd


def read_csv(data_dir, name):
    return pd.read_csv(
        os.path.join(data_dir, name), dtype=str, keep_default_na=False, encoding="utf-8-sig"
    )


def to_num(s):
    return pd.to_numeric(s, errors="coerce").astype("float64")


def batch_index(s):
    return s.str.extract(r"B(\d+)", expand=False).astype(float)


def parse_score_band(s):
    """'4.5-5.0' -> 4.5（取区间下界）；miss/空 -> nan"""
    out = np.full(len(s), np.nan)
    for i, v in enumerate(s.to_numpy()):
        v = v.strip()
        if not v or v == "miss":
            continue
        head = v.split("-")[0]
        try:
            out[i] = float(head)
        except ValueError:
            continue
    return out


def parse_size_band(s):
    """b00..b09 -> 0..9；miss/空 -> nan"""
    out = np.full(len(s), np.nan)
    for i, v in enumerate(s.to_numpy()):
        v = v.strip().lower()
        if not v or v == "miss":
            continue
        if v.startswith("b") and v[1:].isdigit():
            out[i] = float(int(v[1:]))
    return out


def parse_rate_band(s):
    """'00-05%' -> 区间中点 2.5；'无历史'/空 -> nan"""
    out = np.full(len(s), np.nan)
    for i, v in enumerate(s.to_numpy()):
        v = v.strip().replace("%", "")
        if not v or v == "无历史":
            continue
        try:
            nums = [float(p) for p in v.split("-") if p != ""]
        except ValueError:
            continue
        if len(nums) == 2:
            out[i] = (nums[0] + nums[1]) / 2.0
        elif len(nums) == 1:
            out[i] = nums[0]
    return out


def split_tokens(s):
    if not s:
        return []
    for ch in ["；", ";", "，", ",", "、"]:
        s = s.replace(ch, "；")
    return [t.strip() for t in s.split("；") if t.strip()]


def pct_rank_within(values, groups):
    """组内百分比秩（含 nan 保持 nan），用于把绝对计数变成可跨批次比较的相对量"""
    return pd.Series(values).groupby(pd.Series(groups)).rank(pct=True).to_numpy()


def log1p_count_within(frame, key_cols):
    """按 key_cols 分组的同组件数，取 log1p"""
    return np.log1p(frame.groupby(key_cols)[key_cols[0]].transform("size").to_numpy())


class Tables:
    """一次性读入并预解析历史表，避免每个特征块重复 parse。

    只提供查表方法；不暴露原始 DataFrame，防止下游绕过 batch 语义。
    """

    def __init__(self, data_dir):
        self.data_dir = data_dir
        self._hist = self._load_hist(read_csv(data_dir, "shop_hist_monthly.csv"))
        self._demand, self._supply = self._load_trend(read_csv(data_dir, "category_trend.csv"))
        self._reg = self._load_shop(read_csv(data_dir, "shop.csv"))

    @staticmethod
    def _load_hist(hist):
        cum = to_num(hist["cum_sku"]).to_numpy()
        hit = parse_rate_band(hist["hit_rate_band"])
        gmv = to_num(hist["gmv_band"]).to_numpy()
        no_hist = (hist["hit_rate_band"].str.strip() == "无历史").astype("float64").to_numpy()
        keys = hist["shop_id"].to_numpy()
        batches = batch_index(hist["batch"]).to_numpy()
        out = {}
        for k, b, c, h, g, n in zip(keys, batches, cum, hit, gmv, no_hist):
            out[(k, b)] = (c, h, g, n)
        return out

    @staticmethod
    def _load_trend(trend):
        demand = to_num(trend["demand_index"]).to_numpy()
        supply = to_num(trend["supply_count"]).to_numpy()
        cate = trend["cate_code"].to_numpy()
        bnum = batch_index(trend["batch"]).to_numpy()
        d, s = {}, {}
        for c, b, dv, sv in zip(cate, bnum, demand, supply):
            d[(c, b)] = dv
            s[(c, b)] = sv
        return d, s

    @staticmethod
    def _load_shop(shop):
        reg = batch_index(shop["register_batch"]).to_numpy()
        return dict(zip(shop["shop_id"].to_numpy(), reg))

    def hist_at(self, shop_ids, batches):
        """对每个 (shop_id, 进入本批之前) 取历史快照，返回四列数组"""
        n = len(shop_ids)
        cum = np.full(n, np.nan)
        hit = np.full(n, np.nan)
        gmv = np.full(n, np.nan)
        no_hist = np.full(n, np.nan)
        for i, (k, b) in enumerate(zip(shop_ids, batches)):
            v = self._hist.get((k, b))
            if v is not None:
                cum[i], hit[i], gmv[i], no_hist[i] = v
        return cum, hit, gmv, no_hist

    def demand(self, cates, batches):
        return np.array([self._demand.get((c, b), np.nan) for c, b in zip(cates, batches)],
                        dtype="float64")

    def supply(self, cates, batches):
        return np.array([self._supply.get((c, b), np.nan) for c, b in zip(cates, batches)],
                        dtype="float64")

    def register_batch(self, shop_ids):
        return np.array([self._reg.get(s, np.nan) for s in shop_ids], dtype="float64")
