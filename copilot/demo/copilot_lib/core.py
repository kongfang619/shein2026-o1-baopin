# -*- coding: utf-8 -*-
"""Copilot 只读复用层：把 team_pkg 的判决翻成可审计的字段级明细。

本模块**不改 dist/team_pkg 一行**，只 sys.path 后 import。判决口径全部沿用单一实现：
  代价表与地板      ← decision/floor.py（COST_ALLOW / COST_REJECT / floor_allow）
  五分类概率与判决  ← model/decision.py（predict_proba / decide_from_proba）
  规则触发表与阈值  ← model/decision.py（TRIGGERS / TAU / TRIGGER_FEATS）
  排序分            ← model/rank.py（build_score）

Copilot 唯一新增的是"中间量"：规则循环里每一条命中（g 值、是否越过 TAU、是否
真的改了判决），以及反事实重判。为保证这份新增没有偷偷改口径，selfcheck() 会把
本模块的判决与 team_pkg 官方 build_decision 逐行比对，不一致即报错。
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True  # 不在 team_pkg 里留 __pycache__

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
TEAM_PKG = os.path.join(ROOT, "dist", "team_pkg")
if TEAM_PKG not in sys.path:
    sys.path.insert(0, TEAM_PKG)

from decision.floor import COST_ALLOW, COST_REJECT, TIERS, floor_allow  # noqa: E402
from features import decision_only  # noqa: E402
from model.decision import (TAU, TRIGGER_FEATS, TRIGGERS,  # noqa: E402
                            build_decision, predict_proba)
from o1kit.io.schema import Tables, read_csv  # noqa: E402

FLOOR_MODE = "全托管"
OTHER_GROUP = "非全托管"
TIE_EPS = 1e-6

# 单字段理由码在本包数据里的可验证性。诚实分级，不假装全能：
#   field      —— 有直接字段可查
#   proxy      —— 只有间接代理字段，结论只能算线索
#   unverified —— 本包数据里没有对应字段，只能转人工
REASON_VERIFIABILITY = {
    "R01": ("field", "n_attr_rows / n_attr_types / is_complete"),
    "R02": ("unverified", "本包无图片字段（无图片 URL、无尺寸、无清晰度）"),
    "R03": ("proxy", "cate_code 与 attr_vals 品类词一致性"),
    "R04": ("unverified", "本包无标题字段"),
    "R05": ("proxy", "is_similar 恒为 0、group_band 未下发；只能用 attr token 近似度代理"),
    "R06": ("field", "price 与同类目同批次价格分布分位"),
    "R07": ("unverified", "本包无资质/认证字段，需外部法规证据 + 人工核验"),
    "R08": ("unverified", "本包无图案/版型信息"),
    "R09": ("proxy", "服饰类 attr_vals 是否含尺码 token"),
    "R10": ("field", "attr_vals 中的物流属性 token（含液体 / 运输敏感）"),
    "R11": ("unverified", "本包无成分表/洗涤标签文本"),
    "R12": ("unverified", "人工说明项"),
}

# 从 attr_vals 里认得的"风格 / 场景"词。只用于给外部证据做挂钩，不参与任何模型计算。
STYLE_TOKENS = ["波西米亚", "复古", "优雅", "休闲", "简约", "时尚", "运动",
                "Vintage复古", "Elegant优雅", "Casual休闲", "Simple简约", "Y2K"]
SCENE_TOKENS = ["派对", "返校季", "圣诞节", "节日", "日常", "婚礼", "万圣节", "情人节"]


def _split_tokens(v):
    if not v:
        return []
    v = str(v)
    for ch in ["；", ";", "，", ",", "、", "/", "|"]:
        v = v.replace(ch, "；")
    return [t.strip() for t in v.split("；") if t.strip()]


def batch_num(s):
    return pd.Series([s]).astype(str).str.extract(r"B(\d+)", expand=False).astype(float).iloc[0]


class Context:
    """一个数据目录下的全部只读上下文。"""

    def __init__(self, data_dir, verbose=True):
        self.data_dir = os.path.abspath(data_dir)
        self.verbose = verbose
        self.tables = Tables(self.data_dir)
        self.train = read_csv(self.data_dir, "train.csv")
        self.test = read_csv(self.data_dir, "test.csv")
        self.feat = decision_only.build(self.test, self.tables)
        self._view = None
        self._rule_allow = None
        self._rank = None

        self.baseline = self._opt_csv("baseline_scores.csv", "item_id")
        self.reasons = self._opt_csv("audit_reason_dict.csv", "code")
        self.reviews = self._opt_csv("human_review_sample.csv", "item_id")
        self._idx = {str(k): i for i, k in enumerate(self.test["item_id"].astype(str))}

        # 逐件用到的列先摊成 numpy：rule_trace 每行都要读，用 iloc 取出 4321 行会慢一个量级
        self._trig_cols = {f: self.feat[f].astype(str).to_numpy() for f in TRIGGER_FEATS}
        self._modes = self.feat["mode"].astype(str).to_numpy()
        self._price_groups = None

    def _opt_csv(self, name, key):
        path = os.path.join(self.data_dir, name)
        if not os.path.exists(path):
            return {}
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        return {str(r[key]): r.to_dict() for _, r in df.iterrows()}

    # ---------- 模型视图 ----------
    @property
    def view(self):
        """持有 5 个 booster，用来做单字段反事实；probA 与官方 predict_proba 对拍一致"""
        if self._view is None:
            from copilot_lib.model_view import ModelView
            self._view = ModelView(self.train, self.test, self.tables)
        return self._view

    def proba(self):
        return self.view.proba

    def rank_score(self):
        """排序头（~8s/次）。必须缓存：逐件取用时禁止重拟合，否则 O(n×8s)。"""
        if self._rank is None:
            from model.rank import build_score
            self._rank = build_score(self.test, self.tables, train_df=self.train)
        return self._rank

    def rule_allow(self):
        if self._rule_allow is None:
            self._rule_allow = build_decision(self.test, self.tables,
                                              train_df=self.train, mode="rule")
        return self._rule_allow

    # ---------- 明细 ----------
    def find(self, item_id):
        i = self._idx.get(str(item_id).strip())
        if i is None:
            raise KeyError("item_id %r 不在 test.csv（共 %d 件）" % (item_id, len(self.test)))
        return i

    def _price_groups_of(self):
        """(cate_code, listing_batch) → 已排序的参考价数组，供价格分位 O(log n) 查询"""
        if self._price_groups is None:
            p = pd.to_numeric(self.test["price"], errors="coerce")
            keys = list(zip(self.test["cate_code"], self.test["listing_batch"]))
            self._price_groups = {}
            for k, v in zip(keys, p.to_numpy()):
                self._price_groups.setdefault(k, []).append(v)
            self._price_groups = {k: np.sort(np.array([x for x in v if np.isfinite(x)]))
                                  for k, v in self._price_groups.items()}
        return self._price_groups

    def price_ctx(self, cate, batch, price):
        """同类目同批次的价格分布：R06 的价格异常只有相对同类目才有意义"""
        v = self._price_groups_of().get((cate, batch), np.array([]))
        try:
            p = float(str(price).strip())
        except ValueError:
            p = np.nan
        if len(v) == 0 or not np.isfinite(p):
            return {"n": int(len(v)), "pct": None, "median": None}
        lo = int(np.searchsorted(v, p, side="left"))
        return {"n": int(len(v)), "pct": round(lo / float(len(v)), 4),
                "median": round(float(np.median(v)), 2)}

    def rule_trace(self, i):
        """复现 _decide_rule 的循环并记录每一条命中。

        与官方实现的唯一差别：官方只留最后一个写入者的布尔值，这里把每一次命中都
        留下（特征名、分档值、组别、g 值、是否越过 TAU、是否真的改了判决）。
        selfcheck() 保证最终布尔值与官方逐行一致。
        """
        mode = self._modes[i]
        grp = FLOOR_MODE if mode == FLOOR_MODE else OTHER_GROUP
        at_floor = grp == FLOOR_MODE
        allow = at_floor
        hits = []
        for f in TRIGGER_FEATS:
            v = self._trig_cols[f][i]
            per = TRIGGERS.get((f, v))
            g = None if per is None else per.get(grp)
            fired = False
            flipped = False
            if g is not None:
                fired = (at_floor and g < -TAU) or ((not at_floor) and g > TAU)
                before = allow
                if at_floor and g < -TAU:
                    allow = False
                elif (not at_floor) and g > TAU:
                    allow = True
                flipped = allow != before
            hits.append({"feature": f, "value": v, "group": grp,
                         "g": None if g is None else round(float(g), 6),
                         "in_table": g is not None, "fired": bool(fired),
                         "flipped": bool(flipped)})
        return {"allow": allow, "floor_allow": at_floor, "group": grp,
                "threshold": TAU, "hits": hits,
                "fired": [h for h in hits if h["fired"]]}

    def trend(self, cate, batch_label):
        """类目三条趋势量，语义完全按 schema：demand 取批前、supply 取当期"""
        b = float(batch_num(batch_label))
        cur = float(self.tables.demand([cate], [b])[0])
        prev = float(self.tables.demand([cate], [b - 1])[0])
        sup = float(self.tables.supply([cate], [b])[0])
        return {"demand_cur": None if np.isnan(cur) else round(cur, 2),
                "demand_prev": None if np.isnan(prev) else round(prev, 2),
                "demand_delta": None if (np.isnan(cur) or np.isnan(prev) or prev <= 0)
                else round(cur / prev, 4),
                "supply_cur": None if np.isnan(sup) else round(sup, 2),
                "batch": batch_label}

    def item(self, item_id):
        i = self.find(item_id)
        raw = self.test.iloc[i]
        row = self.feat.iloc[i]
        iid = str(raw["item_id"])
        cate = str(raw["cate_code"])
        batch = str(raw["listing_batch"])

        p = self.proba()[i]
        e_allow = float(np.dot(p, COST_ALLOW))
        e_reject = float(np.dot(p, COST_REJECT))
        margin = e_allow - e_reject
        model_allow = bool(abs(margin) < TIE_EPS or margin < -TIE_EPS)

        cum = row["cum_sku"]
        toks = _split_tokens(raw.get("attr_vals", ""))
        feats = {
            "mode": str(row["mode"]), "shop_level": str(row["shop_level"]),
            "supplier_layer": str(row["supplier_layer"]),
            "score_band": str(raw["score_band"]),
            "score_n": None if pd.isna(row["score_n"]) else float(row["score_n"]),
            "onsale_band": str(raw["onsale_band"]), "follow_band": str(raw["follow_band"]),
            "fol_b": str(row["fol_b"]),
            "price": str(raw["price"]).strip(),
            "price_log": None if pd.isna(row["price_log"]) else round(float(row["price_log"]), 4),
            # 注意：team_pkg 的 decision_only 把这一列叫 price_missing，但它的值是
            # (isfinite & >0)，即 True = 有价。这里换成本义命名，避免把含义读反。
            "has_price": bool(row["price_missing"]),
            "n_attr_rows": str(raw["n_attr_rows"]), "n_attr_types": str(raw["n_attr_types"]),
            "is_complete": str(raw["is_complete"]), "is_similar": str(raw["is_similar"]),
            "is_fashion_shop": str(raw["is_fashion_shop"]),
            "is_old_shop": str(raw["is_old_shop"]),
            "is_mid_price_shop": str(raw["is_mid_price_shop"]),
            "shop_main_cate": str(raw["shop_main_cate"]),
            "supplier_region": str(raw["supplier_region"]),
            "cate_group": str(raw["cate_group"]),
            "demand_log": None if pd.isna(row["demand_log"]) else round(float(row["demand_log"]), 4),
            "demand_delta": None if pd.isna(row["demand_delta"]) else round(float(row["demand_delta"]), 4),
            "supply_log": None if pd.isna(row["supply_log"]) else round(float(row["supply_log"]), 4),
            "shop_batch_n": None if pd.isna(row["shop_batch_n"]) else round(float(row["shop_batch_n"]), 4),
            "cate_batch_n": None if pd.isna(row["cate_batch_n"]) else round(float(row["cate_batch_n"]), 4),
        }
        return {
            "item_id": iid, "_row": i, "cate_code": cate, "listing_batch": batch,
            "shop_id": str(raw["shop_id"]),
            "tokens": toks,
            "styles": [t for t in toks if t in STYLE_TOKENS],
            "scenes": [t for t in toks if t in SCENE_TOKENS],
            "attr_vals_raw": str(raw["attr_vals"]),
            "floor": {"mode": str(raw["fulfillment_mode"]),
                      "allow": bool(floor_allow([str(raw["fulfillment_mode"])])[0])},
            "proba": {t: float(p[k]) for k, t in enumerate(TIERS)},
            "cost": {"allow": round(e_allow, 4), "reject": round(e_reject, 4)},
            "margin": round(margin, 6), "model_allow": model_allow,
            "rank_score": round(float(self.rank_score()[i]), 4),
            "hist": {"cum_sku": None if pd.isna(cum) else float(cum),
                     "hit_rate": None if pd.isna(row["hit_rate"]) else float(row["hit_rate"]),
                     "hit_b": str(row["hit_b"]),
                     "gmv_band": None if pd.isna(row["gmv_band"]) else float(row["gmv_band"]),
                     "cold_pool": bool(pd.isna(cum))},
            "feats": feats,
            "trend": self.trend(cate, batch),
            "price_ctx": self.price_ctx(cate, batch, raw["price"]),
            "rule": self.rule_trace(i),
            "baseline": self.baseline.get(iid),
            "human_review": self.reviews.get(iid),
        }

    # ---------- 自检 ----------
    def selfcheck(self):
        """本模块的规则明细/模型判决 vs team_pkg 官方实现，逐行比对"""
        official_rule = self.rule_allow()
        mine = np.array([self.rule_trace(i)["allow"] for i in range(len(self.test))], dtype=bool)
        bad = int((mine != official_rule).sum())
        if bad:
            raise SystemExit("[FAIL] 规则明细与官方 mode='rule' 不一致 %d 行" % bad)

        p = self.view.proba
        off = predict_proba(self.train, self.test, self.tables)
        dp = float(np.max(np.abs(p - off)))
        if dp > 1e-9:
            raise SystemExit("[FAIL] booster 复算概率与官方 predict_proba 偏差 %.2e" % dp)

        official_model = build_decision(self.test, self.tables, train_df=self.train, mode="model")
        margin = p @ COST_ALLOW - p @ COST_REJECT
        mine_model = np.where(np.abs(margin) < TIE_EPS, True, margin < -TIE_EPS)
        bad2 = int((mine_model != official_model).sum())
        if bad2:
            raise SystemExit("[FAIL] 模型判决与官方 mode='model' 不一致 %d 行" % bad2)
        return {"rows": len(self.test), "rule_mismatch": bad,
                "model_mismatch": bad2, "proba_max_abs_diff": dp}


def jdump(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2)
