# -*- coding: utf-8 -*-
"""把决策头拆到"单字段反事实"：某字段换成它在本批的典型值时，margin 会走多远。

为什么不自己写特征/超参：全部 import 自 team_pkg 的 model/decision.py
（_matrix / _params / NUM_COLS / CAT_COLS / SEED / N_MODELS / ROUNDS），
训练循环与官方 predict_proba 逐字对应，构造后立即与官方概率对拍（见 assert_against）。

反事实的口径（必须在输出里讲清楚，否则就变成玄学归因）：
  对第 j 个字段，保留其余 25 个字段不动，只把第 j 个换成本批该字段的众数（分类）
  或中位数（数值），重算 margin = E[cost|放行] - E[cost|驳回]，取差值。
  这是一个**单字段替换的敏感性**，不是因果效应，也不是 Shapley 分解；
  线性可加性不成立，所以只用来回答"这个字段值到底把判决往哪边推了多少"。
"""
import numpy as np
import pandas as pd
import lightgbm as lgb

from decision.floor import COST_ALLOW, COST_REJECT
from features import decision_only
from model.decision import (CAT_COLS, N_MODELS, NUM_COLS, ROUNDS, SEED,  # noqa: E402
                            TIER_INDEX, _matrix, _params)


def _margin(p):
    return float(np.dot(p, COST_ALLOW) - np.dot(p, COST_REJECT))


class ModelView:
    def __init__(self, train_df, test_df, tables):
        f_tr = decision_only.build(train_df, tables)
        f_te = decision_only.build(test_df, tables)
        X_tr, X_te = _matrix(f_tr, f_te)
        y = train_df["tier"].map(TIER_INDEX).to_numpy()

        self.feat_names = list(NUM_COLS) + list(CAT_COLS)
        self.cat_labels = {}
        for k, c in enumerate(CAT_COLS):
            both = pd.concat([f_tr[c], f_te[c]], ignore_index=True).astype(str)
            self.cat_labels[len(NUM_COLS) + k] = list(pd.Categorical(both).categories)

        self.boosters = []
        acc = np.zeros((len(X_te), len(TIER_INDEX)))
        for k in range(int(N_MODELS)):
            b = lgb.train(_params(SEED + 1000 * k), lgb.Dataset(X_tr, label=y),
                          num_boost_round=ROUNDS)
            p = np.clip(b.predict(X_te), 1e-6, 1.0)
            acc += p / p.sum(axis=1, keepdims=True)
            self.boosters.append(b)
        self.X_te = X_te
        self.proba = acc / int(N_MODELS)

        # 参照值：分类取众数码，数值取中位数
        self.ref = np.empty(X_te.shape[1])
        for j in range(X_te.shape[1]):
            col = X_te[:, j]
            if j in self.cat_labels:
                self.ref[j] = float(pd.Series(col).mode().iloc[0])
            else:
                self.ref[j] = float(np.nanmedian(col))

    def _predict(self, x):
        acc = np.zeros(len(TIER_INDEX))
        for b in self.boosters:
            p = np.clip(b.predict(x.reshape(1, -1))[0], 1e-6, 1.0)
            acc += p / p.sum()
        return acc / len(self.boosters)

    def _label(self, j, v):
        if j in self.cat_labels:
            labs = self.cat_labels[j]
            k = int(round(float(v)))
            return labs[k] if 0 <= k < len(labs) else "?"
        if not np.isfinite(float(v)):
            return "缺失"
        return ("%.4f" % float(v)).rstrip("0").rstrip(".")

    def attrib(self, i, topk=6):
        x0 = self.X_te[i]
        m0 = _margin(self._predict(x0))
        rows = []
        for j, name in enumerate(self.feat_names):
            if np.isclose(x0[j], self.ref[j], equal_nan=True):
                continue
            x = x0.copy()
            x[j] = self.ref[j]
            d = _margin(self._predict(x)) - m0
            if abs(d) < 1e-9:
                continue
            rows.append({"feature": name, "from": self._label(j, x0[j]),
                         "to": self._label(j, self.ref[j]),
                         "d_margin": round(float(d), 4),
                         "flips": bool(np.sign(m0 + d) != np.sign(m0))})
        rows.sort(key=lambda r: -abs(r["d_margin"]))
        return {"margin": round(m0, 6), "top": rows[:topk], "n_fields": len(self.feat_names)}

    def assert_against(self, official_proba, atol=1e-9):
        d = float(np.max(np.abs(self.proba - official_proba)))
        if d > atol:
            raise SystemExit("[FAIL] booster 复算与官方 predict_proba 偏差 %.2e" % d)
        return d
