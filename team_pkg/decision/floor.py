# -*- coding: utf-8 -*-
"""单字段地板规则与决策代价换算 —— 全项目唯一实现。

赛题定义：`fulfillment_mode = 全托管` → 放行，其余 → 驳回，按定义记 0 分。
代价表来自赛题 cost_matrix.csv（S 驳回 12 / A 驳回 8 / B 两侧 2 / C 放行 3 / D 放行 4）。
决策模型必须以本模块为 offset 只学残差；Copilot 解释也引用这里，不许另写一份。

关键代数事实（后续所有分析都用到）：B 档放行与驳回同价，因此在期望代价里消掉，
放行当且仅当 `12*pS + 8*pA > 3*pC + 4*pD`。错杀 A 的代价是放过 C 的约 2.7 倍，
这就是决策侧天然极保守的原因。
"""
import numpy as np

TIERS = ("S", "A", "B", "C", "D")
COST_ALLOW = np.array([0.0, 0.0, 2.0, 3.0, 4.0])
COST_REJECT = np.array([12.0, 8.0, 2.0, 0.0, 0.0])
FLOOR_MODE = "全托管"
OTHER_GROUP = "非全托管"
TIE_EPS = 1e-6


def floor_allow(mode):
    """地板决策：全托管 → True（放行），其余 → False（驳回）"""
    return np.asarray(mode, dtype=object) == FLOOR_MODE


def floor_group(mode):
    """地板分组：地板唯一区分的就是这两组，触发表与消融都按它切。"""
    return np.where(floor_allow(mode), FLOOR_MODE, OTHER_GROUP)


def expected_costs(proba):
    """proba: (n,5) 按 TIERS 顺序的档位概率 → (放行期望代价, 驳回期望代价)"""
    p = np.asarray(proba, dtype="float64")
    return p @ COST_ALLOW, p @ COST_REJECT


def decide_from_proba(proba):
    """按期望代价取小者；差值落在死区内固定放行，保证跨平台两次运行逐字节一致。"""
    e_allow, e_reject = expected_costs(proba)
    margin = e_allow - e_reject
    allow = margin < -TIE_EPS
    return np.where(np.abs(margin) < TIE_EPS, True, allow)


def tier_index(tier):
    idx = {t: i for i, t in enumerate(TIERS)}
    return np.array([idx[t] for t in tier])


def per_item_cost(tier, allow):
    """诊断用：给定真值与决策，返回逐件代价（不参与评分，评分只走官方 evaluate.py）"""
    ti = tier_index(tier)
    return np.where(np.asarray(allow, dtype=bool), COST_ALLOW[ti], COST_REJECT[ti])


def cost_saving(tier):
    """把"驳回"改成"放行"省下的逐件代价 = 驳回代价 - 放行代价。

    B 档两边都是 2，所以在 S/A/B/C/D 上是 [12, 8, 0, -3, -4]——B 整档消失，
    这就是决策只由 pS/pA 与 pC/pD 决定的原因。
    """
    return (COST_REJECT - COST_ALLOW)[tier_index(tier)]


def mean_saving(tier):
    """一批真值下，放行相对驳回的期望代价节省（>0 该组应放行）。拟合触发表时用。"""
    return float(np.mean(cost_saving(tier)))
