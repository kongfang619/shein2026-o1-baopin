# -*- coding: utf-8 -*-
"""12 类标准审款理由（R01-R12）的逐条核查。

设计原则：**能查的就说查到了什么，不能查的直接说不能查**。
本包没有图片、标题、资质附件、图案，所以 R02/R04/R07/R08/R11 在站内一律不可验证——
把它们说成"已核查通过"就是编造。可查的只有四个（R01/R06/R10 + 两个代理 R05/R09）。

代理（proxy）与直接字段（field）必须区分：代理只能产出"线索"，不能产出"结论"。
"""
import numpy as np

from copilot_lib.core import REASON_VERIFIABILITY


def _tok_set(item):
    return set(item.get("tokens") or [])


def _jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


def _check_r01(item):
    n = str(item["feats"]["n_attr_rows"])
    if n == "-1":
        return {"status": "不适用", "detail": "n_attr_rows=-1 表示零属性池（半托管/自运营由商家自填属性），"
                                              "这是接单模式特征，不等价于素材缺失。R01 在本题无法据此判定。"}
    try:
        k = int(float(n))
    except ValueError:
        return {"status": "无法判定", "detail": "n_attr_rows 非数值：%r" % n}
    if k < 8:
        return {"status": "线索：偏薄", "detail": "n_attr_rows=%d（本批中位数 %d），属性条目偏少，"
                                              "建议人工核对主图/详情的素材数量。" % (k, item["_attr_median"])}
    return {"status": "未见异常", "detail": "n_attr_rows=%d（本批中位数 %d），属性条目不薄。"
                                        % (k, item["_attr_median"])}


def _check_r05(item, ctx, feat_sets):
    """重复铺货：用同店同批次的 attr token 近似度做代理。is_similar 恒为 0，不能直接查。

    只用"有区分度"的 token（剔除本批出现率 > 5% 的样板词，如 件 / 多色 / 无次要材质）：
    实测原做法会把样板词算进相似度，同店商品之间普遍 0.9+，代理完全失效——这是 PROCESS.md
    里被证伪的那个假设，代码在这里改正。
    """
    i = item["_row"]
    shop = item["shop_id"]
    batch = item["listing_batch"]
    mine = feat_sets["sel"][i]
    best = []
    for j, (s, b) in enumerate(feat_sets["shop_batch"]):
        if j == i or s != shop or b != batch:
            continue
        sim = _jaccard(mine, feat_sets["sel"][j])
        raw = _jaccard(_tok_set(item), feat_sets["tokens"][j])
        if sim > 0:
            best.append((sim, raw, feat_sets["ids"][j]))
    best.sort(reverse=True)
    if not best:
        return {"status": "代理：未命中",
                "detail": "同店同批次内没有任何『有区分度』的属性词重合；但这只说明属性层面没有近似品，"
                          "不等于不存在重复铺货（is_similar 在本包恒为 0、group_band 未下发）。",
                "top": []}
    top = [{"item_id": k, "token_jaccard": round(s, 3), "raw_jaccard": round(r, 3)}
           for s, r, k in best[:3]]
    if best[0][0] >= 0.6:
        return {"status": "代理：高度相似",
                "detail": "同店同批次内存在有区分度属性词重合度 %.2f 的商品（未剔除样板词时为 %.2f），"
                          "按 R05 需人工确认是否为重复铺货。" % (best[0][0], best[0][1]), "top": top}
    return {"status": "代理：弱相似",
            "detail": "同店同批次内最高有区分度重合度 %.2f（<0.6），作为 R05 的证据不足。" % best[0][0],
            "top": top}


def _check_r06(item):
    """价格异常：只靠分位会漏。实测 H-012615 价格 2063 对同类目中位 13.68（151 倍），
    却因为该类目样本里有几件更贵的，只落在 92 分位被判『未见异常』——所以要同时看
    『分位』与『相对中位数的倍数』，任一越界即命中。
    """
    pc = item.get("price_ctx") or {}
    if not item["feats"]["has_price"]:
        return {"status": "无法判定", "detail": "价格缺失（B05 实测 53.3% 的商品无站内比价，新品格外多），R06 无从比较。"}
    if pc.get("pct") is None:
        return {"status": "无法判定",
                "detail": "同类目同批次样本仅 %s 件，不足以构成价格分布，R06 只能转人工。"
                          % pc.get("n")}
    price = float(str(item["feats"]["price"]).strip())
    p, med, n = pc["pct"], pc["median"], pc["n"]
    ratio = (price / med) if med and med > 0 else None
    base = "价格 %.2f，同类目同批次 %d%% 分位（n=%d，中位 %.2f" % (price, round(p * 100), n, med)
    base += "，为中位数的 %.1f 倍）" % ratio if ratio else "）"
    if p >= 0.95 or (ratio and ratio >= 10):
        return {"status": "命中", "detail": base + "：高于同类目常态，按 R06 需人工确认是否标错价或引流。"}
    if p <= 0.05 or (ratio and ratio <= 0.1):
        return {"status": "命中", "detail": base + "：显著低于同类目常态，疑似引流价。"}
    return {"status": "未见异常", "detail": base + "。"}


def _check_r09(item):
    toks = _tok_set(item)
    size_words = {"均码", "S", "M", "L", "XL", "XXL", "XS", "2XL", "3XL"} | \
                 {t for t in toks if t.endswith("Y") and t[:-1].isdigit()}
    garment = any(k in toks for k in ("卫衣", "连裤袜", "连衣裙", "T恤", "衬衫", "毛衣",
                                      "套头衫", "裤", "裙", "外套", "针织"))
    if not garment:
        return {"status": "不适用", "detail": "属性词中未见服饰类品类词，R09 不适用。"}
    hit = sorted(toks & size_words)
    if hit:
        return {"status": "代理：有尺码标注", "detail": "属性含尺码 token %s；但『有无目标市场尺码表』"
                                                  "需要附件，本包无附件字段。" % "、".join(hit)}
    return {"status": "代理：缺尺码标注", "detail": "服饰类但属性中未见任何尺码 token，建议人工核对尺码表。"}


def _check_r10(item):
    toks = _tok_set(item)
    liq = [t for t in toks if "含液体" in t or "液体" in t]
    sens = [t for t in toks if "运输敏感" in t and "非运输敏感" not in t]
    if liq:
        return {"status": "命中", "detail": "属性含「%s」：带电/带液体的物流属性申报必须与渠道一致，"
                                        "否则属于 R10。" % "、".join(liq)}
    if sens:
        return {"status": "命中", "detail": "属性含「%s」：运输敏感品，需核对渠道限制。" % "、".join(sens)}
    return {"status": "未见异常", "detail": "属性申报为「其他(非运输敏感品)」或未出现液体/敏感标记。"}


def check_all(item, ctx, feat_sets):
    """返回 12 条理由的核查结果（顺序固定 R01..R12）"""
    item = dict(item)
    item["_attr_median"] = feat_sets["attr_median"]
    item["_row"] = item["_row"]
    res = {}
    res["R01"] = _check_r01(item)
    res["R05"] = _check_r05(item, ctx, feat_sets)
    res["R06"] = _check_r06(item)
    res["R09"] = _check_r09(item)
    res["R10"] = _check_r10(item)
    for code in ("R02", "R03", "R04", "R07", "R08", "R11", "R12"):
        kind, why = REASON_VERIFIABILITY[code]
        res[code] = {"status": "无法验证" if kind == "unverified" else "仅代理",
                     "detail": why}
    return {code: {"code": code,
                   "name": (ctx.reasons.get(code) or {}).get("name", ""),
                   "desc": (ctx.reasons.get(code) or {}).get("desc", ""),
                   "verifiability": REASON_VERIFIABILITY[code][0],
                   **res[code]} for code in sorted(res)}


def build_sets(ctx):
    """一次性预计算 token 集合、样板词（出现率 >5%）与同店同批次索引"""
    from copilot_lib.core import _split_tokens
    tokens, ids, shop_batch = [], [], []
    df = {}
    for raw in ctx.test.itertuples(index=False):
        t = _split_tokens(getattr(raw, "attr_vals", ""))
        s = set(t)
        tokens.append(s)
        for w in s:
            df[w] = df.get(w, 0) + 1
        ids.append(str(raw.item_id))
        shop_batch.append((str(raw.shop_id), str(raw.listing_batch)))
    n = max(1, len(tokens))
    boiler = {w for w, c in df.items() if c / float(n) > 0.05}
    sel = [s - boiler for s in tokens]
    vals = [int(float(v)) for v in ctx.test["n_attr_rows"] if str(v) != "-1"]
    return {"tokens": tokens, "sel": sel, "boilerplate": sorted(boiler),
            "ids": ids, "shop_batch": shop_batch,
            "attr_median": int(np.median(vals)) if vals else 0}
