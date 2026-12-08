# -*- coding: utf-8 -*-
"""检索证据链：加载、校验、按商品挂钩。

校验不是走过场——它是"没有记录的外部信息等于不存在"这条硬约束的执行点：
缺字段、verdict 非法、推翻条缺 initial_judgment/overturned_by、source_url 不是 http、
以及最要紧的一条：**片段里出现本赛题商品编号（H-######）一律判为商品级引用，直接报错**。
"""
import json
import os
import re

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PATH = os.path.abspath(os.path.join(_HERE, "..", "..", "evidence", "evidence.jsonl"))

REQUIRED = ["id", "ts", "query", "source_url", "fetched_at", "snippet",
            "claim", "would_change_if_absent", "verdict"]
OVERTURN_REQUIRED = ["initial_judgment", "overturned_by"]
VERDICTS = ("采纳", "推翻", "存疑")
SCOPES = ("style", "scene", "category", "regulation", "logistics", "fx", "ip")

_ITEM_ID = re.compile(r"H-\d{6}")
_LEVEL_WORDS = ("销量", "卖出", "销售了", "成交", "爆款榜", "畅销榜", "review count", "units sold")


def load(path=None, strict=True):
    path = path or DEFAULT_PATH
    if not os.path.exists(path):
        raise SystemExit("[FAIL] 证据链文件不存在：%s" % path)
    out, seen = [], set()
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            try:
                e = json.loads(line)
            except ValueError as ex:
                raise SystemExit("[FAIL] 第 %d 行不是合法 JSON：%s" % (ln, ex))
            problems = _problems(e, ln)
            if e.get("id") in seen:
                problems.append("id 重复：%s" % e.get("id"))
            seen.add(e.get("id"))
            if problems:
                msg = "证据链第 %d 行（%s）：" % (ln, e.get("id")) + "；".join(problems)
                if strict:
                    raise SystemExit("[FAIL] " + msg)
                raise SystemExit("[WARN] " + msg)
            out.append(e)
    return out


def _problems(e, ln):
    p = []
    for k in REQUIRED:
        if not str(e.get(k, "")).strip():
            p.append("缺字段 %s" % k)
    if e.get("verdict") not in VERDICTS:
        p.append("verdict 非法 %r" % e.get("verdict"))
    if e.get("verdict") == "推翻":
        for k in OVERTURN_REQUIRED:
            if not str(e.get(k, "")).strip():
                p.append("推翻条缺 %s" % k)
    url = str(e.get("source_url", ""))
    if not url.startswith("http"):
        p.append("source_url 不是 http(s)")
    if e.get("scope") and e["scope"] not in SCOPES:
        p.append("scope 非法 %r" % e.get("scope"))
    if e.get("macro_only") is not True:
        p.append("macro_only 必须为 true（本条须是风格/场景/品类/法规级，不得是单品数据）")
    # 只扫"原始材料"三个字段：claim / would_change_if_absent 是我自己的结论，
    # 里面合法地会出现「与销量无关」这类否定句，扫它们只会制造假警报。
    blob = " ".join(str(e.get(k, "")) for k in ("query", "snippet", "source_title"))
    if _ITEM_ID.search(blob):
        p.append("片段中出现赛题商品编号（%s）——等于商品级引用，禁止" % _ITEM_ID.search(blob).group())
    for w in _LEVEL_WORDS:
        if w in blob:
            p.append("片段含商品级销售措辞「%s」，需改写或降级" % w)
    return p


def audit(entries):
    n = len(entries)
    v = {k: sum(1 for e in entries if e["verdict"] == k) for k in VERDICTS}
    return {
        "total": n,
        "verdict": v,
        "overturned": [e["id"] for e in entries if e["verdict"] == "推翻"],
        "scopes": {s: sum(1 for e in entries if e.get("scope") == s) for s in SCOPES},
        "meets_20": n >= 20,
        "meets_5_overturned": v["推翻"] >= 5,
        "has_commercial_source": any("pinterest" in e["source_url"] or "trends" in e["source_url"]
                                     for e in entries),
    }


def _price_of(item):
    try:
        return float(str(item["feats"]["price"]).strip())
    except (TypeError, ValueError):
        return None


def match(item, entries):
    """把证据挂到商品上。只按 cate_code / attr token / 价格这几个字段匹配，不看任何个体表现。"""
    toks = set(item.get("tokens") or [])
    toks |= set(item.get("styles") or []) | set(item.get("scenes") or [])
    price = _price_of(item)
    hits = []
    for e in entries:
        a = e.get("applies_to") or {}
        codes = a.get("cate_codes") or []
        want = a.get("tokens") or []
        req = a.get("require_tokens") or []
        # require_tokens 是 AND 前置条件：例如"儿童玩具法规"只有在商品自己带
        # 儿童/年龄标注时才成立。少了这一层，成人的解压玩具也会被套上儿童玩具门槛。
        if req and not (toks & set(req)):
            continue
        why = []
        if a.get("always"):
            why.append("常设要求（对所有跨境消费品适用）")
        if item["cate_code"] in codes:
            why.append("类目 %s" % item["cate_code"])
        inter = sorted(toks & set(want))
        if inter:
            why.append("属性词 %s" % "、".join(inter))
        if a.get("always_with_price") and price is not None:
            why.append("有参考价")
        if not why:
            continue
        hits.append({"evidence": e, "matched": why, "price": price,
                     "always": bool(a.get("always"))})
    return hits


def burden(item, hits):
    """把『按件固定费用 / 参考价』算出来，供判决规则用；币种未知，只当量级。"""
    price = _price_of(item)
    if not price or price <= 0:
        return None
    for h in hits:
        q = h["evidence"].get("quant") or {}
        if q.get("kind", "").startswith("per_item_fee"):
            fee = float(q.get("duty") or 0) + float(q.get("handling") or 0)
            if fee > 0:
                return {"fee": fee, "price": price, "ratio": round(fee / price, 4),
                        "kind": q["kind"], "evidence_id": h["evidence"]["id"]}
    return None
