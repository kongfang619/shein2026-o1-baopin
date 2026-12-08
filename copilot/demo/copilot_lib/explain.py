# -*- coding: utf-8 -*-
"""把一份判决渲染成运营能直接照着干活的报告。

两条轴分开算，不许混：
  【机会】 能不能爆 —— 只看排序头（rank_score 的批内分位）+ 店铺历史 + 类目趋势
  【合规/成本】 能不能上 —— 只看外部证据（法规门槛、按件费用）
最终建议 = 合规/成本 优先于机会；合规不过，机会分再高也不放行。

证据 → 判决的作用规则只有 4 条，全部写死在这里，可逐条审计：
  RX1 合规门槛：命中 ≥2 条 subtype=compliance_gate 且 effect=flag_reject 的外部证据 → 驳回待资质
  RX2 成本打穿：按件固定费用（subtype=cost）/ 参考价 ≥ 0.5 → 复核定价后再放行（不改爆品判断，但阻止"直接放行"）
  RX3 风格降温：命中 style/scene 证据且其 verdict=推翻（方向为降温）→ 机会分 -10，不改判决
  RX4 无命中：外部证据未覆盖本品 → 建议 = 模型判决，并显式写明"外部证据未参与"
"""
from copilot_lib import evidence as ev

RX_COMPLIANCE_MIN_HITS = 2
RX_COST_BLOCK = 1.0   # 固定费用 ≥ 货值：此时价格结构已经无法吸收，才允许改判
RX_COST_WARN = 0.3    # 0.3~1.0 只提示，不改判（数据里没有目的国字段，不能对全库判死）
RX_STEP = 10          # 单条风格/场景/品类证据对机会分的作用幅度
RX_CAP = 10           # 机会分的净调整封顶（正负都封）


def _tokens_of(e):
    return set((e.get("applies_to") or {}).get("tokens") or [])


def opportunity_delta(hits):
    """风格/场景/品类证据对机会分的净影响。

    两条纪律（对应 E18 / E20）：
      1) 若同一组属性词上同时有『采纳』与『存疑』两条证据，采纳的那条不计分——
         只引用对自己有利的一方属于选择性取证；
      2) 净调整封顶 ±RX_CAP：外部宏观信息只允许微调品类水位，不允许把一件低分商品
         说成有机会（层级谬误）。
    """
    boost, cool, conflict = [], [], []
    for h in hits:
        e = h["evidence"]
        eff = e.get("effect")
        if eff == "boost":
            boost.append(e)
        elif eff == "cool":
            cool.append(e)
    for h in hits:
        e = h["evidence"]
        if e.get("verdict") == "存疑":
            t = _tokens_of(e)
            for b in boost:
                if t & _tokens_of(b) and b not in conflict:
                    conflict.append(b)
    raw = RX_STEP * (len(boost) - len(conflict)) - RX_STEP * len(cool)
    net = max(-RX_CAP, min(RX_CAP, raw))
    return {"raw": raw, "net": net,
            "boost": [e["id"] for e in boost],
            "cool": [e["id"] for e in cool],
            "cancelled": [e["id"] for e in conflict]}


def _pct(rank_scores, i):
    v = float(rank_scores[i])
    return round(float((rank_scores < v).mean()) * 100, 1)


def analyse(ctx, item, entries, sets, reason_checks):
    hits = ev.match(item, entries)
    burden = ev.burden(item, hits)

    gate_hits = [h for h in hits
                 if h["evidence"].get("subtype") == "compliance_gate"
                 and h["evidence"].get("effect") == "flag_reject"]
    cost_hits = [h for h in hits if h["evidence"].get("subtype") == "cost"]

    rs = ctx.rank_score()
    opp_pct = _pct(rs, item["_row"])
    delta = opportunity_delta(hits)
    opp = {"rank_score": item["rank_score"], "pct": opp_pct,
           "adjust": delta["net"], "delta": delta, "notes": []}
    if delta["boost"]:
        opp["notes"].append("机会加分候选：%s" % "、".join(delta["boost"]))
    if delta["cool"]:
        opp["notes"].append("机会降温证据：%s" % "、".join(delta["cool"]))
    if delta["cancelled"]:
        opp["notes"].append("被『存疑』抵消、不予计分：%s（避免只引用有利一方）"
                            % "、".join(delta["cancelled"]))
    if delta["net"] != delta["raw"]:
        opp["notes"].append("净调整已按 ±%d 封顶（原 %+d）" % (RX_CAP, delta["raw"]))
    opp["score"] = round(max(0.0, min(100.0, opp_pct + delta["net"])), 1)

    block_gate = len(gate_hits) >= RX_COMPLIANCE_MIN_HITS
    ratio = burden["ratio"] if burden else None
    block_cost = bool(ratio is not None and ratio >= RX_COST_BLOCK)

    comp = {"status": "通过", "fired": [], "warns": [],
            "block_gate": block_gate, "block_cost": block_cost}
    if block_gate:
        comp["fired"].append({
            "rule": "RX1",
            "why": "命中 %d 条合规门槛证据（%s）"
                   % (len(gate_hits), "、".join(h["evidence"]["id"] for h in gate_hits)),
            "detail": "；".join("%s：%s" % (h["evidence"]["id"], h["evidence"].get("effect_note", ""))
                               for h in gate_hits)})
    if block_cost:
        comp["fired"].append({
            "rule": "RX2",
            "why": "按件固定费用 %.1f / 参考价 %.2f = %.2f ≥ %.1f（来源 %s）"
                   % (burden["fee"], burden["price"], ratio, RX_COST_BLOCK, burden["evidence_id"]),
            "detail": "data_dictionary 未标注 price 币种，且数据里没有目的国字段；"
                      "本判据只在『走欧盟 B2C 直邮且费用已超过货值』这一条件下成立。"})
    elif ratio is not None and ratio >= RX_COST_WARN:
        comp["warns"].append({
            "rule": "RX2-提示",
            "why": "按件固定费用 %.1f / 参考价 %.2f = %.2f（%.1f 以下只提示，不改判）"
                   % (burden["fee"], burden["price"], ratio, RX_COST_BLOCK),
            "detail": "先确认目的市场；若确为欧盟直邮，该价位需要重新核算定价，但不足以据此驳回。"})
    if block_gate and block_cost:
        comp["status"] = "未通过（资质门槛 + 到岸成本）"
    elif block_gate:
        comp["status"] = "未通过（缺资质/检测）"
    elif block_cost:
        comp["status"] = "未通过（到岸成本超过货值）"
    elif comp["warns"]:
        comp["status"] = "通过（附成本提示）"

    base = "建议放行" if item["model_allow"] else "建议驳回"
    if block_gate:
        verdict = "驳回待资质"
    elif block_cost:
        verdict = "复核定价后再放行"
    else:
        verdict = base
    changed = block_gate or block_cost

    if not hits:
        rx4 = "外部证据未覆盖本品（类目 %s / 属性词 %s），建议完全来自模型判决。" % (
            item["cate_code"], "、".join(item["tokens"][:4]) or "无")
    else:
        rx4 = None

    return {"hits": hits, "burden": burden, "reg_hits": gate_hits,
            "cost_hits": cost_hits, "opportunity": opp, "compliance": comp, "verdict": verdict,
            "baseline_verdict": base, "changed_by_evidence": changed, "rx4": rx4}


def _bar(p, width=18):
    k = int(round(float(p) * width))
    return "█" * k + "·" * (width - k)


def render(ctx, item, rep, reason_checks, entries):
    L = []
    A = L.append
    f = item["feats"]
    r = item["rule"]

    A("=" * 78)
    A("选品 Copilot 判决单   商品 %s   类目 %s / %s   批次 %s   店铺 %s"
      % (item["item_id"], item["cate_code"], f["cate_group"], item["listing_batch"], item["shop_id"]))
    A("=" * 78)
    A("")
    A("【1】最终建议：%s%s" % (rep["verdict"],
                            "" if not rep["changed_by_evidence"]
                            else "   ← 外部证据参与了最终建议，模型基线是「%s」"
                                 % rep["baseline_verdict"]))
    A("     模型基线判决：%s（margin=%+.4f，<0 倾向放行）" % (rep["baseline_verdict"], item["margin"]))
    if rep["rx4"]:
        A("     注：" + rep["rx4"])
    A("")

    A("【2】三层判决口径（同一件商品，三条路径并列，不混用）")
    A("     地板（fulfillment_mode 单字段）：%s  → %s"
      % (item["floor"]["mode"], "放行" if item["floor"]["allow"] else "驳回"))
    A("     规则版（14 条冻结触发表，TAU=%.2f）：%s" % (r["threshold"], "放行" if r["allow"] else "驳回"))
    A("     模型版（五分类期望代价，提交路径）：%s" % ("放行" if item["model_allow"] else "驳回"))
    A("")

    A("【3】五类概率与期望代价")
    for t in ("S", "A", "B", "C", "D"):
        A("     p%-1s %s %.4f" % (t, _bar(item["proba"][t]), item["proba"][t]))
    A("     E[cost|放行] = %.4f    E[cost|驳回] = %.4f    margin = %+.4f"
      % (item["cost"]["allow"], item["cost"]["reject"], item["margin"]))
    A("     判别式：12·pS + 8·pA = %.4f   vs   3·pC + 4·pD = %.4f"
      % (12 * item["proba"]["S"] + 8 * item["proba"]["A"],
         3 * item["proba"]["C"] + 4 * item["proba"]["D"]))
    A("")

    A("【4】规则触发明细（TRIGGER_FEATS 三条，逐条列出是否在表内、是否越过 TAU）")
    for h in r["hits"]:
        if not h["in_table"]:
            A("     %-12s = %-10s 组=%s   [不在冻结表内]"
              % (h["feature"], h["value"], h["group"]))
            continue
        mark = "命中并改写判决" if h["flipped"] else ("越过阈值但未改判" if h["fired"] else "未越阈值")
        A("     %-12s = %-10s 组=%s  g=%+.4f  %-16s %s"
          % (h["feature"], h["value"], h["group"], h["g"], mark,
             "（g>TAU 放行 / g<-TAU 驳回）"))
    if not r["fired"]:
        A("     → 三条触发均未越过 TAU：规则版判决等于地板判决（未得分歧）")
    A("")

    A("【5】单字段反事实（把该字段换成它在本批的众数/中位数后的 margin 变化）")
    A("     %-16s %-18s → %-18s %+9s  %s" % ("字段", "本品取值", "本批典型值", "Δmargin", "方向"))
    for a in item["_attrib"]["top"]:
        direction = "原值偏放行" if a["d_margin"] > 0 else "原值偏驳回"
        A("     %-16s %-18s → %-18s %+9.4f  %s"
          % (a["feature"], str(a["from"])[:18], str(a["to"])[:18], a["d_margin"], direction))
    A("     注：单字段替换的敏感性，不是因果效应，也不可加总。")
    A("")

    A("【6】站内关键字段")
    A("     合作模式=%s  店铺层级=%s  供应商层级=%s  地区=%s"
      % (f["mode"], f["shop_level"], f["supplier_layer"], f["supplier_region"]))
    A("     评分带=%s(%.2f)  在售带=%s  关注带=%s  价格=%s%s"
      % (f["score_band"], f["score_n"] or float("nan"), f["onsale_band"], f["follow_band"],
         f["price"] or "（缺失）", "" if f["has_price"] or not f["price"] else "（无比价）"))
    A("     店铺历史（进入本批之前）：cum_sku=%s  hit_rate=%s  档=%s  GMV带=%s%s"
      % (item["hist"]["cum_sku"], item["hist"]["hit_rate"], item["hist"]["hit_b"],
         item["hist"]["gmv_band"], "  ← 冷启动池" if item["hist"]["cold_pool"] else ""))
    A("     类目趋势（B05=进入本批之前）：demand=%.1f  上批=%.1f  环比=%.2f 当期供给=%.0f"
      % (item["trend"]["demand_cur"], item["trend"]["demand_prev"],
         item["trend"]["demand_delta"], item["trend"]["supply_cur"]))
    A("     属性：n_attr_rows=%s  is_complete=%s  属性词=%s"
      % (f["n_attr_rows"], f["is_complete"],
         "、".join(item["tokens"][:10]) or "（零属性池）"))
    A("")

    A("【7】两条轴")
    opp = rep["opportunity"]
    A("     【机会】排序分 %.4f → 本批第 %s 百分位，调整后 %.1f / 100"
      % (opp["rank_score"], opp["pct"], opp["score"]))
    for n in opp["notes"]:
        A("            " + n)
    comp = rep["compliance"]
    A("     【合规/成本】%s" % comp["status"])
    for fr in comp["fired"]:
        A("            %s %s" % (fr["rule"], fr["why"]))
        A("               %s" % fr["detail"])
    for fr in comp.get("warns", []):
        A("            %s %s" % (fr["rule"], fr["why"]))
        A("               %s" % fr["detail"])
    A("")

    A("【8】站外证据（编号可回到 evidence.jsonl 逐条打开原文）")
    specific = [h for h in rep["hits"] if not h.get("always")]
    standing = [h for h in rep["hits"] if h.get("always")]
    if not specific:
        A("     无。本品没有命中任何【针对本品】的外部证据。")
    for h in specific:
        e = h["evidence"]
        A("     [%s] %s" % (e["id"], e["source_title"]))
        A("          命中理由：%s ｜ 判定：%s ｜ 作用：%s"
          % ("、".join(h["matched"]), e["verdict"], e.get("effect")))
        A("          %s" % e["source_url"])
        A("          它支持什么：%s" % e["claim"])
        A("          没有它会怎样：%s" % e["would_change_if_absent"])
        if e.get("verdict") == "推翻":
            A("          被推翻的原判断：%s" % e["initial_judgment"])
            A("          被什么推翻：%s" % e["overturned_by"])
    if standing:
        A("     ── 以下是常设要求，对所有跨境消费品都成立，不构成本品缺陷（不参与判决）：")
        for h in standing:
            A("        [%s] %s（%s）" % (h["evidence"]["id"], h["evidence"]["source_title"],
                                       h["evidence"].get("info_time", "")))
    if rep["burden"]:
        b = rep["burden"]
        A("     到岸成本试算：按件固定费用 %.1f ÷ 参考价 %.2f = %.2f（来源 %s）"
          % (b["fee"], b["price"], b["ratio"], b["evidence_id"]))
        A("     警告：data_dictionary 未标注 price 币种，此比值只能当量级参考。")
    A("")

    A("【9】12 类理由码核查（能查的说查到什么，不能查的直接说不能查）")
    for code, chk in reason_checks.items():
        A("     %s %-6s [%-9s] %s" % (code, chk["name"], chk["status"], chk["detail"]))
        if chk.get("top"):
            A("              近似品：%s" % "；".join("%s(%.2f)" % (t["item_id"], t["token_jaccard"])
                                                  for t in chk["top"]))
    A("")

    A("【10】可追问（复制下面任一条即可重判）")
    A("     python copilot/demo/copilot.py --data-dir %s --item %s --recheck R05"
      % (ctx.data_dir, item["item_id"]))
    A("     可用理由码：R01 素材完整性 / R03 类目错挂 / R05 重复铺货 / R06 价格异常 /")
    A("                 R07 资质缺失 / R09 尺码表 / R10 物流属性 / R12 其他")
    A("=" * 78)
    return "\n".join(L)
