#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AI 选品 Copilot —— 命令行 demo。

用法（评委 5 分钟路径）：
  1) 看一件商品怎么判：
     python copilot/demo/copilot.py --data-dir D:\\o1val --item H-013217
  2) 运营不信，按理由码重判一次（并留下可审计的例外记录）：
     python copilot/demo/copilot.py --data-dir D:\\o1val --item H-013217 --recheck R05 --operator 运营A
  3) 自检（判决口径是否与主赛道 team_pkg 逐行一致 + 证据链是否合规）：
     python copilot/demo/copilot.py --selfcheck
  4) 挑几个值得看的商品：
     python copilot/demo/copilot.py --data-dir D:\\o1val --list

只读复用 dist/team_pkg，不修改它，也不被它 import。
"""
import argparse
import json
import os
import sys
import time
import warnings

sys.dont_write_bytecode = True
# LightGBM 在 1 行预测上会刷 "sliced data" 提示，与判决无关，屏蔽掉以免干扰评委阅读
warnings.filterwarnings("ignore", message=".*sliced data.*")
warnings.filterwarnings("ignore", module="lightgbm.*")
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from copilot_lib import evidence as ev  # noqa: E402
from copilot_lib import explain as ex  # noqa: E402
from copilot_lib import reasons as rs  # noqa: E402
from copilot_lib.core import Context  # noqa: E402

RECORDS = os.path.abspath(os.path.join(_HERE, "..", "exceptions", "exceptions.jsonl"))


def _load_records():
    if not os.path.exists(RECORDS):
        return []
    out = []
    with open(RECORDS, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _prior(records, item):
    """历史例外：同品类 + 同理由码的既往人工决策，作为本次判断的先验提示"""
    return [r for r in records
            if r.get("cate_code") == item["cate_code"] and r.get("reason_code")]


def _write_record(rec):
    os.makedirs(os.path.dirname(RECORDS), exist_ok=True)
    with open(RECORDS, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def recheck(ctx, item, code, entries, sets, checks, operator, note):
    """按一个理由码重判：先查这个码在本包能不能验证，再说判决怎么动。"""
    code = code.upper()
    if code not in checks:
        raise SystemExit("[FAIL] 未知理由码 %r，可用：%s" % (code, " ".join(sorted(checks))))
    chk = checks[code]
    status = chk["status"]
    hit = status.startswith("命中") or status.startswith("代理：高度相似") or status.startswith("代理：缺尺码")
    unverifiable = chk["verifiability"] == "unverified"

    base = "放行" if item["model_allow"] else "驳回"
    if unverifiable:
        verdict = base
        outcome = "无法据此改判"
        advice = ("该理由在本包数据里没有可核字段（%s）。我能做的是：把 %s 的字段依据整理成人工核验清单，"
                  "但不会假装已经验过。" % (chk["detail"], code))
    elif hit and chk["verifiability"] == "field":
        verdict = "驳回"
        outcome = "转为驳回"
        advice = "该理由在字段上直接成立（%s），判决应改为驳回，并把整改要求写清。" % chk["detail"]
    elif hit:
        verdict = "驳回（待人工确认）"
        outcome = "代理线索成立，转人工确认后再驳回"
        advice = ("这是代理证据，不是直接字段（%s）。代理只能提出线索，不能单独定案："
                  "请运营按上面的近似品清单确认后，本次例外才生效。" % chk["detail"])
    else:
        verdict = base
        outcome = "驳回理由不成立，回到模型基线"
        advice = "该理由在字段上不成立（%s），不能作为驳回依据。" % chk["detail"]

    rec = {
        "id": "X%04d" % (len(_load_records()) + 1),
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "kind": "operator_recheck",
        "item_id": item["item_id"],
        "cate_code": item["cate_code"],
        "listing_batch": item["listing_batch"],
        "reason_code": code,
        "reason_name": chk["name"],
        "operator": operator or "未署名",
        "operator_note": note or "",
        "model_baseline_verdict": base,
        "model_margin": item["margin"],
        "reason_verifiability": chk["verifiability"],
        "reason_check_status": status,
        "reason_check_detail": chk["detail"],
        "counterfactual_verdict": verdict,
        "outcome": outcome,
        "evidence_ids": [h["evidence"]["id"] for h in ev.match(item, entries)],
        # 三态：字段直接确认 / 代理待确认 / 无法验证。把代理记成 confirmed 会高估证据强度。
        "decision_source": ("not_applicable" if unverifiable
                            else ("field_confirmed" if (hit and chk["verifiability"] == "field")
                                  else ("proxy_pending" if hit else "reason_not_substantiated"))),
        "review_condition": ("同类目 %s 再出现 %s 时，先提示本条例外" % (item["cate_code"], code)),
        "provenance": {"model": "model.decision mode=model (5 seeds ensemble)",
                       "rule_table": "mode=rule TRIGGERS(14) TAU=0.45",
                       "data_dir": ctx.data_dir,
                       "copilot_version": "2026-12-07"},
    }
    _write_record(rec)

    L = []
    L.append("-" * 78)
    L.append("追问重判：商品 %s  ← 理由码 %s %s（运营：%s）"
             % (item["item_id"], code, chk["name"], rec["operator"]))
    L.append("-" * 78)
    L.append(" 1) 这个理由码在本包能不能验证：%s" % {"field": "有直接字段",
                                            "proxy": "只有代理字段",
                                            "unverified": "没有对应字段"}[chk["verifiability"]])
    L.append("    核查结果：%s" % status)
    L.append("    明细：%s" % chk["detail"])
    if chk.get("top"):
        L.append("    近似品：%s" % "；".join("%s(重合度 %.2f)" % (t["item_id"], t["token_jaccard"])
                                          for t in chk["top"]))
    L.append(" 2) 判决怎么动：%s" % outcome)
    L.append("    模型基线：%s（margin=%+.4f）→ 按 %s 重看后：%s"
             % (base, item["margin"], code, verdict))
    L.append(" 3) %s" % advice)
    L.append(" 4) 已写入例外记录：%s" % RECORDS)
    L.append("    %s" % json.dumps({k: rec[k] for k in
                                   ("id", "operator", "counterfactual_verdict", "outcome",
                                    "review_condition")}, ensure_ascii=False))
    hist = [r for r in _load_records()[:-1]
            if r.get("cate_code") == item["cate_code"] and r.get("reason_code") == code]
    if hist:
        joined = "；".join("%s/%s→%s" % (r["id"], r["reason_code"], r["counterfactual_verdict"])
                          for r in hist[-3:])
        L.append(" 5) 同品类同类理由的历史例外 %d 条：%s" % (len(hist), joined))
    L.append("-" * 78)
    return "\n".join(L), rec


def cmd_list(ctx, entries, sets):
    """按三种看点分组给候选，方便评委挑一件走完判断。"""
    out_rows = []
    for i in range(len(ctx.test)):
        d = ctx.item(ctx.test["item_id"].iloc[i])
        rep = ex.analyse(ctx, d, entries, sets, {})
        out_rows.append({
            "item_id": d["item_id"], "cate": d["cate_code"], "mode": d["feats"]["mode"],
            "floor": d["floor"]["allow"], "model": d["model_allow"], "margin": d["margin"],
            "rank": d["rank_score"], "n_ev": len(rep["hits"]),
            "verdict": rep["verdict"], "changed": rep["changed_by_evidence"],
            "review": d["human_review"],
        })
    L = []

    def show(title, rows, note):
        L.append("")
        L.append("== %s ==" % title)
        L.append("   %-10s %-7s %-6s %-14s %8s %7s %5s  %s"
                 % ("item_id", "cate", "模式", "建议", "margin", "rank", "证据", note))
        for r in rows:
            L.append("   %-10s %-7s %-6s %-14s %+8.4f %7.4f %5d  %s"
                     % (r["item_id"], r["cate"], r["mode"], r["verdict"], r["margin"], r["rank"],
                        r["n_ev"],
                        ("人审:%s→%s" % (r["review"]["machine_verdict"], r["review"]["human_verdict"]))
                        if r["review"] else ""))

    changed = sorted([r for r in out_rows if r["changed"]], key=lambda r: -abs(r["margin"]))
    show("外部证据改变了建议（演示域外维度用这几件）", changed[:6], "命中证据越多越值得看")

    flip = sorted([r for r in out_rows if r["floor"] != r["model"]], key=lambda r: -abs(r["margin"]))
    show("模型推翻地板（演示『三层口径并列』用这几件）", flip[:6], "floor≠model")

    rev = sorted([r for r in out_rows if r["review"]],
                 key=lambda r: (r["review"]["machine_verdict"] == r["review"]["human_verdict"],
                                -abs(r["margin"])))
    show("带人审记录（演示例外闭环用这几件）", rev[:8], "machine→human")

    L.append("")
    L.append("共 %d 件；证据改变建议 %d 件，模型推翻地板 %d 件，带人审记录 %d 件。"
             % (len(out_rows), len(changed), len(flip), len(rev)))
    L.append("挑一件：python copilot/demo/copilot.py --data-dir %s --item <item_id>" % ctx.data_dir)
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=r"D:\o1val")
    ap.add_argument("--item", default=None)
    ap.add_argument("--recheck", default=None, help="理由码 R01..R12")
    ap.add_argument("--operator", default=None)
    ap.add_argument("--note", default=None)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--evidence-audit", action="store_true")
    ap.add_argument("--evidence", default=None, help="证据链路径（默认 copilot/evidence/evidence.jsonl）")
    a = ap.parse_args()

    entries = ev.load(a.evidence)

    if a.evidence_audit:
        print(json.dumps(ev.audit(entries), ensure_ascii=False, indent=2))
        return

    t0 = time.time()
    ctx = Context(a.data_dir)
    sets = rs.build_sets(ctx)

    if a.selfcheck:
        print("自检 1/2：判决口径 vs 主赛道 team_pkg")
        print("  ", ctx.selfcheck())
        print("自检 2/2：证据链")
        aud = ev.audit(entries)
        print("  ", json.dumps(aud, ensure_ascii=False))
        # 逐件跑一遍挂证据，确认没有一条证据是靠商品级数据挂钩的
        n_hit = sum(1 for i in range(len(ctx.test))
                    if ev.match(ctx.item(ctx.test["item_id"].iloc[i]), entries))
        print("   证据可挂钩的商品数：%d/%d" % (n_hit, len(ctx.test)))
        print("   耗时 %.1fs" % (time.time() - t0))
        return

    if a.list:
        print(cmd_list(ctx, entries, sets))
        print("  耗时 %.1fs" % (time.time() - t0))
        return

    if not a.item:
        raise SystemExit("[FAIL] 需要 --item（或用 --list 看候选）")

    item = ctx.item(a.item)
    item["_attrib"] = ctx.view.attrib(item["_row"])
    checks = rs.check_all(item, ctx, sets)

    if a.recheck:
        text, _ = recheck(ctx, item, a.recheck, entries, sets, checks, a.operator, a.note)
        print(text)
        return

    rep = ex.analyse(ctx, item, entries, sets, checks)
    if a.json:
        payload = {"item": {k: v for k, v in item.items() if not k.startswith("_")},
                   "attrib": item["_attrib"], "reason_checks": checks,
                   "analysis": {k: v for k, v in rep.items() if k != "hits"},
                   "evidence_hits": [{"id": h["evidence"]["id"], "matched": h["matched"],
                                      "effect": h["evidence"].get("effect")} for h in rep["hits"]]}
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
        return

    print(ex.render(ctx, item, rep, checks, entries))
    print("（本次判断耗时 %.1fs；判决口径与主赛道 team_pkg 一致，可用 --selfcheck 复核）"
          % (time.time() - t0))


if __name__ == "__main__":
    main()
