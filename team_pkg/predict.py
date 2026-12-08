#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""O1 · 爆品早知道 —— 唯一提交入口。

调用方式（与赛题约定一致）:
    python3 predict.py --data-dir <数据目录> --out submission.csv

两个头严格正交，各自只有一份实现，本文件不含任何特征、代价或判决逻辑
（知识库 n4/n5 的单一真相表）：
  排序分  ← model.rank.build_score     （默认配置即生产方案，5 种子 ensemble 在内部完成）
  决策列  ← model.decision.build_decision（默认 mode="model"：地板作 offset，五分类算期望代价；
              mode="rule" 的地板 + 冻结触发表只作消融对照；两条路径都不读排序分也不读 proba）

约束（知识库 n6 可运行性九条）：只读 --data-dir、只写 --out、无网络、仅 CPU、
单线程、固定种子、输出确定；不 import 任何开发期工具或 Copilot 代码。
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model.decision import build_decision  # noqa: E402
from model.rank import build_score  # noqa: E402
from o1kit.io.schema import Tables, read_csv  # noqa: E402


def validate_output(test, sub):
    expect = set(test["item_id"].astype(str))
    got = sub["item_id"].astype(str)
    if len(got) != len(expect):
        raise SystemExit("[FAIL] 输出行数 %d 与测试集 %d 不一致" % (len(got), len(expect)))
    if got.duplicated().any():
        raise SystemExit("[FAIL] item_id 存在重复")
    if set(got) != expect:
        raise SystemExit("[FAIL] item_id 与测试集不完全一致")
    s = sub["score"].to_numpy(dtype="float64")
    if not np.isfinite(s).all():
        raise SystemExit("[FAIL] score 含 NaN/inf")
    if s.min() < 0.0 or s.max() > 1.0:
        raise SystemExit("[FAIL] score 越界: %.6f ~ %.6f" % (s.min(), s.max()))
    if not set(sub["decision"].unique()) <= {"放行", "驳回"}:
        raise SystemExit("[FAIL] decision 取值非法")


def build_submission(train, test, tables):
    """产三列待写盘 frame（只在内存里，不落盘），供 main 与等价性自检共用"""
    score = build_score(test, tables, train_df=train)
    allow = build_decision(test, tables)
    sub = pd.DataFrame(
        {
            "item_id": test["item_id"].to_numpy(),
            "score": np.clip(np.round(score, 4), 0.0, 1.0),
            "decision": np.where(allow, "放行", "驳回"),
        }
    )
    validate_output(test, sub)
    return sub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=".")
    ap.add_argument("--out", default="submission.csv")
    a = ap.parse_args()

    # 评委容器 locale 可能是纯 ASCII（LANG=C 且无 C.UTF-8）：此时 print 中文会抛
    # UnicodeEncodeError，进程非零退出在终评里直接记 0，所以不指望环境给对编码
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    tables = Tables(a.data_dir)
    train = read_csv(a.data_dir, "train.csv")
    test = read_csv(a.data_dir, "test.csv")

    sub = build_submission(train, test, tables)
    sub.to_csv(a.out, index=False, encoding="utf-8")
    try:
        print("已写入 %s（%d 行；score %.4f~%.4f；放行 %d 件）"
              % (a.out, len(sub), sub["score"].min(), sub["score"].max(),
                 int((sub["decision"] == "放行").sum())))
    except UnicodeEncodeError:
        print("wrote %s (%d rows; score %.4f~%.4f; allow %d)"
              % (a.out, len(sub), sub["score"].min(), sub["score"].max(),
                 int((sub["decision"] == "放行").sum())))


if __name__ == "__main__":
    main()
