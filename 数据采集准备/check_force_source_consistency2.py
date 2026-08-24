# -*- coding: utf-8 -*-
"""在181物体数据集内核查力值来源构成(排除隔离区/未入库行)"""
import csv
from collections import defaultdict

ROOT = r"E:\A-触觉机器学习"
fm = list(csv.DictReader(open(ROOT + r"\RGB_dataset\force_map.csv", encoding="utf-8-sig")))
lb = list(csv.DictReader(open(ROOT + r"\RGB_dataset\labels.csv", encoding="utf-8-sig")))
lbobj = {}
for r in lb:
    lbobj.setdefault(r["object_id"], r)

fmin_src = defaultdict(int)
fmax_src = defaultdict(int)
trans_in_ds = []
for r in fm:
    oid = r["object_id"]
    if oid not in lbobj:
        continue
    if r["f_min_label_N"]:
        s = r["label_source"]
        if s == "ExpForce实测":
            fmin_src["ExpForce本物实测"] += 1
        elif "同型" in s:
            fmin_src["同型转移(复制ExpForce值)"] += 1
            trans_in_ds.append((oid, s[:55]))
        elif "近似" in s:
            fmin_src["!!近似转移(在库?)"] += 1
        else:
            fmin_src[s] += 1
    if r["f_max_label_N"]:
        b = r["f_max_basis"]
        if "近似" in b:
            fmax_src["FEA/文献近似"] += 1
        else:
            fmax_src["文献/国标实测(×2换算)"] += 1

print("== 181数据集内 f_min 来源 ==")
for k, v in sorted(fmin_src.items(), key=lambda x: -x[1]):
    print(f"  {v:3d}  {k}")
print(f"  合计 {sum(fmin_src.values())} 个有 f_min")
print("\n== 181数据集内 f_max 来源 ==")
for k, v in sorted(fmax_src.items(), key=lambda x: -x[1]):
    print(f"  {v:3d}  {k}")
print(f"  合计 {sum(fmax_src.values())} 个有 f_max")

print("\n== 在库的 20 个同型转移明细 ==")
for oid, s in trans_in_ds:
    cat = lbobj[oid].get("category", "?")
    print(f"  {oid}({cat})  {s}")
