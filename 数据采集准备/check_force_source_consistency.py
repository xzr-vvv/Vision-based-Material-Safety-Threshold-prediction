# -*- coding: utf-8 -*-
"""核查 181 物体数据集的力值来源一致性:
1. f_min / f_max 来源池单一性(是否存在跨来源同物体对撞)
2. 同型转移物体的引用源是否也在库、是否同族
3. 同型异族未合并的漏网检查(f_min 不同值的近亲物体)
"""
import csv
import re
from collections import defaultdict

ROOT = r"E:\A-触觉机器学习"
fm = list(csv.DictReader(open(ROOT + r"\RGB_dataset\force_map.csv", encoding="utf-8-sig")))
lb = list(csv.DictReader(open(ROOT + r"\RGB_dataset\labels.csv", encoding="utf-8-sig")))
lbobj = {}
for r in lb:
    lbobj.setdefault(r["object_id"], r)

print("== 1. f_min 来源分布 ==")
src_min = defaultdict(int)
for r in fm:
    if r["f_min_label_N"]:
        src_min[r["label_source"]] += 1
for k, v in sorted(src_min.items(), key=lambda x: -x[1]):
    print(f"  {v:3d}  {k[:70]}")

print("\n== 2. f_max_basis 分布 ==")
src_max = defaultdict(int)
for r in fm:
    if r["f_max_label_N"]:
        src_max[r["f_max_basis"]] += 1
for k, v in sorted(src_max.items(), key=lambda x: -x[1]):
    print(f"  {v:3d}  {k[:70]}")

print("\n== 3. 同型转移物体引用核查 ==")
n = 0
for r in fm:
    if "同型" in r["label_source"]:
        n += 1
        s = r["label_source"]
        m = re.search(r"E\d+", s)
        oid = r["object_id"]
        cat = lbobj.get(oid, {}).get("category", "?")
        if m:
            ref = m.group(0)
            fam_ref = lbobj.get(ref, {}).get("object_family_id", "?")
            fam_oid = lbobj.get(oid, {}).get("object_family_id", "?")
            if ref not in lbobj:
                tag = "源不在库"
            elif fam_ref == fam_oid:
                tag = "同族OK"
            else:
                tag = "!!异族(泄漏风险)"
            print(f"  {oid}({cat}) <- {ref} [{tag}] {s[:60]}")
        else:
            print(f"  {oid}({cat}) <- (无可解析引用) {s[:60]}")
print(f"共 {n} 个同型转移")

print("\n== 4. 同族物体 f_min 一致性(族内不同值=冲突信号) ==")
fam_min = defaultdict(set)
fam_members = defaultdict(list)
for r in fm:
    oid = r["object_id"]
    if oid in lbobj:
        fam = lbobj[oid]["object_family_id"]
        fam_members[fam].append(oid)
        if r["f_min_label_N"]:
            fam_min[fam].add(float(r["f_min_label_N"]))
conflict = 0
for fam, vals in fam_min.items():
    if len(vals) > 1:
        conflict += 1
        print(f"  !! 族 {fam}: f_min 有多个值 {sorted(vals)}  成员={fam_members[fam]}")
print(f"多值族: {conflict} / {len(fam_members)} 族")

print("\n== 5. 跨来源同型对撞扫描(名称近似的物体, 不同 f_min) ==")
import unicodedata
def norm_name(n):
    return re.sub(r"[\s\-_()（）\d]+", "", unicodedata.normalize("NFKC", n)).lower()

by_name = defaultdict(list)
for r in fm:
    oid = r["object_id"]
    if oid in lbobj and r["f_min_label_N"]:
        nm = lbobj[oid].get("note", "") or ""
        by_name[norm_name(lbobj[oid].get("object_family_id", oid))].append(
            (oid, float(r["f_min_label_N"]), r["label_source"][:40]))
# 族名归一后如果合并了多个原族, 打印
merged = {k: v for k, v in by_name.items() if len({x[0] for x in v}) > 1}
hit = 0
for k, v in merged.items():
    vals = {x[1] for x in v}
    if len(vals) > 1:
        hit += 1
        print(f"  ?? 近似族 {k[:30]}: {[(x[0], x[1]) for x in v]}")
print(f"名称近似但 f_min 不同: {hit} 组")
