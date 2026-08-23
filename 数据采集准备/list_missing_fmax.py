import csv, os, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

BASE = r"E:\A-触觉机器学习\RGB_dataset"
PREP = r"E:\A-触觉机器学习\数据采集准备"

fm = {}
with open(os.path.join(BASE, "force_map.csv"), encoding="utf-8-sig", newline="") as f:
    for r in csv.DictReader(f):
        fm.setdefault(r["object_id"], r)

print("=== 现有 f_max 记录格式示例(3条) ===")
for oid in ["E060", "E080", "FRA002"]:
    r = fm.get(oid, {})
    for k in ["f_max_label_N", "f_max_basis", "f_max_semantics", "f_max_total_N", "conversion_rule", "evidence"]:
        print(f"  {oid}.{k} = {r.get(k, '')[:120]}")
    print()

names = {}
for fn, key in [("objects_模板.csv", None)]:
    p = os.path.join(PREP, fn)
    if os.path.exists(p):
        with open(p, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        print(f"{fn} 列名:", list(rows[0].keys())[:15])
        for r in rows:
            oid = r.get("object_id", "")
            nm = r.get("object_name") or r.get("name") or r.get("名称") or ""
            if oid and nm:
                names[oid] = nm

p2 = os.path.join(PREP, "objects_已有安全阈值.csv")
if os.path.exists(p2):
    with open(p2, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    print("objects_已有安全阈值.csv 列名:", list(rows[0].keys())[:20])
    for r in rows:
        oid = r.get("object_id", "")
        nm = r.get("object_name") or ""
        if oid and nm:
            names.setdefault(oid, nm)

targets = ["FRA026","FRA027","FRA055","FRA028","FRA029","FRA030","FRA057","FRA067","FRA068","FRA069",
           "FRA070","FRA020","FRA021","FRA041","FRA042","FRA043","FRA044","FRA048","FRA049","FRA050",
           "FRA025","FRA051","FRA056","E038","E110","E013","E048","E049","E122","E009","E031","E022",
           "E025","E070","E071","E072","E087","E063","FRA035","FRA062","FRA004","FRA037","FRA008",
           "FRA033","FRA014","FRA015","FRA038","FRA060","FRA066","E046","E123","E039","E012",
           "FRA001","FRA031","E041","E116","E117","E118","E119","E120","FRA010","FRA011","FRA034",
           "E008","E108","FRA005","FRA006","FRA032","E020","E021"]
print("\n=== 候选物体名称 ===")
for oid in targets:
    print(f"  {oid} = {names.get(oid, '(无名称)')}")
