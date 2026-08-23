# -*- coding: utf-8 -*-
r"""为单指力传感器控制器补显式 f_max 单指列 (20260823, 用户确认)

背景: 用户机械臂(单指力传感器)读数=单指法向力 F_single。f_max 主列为两指合力语义,
单指值此前只埋在 note 文本里, 人肉解析易踩 2 倍坑(把合力当单指用会 2 倍危险高估)。

改动(纯增量加列, 不动任何现有数值):
- RGB_dataset/labels.csv:   新增 f_max_single_finger_N = f_max_measured_N / 2
- RGB_dataset/force_map.csv: 新增 f_max_single_N       = f_max_total_N / 2 (与 f_min_single_N 对称)
交付包 objects.csv 同名列由 build_delivery.py 重新生成。

口径说明(README §4 同步声明):
- 39 个文献换算物体: 单指列 == 文献原始单接触报告值(f_max_label_N), 数学一致;
- 3 个夹持口径未确认物体(E026/E073/E074) + 2 个 FEA 近似(FRA002/FRA003):
  主列保守按合力, 单指列 = 主列/2, 仍是保守方向(实际阈值只会更高不会更低)。
"""
import csv

ROOT = r"E:\A-触觉机器学习"


def half(v):
    if not v.strip():
        return ""
    s = f"{float(v) / 2.0:.4f}".rstrip("0").rstrip(".")
    return s or "0"


def patch(path, src_col, new_col, after_col):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        rows = list(rd)
        fields = list(rd.fieldnames)
    assert src_col in fields, f"{path}: missing {src_col}"
    assert new_col not in fields, f"{path}: {new_col} already exists"
    fields.insert(fields.index(after_col) + 1, new_col)
    for r in rows:
        r[new_col] = half(r[src_col])
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    filled = sum(1 for r in rows if r[new_col])
    print(f"{path}\n  +{new_col} (after {after_col}), filled={filled}/{len(rows)} rows")


if __name__ == "__main__":
    patch(ROOT + r"\RGB_dataset\labels.csv",
          "f_max_measured_N", "f_max_single_finger_N", "f_max_measured_N")
    patch(ROOT + r"\RGB_dataset\force_map.csv",
          "f_max_total_N", "f_max_single_N", "f_max_semantics")
