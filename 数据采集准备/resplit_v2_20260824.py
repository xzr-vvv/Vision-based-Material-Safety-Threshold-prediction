# -*- coding: utf-8 -*-
r"""评测协议 v2: 测试集分叶配额重切 + 开发池5折交叉验证 (20260824)

背景: v1 切分(20260821, md5哈希70/15/15 + 四叶覆盖修正)统计缺陷:
  - 测试集轻脆仅 1 族/1 物体 → 轻脆召回只有 0%/100% 两种取值(掷硬币)
  - 校准集重脆仅 1 族/3 物体 → 保形校准/门控阈值标定偏薄

数据事实(20260824 诊断, 决定规则形态):
  - 混合族 2 个: brittle_snack(11轻脆+2刚体), thin_wall_plastic(1轻脆+2柔性);
    族是切分原子, 混合族整体迁移, 异叶物体"搭车", 各表按物体真实叶类计数
  - 轻脆 10族/30物 双峰分布(13物大族+中族+5单物族) → 纯 md5 发牌会把大族
    甩进校准集; 重脆 11族/30物 健康; 刚体 56族几乎全单物; 柔性 26族

v2 规则(整族划入, 永不拆族, 全程确定性):
  - 易碎两叶(轻脆/重脆): 配额 test=3族, calibration=3族, train=其余;
    族序 = md5(family) 升序(无偏); 发牌后执行确定性换防——
    当 calib 叶内物体数 > train 叶内物体数时, 用 calib 最大族换 train 最小族,
    直到不再倒挂(防止大族淤积在校准集)
  - 刚体/柔性: 小族优先凑目标(test≥9物, calib≥9物), 大族留给 train 保体积;
    族序 = (族内物体数升序, md5)
  - 5折CV(开发池 = v2 train+calibration): 按族分组, 每叶内族按(物体数降序,md5)
    贪心分配到当前该叶验证物体最少的折; **按物体真实叶类计数**(混合族修正)
  - 三条铁律不变: 族完整 / 零族泄漏 / 确定性可复现

输出:
  RGB_dataset/splits_v2.json     (v2 切分, 交付包 splits.json 的唯一来源)
  RGB_dataset/cv5_dev_pool.json  (开发池5折交叉验证)
"""
import csv
import hashlib
import json
import os
import collections

ROOT = r"E:\A-触觉机器学习"
PKG = os.path.join(ROOT, "safety_vtla_data_delivery_20260823")
LEAVES = ["轻脆", "重脆", "刚体", "柔性"]
SPS = ("train", "calibration", "test")

QUOTA_FAM = {"轻脆": {"test": 3, "calibration": 3},
             "重脆": {"test": 3, "calibration": 3}}
QUOTA_OBJ = {"刚体": {"test": 9, "calibration": 9},
             "柔性": {"test": 9, "calibration": 9}}
K = 5


def md5key(f):
    return hashlib.md5(f.encode("utf-8")).hexdigest()


def main():
    # ---- 读 labels.csv: 物体 → 族/叶/图数 ----
    obj2fam, obj2leaf = {}, {}
    obj2n = collections.Counter()
    with open(os.path.join(ROOT, "RGB_dataset", "labels.csv"),
              encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            oid = r["object_id"]
            obj2fam[oid] = r["object_family_id"]
            obj2leaf[oid] = r["leaf_class"]
            obj2n[oid] += 1

    fam2oids = collections.defaultdict(set)
    for oid, fam in obj2fam.items():
        fam2oids[fam].add(oid)
    # fam2leaf = 族在 labels.csv 中首个物体的叶类(族 dealing 归属; 混合族如实报告)
    fam_first_leaf, fam2leaf = {}, {}
    with open(os.path.join(ROOT, "RGB_dataset", "labels.csv"),
              encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            fam = r["object_family_id"]
            if fam not in fam_first_leaf:
                fam_first_leaf[fam] = r["leaf_class"]
    fam2leaf = fam_first_leaf
    leaf2fams = collections.defaultdict(list)
    for fam, leaf in fam2leaf.items():
        leaf2fams[leaf].append(fam)

    mixed = {}
    for fam, oids in fam2oids.items():
        c = collections.Counter(obj2leaf[o] for o in oids)
        if len(c) > 1:
            mixed[fam] = dict(c)

    def leaf_obj_count(fam, leaf):
        return sum(1 for o in fam2oids[fam] if obj2leaf[o] == leaf)

    # ---- v1 旧切分(从交付包读, 作为对照基准) ----
    with open(os.path.join(PKG, "visual_prior", "splits.json"), encoding="utf-8") as f:
        v1 = json.load(f)
    v1_fam2split = {fam: sp for sp, fams in v1["splits"].items() for fam in fams}
    assert set(v1_fam2split) == set(fam2oids), "v1 splits.json 与 labels.csv 族集合不一致"

    # ---- v2 分叶配额切分 ----
    fam2split = {}
    dealing_log = {}
    for leaf in LEAVES:
        fams = leaf2fams[leaf]
        if leaf in QUOTA_FAM:
            # 配额 + md5 序发牌
            ordered = sorted(fams, key=md5key)
            tq, cq = QUOTA_FAM[leaf]["test"], QUOTA_FAM[leaf]["calibration"]
            test_f = ordered[:tq]
            calib_f = ordered[tq:tq + cq]
            train_f = ordered[tq + cq:]
            swaps = []
            # 确定性换防: calib 叶内物体数 > train 时, calib 最大族 ↔ train 最小族
            while True:
                c_obj = sum(leaf_obj_count(f, leaf) for f in calib_f)
                t_obj = sum(leaf_obj_count(f, leaf) for f in train_f)
                if c_obj <= t_obj or not calib_f or not train_f:
                    break
                c_big = max(calib_f, key=lambda f: (leaf_obj_count(f, leaf), md5key(f)))
                t_small = min(train_f, key=lambda f: (leaf_obj_count(f, leaf), md5key(f)))
                if leaf_obj_count(c_big, leaf) <= leaf_obj_count(t_small, leaf):
                    break
                calib_f.remove(c_big)
                train_f.remove(t_small)
                calib_f.append(t_small)
                train_f.append(c_big)
                swaps.append((c_big, t_small))
            dealing_log[leaf] = {"rule": f"md5序配额发牌 test={tq}族/calib={cq}族 + 换防{len(swaps)}次",
                                 "swaps": swaps}
        else:
            # 小族优先凑物体数目标, 大族留给 train
            ordered = sorted(fams, key=lambda f: (len(fam2oids[f]), md5key(f)))
            taken = {"test": [], "calibration": []}
            cnt = {"test": 0, "calibration": 0}
            rest = ordered
            for sp in ("test", "calibration"):
                nxt = []
                for fam in rest:
                    if cnt[sp] < QUOTA_OBJ[leaf][sp]:
                        taken[sp].append(fam)
                        cnt[sp] += len(fam2oids[fam])
                    else:
                        nxt.append(fam)
                rest = nxt
            test_f, calib_f, train_f = taken["test"], taken["calibration"], rest
            dealing_log[leaf] = {"rule": f"小族优先凑目标 test≥{QUOTA_OBJ[leaf]['test']}物/"
                                          f"calib≥{QUOTA_OBJ[leaf]['calibration']}物, 大族留train"}
        for fam in test_f:
            fam2split[fam] = "test"
        for fam in calib_f:
            fam2split[fam] = "calibration"
        for fam in train_f:
            fam2split[fam] = "train"
        if len(train_f) < 3:
            print(f"[警告] {leaf} train 仅 {len(train_f)} 族")

    obj2split = {oid: fam2split[obj2fam[oid]] for oid in obj2fam}

    # ---- 校验: 零泄漏 + 四叶覆盖 + 配额达成 ----
    for sp in SPS:
        leaves_in = {fam2leaf[f] for f, s in fam2split.items() if s == sp}
        assert leaves_in == set(LEAVES), f"{sp} 叶类覆盖不全: {leaves_in}"
    for leaf in ("轻脆", "重脆"):
        n_test = len([f for f, s in fam2split.items()
                      if s == "test" and fam2leaf[f] == leaf])
        n_calib = len([f for f, s in fam2split.items()
                       if s == "calibration" and fam2leaf[f] == leaf])
        assert n_test >= 3 and n_calib >= 3, f"{leaf} 配额未达成 test={n_test} calib={n_calib}"

    # ---- 统计与新旧对照表(按物体真实叶类) ----
    def leaf_split_stats(f2s):
        st = {}
        for leaf in LEAVES:
            for sp in SPS:
                fams = [f for f, s in f2s.items() if s == sp and fam2leaf[f] == leaf]
                objs = [o for o in obj2fam if f2s[obj2fam[o]] == sp
                        and obj2leaf[o] == leaf]
                st[(leaf, sp)] = (len(fams), len(objs))
        return st

    v1st = leaf_split_stats(v1_fam2split)
    v2st = leaf_split_stats(fam2split)

    print("=" * 88)
    print("新旧对照: (族数, 物体数)  [v1 = 20260821 md5哈希 | v2 = 20260824 分叶配额+换防]")
    print("=" * 88)
    print(f"{'叶类':<6}{'split':<14}{'v1':>12}{'v2':>12}")
    for leaf in LEAVES:
        for sp in SPS:
            f1, o1 = v1st[(leaf, sp)]
            f2, o2 = v2st[(leaf, sp)]
            mark = "  <<<" if (leaf, sp) in (("轻脆", "test"), ("重脆", "calibration")) else ""
            print(f"{leaf:<6}{sp:<14}{f1:>4}族{o1:>4}物{f2:>6}族{o2:>4}物{mark}")
    for sp in SPS:
        f1 = sum(v1st[(l, sp)][0] for l in LEAVES)
        o1 = sum(v1st[(l, sp)][1] for l in LEAVES)
        f2 = sum(v2st[(l, sp)][0] for l in LEAVES)
        o2 = sum(v2st[(l, sp)][1] for l in LEAVES)
        print(f"{'合计':<6}{sp:<14}{f1:>4}族{o1:>4}物{f2:>6}族{o2:>4}物")
    print("图片数 v1 train/calib/test =", [sum(obj2n[o] for o in obj2fam
          if v1_fam2split[obj2fam[o]] == sp) for sp in SPS],
          "| v2 =", [sum(obj2n[o] for o in obj2fam
          if obj2split[o] == sp) for sp in SPS])

    # ---- 易碎叶各 split 族明细(人工复核) ----
    print()
    for leaf in ("轻脆", "重脆"):
        for sp in SPS:
            fams = sorted([f for f, s in fam2split.items()
                           if s == sp and fam2leaf[f] == leaf],
                          key=lambda f: -len(fam2oids[f]))
            detail = ", ".join(f"{f}({len(fam2oids[f])})" for f in fams)
            print(f"  {leaf}|{sp}: {detail}")

    # ---- 5折CV(开发池 = train + calibration), 按物体真实叶类计数 ----
    dev_fams = [f for f, s in fam2split.items() if s != "test"]
    fold_fams = {i: [] for i in range(K)}
    fold_leaf_obj = {i: collections.Counter() for i in range(K)}
    for leaf in LEAVES:
        lfams = sorted([f for f in dev_fams if fam2leaf[f] == leaf],
                       key=lambda f: (-len(fam2oids[f]), md5key(f)))
        for fam in lfams:
            i = min(range(K), key=lambda k: (fold_leaf_obj[k][leaf], k))
            fold_fams[i].append(fam)
            for o in fam2oids[fam]:
                fold_leaf_obj[i][obj2leaf[o]] += 1

    allc = []
    for i in range(K):
        leaves_in = {obj2leaf[o] for o in obj2fam if obj2fam[o] in fold_fams[i]}
        assert leaves_in == set(LEAVES), f"折{i+1} 叶类覆盖不全: {leaves_in}"
        allc += fold_fams[i]
    assert len(allc) == len(set(allc)) == len(dev_fams)

    print()
    print("=" * 88)
    print(f"开发池5折CV (开发池 = v2 train+calib = {len(dev_fams)}族/"
          f"{len([o for o in obj2fam if obj2fam[o] in dev_fams])}物体)")
    print("=" * 88)
    print(f"{'折':<5}{'val族数':>8}{'轻脆物':>8}{'重脆物':>8}{'刚体物':>8}{'柔性物':>8}"
          f"{'val物体':>9}{'val图片':>9}")
    folds_doc = []
    obj2fold = {}
    for i in range(K):
        val_objs = [o for o in obj2fam if obj2fam[o] in fold_fams[i]]
        for o in val_objs:
            obj2fold[o] = i
        per_leaf = {leaf: fold_leaf_obj[i][leaf] for leaf in LEAVES}
        n_img = sum(obj2n[o] for o in val_objs)
        print(f"{i + 1:<5}{len(fold_fams[i]):>8}{per_leaf['轻脆']:>8}{per_leaf['重脆']:>8}"
              f"{per_leaf['刚体']:>8}{per_leaf['柔性']:>8}{len(val_objs):>9}{n_img:>9}")
        folds_doc.append({
            "fold": i + 1,
            "val_families": sorted(fold_fams[i]),
            "val_objects": len(val_objs),
            "val_images": n_img,
            "val_objects_per_leaf": per_leaf,
        })

    # ---- 写文件 ----
    sp_fams = {sp: sorted(f for f, s in fam2split.items() if s == sp) for sp in SPS}
    sp_objs = {sp: sum(1 for o, s in obj2split.items() if s == sp) for sp in SPS}
    sp_imgs = {sp: sum(obj2n[o] for o, s in obj2split.items() if s == sp) for sp in SPS}
    splits_v2 = {
        "method": ("v2 分叶配额确定性切分(20260824): 易碎两叶 md5 序配额发牌(test=3族/calib=3族)"
                   "+确定性换防(校准集叶内物体数不得大于训练集); 刚体/柔性小族优先凑物体目标"
                   "(test≥9物/calib≥9物)大族留训练; 整族划入永不拆族"),
        "rule": "同一物体/同一族的所有图片必然进入同一 split; 不按图片随机切分; "
                "训练/校准/测试互不共享任何 object_family_id",
        "quota_spec": {"family_quota": QUOTA_FAM, "object_target": QUOTA_OBJ,
                       "family_order": "md5(family) hex 升序(易碎叶) / (族物体数,md5)升序(刚体柔性)",
                       "rebalance": "易碎叶: calib叶内物体数>train时, calib最大族↔train最小族"},
        "history": ("v1(20260821)=md5(family)哈希70/15/15+四叶覆盖修正, 因测试集轻脆仅1族/1物体"
                    "(召回分辨率只有0%/100%)、校准集重脆仅1族/3物体而重切; "
                    "重切发生在任何测试评测之前(合法性窗口内)"),
        "mixed_families": mixed,
        "splits": sp_fams,
        "object_counts": sp_objs,
        "image_counts": sp_imgs,
        "leaf_class_coverage": {sp: sorted({obj2leaf[o] for o in obj2fam
                                            if obj2split[o] == sp}) for sp in SPS},
        "per_leaf_split_stats": {f"{leaf}|{sp}": {"families": v2st[(leaf, sp)][0],
                                                  "objects": v2st[(leaf, sp)][1]}
                                 for leaf in LEAVES for sp in SPS},
        "dealing_log": dealing_log,
        "notes": ("测试集易碎两叶超额采样(轻脆~27%/重脆~23%物体)是有意为之: 换取该叶召回的"
                  "族级分辨率; 代价=训练端易碎样本变薄, 由开发池5折CV"
                  "(RGB_dataset/cv5_dev_pool.json)补偿评估; "
                  f"混合族{list(mixed)}整体迁移, 异叶物体随族搭车, 各统计按物体真实叶类计数"),
    }
    with open(os.path.join(ROOT, "RGB_dataset", "splits_v2.json"), "w",
              encoding="utf-8") as f:
        json.dump(splits_v2, f, ensure_ascii=False, indent=2)

    dev_objs = [o for o in obj2fam if obj2fam[o] in dev_fams]
    cv5 = {
        "method": ("开发池(v2 train+calibration)按族分组5折交叉验证; 每叶内族按(物体数降序,md5)"
                   "贪心分配到当前该叶验证物体最少的折; 按物体真实叶类计数(混合族修正); "
                   "每折验证集必含全部4叶"),
        "k": K,
        "dev_pool": {"families": len(dev_fams), "objects": len(dev_objs),
                     "images": sum(obj2n[o] for o in dev_objs)},
        "folds": folds_doc,
        "object_to_fold": {o: obj2fold[o] for o in sorted(obj2fold)},
        "usage": ("开发期选型/调参专用: 每折 训练=开发池减该折验证集, 5折成绩报 mean±std; "
                  "最终认证只用锁死 test split(只碰一次); 折内任何调参不得触碰 test"),
    }
    with open(os.path.join(ROOT, "RGB_dataset", "cv5_dev_pool.json"), "w",
              encoding="utf-8") as f:
        json.dump(cv5, f, ensure_ascii=False, indent=2)

    print()
    print(f"混合族: {mixed}")
    print(f"写出: RGB_dataset/splits_v2.json (test {sp_objs['test']}物/{sp_imgs['test']}图)")
    print(f"写出: RGB_dataset/cv5_dev_pool.json (开发池 {cv5['dev_pool']['families']}族/"
          f"{cv5['dev_pool']['objects']}物/{cv5['dev_pool']['images']}图)")


if __name__ == "__main__":
    main()
