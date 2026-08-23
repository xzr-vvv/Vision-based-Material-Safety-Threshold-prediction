# -*- coding: utf-8 -*-
# 20260823 食品质构文献挖掘批次写入
# 填充: FRA025皮蛋 / FRA026薄壳核桃
# 删除: E023/E065/SOF008 柠檬(50.57N为香橼果皮切块值, 三重错误)
# 改标: FRA003 f_max_basis "文献实测"→"文献近似"(GraspSense为FEA计算值)
# 依据: 数据采集准备\_lit_tmp\findings_fmax_20260823.md 加载方式复核
import csv, shutil, os

FM = r'E:\A-触觉机器学习\RGB_dataset\force_map.csv'
LB = r'E:\A-触觉机器学习\RGB_dataset\labels.csv'
BAK = '.bak_before_0823_fill'

for p in (FM, LB):
    if not os.path.exists(p + BAK):
        shutil.copy2(p, p + BAK)
        print('backup:', os.path.basename(p) + BAK)

# ---------- force_map ----------
rows = list(csv.DictReader(open(FM, encoding='utf-8-sig')))
cols = list(rows[0].keys())

FILL = {
    'FRA025': dict(
        f_max_label_N='15.59',
        f_max_basis='文献实测(平板压缩赤道破裂力)',
        f_max_semantics='单指法向力(平板压缩,中间受压赤道)',
        f_max_total_N='31.18',
        conversion_rule='F_total = 2×F_single (SAFETYVTLA默认反算)',
    ),
    'FRA026': dict(
        f_max_label_N='52.41',
        f_max_basis='文献实测(整果静压初次破裂力,缝向最弱+最低含水率)',
        f_max_semantics='单指法向力(平板压缩,缝向)',
        f_max_total_N='104.82',
        conversion_rule='F_total = 2×F_single (SAFETYVTLA默认反算)',
    ),
}

FRA025_EV = ('ExpForce同类参照: Large brown egg 0.5N (皮蛋) | [0823填] 梅志敏,王树才,张融2015华中农业大学学报'
             '34(3):130-133 doi:10.13300/j.cnki.hnlkxb.2015.03.038: TMS-PRO质构仪刚性平板压缩整蛋60枚'
             '(湖北神丹铜锌法皮蛋,50-55g,壳厚0.40-0.45mm,长轴59.5-60.5mm),中间受压(赤道,两指对应方向)破裂力'
             '15.59N(SD2.269); 两端受压42.08N(SD9.928)佐证方向各向异性')
FRA026_EV = ('[0821删] 原近似转移值0.5N(近似转移(薄壳)) | [0823填] 沈柳杨,张宏,范修文,李勇等2016山东农业大学学报'
             '(自然科学版)47(3):332-337 含水率对温185核桃静压力学性能的影响: 质构仪静压整果(温185薄壳),初次破裂力'
             '缝向加载/含水率3.24%最小52.41N(变形0.39mm),横向/含水率12.99%最大200.19N; 同组"温185核桃压缩力学特性研究"'
             '用万能材料试验机整果压缩佐证构型; 保守取最弱方向+最脆含水率; 佐证: 林业科学2011 47(4):70-75 普通核桃9品种'
             '硬壳机械强度113.35~575.74N')

LEMON_DEL = ('[0823删] 原50.57N(压缩50%形变最大力): 50.57N实为Jentzsch2022(Frontiers in Materials 9:979151)Table 4'
             '香橼(C.medica)果皮17×17mm切块50%应变中位力,非柠檬(C.x limon)整果破裂力(物种+试样+指标三重错误); '
             '柠檬整果两指夹持实测未找到')

FRA003_BASIS = ('[0823改] 文献近似(GraspSense玻璃高脚杯杯碗69N为FEA几何+材料模型计算容许力,非实测破坏力; '
                '原标注"文献实测"有误,值保留沿用)')
FRA003_EV_APPEND = ' | [0823改] f_max_basis原标"文献实测"更正为"文献近似"(GraspSense为计算值,非实测)'

changed = []
for r in rows:
    oid = r['object_id']
    if oid in FILL:
        for k, v in FILL[oid].items():
            r[k] = v
        r['evidence'] = FRA025_EV if oid == 'FRA025' else FRA026_EV
        changed.append(oid)
    elif oid in ('E023', 'E065', 'SOF008'):
        r['f_max_label_N'] = ''
        r['f_max_total_N'] = ''
        r['f_max_semantics'] = '未找到实测'
        r['f_max_basis'] = LEMON_DEL
        ev = r.get('evidence', '')
        if 'Jentzsch' in ev:
            ev = ev.split(' | Jentzsch')[0]
        r['evidence'] = ev + ' | ' + LEMON_DEL
        changed.append(oid)
    elif oid == 'FRA003':
        r['f_max_basis'] = FRA003_BASIS
        r['evidence'] = r.get('evidence', '') + FRA003_EV_APPEND
        changed.append(oid)

with open(FM, 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
print('force_map changed:', changed)

# ---------- labels ----------
lrows = list(csv.DictReader(open(LB, encoding='utf-8-sig')))
lcols = list(lrows[0].keys())

NOTE_NEW = {
    'FRA025': ('f_min:同型转移(蛋类)(0.5N,两指合力) | f_max:文献实测15.59N'
               '(单指法向力(平板压缩,中间受压赤道))×2换算=31.18N(两指合力,非直接实测)'),
    'FRA026': ('f_min:无实测 | f_max:文献实测52.41N'
               '(单指法向力(平板压缩,缝向最弱))×2换算=104.82N(两指合力,非直接实测)'),
}
LEMON_NOTE = ('f_max:[0823删]原101.14N有误(50.57N为香橼果皮切块50%应变力,非柠檬整果破裂力),'
              '柠檬整果实测未找到')
FRA003_NOTE = ('f_max:文献近似(GraspSense高脚杯杯碗FEA计算容许力69N,非实测)[0823改]')

cnt = {}
for r in lrows:
    oid = r['object_id']
    if oid in NOTE_NEW:
        r['f_max_measured_N'] = '31.18' if oid == 'FRA025' else '104.82'
        r['note'] = NOTE_NEW[oid]
        cnt[oid] = cnt.get(oid, 0) + 1
    elif oid in ('E023', 'E065', 'SOF008'):
        r['f_max_measured_N'] = ''
        note = r.get('note', '')
        head = note.split(' | f_max:')[0] if ' | f_max:' in note else note
        r['note'] = head + ' | ' + LEMON_NOTE
        cnt[oid] = cnt.get(oid, 0) + 1
    elif oid == 'FRA003':
        note = r.get('note', '')
        head = note.split(' | f_max:')[0] if ' | f_max:' in note else note
        r['note'] = head + ' | ' + FRA003_NOTE
        cnt[oid] = cnt.get(oid, 0) + 1

with open(LB, 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.DictWriter(f, fieldnames=lcols)
    w.writeheader()
    w.writerows(lrows)
print('labels rows touched:', cnt)

# ---------- 校验 ----------
rows2 = list(csv.DictReader(open(FM, encoding='utf-8-sig')))
n_fmax = sum(1 for r in rows2 if (r.get('f_max_label_N') or '').strip())
print('force_map rows with f_max now:', n_fmax, '(原53, -3柠檬 +2填充 = 52)')
for oid in ('FRA025', 'FRA026', 'E023', 'E065', 'SOF008', 'FRA003'):
    r = next(x for x in rows2 if x['object_id'] == oid)
    print(f"  {oid}: label={r['f_max_label_N']!r} total={r['f_max_total_N']!r} basis={r['f_max_basis'][:60]!r}")
lrows2 = list(csv.DictReader(open(LB, encoding='utf-8-sig')))
bad = [r['image_file'] for r in lrows2 if r['object_id'] in ('FRA025', 'FRA026') and not r['f_max_measured_N'].strip()]
lemon_bad = [r['image_file'] for r in lrows2 if r['object_id'] in ('E023', 'E065', 'SOF008') and r['f_max_measured_N'].strip()]
print('fill missing rows:', len(bad), '| lemon leftover values:', len(lemon_bad))
print('labels total rows:', len(lrows2))
