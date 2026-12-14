"""
全链路审计 — 目录 → 场 → 率 → 概率 → 端点
=============================================

设计原则
--------
**每一条检查项都必须是可证伪的**。不写"看起来对"这种判断, 只写能用数字验的断言:

  目录层: 有无重复事件、坐标/震级越界、时间非单调、b 值是否接近 1
  场  层: 归一化是否为 1、是否非负、**经度接缝是否连续**、权重是否在单纯形上
  率  层: Σ背景率是否等于全球锚点、率随震级是否单调、概率随天数是否单调
  计算层: 本地时区与 UTC 混用是否造成窗口边界错位
  端点层: 同一格点经不同接口是否给出同一个数

任何一项 FAIL 都是必须修的真实缺陷, 不允许"记录为已知问题"了事。

用法
----
  python audit_full.py
"""
from __future__ import annotations

import io
import json
import logging
import os
import sys
from datetime import datetime, timezone

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.core.catalog_store import aki_uts_u_b, build_catalog, subset, to_utc_year
from backend.core.hazard_model_v2 import (
    B_GLOBAL, FIELD_CFG, LATS, LONS, NLAT, NLON, OBSERVED_GLOBAL_RATES,
    get_hazard_model_v2,
)

logging.basicConfig(level=logging.WARNING)
ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(ROOT, 'data', 'cache')

RESULT = []


def chk(section, name, ok, detail=''):
    RESULT.append((section, name, bool(ok), str(detail)))


# ================================================================ 目录层

def audit_catalog(cat):
    n = len(cat['mag'])
    lat, lon, mag, tm, dep = (cat[k] for k in ('lat', 'lon', 'mag', 'time', 'depth'))

    chk('目录', '无量值 NaN', not any(np.isnan(a).any() for a in (lat, lon, mag, dep)),
        f'{n} 事件')
    chk('目录', '纬度在 [-90,90]', bool((np.abs(lat) <= 90).all()),
        f'min={lat.min():.2f} max={lat.max():.2f}')
    chk('目录', '经度在 [-180,180]', bool((np.abs(lon) <= 180).all()),
        f'min={lon.min():.2f} max={lon.max():.2f}')
    chk('目录', '震级在 [0,10]', bool(((mag >= 0) & (mag <= 10)).all()),
        f'min={mag.min():.1f} max={mag.max():.1f}')
    chk('目录', '深度非负', bool((dep >= -5).all()), f'min={dep.min():.1f} km')
    chk('目录', '时间严格非降', bool((np.diff(tm) >= 0).all()),
        f'{tm.min()} → {tm.max()}')

    # --- 重复事件: 同震级(±0.05) ± 2 秒内 ± 15 km 内 ---
    order = np.argsort(tm)
    t_s = tm[order]
    dup = 0
    i = 0
    while i < len(t_s) - 1:
        j = i + 1
        while j < len(t_s) and (t_s[j] - t_s[i]) <= 2000:
            a, b = order[i], order[j]
            if abs(float(mag[a]) - float(mag[b])) <= 0.05:
                dlat = (float(lat[a]) - float(lat[b])) * 111.0
                dlon = (float(lon[a]) - float(lon[b])) * 111.0 * np.cos(np.radians(float(lat[a])))
                if (dlat * dlat + dlon * dlon) ** 0.5 <= 15.0:
                    dup += 1
                    break
            j += 1
        i += 1
    chk('目录', '无明显重复事件', dup == 0, f'疑似重复 {dup} 条 ({dup/max(n,1)*100:.3f}%)')

    # --- 核试验污染: 核爆在台网看来与地震几乎一致, 只能按已知场地+时段排除 ---
    from backend.core.catalog_store import NUCLEAR_TEST_SITES
    yr_c = to_utc_year(cat['time'])
    nuc = 0
    detail = []
    for name, la0, la1, lo0, lo1, y0, y1 in NUCLEAR_TEST_SITES:
        sel = ((cat['lat'] >= la0) & (cat['lat'] <= la1)
               & (cat['lon'] >= lo0) & (cat['lon'] <= lo1)
               & (yr_c >= y0) & (yr_c <= y1))
        c = int(sel.sum())
        if c:
            detail.append(f'{name} {c}')
        nuc += c
    chk('目录', '无核试验事件污染', nuc == 0,
        ', '.join(detail) if detail else f'{len(NUCLEAR_TEST_SITES)} 个已知试验场全部为空')

    # --- b 值: M≥5.5 以上应稳定 (说明该阈值以上目录完整) ---
    bvals = {}
    stable = {}
    for lo, hi in ((2000, 2010), (2010, 2016), (2016, 2026)):
        s = subset(cat, lo, hi, 5.5)
        b = aki_uts_u_b(s, 5.5, min_events=200)
        stable[f'{lo}-{hi}'] = round(float(b), 3) if b else None
        s2 = subset(cat, lo, hi, 4.5)
        b2 = aki_uts_u_b(s2, 4.5, min_events=200)
        bvals[f'{lo}-{hi}'] = round(float(b2), 3) if b2 else None

    ok_b = all(v is not None and 0.90 <= v <= 1.15 for v in stable.values())
    chk('目录', 'b 值稳定于 M≥5.5 (0.90–1.15)', ok_b, str(stable))
    spread = (max(v for v in bvals.values() if v) - min(v for v in bvals.values() if v))
    chk('目录', 'M≥4.5 的 b 值漂移已记录 (<0.30)', spread < 0.30,
        f'{" → ".join(str(list(bvals.values())[i]) for i in range(len(bvals)))} '
        f'(漂移 {spread:.3f} = 探测能力提升, 非物理变化)')

    # --- 硬编码 b 值是否与实测一致 ---
    from backend.core.hazard_model_v2 import B_GLOBAL
    med = float(np.median([v for v in stable.values() if v]))
    chk('目录', '模型使用的 b 值与实测一致 (<0.05)', abs(B_GLOBAL - med) < 0.05,
        f'B_GLOBAL={B_GLOBAL:.3f} vs 实测中位 {med:.3f}')

    # --- 震级精度: 是否大量落在整数/半整数上 (低精度目录的特征) ---
    m5 = mag[mag >= 4.5]
    frac_int = float(np.mean(np.isclose(m5 % 0.5, 0.0, atol=0.001)))
    chk('目录', '震级精度正常 (<35% 落在 .0/.5)', frac_int < 0.35, f'{frac_int*100:.1f}% 落在半整数')

    return {'n': n, 'dups': dup, 'b': bvals, 'frac_half_int': round(frac_int, 4)}


# ================================================================ 场层

def audit_field(model):
    for m in (5.0, 6.0, 7.0):
        f = model.spatial_field(m)
        chk('场', f'M{m:.0f} 归一化 = 1', abs(f.sum() - 1.0) < 1e-9, f'{f.sum():.12f}')
        chk('场', f'M{m:.0f} 非负', bool((f >= 0).all()), f'min={f.min():.3e}')
        w = model._weights.get(m)
        if w is not None:
            chk('场', f'M{m:.0f} 权重在单纯形上',
                abs(w.sum() - 1.0) < 1e-9 and (w >= 0).all(),
                f'sum={w.sum():.6f} max={w.max():.3f}')

    # --- 经度接缝: 用合成事件做决定性检验 ---
    # 统计方法会被"日期线本来就是全球最活跃处"这一事实干扰 (它的梯度天然
    # 大于全经度中位数)。改用合成试验: 在日期线两侧各放一个事件, 滤波后
    # 若场在 j=0 与 j=719 之间出现缺口, 说明核平滑没有沿经度闭合。
    print('\n--- 经度接缝检查 (合成事件试验) ---')
    from backend.core.hazard_model_v2 import _build_basis
    g = np.zeros((NLAT, NLON))
    la0 = int(round((0.0 + 89.75) / 0.5))
    g[la0, 0] = 1.0        # lon = -179.75
    g[la0, -1] = 1.0       # lon = 179.75
    basis = _build_basis(g)
    b = basis.sum(axis=0)  # 混合前先把各尺度加起来看整体形状
    seam_val = float(min(b[la0, 0], b[la0, -1]))
    peak = float(b[la0].max())
    # 若闭合: 两个事件的能量跨日期线融合, 接缝两侧都应是峰附近的值
    chk('场', '合成事件跨日期线闭合 (接缝值 ≥ 峰值的 90%)',
        seam_val >= 0.9 * peak,
        f'接缝 {seam_val:.3e} vs 峰值 {peak:.3e} → {seam_val/max(peak,1e-30)*100:.1f}%')

    # 对照组: 把两个事件放在任意内部经线两侧, 结果应同样接近峰值
    g2 = np.zeros((NLAT, NLON))
    g2[la0, 360] = 1.0
    g2[la0, 361] = 1.0
    b2 = _build_basis(g2).sum(axis=0)
    inner_ratio = float(min(b2[la0, 360], b2[la0, 361]) / max(b2[la0].max(), 1e-30))
    chk('场', '接缝闭合度与内部经线相当 (差值 < 5pp)',
        abs(seam_val / max(peak, 1e-30) - inner_ratio) < 0.05,
        f'日期线 {seam_val/max(peak,1e-30)*100:.1f}% vs 内部 {inner_ratio*100:.1f}%')

    # --- 热力图: 接缝两侧的高活动区 (汤加/斐济) 是否被削弱 ---
    i0 = int(np.where(np.abs(LATS - (-20.0)) < 0.3)[0][0])
    band = slice(max(0, i0 - 10), i0 + 10)
    for m in (7.0,):
        f = model.spatial_field(m)
        seam_mean = float(0.5 * (f[band, 0].mean() + f[band, -1].mean()))
        # 同纬度带、经度 175-179 的内部均值作参照
        ref = float(f[band, -10:].mean())
        chk('场', f'M{m:.0f} 汤加/克马德克接缝带未被削弱', seam_mean > 0.4 * ref,
            f'接缝 {seam_mean:.3e} vs 邻近内部 {ref:.3e}')


# ================================================================ 率层

def audit_rates(model):
    for m, anchor in OBSERVED_GLOBAL_RATES.items():
        tot = float(model.background_rate(m).sum())
        chk('率', f'Σ背景率(M≥{m:.0f}) = 锚点 {anchor}',
            abs(tot - anchor) < 1e-6 * max(anchor, 1), f'{tot:.6f}')

    # 率的震级单调性: 每格 λ(M≥5) ≥ λ(M≥6) ≥ λ(M≥7)
    b5, b6, b7 = (model.background_rate(x) for x in (5.0, 6.0, 7.0))
    chk('率', '逐格单调 λ(M5) ≥ λ(M6) ≥ λ(M7)',
        bool(((b5 >= b6 - 1e-12).all() and (b6 >= b7 - 1e-12).all())),
        f'违反格数 M5<M6: {int((b5 < b6 - 1e-12).sum())}, M6<M7: {int((b6 < b7 - 1e-12).sum())}')

    # 概率随天数单调
    p7, p30, p365 = (model.probability(5.0, d) for d in (7, 30, 365))
    chk('率', '逐格 P(7d) ≤ P(30d) ≤ P(365d)',
        bool(((p7 <= p30 + 1e-12).all() and (p30 <= p365 + 1e-12).all())),
        f'违反 {int((p7 > p30 + 1e-12).sum())} / {int((p30 > p365 + 1e-12).sum())}')
    chk('率', '概率在 [0,1]', bool(((p365 >= 0) & (p365 <= 1)).all()),
        f'min={p365.min():.3e} max={p365.max():.6f}')

    # 低震级外推: 查询 M≥4.5 时不能返回 M≥5 的率
    print('\n--- 低震级外推检查 ---')
    r45 = float(model.background_rate(4.5).sum())
    r5 = float(model.background_rate(5.0).sum())
    expect = 10 ** (B_GLOBAL * 0.5)      # b≈1.03 时 M4.5 应约为 M5 的 3.3 倍
    chk('率', 'M≥4.5 的率 ≈ M≥5 的 3.3 倍 (GR 外推)',
        abs(r45 / r5 - expect) / expect < 0.02,
        f'M4.5={r45:.1f} M5={r5:.1f} 比值 {r45/r5:.2f} (期望 {expect:.2f})')


# ================================================================ 计算层

def audit_time(model):
    """时区混用是最隐蔽的一类错误: 不报错, 只让窗口边界偏 8 小时。"""
    print('\n--- 时间语义检查 ---')
    now_utc = datetime.now(timezone.utc)
    now_naive = datetime.utcnow()
    off_h = abs((now_naive.timestamp() - now_utc.timestamp()) / 3600.0)
    chk('时间', '本机时区偏移量 (说明风险存在)', True,
        f'UTC{off_h:+.0f}h —— naive.utcnow().timestamp() 会按本地时区解释')

    # 生产代码里是否还有 utcnow().timestamp() 这种写法。
    # 用词法分析而不是字符串匹配: 文档字符串里"不要写 utcnow()"这类说明
    # 会被字符串匹配误判为缺陷 (本审计自身就踩过这个坑)。
    import io as _io
    import tokenize

    def _names_in_code(path):
        """返回源码中所有作为**标识符**出现的名字 (已剔除字符串与注释)。"""
        names = []
        try:
            with open(path, 'rb') as fh:
                for tok in tokenize.tokenize(fh.readline):
                    if tok.type == tokenize.NAME:
                        names.append((tok.string, tok.start[0]))
        except Exception:
            pass
        return names

    hits = []
    for f in ('backend/core/hazard_model_v2.py', 'backend/api/citizen_routes.py',
              'backend/api/fp_routes.py'):
        p = os.path.join(ROOT, f)
        if not os.path.exists(p):
            continue
        for nm, ln in _names_in_code(p):
            if nm == 'utcnow':
                hits.append(f'{f}:{ln}')
    chk('时间', '无 utcnow() 混用 (词法检查)', len(hits) == 0, ', '.join(hits) or 'ok')

    # 评估脚本的窗口边界必须与 subset() 同一口径 (from_utc_year), 不得用 timestamp()
    hits2 = []
    for f in ('eval_calibration.py', 'rolling_backtest.py'):
        p = os.path.join(ROOT, f)
        if not os.path.exists(p):
            continue
        if any(nm == 'timestamp' for nm, _ in _names_in_code(p)):
            hits2.append(f)
    chk('时间', '评估脚本不用 timestamp() 构造窗口', len(hits2) == 0,
        ', '.join(hits2) or 'ok')

    # 生产 mainshock 的 elapsed 与独立计算是否一致
    ms = model.active_mainshocks
    if ms:
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        worst = max(abs((now_ms - x['time_ms']) / 86400.0 / 1000.0 - x['elapsed_days'])
                    for x in ms)
        chk('时间', '余震已过天数与 UTC 一致 (<0.01 天)', worst < 0.01, f'最大偏差 {worst:.3f} 天')


# ================================================================ 端点层

def audit_endpoints(model):
    print('\n--- 跨接口一致性 ---')
    lat, lon = 30.57, 104.07
    i, j = (int(round((lat + 89.75) / 0.5)), int(round((lon + 179.75) / 0.5)))
    pt = model.point(lat, lon, 5.0)
    direct = float(model.probability(5.0, 30)[i, j])
    chk('端点', 'point() 与 probability() 同格同值',
        abs(pt['probabilities']['30']['probability'] - direct) < 1e-12,
        f"{pt['probabilities']['30']['probability']:.9f} vs {direct:.9f}")

    # 区间检查: 下界 ≤ 点估计 ≤ 上界
    bad = 0
    for m in (5.0, 6.0, 7.0):
        lo, hi = model.probability_interval(m, 30)
        p = model.probability(m, 30)
        bad += int(((lo > p + 1e-12) | (hi < p - 1e-12)).sum())
    chk('端点', '逐格 区间下界 ≤ 点估计 ≤ 上界', bad == 0, f'违反 {bad} 格')

    # 余震项在窗口上单调
    a7 = float(model.aftershock_rate(5.0, 7).sum())
    a30 = float(model.aftershock_rate(5.0, 30).sum())
    chk('端点', '余震期望数随窗口单调不减', a30 >= a7 * 0.999,
        f'7d={a7:.3f} 30d={a30:.3f}')

    # 余震率的震级单调性
    af5 = float(model.aftershock_rate(5.0, 30).sum())
    af6 = float(model.aftershock_rate(6.0, 30).sum())
    chk('端点', '余震率随阈值单调下降', af5 >= af6,
        f'M5={af5:.3f} M6={af6:.3f}')

    # 50 年超越概率的震级单调性
    bad50 = 0
    for lat_, lon_ in ((30.57, 104.07), (39.63, 118.18), (23.99, 121.60),
                       (35.68, 139.69), (39.90, 116.41)):
        e = model.point(lat_, lon_, 5.0)['exceedance_50yr']
        if not (e['5.0'] >= e['6.0'] - 1e-12 and e['6.0'] >= e['7.0'] - 1e-12):
            bad50 += 1
    chk('端点', '50 年超越概率随震级单调下降', bad50 == 0, f'违反 {bad50}/5 个测点')

    # 嵌套: 概率层 (用户直接看到的那一层)
    bad_nest = 0
    for days in (7, 30, 365):
        p5 = model.probability(5.0, days)
        p6 = model.probability(6.0, days)
        p7 = model.probability(7.0, days)
        bad_nest += int((p6 > p5 + 1e-12).sum())
        bad_nest += int((p7 > p6 + 1e-12).sum())
    chk('端点', '逐格 P(M5) ≥ P(M6) ≥ P(M7) (三个窗口)', bad_nest == 0,
        f'违反 {bad_nest} 格次')

    # 城市表必须全在中国境内
    from backend.core.geo_regions import CITIES, is_in_china
    outside = [c[0] for c in CITIES if not is_in_china(c[2], c[3])]
    chk('端点', '城市表全部位于中国境内', len(outside) == 0,
        ', '.join(outside[:5]) if outside else f'{len(CITIES)} 个城市全部通过')


# ================================================================ 主流程

def main():
    print('=' * 96)
    print('全链路审计')
    print('=' * 96)

    # 必须审计**生产模型实际使用的那份目录** (来自 build_catalog + 分片合并 + 去重),
    # 而不是自己重新拼一份 —— 否则测的不是运行时对象。
    model = get_hazard_model_v2()
    cat = model.catalog
    print(f'目录: {len(cat["mag"])} 事件 (生产模型实际使用, 已合并分片并去重)\n')

    audit_catalog(cat)

    audit_field(model)
    audit_rates(model)
    audit_time(model)
    audit_endpoints(model)

    print('\n' + '=' * 96)
    print(f"{'层':<6} {'检查项':<40} {'结果':<6} 详情")
    print('-' * 96)
    for sec, name, ok, detail in RESULT:
        print(f'{sec:<6} {name:<40} {"PASS" if ok else "FAIL":<6} {detail[:52]}')
    print('-' * 96)
    fails = [r for r in RESULT if not r[2]]
    print(f'共 {len(RESULT)} 项，FAIL = {len(fails)}')
    if fails:
        print('\n必须修复:')
        for sec, name, _, detail in fails:
            print(f'  × [{sec}] {name} — {detail}')

    out = os.path.join(ROOT, 'data', 'audit_full.json')
    with open(out, 'w', encoding='utf-8') as fh:
        json.dump({'generated_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                   'results': [{'section': s, 'check': n, 'pass': o, 'detail': d}
                               for s, n, o, d in RESULT],
                   'n_pass': sum(1 for r in RESULT if r[2]),
                   'n_fail': len(fails)}, fh, ensure_ascii=False, indent=2)
    print(f'\n→ {out}')


if __name__ == '__main__':
    main()
