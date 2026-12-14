# -*- coding: utf-8 -*-
"""
模型冻结认证 (Freeze Certification)
===================================

用途: 在"确定使用这一版做预测与交付"之前, 用**可证伪的断言**逐层核验
数据源 → 场 → 率 → 时间 → 端点 → 确定性。任何一项 FAIL, 该版本不得冻结。

与 audit_full.py 的分工:
  · audit_full.py —— 缺陷狩猎 (宽口径, 允许发现"审计器自身"的问题)
  · 本文件        —— 交付放行 (窄而硬, 只判断"能不能用", 全项必须 PASS)

每项检查都必须能从数字上被推翻。不接受"看起来对"。
"""
from __future__ import annotations

import io
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(ROOT, 'data', 'cache')
BASE = 'http://127.0.0.1:8000'

RESULTS: List[Tuple[str, str, bool, str]] = []


def chk(layer: str, name: str, ok: bool, detail: str = '') -> bool:
    RESULTS.append((layer, name, bool(ok), str(detail)))
    return bool(ok)


def _get(path: str, timeout: int = 180):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read().decode())


# ============================================================ A. 数据源层

def layer_a(model) -> None:
    from backend.core.catalog_store import aki_uts_u_b, subset, to_utc_year
    cat = model.catalog
    n = len(cat['mag'])
    yr = to_utc_year(cat['time'])

    chk('A数据源', '事件数 > 200000', n > 200000, f'{n} 事件')
    chk('A数据源', '时间覆盖 1900–至今',
        yr.min() < 1901 and yr.max() > 2026.7, f'{yr.min():.2f}–{yr.max():.2f}')
    chk('A数据源', '无 NaN / inf',
        all(np.isfinite(cat[k]).all() for k in ('lat', 'lon', 'mag', 'depth')),
        'lat/lon/mag/depth 全部有限')
    chk('A数据源', '经纬度范围合法',
        bool((np.abs(cat['lat']) <= 90).all() and (np.abs(cat['lon']) <= 180).all()),
        f'lat[{cat["lat"].min():.1f},{cat["lat"].max():.1f}] '
        f'lon[{cat["lon"].min():.1f},{cat["lon"].max():.1f}]')
    chk('A数据源', '震级在 [4.4, 9.7]',
        bool((cat['mag'] >= 4.4).all() and (cat['mag'] <= 9.7).all()),
        f'M{cat["mag"].min():.1f}–M{cat["mag"].max():.1f}')
    # 深度: USGS 对海平面以上的解（矿山/火山/定位不良）会给负深度，
    # 实测 28 条 min=-3.0 km，属合法观测值。深度不参与本模型任何计算，只需范围合理。
    chk('A数据源', '深度范围合理 (-10..800 km)',
        bool((cat['depth'] >= -10).all() and (cat['depth'] <= 800).all()),
        f'min {cat["depth"].min():.1f} / max {cat["depth"].max():.1f} km '
        f'(负深度 {int((cat["depth"] < 0).sum())} 条, 均为海平面以上解)')
    chk('A数据源', '时间严格升序', bool((np.diff(cat['time']) >= 0).all()),
        '单调不减 (下游二分/切片依赖此性质)')

    # 无重复: 相邻记录不同时满足 (dt<=2s 且 距离<=15km 且 |dmag|<=0.05)
    t, la, lo, mg = cat['time'], cat['lat'], cat['lon'], cat['mag']
    dup = 0
    for i in range(len(t) - 1):
        if t[i + 1] - t[i] > 2000:
            continue
        if abs(mg[i + 1] - mg[i]) > 0.05:
            continue
        dy = (la[i + 1] - la[i]) * 111.0
        dx = (lo[i + 1] - lo[i]) * 111.0 * math.cos(math.radians(la[i]))
        if dy * dy + dx * dx <= 225:
            dup += 1
    chk('A数据源', '无重复事件残留', dup == 0, f'{dup} 对')

    # 核试验
    from backend.core.catalog_store import NUCLEAR_TEST_SITES  # noqa
    sites = [('塞米巴拉金斯克', 49.3, 50.5, 77.5, 79.8, 1949, 1990),
             ('新地岛', 70.5, 74.5, 54.0, 58.0, 1955, 1991),
             ('内华达', 36.8, 37.5, -116.6, -115.7, 1951, 1993),
             ('穆鲁罗瓦', -22.0, -21.3, -138.9, -138.4, 1966, 1997),
             ('罗布泊', 40.0, 41.0, 88.0, 89.8, 1964, 1997)]
    tot = 0
    detail = []
    for nm, a0, a1, o0, o1, y0, y1 in sites:
        sel = ((cat['lat'] >= a0) & (cat['lat'] <= a1) & (cat['lon'] >= o0)
               & (cat['lon'] <= o1) & (yr >= y0) & (yr <= y1))
        c = int(sel.sum())
        tot += c
        if c:
            detail.append(f'{nm}={c}')
    chk('A数据源', '无核试验事件', tot == 0, f'残留 {tot} 条 {detail}')

    # b 值: M≥5.5 应稳定 (该阈值以上目录完整)
    bs = {}
    for lo, hi in ((1976, 2000), (2000, 2013), (2013, 2026)):
        s = subset(cat, lo, hi, 5.5)
        b = aki_uts_u_b(s, 5.5, min_events=200)
        bs[f'{lo}-{hi - 1}'] = round(float(b), 3) if b else None
    ok = all(v is not None and 0.90 <= v <= 1.15 for v in bs.values())
    chk('A数据源', 'b 值稳定 (M≥5.5, 0.90–1.15)', ok, str(bs))

    # 新鲜度
    last = datetime.fromtimestamp(int(cat['time'].max()) / 1000)
    gap_h = (datetime.now() - last).total_seconds() / 3600
    chk('A数据源', '目录新鲜度 < 24h', gap_h < 24,
        f'最新事件 {last:%Y-%m-%d %H:%M} ({gap_h:.1f}h 前)')


# ============================================================ B. 空间场层

def layer_b(model) -> None:
    from backend.core.hazard_model_v2 import LATS, LONS, NLAT, NLON
    fields = {}
    for m in (5.0, 6.0, 7.0):
        f = model.spatial_field(m)
        fields[m] = f
        chk('B空间场', f'M≥{m:.0f} 归一化 (Σ=1)', abs(f.sum() - 1.0) < 1e-6,
            f'Σ={f.sum():.9f}')
        chk('B空间场', f'M≥{m:.0f} 无 NaN/inf', bool(np.isfinite(f).all()),
            f'min={f.min():.2e} max={f.max():.2e}')
        chk('B空间场', f'M≥{m:.0f} 全为正 (无零概率陷阱)',
            bool((f > 0).all()), f'最小 {f.min():.3e}')

        # 经度接缝: 必须用**局部**判据。
        # 错误做法: 拿跨日期线 (1.0°) 的落差去比"每隔 30° 取一条经线"的落差 ——
        #   日期线正好穿过汤加-克马德克 (全球最活跃区), 而 0°/30°E/60°E 多为安静区,
        #   这个指标测的是"活跃区 vs 安静区", 不是"接缝是否连续"。
        # 正确做法: 比较跨日期线的**每度梯度**与紧邻两侧的每度梯度。
        #   g_seam 跨 1.0°, g_left/g_right 各跨 0.5° → 归一化到每度后比较。
        g_seam = float(np.abs(f[:, 0] - f[:, -1]).mean())
        g_left = float(np.abs(f[:, -1] - f[:, -2]).mean())
        g_right = float(np.abs(f[:, 1] - f[:, 0]).mean())
        ratio = g_seam / max(g_left + g_right, 1e-30)
        chk('B空间场', f'M≥{m:.0f} 经度接缝连续 (<2.0x 局部梯度)', ratio < 2.0,
            f'跨日期线 {g_seam:.2e}/1.0° vs 两侧 {g_left:.2e}+{g_right:.2e}/0.5° '
            f'→ {ratio:.2f}x')

        # 质量集中度: top1% 格点占多少场质量 (越高越"尖")
        flat = np.sort(f.ravel())[::-1]
        n1 = int(flat.size * 0.01)
        chk('B空间场', f'M≥{m:.0f} top1% 质量合理 (10–70%)',
            0.10 < float(flat[:n1].sum()) < 0.70,
            f'{flat[:n1].sum() * 100:.1f}%')

    # 嵌套: 逐格 P(M5) ≥ P(M6) ≥ P(M7)
    p = {m: model.probability(m, 30.0) for m in (5.0, 6.0, 7.0)}
    v1 = int((p[6.0] > p[5.0] + 1e-12).sum())
    v2 = int((p[7.0] > p[6.0] + 1e-12).sum())
    chk('B空间场', '物理嵌套 P(M5)≥P(M6)≥P(M7)', v1 == 0 and v2 == 0,
        f'M6>M5 违反 {v1} 格, M7>M6 违反 {v2} 格')


# ============================================================ C. 速率层

def layer_c(model) -> None:
    from backend.core.hazard_model_v2 import OBSERVED_GLOBAL_RATES
    for m, want in OBSERVED_GLOBAL_RATES.items():
        got = float(model.background_rate(m).sum())
        chk('C速率', f'M≥{m:.0f} 空间积分 = 全球锚定', abs(got - want) < 0.5,
            f'{got:.2f} vs {want:.1f} /yr')

    # 时间单调
    for m in (5.0, 6.0, 7.0):
        p7 = model.probability(m, 7.0)
        p30 = model.probability(m, 30.0)
        p365 = model.probability(m, 365.0)
        bad = int(((p7 > p30 + 1e-12) | (p30 > p365 + 1e-12)).sum())
        chk('C速率', f'M≥{m:.0f} 概率随时间单调', bad == 0,
            f'违反 {bad} 格')

    # 余震项随时间单调
    for m in (5.0, 7.0):
        a7 = float(model.aftershock_rate(m, 7.0).sum())
        a30 = float(model.aftershock_rate(m, 30.0).sum())
        a365 = float(model.aftershock_rate(m, 365.0).sum())
        chk('C速率', f'M≥{m:.0f} 余震期望随窗口单调',
            a7 <= a30 <= a365, f'{a7:.2f} ≤ {a30:.2f} ≤ {a365:.2f}')

    # 50 年超越概率单调 (同一格)
    for name, la, lo in [('成都', 30.57, 104.07), ('唐山', 39.63, 118.18),
                         ('东京', 35.68, 139.69)]:
        e = model.point(la, lo, 5.0)['exceedance_50yr']
        ok = e['5.0'] >= e['6.0'] >= e['7.0'] > 0
        chk('C速率', f'{name} 50年概率随震级递减', ok,
            f"{e['5.0']*100:.1f}% / {e['6.0']*100:.1f}% / {e['7.0']*100:.2f}%")

    # 低震级外推方向正确 (b≈1 → 每降 1 级约 10 倍)
    r45 = float(model.background_rate(4.5).sum())
    r55 = float(model.background_rate(5.5).sum())
    chk('C速率', '低震级外推方向正确', 5.0 < r45 / max(r55, 1e-9) < 20.0,
        f'M4.5/M5.5 = {r45/r55:.2f} (b≈1 应约 10)')

    # 余震空间支撑: 不得出现全局弥散 (应与主震数同量级的有限格点)
    ms = model.active_mainshocks
    if ms:
        af = model.aftershock_rate(5.0, 30.0)
        nz = int((af > 0).sum())
        cap = len(ms) * int((2 * 6.0 / 0.5) ** 2)
        chk('C速率', '余震场空间支撑有限', nz <= cap,
            f'{nz} 格 ≤ 上限 {cap} ({len(ms)} 条主震)')
        chk('C速率', '主震序列非空', len(ms) >= 1,
            f'{len(ms)} 条, 最新 M{max(x["mag"] for x in ms):.1f}')


# ============================================================ D. 时间层

def layer_d(model) -> None:
    """
    时间层。

    注意判据口径: elapsed_days 是**在主震序列被计算的那一刻**算出的, 与"当前时刻"
    天然相差"模型已存活的时间"。用 now 去比对是错误判据（会随进程运行时间增长而
    必然失败）。正确做法是两步:
      ① 内部一致性: elapsed_days 必须等于 (computed_at_ms − time_ms)/86400000
      ② 新鲜度: 缓存必须不超过 MS_REFRESH_SEC, 否则长跑进程会系统性高估余震概率
    """
    from datetime import datetime as _dt
    from backend.core.hazard_model_v2 import MS_REFRESH_SEC
    ms = model.active_mainshocks
    if ms:
        worst_rel = max(abs((x['computed_at_ms'] - x['time_ms']) / 86400_000.0
                            - x['elapsed_days']) for x in ms)
        chk('D时间', 'elapsed_days 与自身时间戳一致 (<1s)', worst_rel < 1.0 / 86400,
            f'最大偏差 {worst_rel * 86400:.3f}s ({len(ms)} 条序列)')

        now_ms = int(_dt.now(timezone.utc).timestamp() * 1000)
        age_s = max((now_ms - x['computed_at_ms']) / 1000.0 for x in ms)
        chk('D时间', f'主震缓存新鲜度 ≤ {MS_REFRESH_SEC}s', age_s <= MS_REFRESH_SEC + 5,
            f'最旧 {age_s:.1f}s —— 长跑进程不会冻结 elapsed_days')

    # 源码层: 不得有 utcnow().timestamp()
    # 必须用 AST 排除文档字符串 —— 代码里有一处 docstring 正是在警告"不要这样写",
    # 按行文本匹配会把它当违规，属假阳性。
    import ast
    hits = []
    for f in ('backend/core/hazard_model_v2.py', 'backend/core/catalog_store.py',
              'backend/api/citizen_routes.py', 'backend/api/fp_routes.py'):
        p = os.path.join(ROOT, f)
        src = open(p, encoding='utf-8').read()
        tree = ast.parse(src)
        doc_lines = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef,
                                 ast.AsyncFunctionDef, ast.ClassDef)):
                body = getattr(node, 'body', None) or []
                if body and isinstance(body[0], ast.Expr) and \
                        isinstance(body[0].value, ast.Constant) and \
                        isinstance(body[0].value.value, str):
                    e = body[0]
                    for ln in range(e.lineno, (e.end_lineno or e.lineno) + 1):
                        doc_lines.add(ln)
        for ln, line in enumerate(src.splitlines(), 1):
            if ln in doc_lines:
                continue
            code = line.split('#')[0]
            if 'utcnow().timestamp()' in code:
                hits.append(f'{f}:{ln}')
    chk('D时间', '无 utcnow().timestamp() 混用', not hits, ', '.join(hits) or 'ok')


# ============================================================ E. 端点层

def layer_e() -> None:
    eps = [
        '/api/health',
        '/api/citizen/profile?lat=30.57&lon=104.07&mag=5',
        '/api/citizen/regions?mag=5&days=30&scope=global&top_k=10',
        '/api/citizen/regions?mag=5&days=30&scope=china&top_k=10',
        '/api/citizen/cities?mag=5&days=30&limit=20',
        '/api/citizen/aftershocks?min_main_mag=6.5&mag=5',
        '/api/citizen/nearby?lat=30.57&lon=104.07&radius_km=500&days=3650',
        '/api/citizen/hazard-grid?lat=30.57&lon=104.07&radius_lat=8&radius_lon=24',
        '/api/citizen/basemap',
        '/api/citizen/transparency',
        '/api/citizen/validation',
        '/api/citizen/calibration',
        '/api/fp/predictions?m=5&days=30&top_k=10',
        '/api/fp/predictions?m=6&days=30&top_k=10',
        '/api/fp/predictions?m=7&days=30&top_k=10',
        '/api/fp/china?m=5&days=30&top_k=10',
        '/api/fp/aftershocks?days=7&min_mainshock_mag=6',
        '/api/fp/rate-field?m=5&downsample=4',
    ]
    bad = []
    tmax = 0.0
    for p in eps:
        t0 = time.time()
        try:
            _get(p)
        except Exception as ex:
            bad.append(f'{p} → {type(ex).__name__}')
        tmax = max(tmax, time.time() - t0)
    chk('E端点', f'{len(eps)} 个端点全部 200', not bad,
        '; '.join(bad) or f'最慢 {tmax:.2f}s')

    # 概率合法性
    d = _get('/api/fp/predictions?m=6&days=30&top_k=10')
    ps = [x['probability'] for x in d['top_predictions']]
    chk('E端点', '概率全部在 [0,1]', all(0.0 <= v <= 1.0 for v in ps),
        f'{len(ps)} 条, 范围 {min(ps):.4f}–{max(ps):.4f}')

    # 区间包含点估计
    ok = True
    for m in (5, 6, 7):
        dd = _get(f'/api/fp/predictions?m={m}&days=30&top_k=10')
        for x in dd['top_predictions']:
            lo, hi = x['probability_interval_90']
            if not (lo - 1e-9 <= x['probability'] <= hi + 1e-9):
                ok = False
    chk('E端点', '概率区间包含点估计', ok, '3 个阈值 × 10 条')

    # 去重
    ok = True
    for scope in ('global', 'china'):
        dd = _get(f'/api/citizen/regions?mag=5&days=30&scope={scope}&top_k=12')
        pl = [r['place'] for r in dd['regions']]
        if len(pl) != len(set(pl)):
            ok = False
    chk('E端点', '震区榜按地名去重', ok, 'global + china')

    # 城市榜必须都在中国境内
    from backend.core.geo_regions import is_in_china
    dd = _get('/api/citizen/cities?mag=5&days=30&limit=20')
    out = [c['city'] for c in dd['cities'] if not is_in_china(c['lat'], c['lon'])]
    chk('E端点', '城市榜全部在境内', not out, f'境外 {out}' if out else f'{len(dd["cities"])} 城')

    # 震级下限拒绝
    try:
        _get('/api/citizen/profile?lat=30&lon=104&mag=4.0')
        chk('E端点', '拒绝 M<4.5 查询', False, '仍接受 4.0')
    except urllib.error.HTTPError as ex:
        chk('E端点', '拒绝 M<4.5 查询', ex.code == 422, f'HTTP {ex.code}')

    # 成绩单必须来自评估文件
    t = _get('/api/citizen/transparency')
    sk = t['skill']['spatial_top1pct_capture']
    f_path = os.path.join(ROOT, 'data', 'production_accuracy.json')
    prod = json.load(open(f_path, encoding='utf-8'))
    same = True
    for mk in ('M5', 'M6', 'M7'):
        want = prod['thresholds'][mk]['test']['top1pct_capture']
        if abs(sk[mk]['new'] - want) > 0.05:
            same = False
    chk('E端点', '成绩单数值 = 生产评估文件', same,
        ' / '.join(f"{mk} {sk[mk]['new']}" for mk in ('M5', 'M6', 'M7')))
    chk('E端点', '滚动回测已接入', t['rolling_backtest']['n_folds'] == 23,
        f"{t['rolling_backtest']['n_folds']} 季, "
        f"M5 {t['rolling_backtest']['aggregate']['M5']['top1pct_weighted']}%")


# ============================================================ F. 确定性层

def layer_f(model) -> None:
    a = model.point(30.57, 104.07, 5.0)
    b = model.point(30.57, 104.07, 5.0)
    same = all(a['probabilities'][k]['probability'] == b['probabilities'][k]['probability']
               for k in ('7', '30', '365'))
    chk('F确定性', '同点重复查询逐位一致', same,
        f"30d={a['probabilities']['30']['probability']:.12g}")

    f1 = model.spatial_field(6.0)
    f2 = model.spatial_field(6.0)
    chk('F确定性', '空间场缓存不漂移', bool(np.array_equal(f1, f2)),
        '两次取同一场完全相等')

    d1 = _get('/api/fp/predictions?m=6&days=30&top_k=10')
    d2 = _get('/api/fp/predictions?m=6&days=30&top_k=10')
    k1 = [(x['lat'], x['lon'], x['probability']) for x in d1['top_predictions']]
    k2 = [(x['lat'], x['lon'], x['probability']) for x in d2['top_predictions']]
    chk('F确定性', '端点重复调用结果一致', k1 == k2, f'{len(k1)} 条逐位相同')


# ============================================================ G. 校准层

def layer_g() -> None:
    """
    头部校准 —— 只有这一项决定"界面上那个数字可不可信"。

    界面永远展示概率最高的格点, 所以必须检验: 排在前面的格子, 我们说的概率对不对。
    近零格点的相对误差不计入判据 (预测 1e-5 而实际 3e-7 差 30 倍, 但对用户的
    信息都是"几乎不可能"), 但必须如实披露。
    """
    p = os.path.join(ROOT, 'data', 'stratified_calibration.json')
    if not os.path.exists(p):
        chk('G校准', '分层校准产物存在', False, '缺 data/stratified_calibration.json')
        return
    d = json.load(open(p, encoding='utf-8'))
    for mk in ('M5', 'M6', 'M7'):
        if mk not in d:
            chk('G校准', f'{mk} 头部校准', False, '未计算')
            continue
        h = d[mk].get('head_calibration') or {}
        t100, t3000 = h.get('top100'), h.get('top3000')
        ok = (t100 is not None and t3000 is not None
              and 0.70 <= t100 <= 1.45 and 0.70 <= t3000 <= 1.45)
        chk('G校准', f'{mk} 头部校准 (top100/top3000 ∈ [0.70,1.45])', ok,
            f'top100={t100} top3000={t3000} 全网格={h.get("all")}')
        chk('G校准', f'{mk} 头部残差方向 (观测≥预测=保守)', (t3000 or 0) >= 0.95,
            f'{t3000}')

    # 校准因子必须与校准产物一致
    cal = os.path.join(ROOT, 'data', 'calibration_eval.json')
    if os.path.exists(cal):
        c = json.load(open(cal, encoding='utf-8'))
        from backend.core.hazard_model_v2 import get_hazard_model_v2
        model = get_hazard_model_v2()
        bad = []
        for m in (5.0, 6.0, 7.0):
            want = c['factors'].get(str(m))
            got = model.calibration_factor(m)
            if want is None or abs(got - want) > 1e-6:
                bad.append(f'M{m:.0f} 生产 {got:.4f} vs 文件 {want}')
        chk('G校准', '校准因子与评估文件一致', not bad, '; '.join(bad) or 'ok')
        # 校正后残差
        rows = []
        for mk in ('M5', 'M6', 'M7'):
            v = c['thresholds'][mk].get('test_after') or {}
            rows.append(f"{mk} {v.get('obs_over_pred')}")
        chk('G校准', '检验期校正后 obs/pred ∈ [0.80,1.25]',
            all(0.80 <= (c['thresholds'][mk]['test_after']['obs_over_pred'] or 0) <= 1.25
                for mk in ('M5', 'M6', 'M7')),
            ' | '.join(rows))


# ============================================================ 主流程

def main() -> int:
    print('=' * 96)
    print('模型冻结认证 — 逐层可证伪检查')
    print(f'时间: {datetime.now(timezone.utc).isoformat(timespec="seconds")}')
    print('=' * 96)

    from backend.core.hazard_model_v2 import get_hazard_model_v2
    t0 = time.time()
    model = get_hazard_model_v2()
    _ = model.catalog
    print(f'模型加载 {time.time() - t0:.2f}s | 目录 {len(model.catalog["mag"])} 事件\n')

    layer_a(model)
    layer_b(model)
    layer_c(model)
    layer_d(model)
    layer_e()
    layer_f(model)
    layer_g()

    layers = ['A数据源', 'B空间场', 'C速率', 'D时间', 'E端点', 'F确定性', 'G校准']
    print(f'\n{"层":<10} {"通过":>5} {"失败":>5}   失败项')
    print('-' * 96)
    total_fail = 0
    for L in layers:
        rows = [r for r in RESULTS if r[0] == L]
        nf = [r[1] for r in rows if not r[2]]
        total_fail += len(nf)
        print(f'{L:<10} {len(rows) - len(nf):>5} {len(nf):>5}   {", ".join(nf) or "—"}')
    print('-' * 96)
    print(f'合计 {len(RESULTS)} 项, 失败 {total_fail} 项')

    if total_fail:
        print('\n失败明细:')
        for L, name, ok, detail in RESULTS:
            if not ok:
                print(f'  [{L}] {name}: {detail}')
    else:
        print('\n★ 全部通过 — 该版本可冻结作为交付基线')

    out = {
        'generated_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'n_checks': len(RESULTS), 'n_failed': total_fail,
        'verdict': 'PASS' if total_fail == 0 else 'FAIL',
        'checks': [{'layer': L, 'name': n, 'pass': ok, 'detail': d}
                   for L, n, ok, d in RESULTS],
    }
    with open(os.path.join(ROOT, 'data', 'freeze_certification.json'), 'w',
              encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print('\n已写入 data/freeze_certification.json')
    return total_fail


if __name__ == '__main__':
    sys.exit(0 if main() == 0 else 1)
