"""
ETAS 余震统计模型 — 用真实目录标定, 不套文献常数
================================================

为什么必须重做
--------------
旧实现把余震写成背景率的**乘性放大**且硬截断 ×2, 数学形式就错了:
藏北背景率 1.4e-5 次/天, M7 后实际 M≥5 余震率约 0.07 次/天, 差 5000 倍。
乘性系数无论怎么调都不可能跨过这个量级。

正确形式 (ETAS, Ogata 1988) 是**绝对发生率叠加**:

    λ(t, x, y) = μ(x, y)  +  Σ_{t_i < t} K · 10^{α(M_i − Mc)} · (t − t_i + c)^{−p}
                              · g(x − x_i, y − y_i; d, q)

    g(r) = (q−1)/(π d²) · (1 + r²/d²)^{−q}     (Ogata 空间核, 2D 归一化)

参数 K, α, p, c, d, q 由**本目录**的最大似然/回归标定, 并做样本外校验。

物理含义
--------
- K·10^{α(M−Mc)}: 主震生产率。α 反映大震产生余震的效率, 典型 0.8–1.2。
- p: Omori 衰减指数, 典型 0.9–1.2。p 越大衰减越快。
- c: 时间偏移 (天), 避免 t→0 发散, 典型 0.01–0.1。
- d: 空间尺度 (km), 余震带宽度。
"""
from __future__ import annotations

import logging
import math
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# 缺省参数 (标定失败时的保守回退, 来自全球平均值文献)
DEFAULT_PARAMS = {
    'K': 0.08,      # 每个 Mc 单位、每天、每 (π d²) 面积
    'alpha': 1.0,
    'p': 1.05,
    'c': 0.02,
    'd_km': 25.0,
    'q': 1.8,
}

SEC_PER_DAY = 86400.0
KM_PER_DEG = 111.0


# ------------------------------------------------------------------ 序列提取

def _haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def wells_coppersmith_length_km(mag: float) -> float:
    """
    Wells & Coppersmith (1994) 地表破裂长度 (全部断层类型):
        log10(L_km) = -3.22 + 0.69 M
    M6 → 8.3 km, M7 → 40 km, M8 → 195 km (与观测一致)
    """
    return float(10 ** (-3.22 + 0.69 * mag))


def aftershock_radius_km(mag: float, factor: float = 2.0,
                         floor_km: float = 30.0) -> float:
    """余震带等效半径: 取 2 倍地表破裂长度, 下限 30 km。"""
    return max(floor_km, factor * wells_coppersmith_length_km(mag))


def extract_sequences(cat: Dict[str, np.ndarray],
                      main_min_mag: float = 6.0,
                      aft_min_mag: float = 4.5,
                      window_days: float = 90.0,
                      radius_scale: float = 3.0,
                      max_sequences: Optional[int] = None) -> List[Dict]:
    """
    从目录中切出主震-余震序列。

    主震判定: M ≥ main_min_mag, 且在其前 window_days 内、radius 范围内
    没有更大的事件 (避免把大余震当主震)。

    radius = radius_scale × Wells-Coppersmith 破裂长度, 下限 50 km。
    这是 Reasenberg-Jones / Woessner 常用的做法。
    """
    t = cat['time'].astype(np.float64) / 1000.0 / SEC_PER_DAY   # 天
    lat, lon, mag = cat['lat'], cat['lon'], cat['mag']

    is_main = mag >= main_min_mag
    seqs: List[Dict] = []

    idx_all = np.where(is_main)[0]
    for a in idx_all:
        ta = t[a]
        prev = np.where((t < ta) & (t >= ta - window_days) & (mag > mag[a]))[0]
        if len(prev):
            d = _haversine_km(lat[a], lon[a], lat[prev], lon[prev])
            if np.any(d < 200.0):
                continue

        rad = aftershock_radius_km(float(mag[a]))
        m = (t > ta) & (t <= ta + window_days) & (mag >= aft_min_mag) & (mag < mag[a])
        if not m.any():
            seqs.append({'t0': ta, 'lat': float(lat[a]), 'lon': float(lon[a]),
                         'mag': float(mag[a]), 'radius_km': rad,
                         'aft_time': np.array([]), 'aft_mag': np.array([]),
                         'aft_dist': np.array([])})
            continue
        cand = np.where(m)[0]
        d = _haversine_km(lat[a], lon[a], lat[cand], lon[cand])
        keep = d <= rad
        cand, d = cand[keep], d[keep]

        seqs.append({
            't0': ta, 'lat': float(lat[a]), 'lon': float(lon[a]), 'mag': float(mag[a]),
            'radius_km': rad,
            'aft_time': (t[cand] - ta),
            'aft_mag': mag[cand].astype(np.float64),
            'aft_dist': d,
        })

    if max_sequences:
        seqs = seqs[:max_sequences]
    logger.info(f'[ETAS] 提取 {len(seqs)} 条主震 M>={main_min_mag} 序列')
    return seqs


# ------------------------------------------------------------------ 参数标定

def _omori_loglik(seqs: List[Dict], p: float, c: float,
                  aft_min_mag: float) -> Tuple[float, float]:
    """
    给定 p, c 计算 Omori 时间项的边际对数似然与总事件数。

    只对**时间分布**做条件似然 (空间边际化), 因为生产率 K 可以解析消去:
      L = Σ_i [ log λ(t_i) − ∫_0^T λ(u) du ]
    其中 λ(t) = (t + c)^{-p} / ∫_0^T (u+c)^{-p} du   (归一化后与 K 无关)
    """
    ll = 0.0
    n = 0
    for s in seqs:
        ta = s['aft_time']
        if len(ta) == 0:
            continue
        T = 90.0
        norm = ((T + c) ** (1 - p) - c ** (1 - p)) / (1 - p) if abs(p - 1) > 1e-6 \
               else np.log((T + c) / c)
        if norm <= 0 or not np.isfinite(norm):
            return -np.inf, n
        ll += float(np.log((ta + c) ** (-p) / norm).sum())
        n += len(ta)
    return ll, n


def fit_omori_p(seqs: List[Dict], aft_min_mag: float = 4.5) -> Tuple[float, float]:
    """网格 + 细化搜索 p ∈ [0.6, 1.6], c ∈ [0.005, 0.2] (天)。"""
    best = (-np.inf, 1.05, 0.02)
    for p in np.arange(0.60, 1.61, 0.05):
        for c in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2):
            ll, n = _omori_loglik(seqs, float(p), float(c), aft_min_mag)
            if ll > best[0]:
                best = (ll, float(p), float(c))
    # 细化
    p0, c0 = best[1], best[2]
    for p in np.arange(p0 - 0.05, p0 + 0.051, 0.01):
        for c in np.geomspace(max(0.003, c0 * 0.5), c0 * 2, 7):
            ll, n = _omori_loglik(seqs, float(p), float(c), aft_min_mag)
            if ll > best[0]:
                best = (ll, float(p), float(c))
    logger.info(f'[ETAS] Omori 拟合: p={best[1]:.3f} c={best[2]:.4f} 天 '
                f'(ll={best[0]:.1f}, n_aft={n})')
    return best[1], best[2]


def _omori_integral(h: float, p: float, c: float) -> float:
    """∫_0^h (u+c)^{-p} du"""
    if abs(p - 1.0) < 1e-6:
        return float(np.log((h + c) / c))
    return float(((h + c) ** (1 - p) - c ** (1 - p)) / (1 - p))


def temporal_fraction(h: float, p: float, c: float,
                      ref_days: float = 7.0) -> float:
    """Omori 时间积分占比: [0,h] 的余震占 [0, ref_days] 的比例。"""
    if h <= 0:
        return 0.0
    num = _omori_integral(h, p, c)
    den = _omori_integral(ref_days, p, c)
    return float(num / den) if den > 0 else 0.0


def window_ratio(elapsed: float, days: float, p: float, c: float,
                 ref_days: float = 7.0) -> float:
    """[elapsed, elapsed+days] 窗口的余震量占 [0, ref_days] 的比例。"""
    r = (temporal_fraction(elapsed + days, p, c, ref_days)
         - temporal_fraction(elapsed, p, c, ref_days))
    return float(max(0.0, min(1.0, r)))


def empirical_to_window(emp: Optional[Dict], elapsed: float, days: float,
                        params: Dict, ref_days: float = 7.0) -> Optional[Dict]:
    """
    把"主震后首 ref_days 天"的经验分布折算到 [elapsed, elapsed+days] 窗口。

    经验表里的 p_any / q10 / q50 / q90 全部是 [0, ref_days] 的实测统计量。
    直接把它们贴到一条已过 27 天的主震上, 会把 4% 说成 45% —— 这是严重
    的过度预警, 会摧毁公众对模型的信任。必须按 Omori-Utsu 核折算:

      1. 由 p_any 反推首窗等效泊松率  λ0 = -ln(1 - p_any)
      2. 衰减比 r = [F(elapsed+days) - F(elapsed)] / F(ref_days)
      3. 当前窗口  p = 1 - exp(-λ0 · r), 次数分位同步乘 r

    temporal_fraction 以 ref_days 归一化, 故 F(ref_days) = 1, r 即窗口占比。
    """
    if not emp:
        return None
    p_any = float(emp.get('p_any') or 0.0)
    r = window_ratio(elapsed, days, params['p'], params['c'], ref_days)
    if p_any <= 0:
        prob = 0.0
    else:
        lam0 = -math.log(1.0 - min(p_any, 0.999))
        prob = float(1.0 - math.exp(-lam0 * r))
    rng = [round(float(emp.get(k, 0.0)) * r, 1) for k in ('q10', 'q50', 'q90')]
    return {'p': prob, 'ratio': r, 'range': rng}


def fit_productivity(seqs: List[Dict], m_ref: float = 5.0,
                     window_days: float = 7.0
                     ) -> Tuple[float, float, Dict]:
    """
    标定生产率: E[N(M≥m_ref, 7天)] = K · 10^{α(M_main − m_ref)}

    方法: 按主震震级分箱取**箱均值**, 再对 log10(均值) 做加权最小二乘。
    为什么不用逐序列泊松回归: M9 级序列的观测量级比 M6 大 3 个数量级,
    逐序列回归会被少数巨震主导, 并让 α 外推到 M9 时爆炸。分箱均值法
    (Reasenberg & Jones 1989 的做法) 对重尾更稳健。
    """
    if not seqs:
        return DEFAULT_PARAMS['K'], DEFAULT_PARAMS['alpha'], {}

    mags = np.array([s['mag'] for s in seqs])
    nref = np.array([np.sum((s['aft_time'] <= window_days) & (s['aft_mag'] >= m_ref))
                     for s in seqs], dtype=float)

    # 0.25 级分箱
    bins = np.arange(np.floor(mags.min() * 4) / 4, mags.max() + 0.25, 0.25)
    xs, ys, ws, ns = [], [], [], []
    empirical = []
    for lo in bins:
        m = (mags >= lo) & (mags < lo + 0.25)
        k = int(m.sum())
        if k < 5:
            continue
        center = float(np.average(mags[m]))
        xs.append(center - m_ref)
        ys.append(np.log10(nref[m].mean() + 0.5))
        ws.append(np.sqrt(k))
        ns.append(k)
        # 经验分布: 大众产品必须给区间, 不能只给均值 (余震数重尾)
        v = nref[m]
        empirical.append({
            'mag_lo': round(float(lo), 2), 'mag_hi': round(float(lo + 0.25), 2),
            'n_seq': k,
            'p_any': round(float(np.mean(v >= 1)), 3),
            'q10': float(np.percentile(v, 10)),
            'q50': float(np.percentile(v, 50)),
            'q90': float(np.percentile(v, 90)),
            'mean': round(float(v.mean()), 2),
        })

    if len(xs) < 3:
        logger.warning('[ETAS] 分箱不足, 沿用缺省生产率')
        return DEFAULT_PARAMS['K'], DEFAULT_PARAMS['alpha'], {'bins': len(xs)}

    X = np.column_stack([np.ones(len(xs)), np.array(xs)])
    W = np.array(ws)
    beta, *_ = np.linalg.lstsq(X * W[:, None], np.array(ys) * W, rcond=None)

    K = float(10 ** beta[0])
    alpha = float(np.clip(beta[1], 0.3, 1.6))
    detail = {
        'bins': [{'dm': round(float(a), 2), 'log10_N': round(float(b), 3),
                  'n_seq': int(c)} for a, b, c in zip(xs, ys, ns)],
        'empirical': empirical,
        'mean_7d_nref': float(nref.mean()),
        'median_7d_nref': float(np.median(nref)),
        'm_ref': m_ref,
    }
    logger.info(f'[ETAS] 生产率: K={K:.4f} α={alpha:.3f} '
                f'(m_ref={m_ref}, {len(xs)} 箱, 均值 {nref.mean():.2f})')
    for d in detail['bins']:
        logger.info(f"    M−m_ref={d['dm']:+.2f} → log10N={d['log10_N']:+.2f} "
                    f"(n={d['n_seq']})")
    return K, alpha, detail


def fit_spatial(seqs: List[Dict]) -> Tuple[float, float]:
    """
    拟合 Ogata 空间核 g(r) ∝ (1 + r²/d²)^{-q}。

    用余震距离的经验分布做最大似然: 对 r_i > 0 的样本,
      log L = Σ [ log(q-1) − log(π d²) − q·log(1 + r_i²/d²) ]
    (该核在无穷平面归一化; 实际受 radius 截断, 这里用截断归一化修正)
    """
    r = np.concatenate([s['aft_dist'] for s in seqs if len(s['aft_dist'])]) \
        if seqs else np.array([])
    r = r[r > 1.0]
    if len(r) < 200:
        logger.warning('[ETAS] 余震距离样本不足, 沿用缺省空间核')
        return DEFAULT_PARAMS['d_km'], DEFAULT_PARAMS['q']

    best = (-np.inf, 25.0, 1.8)
    for d in np.geomspace(5, 120, 25):
        for q in np.arange(1.2, 2.61, 0.1):
            # 截断到 Rmax=400km 的归一化
            Rmax = 400.0
            Z = (1 - (1 + (Rmax / d) ** 2) ** (1 - q))
            if Z <= 0:
                continue
            logpdf = (np.log((q - 1) / (np.pi * d * d))
                      - q * np.log1p((r / d) ** 2) - np.log(Z))
            ll = float(logpdf.sum())
            if ll > best[0]:
                best = (ll, float(d), float(q))
    logger.info(f'[ETAS] 空间核拟合: d={best[1]:.1f} km q={best[2]:.2f} '
                f'(n={len(r)}, 中位距离={np.median(r):.0f} km)')
    return best[1], best[2]


def calibrate(cat: Dict[str, np.ndarray], main_min_mag: float = 6.0,
              m_ref: float = 5.0) -> Dict[str, float]:
    """完整标定入口, 返回参数 dict。"""
    seqs = extract_sequences(cat, main_min_mag=main_min_mag,
                             aft_min_mag=m_ref - 0.5)
    if len(seqs) < 20:
        logger.warning('[ETAS] 序列过少, 返回缺省参数')
        return dict(DEFAULT_PARAMS)

    p, c = fit_omori_p(seqs, m_ref - 0.5)
    K, alpha, detail = fit_productivity(seqs, m_ref=m_ref)
    d, q = fit_spatial(seqs)

    params = {'K': K, 'alpha': alpha, 'p': p, 'c': c, 'd_km': d, 'q': q,
              'm_ref': m_ref, 'n_sequences': len(seqs),
              'mean_7d_nref': detail.get('mean_7d_nref'),
              'empirical': detail.get('empirical', []),
              'main_min_mag': main_min_mag, 'aft_min_mag': m_ref - 0.5}
    logger.info(f'[ETAS] 标定完成: K={K:.4f} α={alpha:.3f} p={p:.3f} c={c:.4f} '
                f'd={d:.1f}km q={q:.2f}')
    return params


def expected_count(main_mag: float, m_target: float, days: float,
                   params: Dict[str, float], b_value: float = 1.0) -> float:
    """
    单个主震在未来 days 天内产生 M≥m_target 余震的期望数 (全域)。

    N = K · 10^{α(M_main − m_ref)} · T(days) · 10^{−b(m_target − m_ref)}
    """
    ref_days = params.get('ref_days', 7.0)
    frac = temporal_fraction(days, params['p'], params['c'], ref_days)
    n_ref = params['K'] * 10 ** (params['alpha'] * (main_mag - params['m_ref']))
    n_m = n_ref * 10 ** (-b_value * (m_target - params['m_ref']))
    return float(max(n_m * frac, 0.0))


# ------------------------------------------------------------------ 校验

def validate(cat: Dict[str, np.ndarray], params: Dict[str, float],
             test_lo: float = 2023.0, test_hi: float = 2026.9,
             horizons=(1, 3, 7, 30)) -> Dict:
    """
    样本外校验: 用 test 期的主震, 比较预测 vs 实际余震数。

    h = 7 天是拟合基准 (自洽性检查); h = 1/3/30 天是**外推预测**,
    才是对 Omori 时间衰减是否正确的真实检验。
    """
    from backend.core.catalog_store import subset as _subset
    from scipy import stats

    m_ref = params.get('m_ref', 5.0)
    test = _subset(cat, test_lo, test_hi, m_ref - 0.5)
    seqs = extract_sequences(test, main_min_mag=params.get('main_min_mag', 6.0),
                             aft_min_mag=m_ref - 0.5)

    out = {'n_sequences': len(seqs), 'm_ref': m_ref, 'horizons': {}}
    for h in horizons:
        preds, obss = [], []
        for s in seqs:
            lam = expected_count(s['mag'], m_ref, h, params)
            obs = float(np.sum((s['aft_time'] <= h) & (s['aft_mag'] >= m_ref)))
            preds.append(lam)
            obss.append(obs)

        if not preds:
            continue
        preds = np.array(preds)
        obss = np.array(obss)
        tp, to = preds.sum(), obss.sum()
        nt = float(min(stats.poisson.cdf(to, tp), stats.poisson.sf(to - 1, tp))) \
            if tp > 0 else float('nan')
        rel = (obss + 0.5) / (preds + 0.5)
        out['horizons'][str(h)] = {
            'n_seq': int(len(preds)),
            'obs_total': float(to),
            'pred_total': float(tp),
            'obs_over_pred': float(to / tp) if tp > 0 else None,
            'n_test_pvalue': nt,
            'median_ratio': float(np.median(rel)),
            'frac_within_2x': float(np.mean((rel > 0.5) & (rel < 2.0))),
            'fitted_baseline': (h == 7),
        }
        logger.info(
            f"[ETAS-VAL] {h:2d}d: 观测={to:.0f} 预测={tp:.1f} "
            f"比值={to/max(tp,1e-9):.2f} N-test p={nt:.3f} "
            f"中位比值={np.median(rel):.2f} 2倍内={100*np.mean((rel>0.5)&(rel<2.0)):.0f}%"
            + ('  [拟合基准]' if h == 7 else '  [外推]'))

    return out
