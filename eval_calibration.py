"""
概率校准检验与校正 — "模型说 0.1% 的时候, 真实发生率是不是 0.1%?"
================================================================

为什么必须做这件事
------------------
Top1% 捕获率和信息增益度量的是**排序技巧**: 模型能不能把危险的地方排在前面。
它们回答不了客户最关心的那个问题:

    你说"未来 30 天这里 0.25%", 这个 0.25% 是真的吗?

排序很好但概率整体放大 1.5 倍的模型, 对公众是有害的 —— 它会制造不必要的恐慌;
反过来缩小, 会让人无视真实风险。这两种偏差 Top1% 都看不出来。

两个口径必须分开 (这是最容易出错的地方)
----------------------------------------
  计数口径  λ(x,Δt) = 物理期望**次数**          → Σ_x λ = 全球实测次数, 可核验
  占用口径  p(x,Δt) = 至少发生**一次**的概率     → 对公众展示的就是这个

泊松模型令 p = 1−exp(−λ), 隐含"事件独立"。但真实地震是丛聚的: 一次大余震序列
会让同一格 30 天内出现 5 次事件 —— 计数是 5, "至少一次"的答案只是 1。
所以 1−exp(−λ) **系统性高估**占用概率, 且 λ 越大高估越多。

本检验的方法 (cell-window 可靠性)
----------------------------------
  1. 空间场用 ≤2013 的数据建 (网格), 核权重用 2013–2017 拟合 —— 无泄漏
  2. 检验期切成不重叠的 30 天窗口
  3. 对每个窗口起点 t_w, 用**当时可见**的信息算该窗口的概率场:
         p(x, w) = 1 − exp(−[k·λ_bg(x)·Δt + λ_af(x, t_w, Δt)])
     余震项只允许使用 t_w 之前已发生的主震 (严格因果)
  4. 逐格累加 Σ_w p(x,w) 与实际"该格出现 ≥1 次事件的窗口数"
  5. 按预测概率分箱, 比较 观测/预测。理想值 = 1.00

校准因子 k
----------
  VALIDATE (2017–2022) 上求解使 Σ_cells Σ_w [1−exp(−k·λ_bg·Δt)] = Σ 观测占用数
  的 k (一维单调方程, 唯一解)。TEST (2022–2026) 只用于验证, 不参与拟合。

输出
----
  data/calibration_map.json   ← 生产模型读取 (每阈值一个 k)
  data/calibration_eval.json  ← 完整可靠性表 + 校正前后对比

用法
----
  python eval_calibration.py
"""
from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.core import etas
from backend.core.catalog_store import (
    build_catalog, from_utc_year, subset, to_utc_year,
)
from backend.core.hazard_model_v2 import (
    FIELD_CFG, GRID_RES, LATS, LONS, NLAT, NLON, OBSERVED_GLOBAL_RATES,
    _build_basis, _deposit_kernel, _events_to_grid, _fit_weights,
)

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger('CALIB')

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(ROOT, 'data', 'cache')
OUT_PATH = os.path.join(ROOT, 'data', 'calibration_eval.json')
MAP_PATH = os.path.join(ROOT, 'data', 'calibration_map.json')

GRID_BUILD_END = 2013.0
WEIGHT_END = 2017.0
VALIDATE = (2017.0, 2022.0)
TEST = (2022.0, 2026.81)
WINDOW_DAYS = 30.0

MIN_MAIN_MAG = 6.0
AFTERSHOCK_WINDOW = 60.0


# ---------------------------------------------------------------- 目录

def load_catalog() -> Dict[str, np.ndarray]:
    cat = build_catalog(2000, 2026, 4.5, CACHE_DIR, end_date='2026-10-23')
    for fname in ('cat_1976_2000_m5.5_v2.npz', 'cat_1900_1975_m6_v2.npz'):
        p = os.path.join(CACHE_DIR, fname)
        if not os.path.exists(p):
            continue
        z = np.load(p)
        add = {k: z[k] for k in ('lat', 'lon', 'mag', 'time', 'depth')}
        cat = {k: np.concatenate([add[k], cat[k]]) for k in cat}
        o = np.argsort(cat['time'])
        cat = {k: v[o] for k, v in cat.items()}
    return cat


# ---------------------------------------------------------------- 建场

def build_field(cat: Dict[str, np.ndarray], target_mag: float
                ) -> Tuple[np.ndarray, np.ndarray, int]:
    """完全按生产 FIELD_CFG 建场, 但把"现在"钉在 2017, 使检验期无泄漏。"""
    cfg = FIELD_CFG[target_mag]
    lo = max(GRID_BUILD_END - cfg['years_back'], 1900.0)
    sub = subset(cat, lo, GRID_BUILD_END, cfg['cat_min_mag'])
    if len(sub['mag']) < 100:
        sub = subset(cat, lo, GRID_BUILD_END, cfg['cat_min_mag'] - 0.5)

    basis = _build_basis(_events_to_grid(sub['lat'], sub['lon']))
    hold = subset(cat, GRID_BUILD_END, WEIGHT_END, cfg['cat_min_mag'])
    w = _fit_weights(basis, hold['lat'], hold['lon'])
    field = np.tensordot(w, basis, axes=(0, 0))
    field = field / max(field.sum(), 1e-300)
    # 唯一组装入口 —— 不要再复制地板的实现, 否则改生产代码后成绩不会变
    from backend.core.hazard_model_v2 import assemble_field
    field = assemble_field(field, target_mag)
    return field, w, int(len(sub['mag']))


# ---------------------------------------------------------------- 因果余震

def mainshocks_asof(cat: Dict[str, np.ndarray], ref_ms: int,
                    min_mag: float = MIN_MAIN_MAG,
                    window_days: float = AFTERSHOCK_WINDOW) -> List[Dict]:
    lo = ref_ms - int(window_days * 86400 * 1000)
    idx = np.where((cat['time'] >= lo) & (cat['time'] <= ref_ms)
                   & (cat['mag'] >= min_mag))[0]
    out = []
    for a in idx:
        ta = cat['time'][a]
        prev = np.where((cat['time'] < ta)
                        & (cat['time'] >= ta - 7 * 86400_000)
                        & (cat['mag'] > cat['mag'][a]))[0]
        if len(prev):
            d = etas._haversine_km(cat['lat'][a], cat['lon'][a],
                                   cat['lat'][prev], cat['lon'][prev])
            if np.any(d < 200):
                continue
        out.append({'lat': float(cat['lat'][a]), 'lon': float(cat['lon'][a]),
                    'mag': float(cat['mag'][a]),
                    'elapsed_days': (ref_ms - ta) / 86400.0 / 1000.0})
    return out


def aftershock_rate_asof(p: Dict, ms_list: List[Dict], mag: float,
                         days: float) -> np.ndarray:
    rate = np.zeros((NLAT, NLON))
    for ms in ms_list:
        n_ref = p['K'] * 10 ** (p['alpha'] * (ms['mag'] - p['m_ref']))
        n_ref *= 10 ** (-1.0 * (mag - p['m_ref']))
        remain = (etas.temporal_fraction(ms['elapsed_days'] + days, p['p'], p['c'])
                  - etas.temporal_fraction(ms['elapsed_days'], p['p'], p['c']))
        n_exp = n_ref * max(remain, 0.0)
        if n_exp <= 1e-6:
            continue
        _deposit_kernel(rate, ms['lat'], ms['lon'], n_exp, p['d_km'], p['q'])
    return rate


# ---------------------------------------------------------------- 窗口统计

def window_stats(typ: str, t0_year: float, t1_year: float, t1_month: int,
                 t1_day: int, cat: Dict[str, np.ndarray],
                 bg_lambda: np.ndarray, target_mag: float, etas_p: Dict
                 ) -> Dict:
    """
    把 [t0_year, t1_year] 切成 30 天窗口。

    ⚠ 窗口边界必须用 from_utc_year 从**十进制年**换算, 不能用 datetime.timestamp():
      前者与 subset() 的切分口径严格一致, 后者会引入本地时区偏移 (东八区 +8h)
      和 365.25 天/年 的年长近似误差。这个偏差不报错, 只让窗口与事件子集错开。
    """
    ev = subset(cat, t0_year, t1_year, target_mag)
    t0_ms = from_utc_year(t0_year)
    t1_ms = from_utc_year(t1_year)
    win_ms = int(WINDOW_DAYS * 86400 * 1000)
    starts = list(range(t0_ms, t1_ms - win_ms, win_ms))
    n_win = len(starts)

    ev_i = np.round((ev['lat'] + 89.75) / GRID_RES).astype(np.int32)
    ev_j = np.round((ev['lon'] + 179.75) / GRID_RES).astype(np.int32)
    ok = (ev_i >= 0) & (ev_i < NLAT) & (ev_j >= 0) & (ev_j < NLON)
    widx = ((ev['time'][ok].astype(np.int64) - t0_ms) // win_ms).astype(np.int64)
    keep = (widx >= 0) & (widx < n_win)
    ev_i, ev_j, widx = ev_i[ok][keep], ev_j[ok][keep], widx[keep]

    key = (widx * NLAT + ev_i) * NLON + ev_j
    uniq = np.unique(key)
    obs_cnt = np.bincount((uniq // NLON) % NLAT * NLON + uniq % NLON,
                          minlength=NLAT * NLON).reshape(NLAT, NLON)

    dt_yr = WINDOW_DAYS / 365.25
    pred_bg = np.zeros((NLAT, NLON))
    pred_full = np.zeros((NLAT, NLON))
    sum_lambda = 0.0
    for st in starts:
        ms = mainshocks_asof(cat, st)
        af = aftershock_rate_asof(etas_p, ms, target_mag, WINDOW_DAYS)
        lam = bg_lambda * dt_yr
        pred_bg += 1.0 - np.exp(-np.clip(lam, 0, 50))
        pred_full += 1.0 - np.exp(-np.clip(lam + af, 0, 50))
        sum_lambda += float(lam.sum() + af.sum())

    return {'pred_bg': pred_bg, 'pred_full': pred_full, 'obs_cnt': obs_cnt,
            'n_win': n_win, 'n_events': int(len([1 for _ in uniq])),
            'n_raw_events': int(len(ev['mag'])), 'sum_lambda': sum_lambda}


def fit_k(lam_30d: np.ndarray, obs_cnt: np.ndarray, n_win: int) -> float:
    """
    求解使 Σ_cells [1−exp(−k·λ30)] · n_win = Σ obs_cnt 的 k。

    左边对 k 严格单调递增 (k→0 时→0, k→∞ 时→n_win·N), 故唯一解。
    """
    target = float(obs_cnt.sum())
    if target <= 0:
        return 1.0

    def gap(k: float) -> float:
        return float(np.sum(1.0 - np.exp(-np.clip(k * lam_30d, 0, 50)))) * n_win - target

    lo, hi = 1e-6, 1.0
    if gap(hi) < 0:          # 即使 k=1 都还低估
        hi = 100.0
        if gap(hi) < 0:
            return float(hi)
    return float(brentq(gap, lo, hi, xtol=1e-6, maxiter=200))


# ---------------------------------------------------------------- 分箱

def _wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * np.sqrt(max(ph * (1 - ph) / n + z * z / (4 * n * n), 0)) / d
    return max(0.0, c - h), min(1.0, c + h)


EDGES = [1e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.01]


def reliability_table(mean_pred: np.ndarray, obs_rate: np.ndarray,
                      n_win: int) -> List[Dict]:
    rows = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        sel = (mean_pred >= lo) & (mean_pred < hi)
        n_cells = int(sel.sum())
        if n_cells < 20:
            continue
        mp = float(mean_pred[sel].mean())
        n = n_cells * n_win
        obs_cnt = int(round(float(obs_rate[sel].sum()) * n_win))
        ci_lo, ci_hi = _wilson(obs_cnt, n)
        op = obs_cnt / n if n else 0.0
        rows.append({
            'bin_lo': lo, 'bin_hi': hi, 'n_cells': n_cells,
            'mean_predicted': round(mp, 8),
            'observed_rate': round(op, 8),
            'obs_over_pred': round(op / mp, 3) if mp > 0 else None,
            'obs_over_pred_ci': [round(ci_lo / mp, 3), round(ci_hi / mp, 3)] if mp > 0 else None,
            'n_observed_windows': obs_cnt,
        })
    return rows


def top_slice(mean_pred: np.ndarray, obs_rate: np.ndarray, n_win: int,
              frac: float) -> Dict:
    k = max(int(mean_pred.size * frac), 1)
    thr = np.partition(mean_pred.ravel(), -k)[-k]
    sel = mean_pred >= thr
    pred = float(mean_pred[sel].sum()) * n_win
    obs = int(round(float(obs_rate[sel].sum()) * n_win))
    return {'frac': frac, 'n_cells': int(sel.sum()),
            'expected_windows': round(pred, 1), 'observed_windows': obs,
            'obs_over_pred': round(obs / pred, 3) if pred > 0 else None}


def calibration_slope(rows: List[Dict]) -> Dict:
    xs, ys, ws = [], [], []
    for r in rows:
        if r['observed_rate'] > 0 and r['mean_predicted'] > 0 and r['n_observed_windows'] >= 5:
            xs.append(np.log10(r['mean_predicted']))
            ys.append(np.log10(r['observed_rate']))
            ws.append(r['n_observed_windows'])
    if len(xs) < 3:
        return {'slope': None, 'intercept': None, 'n_bins': len(xs)}
    x, y, w = np.array(xs), np.array(ys), np.array(ws, float)
    W = w / w.sum()
    mx, my = float((W * x).sum()), float((W * y).sum())
    sxx = float((W * (x - mx) ** 2).sum())
    sxy = float((W * (x - mx) * (y - my)).sum())
    b = sxy / sxx if sxx > 1e-12 else float('nan')
    return {'slope': round(float(b), 3), 'intercept': round(float(my - b * mx), 3),
            'n_bins': len(xs)}


def summarize(st: Dict, k: float, lam_30d: np.ndarray, label: str) -> Dict:
    n_win = st['n_win']
    pred = (1.0 - np.exp(-np.clip(k * lam_30d, 0, 50)))
    obs_rate = st['obs_cnt'] / n_win
    bins = reliability_table(pred, obs_rate, n_win)
    tot_pred = float(pred.sum()) * n_win
    tot_obs = int(st['obs_cnt'].sum())
    logger.info(f'  [{label}] k={k:.3f}  预测占用 {tot_pred:.0f} / 观测 {tot_obs} '
                f'→ 比值 {tot_obs/tot_pred:.3f}' if tot_pred > 0 else f'  [{label}] 空')
    logger.info(f'    {"预测概率":>11} {"网格":>8} {"观测/预测":>10} {"95%CI":>16}')
    for r in bins:
        ci = r['obs_over_pred_ci']
        logger.info(f"    {r['mean_predicted']:>11.2e} {r['n_cells']:>8d} "
                    f"{(r['obs_over_pred'] or 0):>10.2f}   [{ci[0]:.2f}, {ci[1]:.2f}]")
    return {
        'k': round(k, 4),
        'expected_occupancy': round(tot_pred, 1),
        'observed_occupancy': tot_obs,
        'obs_over_pred': round(tot_obs / tot_pred, 3) if tot_pred > 0 else None,
        'bins': bins,
        'top_slices': {f'{int(f*100)}pct': top_slice(pred, obs_rate, n_win, f)
                       for f in (0.001, 0.01, 0.05)},
        'calibration_slope': calibration_slope(bins),
    }


# ---------------------------------------------------------------- 主流程

def main():
    cat = load_catalog()
    logger.info(f'目录 {len(cat["mag"])} 事件, '
                f'{to_utc_year(cat["time"]).min():.1f}–{to_utc_year(cat["time"]).max():.1f}')

    d = json.load(open(os.path.join(ROOT, 'data', 'etas_calibration.json'), encoding='utf-8'))
    etas_p = d.get('params', d)

    out = {
        'protocol': {
            'grid_build_end': GRID_BUILD_END, 'weight_fit': [GRID_BUILD_END, WEIGHT_END],
            'fit_period': list(VALIDATE), 'test_period': list(TEST),
            'window_days': WINDOW_DAYS,
            'note': ('k 只在 VALIDATE(2017–2022) 上拟合, TEST(2022–2026) 只用于验证。'
                     '概率场按 30 天窗口做严格因果积分, 余震只用窗口起点前的主震。'),
        },
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'factors': {},
        'thresholds': {},
    }

    for m in (5.0, 6.0, 7.0):
        logger.info(f'\n{"="*78}\nM>={m}  (FIELD_CFG: {FIELD_CFG[m]})\n{"="*78}')
        field, w, n_src = build_field(cat, m)
        bg = OBSERVED_GLOBAL_RATES[m] * field
        lam30 = bg * (WINDOW_DAYS / 365.25)
        logger.info(f'  建场 {n_src} 事件, 权重 {np.round(w, 2).tolist()}')

        # ---- 选模期: 拟合 k ----
        logger.info('  --- VALIDATE 2017–2022: 拟合校准因子 ---')
        sv = window_stats('val', VALIDATE[0], VALIDATE[1], 1, 1, cat, bg, m, etas_p)
        k = fit_k(lam30, sv['obs_cnt'], sv['n_win'])
        fit_summary = summarize(sv, k, lam30, 'VALIDATE 校正后')
        base_val = summarize(sv, 1.0, lam30, 'VALIDATE 校正前')

        # ---- 检验期: 验证 ----
        logger.info('  --- TEST 2022–2026: 只验证, 不参与拟合 ---')
        st = window_stats('test', TEST[0], TEST[1], 10, 23, cat, bg, m, etas_p)
        test_before = summarize(st, 1.0, lam30, 'TEST 校正前')
        test_after = summarize(st, k, lam30, 'TEST 校正后')

        # ---- 全模型 (含余震) 的一致性 ----
        # pred_full 已经是"逐窗口求和"后的占用数, 不能再乘 n_win
        full_ratio = (float(st['pred_full'].sum())
                      / max(float(st['obs_cnt'].sum()), 1e-9))
        count_ratio = st['sum_lambda'] / max(st['n_raw_events'], 1)
        logger.info(f"  全模型(含余震) 占用 观测/预测 = {full_ratio:.3f} | "
                    f"计数口径 预测/观测 = {count_ratio:.3f} "
                    f"(锚点是 25 年均值, 检验期实际偏少属正常年际起伏)")

        out['factors'][str(m)] = round(k, 4)
        out['thresholds'][f'M{int(m)}'] = {
            'mag_threshold': m,
            'field_cfg': {kk: vv for kk, vv in FIELD_CFG[m].items()},
            'n_source_events': n_src,
            'kernel_weights': [round(float(x), 3) for x in w],
            'k': round(k, 4),
            'validate_before': base_val,
            'validate_after': fit_summary,
            'test_before': test_before,
            'test_after': test_after,
            'full_model': {
                'occupancy_obs_over_pred': round(full_ratio, 3),
                'count_obs_over_pred': round(count_ratio, 3),
                'n_raw_events': st['n_raw_events'],
                'n_occupied_cell_windows': int(st['obs_cnt'].sum()),
                'expected_events_in_period': round(st['sum_lambda'], 1),
            },
        }

    with open(MAP_PATH, 'w', encoding='utf-8') as fh:
        json.dump({'factors': out['factors'],
                   'fitted_on': '2017-2022 (VALIDATE)',
                   'verified_on': '2022-2026 (TEST)',
                   'semantics': ('k 是使"至少一次"概率与实测窗口占用率相等的率缩放因子。'
                                 '它补偿泊松模型忽略地震丛聚造成的系统性高估。'),
                   'generated_at': out['generated_at']},
                  fh, ensure_ascii=False, indent=2)
    with open(OUT_PATH, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)

    logger.info(f'\n校准因子 → {MAP_PATH}  {out["factors"]}')
    logger.info(f'完整报告 → {OUT_PATH}')


if __name__ == '__main__':
    main()
