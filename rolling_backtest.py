"""
滚动回测 — 生成可展示的"成绩单时间序列"
==========================================

为什么需要它
------------
一次性回测 (2022–2026 只跑一次) 在科学上是对的, 但它给客户的信息是一个静态数字。
客户真正想知道的其实是:

    这个系统过去几年**每一年**都行吗? 有没有某段时间完全失灵?

一次性的总分可能是被某一段好运气拉高的。滚动回测把时间轴展开, 让退化立刻可见。

协议 (伪前瞻 / walk-forward)
----------------------------
  对每个季度末 t (2021Q1 … 2026Q3):
    1. 空间场: 只用 ≤ t−4年 的目录建网格 (与生产的 WEIGHT_HOLDOUT_YEARS 一致)
    2. 核权重: 用 (t−4年, t) 的留出期拟合
    3. 余震项: 只用 t 之前已发生的主震
    4. 预报窗口: [t, t+3个月)
    5. 评分: 该窗口内实际发生的 M≥5 / M≥6 事件落在预报场的位置

  每一步都只用当时可得的数据, 没有任何未来信息。

输出
----
  data/rolling_backtest.json
    folds: 逐季度的 n_events / Top1% / Top5% / IG / Molchan α
    aggregate: 汇总 (按事件数加权, 不是简单平均)

用法
----
  python rolling_backtest.py
"""
from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.core import etas
from backend.core.catalog_store import (
    build_catalog, from_utc_year, subset, to_utc_year,
)
from backend.core.hazard_model_v2 import (
    FIELD_CFG, GRID_RES, LATS, LONS, NLAT, NLON, OBSERVED_GLOBAL_RATES,
    WEIGHT_HOLDOUT_YEARS, _build_basis, _deposit_kernel, _events_to_grid,
    _fit_weights,
)
from eval_calibration import aftershock_rate_asof, mainshocks_asof

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger('ROLL')

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(ROOT, 'data', 'cache')
OUT_PATH = os.path.join(ROOT, 'data', 'rolling_backtest.json')

FIRST_YEAR = 2021
LAST_YEAR = 2026
HORIZON_MONTHS = 3
THRESHOLDS = (5.0, 6.0)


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


def field_asof(cat: Dict[str, np.ndarray], m: float, t_year: float) -> np.ndarray:
    """只用 ≤ t_year−4 的数据建网格, 用 (t_year−4, t_year) 拟合权重。"""
    cfg = FIELD_CFG[m]
    grid_end = t_year - WEIGHT_HOLDOUT_YEARS
    lo = max(grid_end - cfg['years_back'], 1900.0)
    sub = subset(cat, lo, grid_end, cfg['cat_min_mag'])
    if len(sub['mag']) < 100:
        sub = subset(cat, lo, grid_end, cfg['cat_min_mag'] - 0.5)
    if len(sub['mag']) < 60:
        return None
    basis = _build_basis(_events_to_grid(sub['lat'], sub['lon']))
    hold = subset(cat, grid_end, t_year, cfg['cat_min_mag'])
    w = _fit_weights(basis, hold['lat'], hold['lon'])
    f = np.tensordot(w, basis, axes=(0, 0))
    f = f / max(f.sum(), 1e-300)
    from backend.core.hazard_model_v2 import assemble_field
    f = assemble_field(f, m)
    return f


def cell_of(lat, lon):
    i = int(round((lat + 89.75) / GRID_RES))
    j = int(round((lon + 179.75) / GRID_RES))
    return min(max(i, 0), NLAT - 1), min(max(j, 0), NLON - 1)


def score(field: np.ndarray, lat, lon) -> Dict:
    flat = field.ravel()
    n = flat.size
    order = np.argsort(flat)
    ranks = np.empty(n, dtype=np.int64)
    ranks[order] = np.arange(n)
    ii = np.array([cell_of(a, b)[0] for a, b in zip(lat, lon)])
    jj = np.array([cell_of(a, b)[1] for a, b in zip(lat, lon)])
    p = np.maximum(field[ii, jj], 1e-30)
    r = ranks[ii * NLON + jj]
    n_ev = len(lat)
    ig = (float(np.log(p).sum()) - n_ev * np.log(1.0 / n)) / n_ev / np.log(2.0)
    a = np.sort(1.0 - r / float(n))
    alarm = np.concatenate([[0.0], a, [1.0]])
    miss = np.concatenate([[1.0], 1.0 - np.arange(1, n_ev + 1) / n_ev, [0.0]])
    auc = float(np.trapezoid(miss, alarm))
    return {'n_events': int(n_ev),
            'median_percentile': round(float(np.median(100.0 * r / n)), 2),
            'top1pct_capture': round(100.0 * float(np.mean(r >= n * 0.99)), 2),
            'top5pct_capture': round(100.0 * float(np.mean(r >= n * 0.95)), 2),
            'info_gain_bits': round(float(ig), 3),
            'molchan_alpha': round(float((0.5 - auc) / 0.5), 3)}


def main():
    cat = load_catalog()
    yr = to_utc_year(cat['time'])
    logger.info(f'目录 {len(cat["mag"])} 事件, {yr.min():.0f}–{yr.max():.1f}')

    d = json.load(open(os.path.join(ROOT, 'data', 'etas_calibration.json'), encoding='utf-8'))
    p = d.get('params', d)

    folds = []
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        for month in (1, 4, 7, 10):
            t0 = datetime(year, month, 1)
            if t0 > datetime(2026, 7, 1):
                continue
            # 预报窗口结束
            em = month + HORIZON_MONTHS
            ey, emo = year + (em - 1) // 12, (em - 1) % 12 + 1
            if (ey, emo) > (2026, 10):
                continue
            t1 = datetime(ey, emo, 1)
            t0y = year + (month - 1) / 12.0
            t1y = ey + (emo - 1) / 12.0

            rec = {'forecast_date': t0.strftime('%Y-%m-%d'),
                   'window_end': t1.strftime('%Y-%m-%d'),
                   'horizon_months': HORIZON_MONTHS}
            ok = True
            for m in THRESHOLDS:
                f = field_asof(cat, m, t0y)
                if f is None:
                    ok = False
                    break
                # 叠加余震项 (只用 t0 之前的主震)。
                # 边界必须走 from_utc_year, 与 subset() 的十进制年口径严格一致;
                # 用 datetime.timestamp() 会引入本地时区偏移 (东八区 +8h)。
                t0_ms = from_utc_year(t0y)
                ms = mainshocks_asof(cat, t0_ms)
                af = aftershock_rate_asof(p, ms, m, HORIZON_MONTHS * 30.42)
                # 场 + 余震: 按率叠加后重归一化排序 (余震是局部的强项)
                lam = OBSERVED_GLOBAL_RATES[m] * f * (HORIZON_MONTHS * 30.42 / 365.25) + af
                full = lam / max(lam.sum(), 1e-300)

                ev = subset(cat, t0y, t1y, m)
                if len(ev['mag']) < 5:
                    rec[f'M{int(m)}'] = {'n_events': int(len(ev['mag'])), 'skipped': True}
                    continue
                rec[f'M{int(m)}'] = score(full, ev['lat'], ev['lon'])
                rec[f'M{int(m)}']['n_aftershock_mainshocks'] = len(ms)
            if not ok:
                continue
            folds.append(rec)
            line = f"  {rec['forecast_date']} → {rec['window_end']}"
            for m in THRESHOLDS:
                r = rec.get(f'M{int(m)}') or {}
                line += (f"  | M{int(m)}: n={r.get('n_events', 0):>4} "
                         f"Top1%={r.get('top1pct_capture', 0):>5.1f} "
                         f"IG={r.get('info_gain_bits', 0):>6.2f}")
            logger.info(line)

    # ---- 汇总: 按事件数加权 (不是简单平均) ----
    agg = {}
    for m in THRESHOLDS:
        key = f'M{int(m)}'
        rows = [f[key] for f in folds if key in f and not f[key].get('skipped')]
        if not rows:
            continue
        n_tot = sum(r['n_events'] for r in rows)
        wsum = sum(r['n_events'] for r in rows)
        agg[key] = {
            'n_folds': len(rows),
            'n_events_total': n_tot,
            'top1pct_weighted': round(sum(r['top1pct_capture'] * r['n_events'] for r in rows) / wsum, 2),
            'top1pct_mean': round(float(np.mean([r['top1pct_capture'] for r in rows])), 2),
            'top1pct_min': round(float(np.min([r['top1pct_capture'] for r in rows])), 2),
            'top1pct_max': round(float(np.max([r['top1pct_capture'] for r in rows])), 2),
            'top5pct_weighted': round(sum(r['top5pct_capture'] * r['n_events'] for r in rows) / wsum, 2),
            'info_gain_weighted': round(sum(r['info_gain_bits'] * r['n_events'] for r in rows) / wsum, 3),
            'info_gain_min': round(float(np.min([r['info_gain_bits'] for r in rows])), 3),
            'n_folds_above_random': int(sum(1 for r in rows if r['top1pct_capture'] > 1.0)),
        }
        logger.info(f"\n{key} 汇总: {len(rows)} 折 / {n_tot} 事件 | "
                    f"Top1% 加权 {agg[key]['top1pct_weighted']:.1f}% "
                    f"(最差 {agg[key]['top1pct_min']:.1f}%, 最好 {agg[key]['top1pct_max']:.1f}%) | "
                    f"IG 加权 {agg[key]['info_gain_weighted']:.3f}")

    out = {
        'protocol': {
            'first_forecast': f'{FIRST_YEAR}-01',
            'last_forecast': folds[-1]['forecast_date'] if folds else None,
            'horizon_months': HORIZON_MONTHS,
            'weight_holdout_years': WEIGHT_HOLDOUT_YEARS,
            'note': ('每折只用该预报日之前的数据 (网格 ≤ t−4年, 权重 t−4年→t, '
                     '余震只用 t 之前的主震), 预报未来 3 个月。'
                     '这是伪前瞻检验, 无任何未来信息。随机猜的 Top1% 期望为 1%。'),
        },
        'folds': folds,
        'aggregate': agg,
        'generated_at': datetime.now().isoformat(timespec='seconds'),
    }
    with open(OUT_PATH, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    logger.info(f'\n结果 → {OUT_PATH}')


if __name__ == '__main__':
    main()
