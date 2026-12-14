"""
第一性原理源场改造 — 严格时间分离回测
======================================

目的: 用**样本外**事件检验空间源场改造是否真的提升预报技巧,
而不是拿 2026-10-22 西藏 M7.0 一个样本反向调参。

协议 (CSEP 风格):
  - 训练窗口: 所有先验只用 ≤ 2022-01-01 的数据构建 (严格时间分离)
  - 评估窗口: 2022-01-01 ~ 2026-10-22 的 M≥6.0 事件 (样本外)
  - 对照: 旧模型 (0.88×近10年目录σ0.5° + 0.07×MORVEL + 0.05×均匀)
          新模型 (w1×近期目录σ1.0° + w2×历史目录σ2.0° + w3×断层σ1.5°)
  - 指标: 事件网格百分位 / Top1% 捕获率 / 相对均匀分布的信息增益

用法:
  python eval_hazard_sources.py            # 默认权重
  python eval_hazard_sources.py --sweep    # 权重敏感性扫描
"""
import argparse
import json
import logging
import os
import sys
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.core.config import CACHE_DIR
from backend.core.hazard_sources import (
    build_source_fields, build_catalog_channels, load_fault_hazard,
    build_fault_channel, _smooth_normalize, _events_to_grid,
    _fetch_events_chunked, _ev_time, SIGMA_RECENT_DEG,
)
from backend.core.morvel import get_morvel

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger('EVAL')

NLAT, NLON = 360, 720
CUTOFF = datetime(2022, 1, 1)
EVAL_START, EVAL_END = '2022-01-01', '2026-10-22'
EVAL_MIN_MAG = 6.0

LATS = np.linspace(-89.75, 89.75, NLAT)
LONS = np.linspace(-179.75, 179.75, NLON)

# 西藏 2026-10-22 M7.0 震中
TIBET = (32.38, 93.78)


def grid_index(lat: float, lon: float):
    return (int(np.argmin(np.abs(LATS - lat))), int(np.argmin(np.abs(LONS - lon))))


def build_old_prior(nlat, nlon) -> np.ndarray:
    """旧模型的目录先验: 近10年 M≥5, σ=0.5° (=1 网格单元), 仅用训练期数据。"""
    start_year = CUTOFF.year - 10
    feats = _fetch_events_chunked(start_year, CUTOFF.year - 1, 5.0, chunk_years=5)
    feats = [f for f in feats if _ev_time(f) and _ev_time(f) <= CUTOFF]
    # 旧代码 gaussian_filter(sigma=1.0) 于 0.5° 网格 = 0.5° 实际平滑
    return _smooth_normalize(_events_to_grid(feats, nlat, nlon), 0.5), len(feats)


def build_old_mixture(nlat, nlon, cache_dir) -> np.ndarray:
    """旧模型混合分布: 0.88×目录 + 0.07×MORVEL矩率 + 0.05×均匀。"""
    from backend.core.morvel import R_EARTH_M, SHEAR_MODULUS, SEISMOGENIC_DEPTH, SECONDS_PER_YEAR
    s_old, n = build_old_prior(nlat, nlon)
    morvel = get_morvel()
    strain = morvel.compute_strain_rate_field(nlat, nlon)
    lat_rad = np.radians(LATS[:, None])
    cell = (R_EARTH_M * np.radians(0.5)) * (R_EARTH_M * np.radians(0.5) * np.cos(lat_rad))
    cell = np.clip(cell, 1e3, None)
    mr = 2.0 * SHEAR_MODULUS * SEISMOGENIC_DEPTH * cell * strain * SECONDS_PER_YEAR
    d = mr / max(mr.sum(), 1e-12)
    uniform = np.ones((nlat, nlon)) / (nlat * nlon)
    mix = 0.88 * s_old + 0.07 * d + 0.05 * uniform
    logger.info(f'[OLD] 目录事件 {n}, mixture 和={mix.sum():.6f}')
    return mix / mix.sum()


def load_eval_events():
    feats = _fetch_events_chunked(int(EVAL_START[:4]), int(EVAL_END[:4]),
                                  EVAL_MIN_MAG, chunk_years=2)
    lo, hi = datetime(2022, 1, 1), datetime(2026, 10, 23)
    out = []
    for f in feats:
        t = _ev_time(f)
        if t is None or not (lo <= t <= hi):
            continue
        try:
            c = f['geometry']['coordinates']
            m = f['properties'].get('mag')
            if m is None or c[1] is None or c[0] is None:
                continue
            out.append({'lat': float(c[1]), 'lon': float(c[0]), 'mag': float(m),
                        'time': t.isoformat(), 'place': f['properties'].get('place', '')})
        except (KeyError, IndexError, TypeError):
            continue
    logger.info(f'[EVAL] 样本外事件 M>={EVAL_MIN_MAG}: {len(out)} 个')
    return out


def score(field: np.ndarray, events: list, label: str) -> dict:
    """CSEP 风格评分。"""
    flat = field.ravel()
    order = np.argsort(flat)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(flat))
    n_cells = flat.size
    top1 = np.percentile(flat, 99)

    pcts, in_top1, ll = [], 0, 0.0
    for ev in events:
        i, j = grid_index(ev['lat'], ev['lon'])
        p = field[i, j]
        pcts.append(100.0 * ranks[i * NLON + j] / n_cells)
        if p >= top1:
            in_top1 += 1
        ll += np.log(max(p, 1e-12))

    pcts = np.array(pcts)
    ll_uniform = len(events) * np.log(1.0 / n_cells)
    res = {
        'label': label,
        'n_events': len(events),
        'median_percentile': float(np.median(pcts)),
        'mean_percentile': float(pcts.mean()),
        'p25_percentile': float(np.percentile(pcts, 25)),
        'top1pct_capture': float(100.0 * in_top1 / len(events)),
        'top1pct_lift': float((in_top1 / len(events)) / 0.01),
        'info_gain_bits_per_event': float((ll - ll_uniform) / len(events) / np.log(2)),
        'tibet_pct': None,
    }
    i, j = grid_index(*TIBET)
    res['tibet_pct'] = float(100.0 * ranks[i * NLON + j] / n_cells)
    logger.info(f"[{label}] 事件数={len(events)} 中位百分位={res['median_percentile']:.1f}% "
                f"Top1%捕获={res['top1pct_capture']:.1f}% "
                f"(提升{res['top1pct_lift']:.1f}x) "
                f"信息增益={res['info_gain_bits_per_event']:.3f} bit/事件 "
                f"西藏百分位={res['tibet_pct']:.1f}%")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sweep', action='store_true')
    args = ap.parse_args()

    cache_dir = str(CACHE_DIR)
    morvel = get_morvel()
    strain = morvel.compute_strain_rate_field(NLAT, NLON)

    events = load_eval_events()

    # ---- 旧模型 ----
    old_mix = build_old_mixture(NLAT, NLON, cache_dir)
    r_old = score(old_mix, events, 'OLD')

    # ---- 新模型 ----
    weights = {'cat_short': 0.45, 'cat_long': 0.30, 'fault': 0.25}
    sf = build_source_fields(NLAT, NLON, cache_dir, strain, weights,
                             prior_end=CUTOFF, tag='_train2021')
    new_mix = sf['mixture']
    r_new = score(new_mix, events, 'NEW')

    results = {'old': r_old, 'new': r_new,
               'diagnostics': {k: (v if not isinstance(v, np.ndarray) else 'array')
                               for k, v in sf['diagnostics'].items()}}

    if args.sweep:
        logger.info('--- 权重敏感性扫描 (cat_short / cat_long / fault) ---')
        s_recent, s_hist = build_catalog_channels(NLAT, NLON, cache_dir,
                                                  prior_end=CUTOFF, tag='_train2021')
        hazard = load_fault_hazard(NLAT, NLON)
        s_fault = build_fault_channel(hazard, NLAT, NLON)
        sweep = []
        for w1 in [0.30, 0.40, 0.50, 0.60]:
            for w2 in [0.15, 0.25, 0.35]:
                w3 = round(1.0 - w1 - w2, 3)
                if w3 <= 0.05:
                    continue
                mix = w1 * s_recent + w2 * s_hist + w3 * s_fault
                mix = mix / mix.sum()
                r = score(mix, events, f'w={w1}/{w2}/{w3}')
                sweep.append({'w_cat_short': w1, 'w_cat_long': w2, 'w_fault': w3,
                              'median_pct': r['median_percentile'],
                              'top1_capture': r['top1pct_capture'],
                              'info_gain': r['info_gain_bits_per_event'],
                              'tibet_pct': r['tibet_pct']})
        sweep.sort(key=lambda x: -x['info_gain'])
        results['sweep'] = sweep
        logger.info('--- 按信息增益排序 Top5 ---')
        for s in sweep[:5]:
            logger.info(f"  {s['w_cat_short']}/{s['w_cat_long']}/{s['w_fault']}  "
                        f"中位={s['median_pct']:.1f}%  Top1={s['top1_capture']:.1f}%  "
                        f"IG={s['info_gain']:.3f} bit  西藏={s['tibet_pct']:.1f}%")

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       'data', 'hazard_source_eval.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info(f'结果已写入 {out}')
    return results


if __name__ == '__main__':
    main()
