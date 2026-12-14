"""
生产配置准确率评估 — 让"报告的数字"和"跑着的代码"是同一个东西
================================================================

问题
----
此前 /transparency 里的 Top1%/IG 来自 eval_accuracy_v2 的**选模消融**,
而生产模型用的是 hazard_model_v2.FIELD_CFG。两边的窗口/阈值并不完全相同,
于是"对外公布的成绩"和"实际运行的模型"不是同一套参数。
这是最容易被审计者抓住的那类错误: 数字本身没错, 但它测的不是你交付的东西。

本脚本
------
直接调用生产模型的 spatial_field(), 严格按三段式协议评分:
  网格 ≤2013 / 权重 2013–2017 / VALIDATE 2017–2022 选模 / TEST 2022–2026 只跑一次
并同时评一份**遗留基线** (旧版单尺度 σ=0.5°、M≥5 目录、10 年窗口) 作对照。

输出 data/production_accuracy.json —— /api/citizen/transparency 只读这一份。

用法
----
  python eval_production.py
"""
from __future__ import annotations

import json
import logging
import os
import sys
from typing import Dict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.core.catalog_store import build_catalog, subset, to_utc_year
from backend.core.hazard_model_v2 import (
    FIELD_CFG, OBSERVED_GLOBAL_RATES, SIGMA_LADDER,
    _build_basis, _events_to_grid, _fit_weights,
)
from eval_m7_upgrade import bootstrap_ci, score_field

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger('PROD')

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(ROOT, 'data', 'cache')
OUT_PATH = os.path.join(ROOT, 'data', 'production_accuracy.json')

GRID_BUILD_END = 2013.0
WEIGHT_END = 2017.0
VALIDATE = (2017.0, 2022.0)
TEST = (2022.0, 2026.85)


def load_catalog():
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


def production_field(cat, m: float):
    """
    生产场的重建, 但时间锚定在 2013/2017（避免用未来的数据建场）。

    ⚠ 组装步骤必须调用 hazard_model_v2.assemble_field —— 那是唯一入口。
    本脚本历史上自带过一份"同构实现", 结果改动生产代码后这里的成绩不变,
    "公布的成绩"与"运行的模型"悄悄分叉。不要再复制那段逻辑。
    """
    from backend.core.hazard_model_v2 import assemble_field
    cfg = FIELD_CFG[m]
    lo = max(GRID_BUILD_END - cfg['years_back'], 1900.0)
    sub = subset(cat, lo, GRID_BUILD_END, cfg['cat_min_mag'])
    if len(sub['mag']) < 100:
        sub = subset(cat, lo, GRID_BUILD_END, cfg['cat_min_mag'] - 0.5)
    basis = _build_basis(_events_to_grid(sub['lat'], sub['lon']))
    hold = subset(cat, GRID_BUILD_END, WEIGHT_END, cfg['cat_min_mag'])
    w = _fit_weights(basis, hold['lat'], hold['lon'])
    f = np.tensordot(w, basis, axes=(0, 0))
    f = f / max(f.sum(), 1e-300)
    f = assemble_field(f, m)
    return f, w, int(len(sub['mag']))


def legacy_field(cat):
    """遗留基线: 单尺度 σ=0.5°、M≥5 目录、1997–2007 建场 (旧版口径)。"""
    from scipy.ndimage import gaussian_filter
    sub = subset(cat, 1997.0, 2007.0, 5.0)
    g = _events_to_grid(sub['lat'], sub['lon'])
    f = gaussian_filter(g, sigma=0.5 / 0.5, mode='constant')
    return f / max(f.sum(), 1e-300)


def main():
    cat = load_catalog()
    logger.info(f'目录 {len(cat["mag"])} 事件, '
                f'{to_utc_year(cat["time"]).min():.0f}–{to_utc_year(cat["time"]).max():.1f}')

    out = {
        'protocol': {
            'grid_build_end': GRID_BUILD_END,
            'weight_fit': [GRID_BUILD_END, WEIGHT_END],
            'validate': list(VALIDATE), 'test': list(TEST),
            'selection': ('配置由 eval_threshold_scan.py 在 VALIDATE 上选出, '
                          'TEST 只跑一次; 本脚本直接调用生产 FIELD_CFG, '
                          '因此公布数字与运行模型完全一致。'),
            'sigma_ladder': list(SIGMA_LADDER),
            'n_cells': 360 * 720,
        },
        'global_rates': {f'M{int(k)}': v for k, v in OBSERVED_GLOBAL_RATES.items()},
        'thresholds': {},
    }

    legacy = legacy_field(cat)
    legacy_scores = {}
    for period in ('validate', 'test'):
        p0, p1 = VALIDATE if period == 'validate' else TEST
        for m in (5.0, 6.0, 7.0):
            ev = subset(cat, p0, p1, m)
            legacy_scores[f'{period}_M{int(m)}'] = score_field(
                legacy, ev['lat'], ev['lon']) if len(ev['mag']) else None

    logger.info(f'\n{"阈值":<6} {"配置":<22} {"建场样本":>7} {"VAL Top1%":>10} '
                f'{"VAL IG":>8} {"TEST Top1%":>11} {"TEST IG":>8} {"TEST CI(Top1%)":>18}')
    logger.info('-' * 104)

    for m in (5.0, 6.0, 7.0):
        f, w, n_src = production_field(cat, m)
        cfg = FIELD_CFG[m]
        cfg_txt = f"{cfg['cat_min_mag']}/{cfg['years_back']:.0f}y"
        rec = {'magnitude_threshold': m,
               'field_cfg': {'cat_min_mag': cfg['cat_min_mag'],
                             'years_back': cfg['years_back'],
                             'floor': cfg['floor']},
               'kernel_weights': [round(float(x), 3) for x in w],
               'n_source_events': n_src}

        for period in ('validate', 'test'):
            p0, p1 = VALIDATE if period == 'validate' else TEST
            ev = subset(cat, p0, p1, m)
            s = score_field(f, ev['lat'], ev['lon'])
            s['legacy'] = legacy_scores.get(f'{period}_M{int(m)}')
            rec[period] = s

        rec['test_bootstrap'] = bootstrap_ci(f, *[subset(cat, *TEST, m)[k]
                                                for k in ('lat', 'lon')])
        out['thresholds'][f'M{int(m)}'] = rec

        sv, st, ci = rec['validate'], rec['test'], rec['test_bootstrap']
        leg = st.get('legacy') or {}
        logger.info(f"M≥{m:<4.0f} {cfg_txt:<22} {n_src:>7} "
                    f"{sv['top1pct_capture']:>10.1f} {sv['info_gain_bits']:>8.3f} "
                    f"{st['top1pct_capture']:>11.1f} {st['info_gain_bits']:>8.3f}  "
                    f"[{ci['top1pct_ci95'][0]:.0f}, {ci['top1pct_ci95'][1]:.0f}]")
        if leg:
            logger.info(f"      {'(遗留基线)':<22} {'':>7} "
                        f"{(leg.get('top1pct_capture') or 0):>10.1f} "
                        f"{(leg.get('info_gain_bits') or 0):>8.3f}")

    with open(OUT_PATH, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    logger.info(f'\n结果 → {OUT_PATH}')


if __name__ == '__main__':
    main()
