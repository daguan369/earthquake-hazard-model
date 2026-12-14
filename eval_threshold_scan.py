"""
阈值 × 建场窗口 扫描 — 把"用多久的目录"从手调参数变成数据选择
================================================================

背景
----
FIELD_CFG 里每个预报阈值的 (cat_min_mag, years_back) 原来是手填的:
    M≥5: (4.5, 40y)   M≥6: (5.0, 30y)   M≥7: (6.0, 30y)
M≥7 的专项实验 (eval_m7_upgrade.py) 发现了一个反直觉但物理合理的事实:
    **窗口越长越好, 100 年后饱和** —— M7 复发周期是百年量级, 30 年只看到
    2–3 个循环, 空间分布被最近几次大震的余震带主导。
于是必须回答: M5 / M6 是不是也被同样的截断偏置了?

候选原则 (不是随手凑的组合)
----------------------------
  对目标阈值 m, 空间分布应当用"尽可能长、且震级尽量接近 m"的目录。
  两个约束互相冲突: 门槛越低样本越多但时间越短 (目录完整性),
  门槛越高时间越长但样本越少。所以扫描 (cat_min_mag, years_back) 二维网格。

协议
----
  网格 ≤2013 | 权重 2013–2017 | VALIDATE 2017–2022 选模 | TEST 2022–2026 只跑一次

用法
----
  python eval_threshold_scan.py
"""
from __future__ import annotations

import json
import logging
import os
import sys
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.core.catalog_store import build_catalog, subset, to_utc_year
from eval_m7_upgrade import (
    GRID_BUILD_END, TEST, TUNE, VALIDATE, bootstrap_ci, build_basis, cell_of,
    events_to_grid, fit_weights, score_field,
)

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger('WSCAN')

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(ROOT, 'data', 'cache')
OUT_PATH = os.path.join(ROOT, 'data', 'threshold_scan.json')

# (cat_min_mag, years_back, uniform_floor) 候选; 130 年 = 用尽全部可用目录
# 地板不是装饰: ① 消除"零概率陷阱"(无地板时安静区概率恰为 0, 一旦发生事件
# 信息增益会被 -inf 拖垮); ② 让不同阈值的场在安静区自动满足物理嵌套
# (λ6 ≤ λ5)。代价是峰值被轻微压低, 所以在 VALIDATE 上选。
GRID = {
    5.0: [(4.5, 40.0, 0.0), (4.5, 40.0, 0.01), (4.5, 40.0, 0.03), (4.5, 40.0, 0.05),
          (5.0, 130.0, 0.03)],
    6.0: [(5.0, 30.0, 0.03), (5.5, 130.0, 0.0), (5.5, 130.0, 0.03),
          (5.5, 130.0, 0.05), (6.0, 130.0, 0.03)],
    7.0: [(6.0, 30.0, 0.0), (6.0, 130.0, 0.0), (6.0, 130.0, 0.02),
          (6.0, 130.0, 0.05), (7.0, 130.0, 0.02)],
}


def make_field(cat, cat_min_mag: float, win: float, floor: float,
               tune_lat, tune_lon):
    lo = max(GRID_BUILD_END - win, 1900.0)
    sub = subset(cat, lo, GRID_BUILD_END, cat_min_mag)
    n_src = len(sub['mag'])
    if n_src < 60:
        sub = subset(cat, lo, GRID_BUILD_END, cat_min_mag - 0.5)
        n_src = len(sub['mag'])
    basis = build_basis(events_to_grid(sub['lat'], sub['lon']))
    w = fit_weights(basis, tune_lat, tune_lon)
    f = np.tensordot(w, basis, axes=(0, 0))
    f = f / max(f.sum(), 1e-300)
    if floor > 0:
        f = (1.0 - floor) * f + floor / f.size
    return f, w, n_src


def main():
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
    logger.info(f'目录 {len(cat["mag"])} 事件, '
                f'{to_utc_year(cat["time"]).min():.0f}–{to_utc_year(cat["time"]).max():.1f}')

    out = {'protocol': {'grid_build_end': GRID_BUILD_END, 'tune': TUNE,
                        'validate': VALIDATE, 'test': TEST,
                        'note': '选模只在 VALIDATE; TEST 只用于最终报告'}}
    summary = {}

    for target in (5.0, 6.0, 7.0):
        tune = subset(cat, *TUNE, target - 1.0)
        val = subset(cat, *VALIDATE, target)
        tst = subset(cat, *TEST, target)
        logger.info(f'\n{"="*96}\nM>={target}  调权 {len(tune["mag"])} 条 M≥{target-1:.0f} | '
                    f'校验 {len(val["mag"])} | 检验 {len(tst["mag"])}\n{"="*96}')
        logger.info(f'{"cmm":>4} {"win":>5} {"floor":>5} {"样本":>6}  {"权重":<30} '
                    f'{"VAL Top1%":>10} {"VAL IG":>8} {"TEST Top1%":>11} {"TEST IG":>8}')
        logger.info('-' * 104)

        rows = {}
        for cmm, win, fl in GRID[target]:
            f, w, n = make_field(cat, cmm, win, fl, tune['lat'], tune['lon'])
            sv = score_field(f, val['lat'], val['lon'])
            st = score_field(f, tst['lat'], tst['lon'])
            key = f'c{cmm}_w{int(win)}_f{fl:.2f}'
            rows[key] = {'cat_min_mag': cmm, 'window_years': win, 'floor': fl,
                         'n_source_events': n,
                         'weights': [round(float(x), 3) for x in w],
                         'validate': sv, 'test': st}
            wtxt = '/'.join(f'{x:.2f}' for x in w)
            logger.info(f'{cmm:>4.1f} {win:>5.0f} {fl:>5.2f} {n:>6}  {wtxt:<30} '
                        f'{sv["top1pct_capture"]:>10.1f} {sv["info_gain_bits"]:>8.3f} '
                        f'{st["top1pct_capture"]:>11.1f} {st["info_gain_bits"]:>8.3f}')

        best = max(rows, key=lambda k: rows[k]['validate']['info_gain_bits']
                   + 0.02 * rows[k]['validate']['top1pct_capture'])
        b = rows[best]
        ci = bootstrap_ci(
            make_field(cat, b['cat_min_mag'], b['window_years'], b['floor'],
                       tune['lat'], tune['lon'])[0], tst['lat'], tst['lon'])
        b['test_bootstrap'] = ci
        logger.info(f'★ VALIDATE 选中 {best}  '
                    f'(cmm={b["cat_min_mag"]}, win={b["window_years"]:.0f}, floor={b["floor"]:.2f})')
        logger.info(f'   检验集 bootstrap 95%: Top1% {ci["top1pct_ci95"]}  IG {ci["info_gain_ci95"]}')

        out[f'M{int(target)}'] = {'candidates': rows, 'selected': best,
                                  'selected_cfg': {'cat_min_mag': b['cat_min_mag'],
                                                   'window_years': b['window_years'],
                                                   'floor': b['floor']}}
        summary[f'M{int(target)}'] = {'selected': best,
                                      'val_ig': b['validate']['info_gain_bits'],
                                      'val_top1': b['validate']['top1pct_capture'],
                                      'test_ig': b['test']['info_gain_bits'],
                                      'test_top1': b['test']['top1pct_capture'],
                                      'test_ci': ci}

    out['summary'] = summary
    with open(OUT_PATH, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    logger.info(f'\n结果 → {OUT_PATH}')


if __name__ == '__main__':
    main()
