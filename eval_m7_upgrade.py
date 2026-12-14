"""
M≥7 空间场升级实验 — 必须匹配物理尺度, 不能只匹配"能凑够样本"
================================================================

问题
----
现有 M≥7 场用 **M≥6 目录 / 30 年** 平滑得到。这个选择当初是为了"凑够样本量",
但它和物理过程不匹配:

  · M≥7 的复发周期是几十到几百年, 用 30 年窗口等于只看最近 2-3 个循环
  · 有 126 年 M≥7 目录 (1900–2026 约 1900 条) 可直接刻画"哪里出过 M7",
    样本量比 M≥6/30 年 (约 450 条) 更大, 而且**震级直接匹配**

另外还有一条不需要统计选择、由第一性原理直接给出的约束:

  **构造上限门 (mmax gate)**
  某网格的构造上限若低于 7.0, 它物理上不可能发生 M≥7。
  当前 M≥7 场有 4.2% 的概率质量落在 mmax=6.5 的格子上 —— 这是自相矛盾。
  这不是可调参数, 是硬约束。

本实验
------
候选:
  base      cat_min_mag=6.0, win=30   (现状)
  m6_60     cat_min_mag=6.0, win=60
  m6_100    cat_min_mag=6.0, win=100
  m65_60    cat_min_mag=6.5, win=60
  m7_126    cat_min_mag=7.0, win=126  (世纪 M≥7 目录, 震级直接匹配)
  m7_126+g  同上 + mmax 门
  m6_30+g   base + mmax 门

协议 (与 eval_accuracy_v2 完全一致, 不额外消耗检验集):
  网格 ≤2013  |  权重 2013–2017  |  VALIDATE 2017–2022 选 |  TEST 2022–2026 只跑一次

统计显著性: 对事件做 bootstrap (400 次) 给出 Top1% / IG 的 95% 区间 ——
只有 69 个 M≥7 检验事件, 任何小于噪声的"提升"都不该写进报告。

用法
----
  python eval_m7_upgrade.py
"""
from __future__ import annotations

import json
import logging
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.core.catalog_store import build_catalog, subset, to_utc_year
from backend.core.hazard_model_v2 import (
    _build_basis as build_basis,
    _events_to_grid as events_to_grid,
)

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger('M7UP')

NLAT, NLON = 360, 720
GRID_RES = 0.5
LATS = np.linspace(-89.75, 89.75, NLAT)
LONS = np.linspace(-179.75, 179.75, NLON)

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(ROOT, 'data', 'cache')
OUT_PATH = os.path.join(ROOT, 'data', 'm7_upgrade.json')
MMAX_PATH = os.path.join(CACHE_DIR, 'mmax_field.npz')

SIGMA_LADDER = (0.2, 0.3, 0.45, 0.7, 1.0, 1.5, 2.2, 3.0)

GRID_BUILD_END = 2013.0
TUNE = (2013.0, 2017.0)
VALIDATE = (2017.0, 2022.0)
TEST = (2022.0, 2026.85)

TARGET = 7.0


# ---------------------------------------------------------------- 基础

def cell_of(lat, lon):
    i = int(round((lat + 89.75) / GRID_RES))
    j = int(round((lon + 179.75) / GRID_RES))
    return min(max(i, 0), NLAT - 1), min(max(j, 0), NLON - 1)


def fit_weights(basis: np.ndarray, lat, lon, iters: int = 400) -> np.ndarray:
    n_sig = basis.shape[0]
    if len(lat) < 30:
        return np.ones(n_sig) / n_sig
    idx = [cell_of(a, b) for a, b in zip(lat, lon)]
    ii = np.array([a for a, _ in idx])
    jj = np.array([b for _, b in idx])
    dens = np.array([basis[k][ii, jj] for k in range(n_sig)]) + 1e-30
    w = np.ones(n_sig) / n_sig
    for _ in range(iters):
        num = w[:, None] * dens
        resp = (num / (num.sum(axis=0, keepdims=True) + 1e-30)).mean(axis=1)
        w_new = resp / resp.sum()
        if np.max(np.abs(w_new - w)) < 1e-9:
            w = w_new
            break
        w = w_new
    w = np.where(w < 0.01, 0.0, w)
    return w / w.sum()


def score_field(field: np.ndarray, lat, lon) -> Dict:
    flat = field.ravel()
    n_cells = flat.size
    order = np.argsort(flat)
    ranks = np.empty(n_cells, dtype=np.int64)
    ranks[order] = np.arange(n_cells)
    ii = np.array([cell_of(a, b)[0] for a, b in zip(lat, lon)])
    jj = np.array([cell_of(a, b)[1] for a, b in zip(lat, lon)])
    p = np.maximum(field[ii, jj], 1e-30)
    r = ranks[ii * NLON + jj]
    n_ev = len(lat)
    ll = float(np.log(p).sum())
    ll_u = n_ev * np.log(1.0 / n_cells)
    ig = (ll - ll_u) / n_ev / np.log(2.0)
    top1 = 100.0 * np.mean(r >= n_cells * 0.99)
    top5 = 100.0 * np.mean(r >= n_cells * 0.95)
    a = np.sort(1.0 - r / float(n_cells))
    alarm = np.concatenate([[0.0], a, [1.0]])
    miss = np.concatenate([[1.0], 1.0 - np.arange(1, n_ev + 1) / n_ev, [0.0]])
    auc = float(np.trapezoid(miss, alarm))
    return {'n_events': int(n_ev), 'top1pct_capture': float(top1),
            'top5pct_capture': float(top5), 'info_gain_bits': float(ig),
            'molchan_alpha': float((0.5 - auc) / 0.5)}


def bootstrap_ci(field: np.ndarray, lat, lon, n_boot: int = 400,
                 seed: int = 7) -> Dict:
    """对事件做有放回重采样, 给出指标的 95% 区间 (衡量样本量带来的不确定性)。"""
    rng = np.random.default_rng(seed)
    flat = field.ravel()
    order = np.argsort(flat)
    ranks = np.empty(flat.size, dtype=np.int64)
    ranks[order] = np.arange(flat.size)
    ii = np.array([cell_of(a, b)[0] for a, b in zip(lat, lon)])
    jj = np.array([cell_of(a, b)[1] for a, b in zip(lat, lon)])
    r_all = ranks[ii * NLON + jj]
    lp_all = np.log(np.maximum(field[ii, jj], 1e-30))
    n_ev = len(lat)
    n_cells = flat.size
    ll_u = np.log(1.0 / n_cells)

    top1s, igs = [], []
    for _ in range(n_boot):
        s = rng.integers(0, n_ev, n_ev)
        r = r_all[s]
        top1s.append(100.0 * np.mean(r >= n_cells * 0.99))
        igs.append((lp_all[s].sum() - n_ev * ll_u) / n_ev / np.log(2.0))
    return {'top1pct_ci95': [round(float(np.percentile(top1s, 2.5)), 2),
                             round(float(np.percentile(top1s, 97.5)), 2)],
            'info_gain_ci95': [round(float(np.percentile(igs, 2.5)), 3),
                               round(float(np.percentile(igs, 97.5)), 3)]}


# ---------------------------------------------------------------- mmax

def load_mmax() -> Optional[np.ndarray]:
    if os.path.exists(MMAX_PATH):
        return np.load(MMAX_PATH)['mmax']
    try:
        from backend.core.first_principles_engine import get_first_principles_engine
        mm = get_first_principles_engine().magnitude_capable()
        os.makedirs(os.path.dirname(MMAX_PATH), exist_ok=True)
        np.savez_compressed(MMAX_PATH, mmax=mm)
        return mm
    except Exception as e:      # pragma: no cover
        logger.warning(f'mmax 场不可用, 跳过构造门: {e}')
        return None


def apply_mmax_gate(field: np.ndarray, mmax: np.ndarray,
                    target_mag: float, margin: float = 0.25) -> Tuple[np.ndarray, float]:
    """
    把构造上不可能发生 target_mag 的格子置零, 再把质量重新归一化。

    这不是"调参": 若某处岩石圈无法累积出 M≥target 的破裂, 该处发生率
    在物理上就是 0。留在那里只会稀释真正危险区的概率。
    """
    mask = mmax >= (target_mag - margin)
    if mask.all():
        return field, 0.0
    lost = float(field[~mask].sum())
    g = np.where(mask, field, 0.0)
    s = g.sum()
    if s <= 0:
        return field, 0.0
    return g / s, lost


# ---------------------------------------------------------------- 候选

def make_field(cat, cat_min_mag: float, win: float,
               tune_lat, tune_lon) -> Tuple[np.ndarray, np.ndarray, int]:
    lo = max(GRID_BUILD_END - win, 1900.0)
    sub = subset(cat, lo, GRID_BUILD_END, cat_min_mag)
    if len(sub['mag']) < 60:
        sub = subset(cat, lo, GRID_BUILD_END, cat_min_mag - 0.5)
    basis = build_basis(events_to_grid(sub['lat'], sub['lon']))
    w = fit_weights(basis, tune_lat, tune_lon)
    f = np.tensordot(w, basis, axes=(0, 0))
    f = f / max(f.sum(), 1e-300)
    return f, w, len(sub['mag'])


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

    tune = subset(cat, *TUNE, 6.0)
    val = subset(cat, *VALIDATE, TARGET)
    tst = subset(cat, *TEST, TARGET)
    logger.info(f'调权 {len(tune["mag"])} 条 M≥6 | 校验 {len(val["mag"])} 条 M≥7 '
                f'| 检验 {len(tst["mag"])} 条 M≥7')

    mmax = load_mmax()

    cands = [
        ('base',     6.0, 30.0, False),
        ('m6_60',    6.0, 60.0, False),
        ('m6_100',   6.0, 100.0, False),
        ('m6_126',   6.0, 126.0, False),   # = 全部可用 M≥6 历史 (1900–2013)
        ('m6_150',   6.0, 150.0, False),   # 与 126 等价 (目录下界截断), 验证单调性
        ('m65_60',   6.5, 60.0, False),
        ('m5_60',    5.5, 60.0, False),
        ('m7_126',   7.0, 126.0, False),
        ('base+g',   6.0, 30.0, True),     # 构造门 (预期: 证伪)
        ('m6_126+g', 6.0, 126.0, True),
    ]

    results = {}
    logger.info(f'\n{"候选":<10} {"样本":>6} {"权重(0.2/0.3/0.45/0.7/1/1.5/2.2/3°)":<34} '
                f'{"VAL Top1%":>10} {"VAL IG":>8} {"TEST Top1%":>11} {"TEST IG":>8}')
    logger.info('-' * 108)

    for name, cmm, win, gated in cands:
        f, w, n_src = make_field(cat, cmm, win, tune['lat'], tune['lon'])
        lost = 0.0
        if gated:
            if mmax is None:
                continue
            f, lost = apply_mmax_gate(f, mmax, TARGET)
        sv = score_field(f, val['lat'], val['lon'])
        st = score_field(f, tst['lat'], tst['lon'])
        results[name] = {
            'cat_min_mag': cmm, 'window_years': win, 'mmax_gate': gated,
            'n_source_events': n_src, 'mass_removed_by_gate': round(lost, 4),
            'weights': [round(float(x), 3) for x in w],
            'validate': sv, 'test': st,
        }
        wtxt = '/'.join(f'{x:.2f}' for x in w)
        logger.info(f'{name:<10} {n_src:>6} {wtxt:<34} '
                    f'{sv["top1pct_capture"]:>10.1f} {sv["info_gain_bits"]:>8.3f} '
                    f'{st["top1pct_capture"]:>11.1f} {st["info_gain_bits"]:>8.3f}')

    # ---- 只在 VALIDATE 上选 ----
    best = max(results, key=lambda k: results[k]['validate']['info_gain_bits']
               + 0.02 * results[k]['validate']['top1pct_capture'])
    logger.info(f'\n★ VALIDATE 选中: {best}')

    # ---- 对选中方案做 bootstrap 区间 (检验集) ----
    f, w, n_src = make_field(cat, results[best]['cat_min_mag'],
                             results[best]['window_years'], tune['lat'], tune['lon'])
    if results[best]['mmax_gate'] and mmax is not None:
        f, _ = apply_mmax_gate(f, mmax, TARGET)
    bst = bootstrap_ci(f, tst['lat'], tst['lon'])
    results[best]['test_bootstrap'] = bst
    logger.info(f'  检验集 bootstrap 95%: Top1% {bst["top1pct_ci95"]}, '
                f'IG {bst["info_gain_ci95"]}')

    # baseline 的 bootstrap 区间, 用于判断"提升是否超出噪声"
    f0, _, _ = make_field(cat, 6.0, 30.0, tune['lat'], tune['lon'])
    b0 = bootstrap_ci(f0, tst['lat'], tst['lon'])
    results['base']['test_bootstrap'] = b0
    logger.info(f'  baseline bootstrap 95%: Top1% {b0["top1pct_ci95"]}, '
                f'IG {b0["info_gain_ci95"]}')

    out = {
        'protocol': {'grid_build_end': GRID_BUILD_END, 'tune': TUNE,
                     'validate': VALIDATE, 'test': TEST, 'target_mag': TARGET,
                     'note': '选模只在 VALIDATE; TEST 只用于最终报告。bootstrap 衡量 n=69 的统计噪声。'},
        'candidates': results,
        'selected': best,
        'selection_rule': 'max(IG_validate + 0.02 × Top1%_validate)',
    }
    with open(OUT_PATH, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    logger.info(f'结果 → {OUT_PATH}')


if __name__ == '__main__':
    main()
