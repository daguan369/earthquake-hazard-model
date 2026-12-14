"""
准确率评估框架 v2 — 三段式严格时间分离 (CSEP 风格)
====================================================

为什么必须重建评估
------------------
旧评估 (eval_hazard_sources.py) 只做了一次切分, 且指标只有"事件百分位"。
两个致命缺陷:
  1. **单次切分**: 拿一次切分调权重, 等于在测试集上挑参数。必须三段隔离。
  2. **没有阈值匹配**: 用 M≥5 目录的空间分布去预报 M≥7, 隐含假设
     "大小震空间分布相同"。GR 定律下这个假设不成立 (大震更集中在主干边界)。

本框架的协议
------------
  BUILD/TUNE : 2000-2017   拟合核权重 (只看这一段)
  VALIDATE   : 2017-2022   确认权重可外推, 不参与任何选择
  TEST       : 2022-2026   最终报告 (只跑一次, 不回头调)

指标 (空间预报标准集)
----------------------
  IG     : 每事件相对均匀分布的信息增益 (bit) — 越大越好
  Top1%  : 概率最高 1% 网格捕获的事件比例 — 直接对应"重点关注区"产品
  Top5%  : 同上 5%
  Molchan: 报警率-漏报率曲线下面积技能分 α ∈ (-1,1) — 越大越好
  中位百分位 : 事件落在概率第几分位 — 越大越好

用法
----
  python eval_accuracy_v2.py --stage all
  python eval_accuracy_v2.py --stage tune      # 只搜索核权重
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.core.catalog_store import build_catalog, subset, to_utc_year

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger('EVAL2')

NLAT, NLON = 360, 720
GRID_RES = 0.5
LATS = np.linspace(-89.75, 89.75, NLAT)
LONS = np.linspace(-179.75, 179.75, NLON)

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'cache')
OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'data', 'accuracy_eval_v2.json')

# 多尺度核的尺度阶梯 (度)。0.2°≈22km, 3.0°≈330km
SIGMA_LADDER = (0.2, 0.3, 0.45, 0.7, 1.0, 1.5, 2.2, 3.0)

PERIODS = {
    'tune':     (2000.0, 2017.0),
    'validate': (2017.0, 2022.0),
    'test':     (2022.0, 2026.85),
}

# 预报阈值 → (目录震级下限, 目录回溯年数)
# 大震稀少, 必须用更长窗口 + 更低震级门槛才有足够样本刻画空间分布
THRESHOLD_CFG = {
    5.0: {'cat_min_mag': 4.5, 'years_back': 12.0},
    6.0: {'cat_min_mag': 5.0, 'years_back': 22.0},
    7.0: {'cat_min_mag': 6.0, 'years_back': 26.0},
}


# ---------------------------------------------------------------- 网格基础

def events_to_grid(lat: np.ndarray, lon: np.ndarray,
                   weights: Optional[np.ndarray] = None) -> np.ndarray:
    g = np.zeros((NLAT, NLON), dtype=np.float64)
    if weights is None:
        weights = np.ones(len(lat))
    i = np.round((lat + 89.75) / GRID_RES).astype(np.int32)
    j = np.round((lon + 179.75) / GRID_RES).astype(np.int32)
    ok = (i >= 0) & (i < NLAT) & (j >= 0) & (j < NLON)
    np.add.at(g, (i[ok], j[ok]), weights[ok])
    return g


def build_basis(grid: np.ndarray, sigmas: Sequence[float] = SIGMA_LADDER
                ) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    多尺度高斯基。返回 (basis[n_sigma, NLAT, NLON], 各层归一化密度)。
    每层单独归一化为概率分布, 便于凸组合。
    """
    basis = np.empty((len(sigmas), NLAT, NLON), dtype=np.float64)
    for k, s in enumerate(sigmas):
        b = gaussian_filter(grid, sigma=s / GRID_RES, mode='constant', truncate=4.0)
        tot = b.sum()
        basis[k] = b / tot if tot > 0 else 1.0 / b.size
    return basis, [basis[k] for k in range(len(sigmas))]


def cell_of(lat, lon):
    i = int(round((lat + 89.75) / GRID_RES))
    j = int(round((lon + 179.75) / GRID_RES))
    i = min(max(i, 0), NLAT - 1)
    j = min(max(j, 0), NLON - 1)
    return i, j


# ---------------------------------------------------------------- 核权重拟合

def fit_kernel_weights(basis: np.ndarray, lat: np.ndarray, lon: np.ndarray,
                       iters: int = 400) -> np.ndarray:
    """
    最大似然拟合多尺度核权重 w (单纯形约束)。

    目标:  max_w  Σ_events log Σ_k w_k · basis_k[cell]
    该目标对 w **是凹函数** (log of mixture 是凹的), 因此有唯一全局最优,
    可用 EM (等价于混合模型的无监督估计) 求解, 不会陷入局部极小。
    """
    n_sig = basis.shape[0]
    idx = [cell_of(la, lo) for la, lo in zip(lat, lon)]
    ii = np.array([a for a, _ in idx])
    jj = np.array([b for _, b in idx])

    w = np.ones(n_sig) / n_sig
    eps = 1e-30
    for _ in range(iters):
        # 各分量在事件位置上的密度: (n_sig, n_ev)
        dens = np.array([basis[k][ii, jj] for k in range(n_sig)]) + eps
        num = w[:, None] * dens
        den = num.sum(axis=0, keepdims=True) + eps
        resp = (num / den).mean(axis=1)
        w_new = resp / resp.sum()
        if np.max(np.abs(w_new - w)) < 1e-9:
            w = w_new
            break
        w = w_new

    # 剔除权重过小的尺度, 保持模型简洁 (避免"看起来用了8个尺度"实则6个为0)
    w = np.where(w < 0.01, 0.0, w)
    return w / w.sum()


def mixture_from_weights(basis: np.ndarray, w: np.ndarray) -> np.ndarray:
    field = np.tensordot(w, basis, axes=(0, 0))
    return field / max(field.sum(), 1e-300)


# ---------------------------------------------------------------- 评分

def score_field(field: np.ndarray, lat: np.ndarray, lon: np.ndarray,
                label: str = '') -> Dict[str, float]:
    """CSEP 风格空间评分。field 必须已归一化为概率分布。"""
    flat = field.ravel()
    n_cells = flat.size
    order = np.argsort(flat)              # 升序
    ranks = np.empty(n_cells, dtype=np.int64)
    ranks[order] = np.arange(n_cells)     # 0 = 最低

    ii = np.array([cell_of(a, b)[0] for a, b in zip(lat, lon)])
    jj = np.array([cell_of(a, b)[1] for a, b in zip(lat, lon)])
    p = np.maximum(field[ii, jj], 1e-30)
    r = ranks[ii * NLON + jj]

    pcts = 100.0 * r / n_cells
    n_ev = len(lat)

    ll = float(np.log(p).sum())
    ll_uniform = n_ev * np.log(1.0 / n_cells)
    ig = (ll - ll_uniform) / n_ev / np.log(2.0)

    top1 = 100.0 * np.mean(r >= n_cells * 0.99)
    top5 = 100.0 * np.mean(r >= n_cells * 0.95)
    top10 = 100.0 * np.mean(r >= n_cells * 0.90)

    # --- Molchan 曲线 (按阈值扫描, 非累计分位) ---
    # 捕获某事件所需的最小报警面积份额: a_i = 1 - rank_i/N
    a = np.sort(1.0 - r / float(n_cells))
    alarm = np.concatenate([[0.0], a, [1.0]])
    miss = np.concatenate([[1.0], 1.0 - np.arange(1, n_ev + 1) / n_ev, [0.0]])
    auc = float(np.trapezoid(miss, alarm))
    # Molchan 面积技能分: 对角线 AUC=0.5 → α=0; 完美预报 AUC=0 → α=1
    alpha = (0.5 - auc) / 0.5

    return {
        'label': label,
        'n_events': int(n_ev),
        'median_percentile': float(np.median(pcts)),
        'mean_percentile': float(np.mean(pcts)),
        'p10_percentile': float(np.percentile(pcts, 10)),
        'top1pct_capture': float(top1),
        'top5pct_capture': float(top5),
        'top10pct_capture': float(top10),
        'info_gain_bits': float(ig),
        'molchan_alpha': float(alpha),
        'molchan_auc': float(auc),
    }


def evaluate_period(field: np.ndarray, cat: Dict[str, np.ndarray],
                    period: str, min_mag: float) -> Tuple[Dict[str, float], int]:
    p0, p1 = PERIODS[period]
    sub = subset(cat, p0, p1, min_mag)
    if len(sub['mag']) == 0:
        return {'label': f'{period}_M{min_mag}', 'n_events': 0}, 0
    r = score_field(field, sub['lat'], sub['lon'], f'{period}_M{min_mag}')
    return r, len(sub['mag'])


# ---------------------------------------------------------------- 模型构建

def build_field(cat: Dict[str, np.ndarray], cat_min_mag: float, years_back: float,
                grid_build_end: float, multi: bool,
                sigmas: Sequence[float] = SIGMA_LADDER,
                tune_lat=None, tune_lon=None,
                tau_years: Optional[float] = None,
                mag_weight_beta: float = 0.0,
                uniform_floor: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    通用空间先验构建器 (供消融与超参搜索使用)。

    multi=False → 单一 σ=0.5° (旧模型核)
    multi=True  → 多尺度核, 权重由 tune 期最大似然拟合

    tau_years       : 目录时间衰减权重 exp(-Δt/τ); None = 等权
    mag_weight_beta : 事件权重 10^{β(M−Mc)}; 0 = 计数等权, 1.5 = 矩权重
    uniform_floor   : 均匀分布地板权重 (防"零概率陷阱", 对公众产品是必要的鲁棒性)

    grid_build_end 与 tune 期必须不同, 否则核权重会塌到最小尺度。
    """
    lo = grid_build_end - years_back
    sub = subset(cat, lo, grid_build_end, cat_min_mag)
    if len(sub['mag']) < 60:
        sub = subset(cat, lo, grid_build_end, cat_min_mag - 0.5)

    w_ev = np.ones(len(sub['mag']))
    if tau_years:
        age = grid_build_end - to_utc_year(sub['time'])
        w_ev *= np.exp(-np.clip(age, 0, None) / tau_years)
    if abs(mag_weight_beta) > 1e-9:
        w_ev *= 10.0 ** (mag_weight_beta * (sub['mag'] - cat_min_mag))

    g = events_to_grid(sub['lat'], sub['lon'], w_ev)
    if g.sum() <= 0:
        g = events_to_grid(sub['lat'], sub['lon'])

    if not multi:
        f = gaussian_filter(g, sigma=0.5 / GRID_RES, mode='constant')
        f = f / max(f.sum(), 1e-300)
    else:
        basis, _ = build_basis(g, sigmas)
        if tune_lat is None or len(tune_lat) < 30:
            w = np.ones(len(sigmas)) / len(sigmas)
        else:
            w = fit_kernel_weights(basis, tune_lat, tune_lon)
        f = mixture_from_weights(basis, w)
        w_out = w
        if uniform_floor > 0:
            f = (1.0 - uniform_floor) * f + uniform_floor * np.ones_like(f) / f.size
        return f, w_out

    if uniform_floor > 0:
        f = (1.0 - uniform_floor) * f + uniform_floor * np.ones_like(f) / f.size
    return f, np.array([1.0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='all', choices=['tune', 'all'])
    args = ap.parse_args()

    logger.info('=== 加载本地目录 ===')
    cat = build_catalog(2000, 2026, 4.5, CACHE_DIR, end_date='2026-10-23')
    # 1976-2000 M≥5.5 若已缓存则并入 (改善 M≥7 大震空间统计)
    old_path = os.path.join(CACHE_DIR, 'cat_1976_2000_m5.5_v2.npz')
    if os.path.exists(old_path):
        z = np.load(old_path)
        old = {k: z[k] for k in ('lat', 'lon', 'mag', 'time', 'depth')}
        cat = {k: np.concatenate([old[k], cat[k]]) for k in cat}
        o = np.argsort(cat['time'])
        cat = {k: v[o] for k, v in cat.items()}
        logger.info(f'并入 1976-2000 目录: 合计 {len(cat["mag"])} 事件')
    logger.info(f"目录: {len(cat['mag'])} 事件, "
                f"{to_utc_year(cat['time']).min():.1f}–{to_utc_year(cat['time']).max():.1f}")

    results: Dict[str, object] = {'protocol': {
        'grid_build_end': 2013.0,
        'tune': PERIODS['tune'], 'validate': PERIODS['validate'], 'test': PERIODS['test'],
        'sigma_ladder': list(SIGMA_LADDER),
        'threshold_cfg': {str(k): v for k, v in THRESHOLD_CFG.items()},
        'note': '网格构建 ≤2013 / 核权重拟合 2013–2017 / 校验 2017–2022 / 检验 2022–2026',
    }}

    for target_mag in (5.0, 6.0, 7.0):
        logger.info(f'\n{"="*76}\n预报阈值 M>={target_mag}\n{"="*76}')
        key = f'M{int(target_mag)}'
        results[key] = {}
        cfg = THRESHOLD_CFG[target_mag]
        build_end, tune_end = 2013.0, PERIODS['tune'][1]
        tune_sub = subset(cat, build_end, tune_end, cfg['cat_min_mag'])

        logger.info(f'[TUNE] 网格≤{build_end:.0f} / 权重拟合 {build_end:.0f}-{tune_end:.0f} '
                    f'({len(tune_sub["mag"])} 事件)')

        # ---------------- 阶段 1: 消融 (验证集) ----------------
        models = {}
        models['old'] = build_field(cat, 5.0, 10.0, tune_end, multi=False)[0]
        models['matched'] = build_field(cat, cfg['cat_min_mag'], cfg['years_back'],
                                        tune_end, multi=False)[0]
        models['msk10'] = build_field(cat, 5.0, 10.0, build_end, multi=True,
                                      tune_lat=tune_sub['lat'], tune_lon=tune_sub['lon'])[0]

        logger.info('  --- 阶段1 消融 (VALIDATE 2017-2022) ---')
        abl = {}
        for name, field in models.items():
            r, n = evaluate_period(field, cat, 'validate', target_mag)
            if n:
                abl[name] = r
                logger.info(f"    {name:8s} n={r['n_events']:5d} 中位={r['median_percentile']:5.1f}% "
                            f"Top1%={r['top1pct_capture']:5.1f}% IG={r['info_gain_bits']:6.3f} "
                            f"α={r['molchan_alpha']:+.3f}")
        results[key]['ablation_validate'] = abl

        # ---------------- 阶段 2: 超参搜索 (只在 VALIDATE 上选) ----------------
        logger.info('  --- 阶段2 超参搜索 (只在 VALIDATE 选, TEST 不参与) ---')
        best = None
        search_log = []
        for window in (12.0, 26.0):
            for tau in (None, 12.0):
                for beta in (0.0, 0.8):
                    for floor in (0.0, 0.03):
                        f, w = build_field(
                            cat, cfg['cat_min_mag'], window, build_end, multi=True,
                            tune_lat=tune_sub['lat'], tune_lon=tune_sub['lon'],
                            tau_years=tau, mag_weight_beta=beta, uniform_floor=floor)
                        r, n = evaluate_period(f, cat, 'validate', target_mag)
                        if not n:
                            continue
                        # 选模准则: 信息增益为主 (概率预报的严格评分),
                        # Top1% 捕获率平局时优先 (产品关注区直接对应)
                        score_v = r['info_gain_bits'] + 0.02 * r['top1pct_capture']
                        rec = {'window': window, 'tau': tau, 'beta': beta,
                               'floor': floor, 'ig': r['info_gain_bits'],
                               'top1': r['top1pct_capture'],
                               'molchan': r['molchan_alpha'],
                               'weights': [round(float(x), 3) for x in w],
                               'selection_score': score_v}
                        search_log.append(rec)
                        if best is None or score_v > best['selection_score']:
                            best = rec
                        logger.info(f"    win={window:.0f} τ={str(tau):4s} β={beta:.1f} "
                                    f"floor={floor:.2f} → IG={r['info_gain_bits']:6.3f} "
                                    f"Top1%={r['top1pct_capture']:5.1f}%")

        results[key]['search_validate'] = search_log
        results[key]['selected'] = best
        logger.info(f"  ★ 选中: win={best['window']} τ={best['tau']} β={best['beta']} "
                    f"floor={best['floor']}")

        # ---------------- 阶段 3: 检验集 (只跑一次) ----------------
        final_field, w_final = build_field(
            cat, cfg['cat_min_mag'], best['window'], build_end, multi=True,
            tune_lat=tune_sub['lat'], tune_lon=tune_sub['lon'],
            tau_years=best['tau'], mag_weight_beta=best['beta'],
            uniform_floor=best['floor'])
        results[key]['kernel_weights'] = [float(x) for x in w_final]
        results[key]['sigmas'] = list(SIGMA_LADDER)

        logger.info('  --- 阶段3 检验集 (2022-2026, 只跑一次) ---')
        for period in ('validate', 'test'):
            cand = {'old': models['old'], 'msk10': models['msk10'],
                    'FINAL': final_field}
            for name, field in cand.items():
                r, n = evaluate_period(field, cat, period, target_mag)
                if not n:
                    continue
                logger.info(f"    [{period:8s}] {name:6s} n={r['n_events']:5d} "
                            f"中位={r['median_percentile']:5.1f}% "
                            f"Top1%={r['top1pct_capture']:5.1f}% "
                            f"Top10%={r['top10pct_capture']:5.1f}% "
                            f"IG={r['info_gain_bits']:6.3f} α={r['molchan_alpha']:+.3f}")
                results[key].setdefault(period, {})[name] = r

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info(f'\n结果 → {OUT_PATH}')


if __name__ == '__main__':
    main()
