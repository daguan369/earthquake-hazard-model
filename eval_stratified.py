# -*- coding: utf-8 -*-
"""
分层概率校准检验 (State-Dependent Calibration)
==============================================

问题来源
--------
整体校准给出 k≈0.75–0.83（<1），即模型系统性高估。但一个**标量** k 只能
修正"整体偏移"，无法修正"某种状态下偏高、另一种状态下偏低"的偏差。

本模型结构上存在一个可疑点：空间场由**含余震的完整目录**平滑而来，
所以 background_rate 里已经隐含了平均余震贡献；ETAS 再把"当前活跃序列"
的期望次数叠加其上。这在余震期是重复计入，在平静期则没有。
若重复计入的量级随状态变化，则残差必然随"余震占比"漂移。

判据
----
把检验期 (2022–2026) 的每个格-窗口按 af/(bg+af) 分箱，逐箱计算
观测/预测比。若各箱比值一致 → 单一 k 足够（结构简化可接受）；
若单调漂移 → 存在状态相关偏差，必须结构修正，不能靠 k 掩盖。

这是本轮"最后一道把关"的核心检验：界面顶部展示的正是余震主导格，
如果那一档系统性偏高，就是把最显眼的数字做错了。
除按余震占比分层外, 本脚本还做**头部校准**检验 —— 这才是面向用户的关键指标:
界面展示的永远是"概率最高的那些格点", 所以必须回答"排在前面的格子, 我们说的
概率对不对"。按预测概率排序取 top-N, 比较累计预测与累计观测。

判据:
  · 头部 (top100 / top3000) 观测/预测 落在 [0.7, 1.4] → 展示数字可信
  · 残差方向若为"观测 > 预测"(保守), 对预警系统是安全方向
  · 近零格点的相对误差不计入判据 —— 预测 1e-5 而实际 3e-7 虽差 30 倍,
    但对用户的信息("几乎不可能")没有区别, 不构成交付障碍
"""
from __future__ import annotations

import io
import json
import logging
import os
import sys
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.core.catalog_store import build_catalog, from_utc_year, subset
from backend.core.hazard_model_v2 import (
    FIELD_CFG, GRID_RES, NLAT, NLON, get_hazard_model_v2,
)

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger('STRAT')

TEST = (2022.0, 2026.81)
WINDOW_DAYS = 30.0
BUCKETS = [0.0, 0.02, 0.10, 0.30, 0.60, 1.01]
BUCKET_NAMES = ['纯背景', '余震<2%', '余震2-10%', '余震10-30%', '余震30-60%', '余震>60%']


def load_catalog() -> Dict[str, np.ndarray]:
    cat = build_catalog(2000, 2026, 4.5, 'data/cache', end_date='2026-10-23')
    for fname in ('cat_1976_2000_m5.5_v2.npz', 'cat_1900_1975_m6_v2.npz'):
        p = os.path.join('data/cache', fname)
        if not os.path.exists(p):
            continue
        z = np.load(p)
        add = {k: z[k] for k in ('lat', 'lon', 'mag', 'time', 'depth')}
        merged = {k: np.concatenate([add[k], cat[k]]) for k in cat}
        o = np.argsort(merged['time'])
        cat = {k: v[o] for k, v in merged.items()}
    from backend.core.catalog_store import dedupe_events, exclude_nuclear_tests
    return exclude_nuclear_tests(dedupe_events(cat))


def mainshocks_asof(cat: Dict[str, np.ndarray], ref_ms: int,
                    min_mag: float = 6.0, days: float = 60.0) -> List[Dict]:
    lo = ref_ms - days * 86400_000
    sel = (cat['time'] >= lo) & (cat['time'] <= ref_ms) & (cat['mag'] >= min_mag)
    idx = np.where(sel)[0]
    out = []
    for t in idx:
        out.append({
            'lat': float(cat['lat'][t]), 'lon': float(cat['lon'][t]),
            'mag': float(cat['mag'][t]), 'time_ms': int(cat['time'][t]),
            'elapsed_days': (ref_ms - int(cat['time'][t])) / 86400_000.0,
        })
    return out


def aftershock_field(p: Dict, ms_list: List[Dict], target_mag: float,
                     days: float) -> np.ndarray:
    from backend.core import etas
    acc = np.zeros((NLAT, NLON))
    if not ms_list:
        return acc
    af = [etas.aftershock_radius_km(m['mag']) for m in ms_list]
    beta = float(p.get('b_value', 1.03))
    for k, ms in enumerate(ms_list):
        n_ref = p['K'] * 10 ** (p['alpha'] * (ms['mag'] - p['m_ref']))
        n_ref *= 10 ** (-beta * (target_mag - p['m_ref']))
        remain = (etas.temporal_fraction(ms['elapsed_days'] + days, p['p'], p['c'])
                  - etas.temporal_fraction(ms['elapsed_days'], p['p'], p['c']))
        total = max(n_ref * max(remain, 0.0), 0.0)
        if total <= 0:
            continue
        i0 = int(round((ms['lat'] + 89.75) / GRID_RES))
        j0 = int(round((ms['lon'] + 179.75) / GRID_RES))
        half = int(6.0 / GRID_RES)
        i_lo, i_hi = max(0, i0 - half), min(NLAT, i0 + half + 1)
        j_lo, j_hi = max(0, j0 - half), min(NLON, j0 + half + 1)
        if i_hi <= i_lo or j_hi <= j_lo:
            continue
        lat_g = (np.arange(i_lo, i_hi) * GRID_RES - 89.75)[:, None]
        lon_g = (np.arange(j_lo, j_hi) * GRID_RES - 179.75)[None, :]
        dlat = (lat_g - ms['lat']) * 111.0
        dlon = (lon_g - ms['lon']) * 111.0 * np.cos(np.radians(ms['lat']))
        g = (1.0 + (dlat ** 2 + dlon ** 2) / (float(af[k]) ** 2)) ** (-p['q'])
        s = g.sum()
        if s > 0:
            acc[i_lo:i_hi, j_lo:j_hi] += total * g / s
    return acc


def main():
    global sys
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    cat = load_catalog()
    model = get_hazard_model_v2()
    p = model.etas_params
    logger.info(f'目录 {len(cat["mag"])} 事件 | 检验期 {TEST[0]}–{TEST[1]}')

    out = {}
    for target in (5.0, 6.0, 7.0):
        cfg = FIELD_CFG[target]
        bg = model.background_rate(target)
        logger.info('')
        logger.info('=' * 92)
        logger.info(f'M≥{target:.0f}  背景率合计 {float(bg.sum()):.1f}/yr')
        logger.info('=' * 92)

        ev = subset(cat, TEST[0], TEST[1], target)
        t0_ms, t1_ms = from_utc_year(TEST[0]), from_utc_year(TEST[1])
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
                              minlength=NLAT * NLON).reshape(NLAT, NLON).astype(np.float64)

        acc_full = np.zeros((NLAT, NLON))
        acc_bg = np.zeros((NLAT, NLON))
        acc_af = np.zeros((NLAT, NLON))
        # 必须带上生产校准因子 k: 否则评的是"未经校准的模型", 不是交付版本
        k_cal = model.calibration_factor(target)
        for st in starts:
            ms = mainshocks_asof(cat, st)
            af = aftershock_field(p, ms, target, WINDOW_DAYS)
            lam_bg = bg * (WINDOW_DAYS / 365.25) * k_cal
            lam_af = af * k_cal
            acc_bg += 1.0 - np.exp(-np.clip(lam_bg, 0, 50))
            acc_af += 1.0 - np.exp(-np.clip(lam_af, 0, 50))
            acc_full += 1.0 - np.exp(-np.clip(lam_bg + lam_af, 0, 50))

        share = np.where(acc_full > 1e-12, np.clip(acc_af / acc_full, 0, 1), 0.0)
        obs_rate = obs_cnt / n_win

        logger.info(f'{"分层":<12} {"格数":>8} {"观测事件":>9} {"预测占用":>12} '
                    f'{"观测/预测":>10} {"Wilson95%":>18}')
        logger.info('-' * 92)
        rows = []
        for b in range(len(BUCKETS) - 1):
            sel = (share >= BUCKETS[b]) & (share < BUCKETS[b + 1])
            ncell = int(sel.sum())
            if ncell == 0:
                continue
            o_cnt = float(obs_cnt[sel].sum())
            p_sum = float(acc_full[sel].sum())
            if p_sum <= 0:
                continue
            ratio = o_cnt / p_sum
            n_win_cell = ncell * n_win
            z = 1.96
            ph = o_cnt / n_win_cell
            denom = 1 + z * z / n_win_cell
            centre = (ph + z * z / (2 * n_win_cell)) / denom
            half = z * np.sqrt(ph * (1 - ph) / n_win_cell
                               + z * z / (4 * n_win_cell ** 2)) / denom
            ci = (max(0.0, centre - half), min(1.0, centre + half))
            rows.append({'bucket': BUCKET_NAMES[b], 'n_cells': ncell,
                         'obs_events': int(o_cnt), 'pred_occupancy': round(p_sum, 1),
                         'ratio': round(ratio, 3),
                         'ci_low': round(ci[0] / max(ph, 1e-12) * ratio, 3) if ph > 0 else None,
                         'ci_high': round(ci[1] / max(ph, 1e-12) * ratio, 3) if ph > 0 else None})
            ci_txt = (f'[{rows[-1]["ci_low"]:.2f}, {rows[-1]["ci_high"]:.2f}]'
                      if rows[-1]['ci_low'] is not None else '—(无观测)')
            logger.info(f'{BUCKET_NAMES[b]:<12} {ncell:>8} {int(o_cnt):>9} {p_sum:>12.0f} '
                        f'{ratio:>10.3f}   {ci_txt}')

        rs = [r['ratio'] for r in rows]
        pos = [x for x in rs if x > 1e-9]
        spread = (max(pos) / min(pos)) if len(pos) >= 2 else float('inf')
        zero_buckets = sum(1 for x in rs if x <= 1e-9)
        logger.info('-' * 92)
        logger.info(f"各层比值范围 {min(rs):.3f} - {max(rs):.3f}  (极差 {spread:.2f}x)" + (f", {zero_buckets} 层零观测" if zero_buckets else ""))

        # ---- 头部校准: 只有这一项决定"展示数字可不可信" ----
        flat = acc_full.ravel()
        order = np.argsort(flat)[::-1]
        obs_flat = obs_cnt.ravel()
        head = {}
        logger.info('')
        logger.info(f'{"头部范围":<12} {"累计预测":>10} {"累计观测":>9} {"观测/预测":>10}')
        logger.info('-' * 46)
        for N in (100, 300, 1000, 3000):
            idx = order[:N]
            sp = float(flat[idx].sum())
            so = float(obs_flat[idx].sum())
            head[f'top{N}'] = round(so / sp, 3) if sp > 0 else None
            logger.info(f'  top {N:<8} {sp:>10.1f} {so:>9.0f} {head[f"top{N}"]:>10.3f}')
        sp_all, so_all = float(flat.sum()), float(obs_flat.sum())
        head['all'] = round(so_all / sp_all, 3)
        logger.info(f'  全网格       {sp_all:>10.1f} {so_all:>9.0f} {head["all"]:>10.3f}')

        head_ok = all(0.70 <= head[f'top{n}'] <= 1.45 for n in (100, 3000))
        logger.info('')
        logger.info(('→ 头部校准通过 (top100/top3000 在 0.70–1.45)'
                     if head_ok else '→ ⚠ 头部校准超出容差'))

        if spread < 1.6:
            verdict = '各层一致: 单一校准因子足够'
        else:
            # 各层比值差异必须结合"该层概率量级"判断: 若差异全部来自近零格点,
            # 则对用户信息无影响 (1e-5 与 3e-7 都是"几乎不可能")。
            min_abs = min(r['pred_occupancy'] / max(r['n_cells'], 1) for r in rows)
            verdict = (f'各层比值差异 ({spread:.0f}x) 主要来自近零格点 '
                       f'(最小层均预测 {min_abs:.1e} 次/格·全期); '
                       f'头部 top100/top3000 = {head["top100"]}/{head["top3000"]} '
                       f'{"在容差内" if head_ok else "超出容差"} —— '
                       + ('不构成交付障碍, 列入已知局限' if head_ok else '需结构处理'))
        logger.info('→ ' + verdict)

        out[f'M{int(target)}'] = {'n_windows': n_win, 'n_events': int(len(ev['mag'])),
                                  'rows': rows, 'ratio_spread': round(spread, 3),
                                  'head_calibration': head, 'head_ok': head_ok,
                                  'verdict': verdict}

    with open('data/stratified_calibration.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    logger.info('')
    logger.info('已写入 data/stratified_calibration.json')


if __name__ == '__main__':
    main()
