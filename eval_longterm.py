"""
长期场 (50 年超越概率) 的严格检验
=================================

问题: 短期模型 (7–30 天) 用"近几十年地震丛集"最有效, 但 50 年超越概率
需要的是**长期构造危险性**, 两者不是同一个量。用同一个场去回答两个问题
是建模错误, 也是公众产品最容易误导人的地方。

检验协议 (真·50 年超前)
------------------------
  建场: 1900–1975 M≥6 目录 (只用这 76 年)
  检验: 1976–2026 M≥6 事件 (未来 50 年, 完全样本外)
  对照: 均匀分布 / 短窗(1946–1975) MSK / 长窗(1900–1975) MSK

用法: python eval_longterm.py
"""
import json
import logging
import os
import sys

import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.core.catalog_store import build_catalog, subset, to_utc_year

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger('LONGTERM')

NLAT, NLON = 360, 720
GRID_RES = 0.5
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'cache')
SIGMAS = (0.2, 0.3, 0.45, 0.7, 1.0, 1.5, 2.2, 3.0)


def grid_of(cat):
    g = np.zeros((NLAT, NLON))
    i = np.round((cat['lat'] + 89.75) / GRID_RES).astype(int)
    j = np.round((cat['lon'] + 179.75) / GRID_RES).astype(int)
    ok = (i >= 0) & (i < NLAT) & (j >= 0) & (j < NLON)
    np.add.at(g, (i[ok], j[ok]), 1.0)
    return g


def basis_of(g):
    b = np.empty((len(SIGMAS), NLAT, NLON))
    for k, s in enumerate(SIGMAS):
        x = gaussian_filter(g, sigma=s / GRID_RES, mode='constant', truncate=4.0)
        b[k] = x / max(x.sum(), 1e-300)
    return b


def fit_w(basis, cat, iters=200):
    ii = np.round((cat['lat'] + 89.75) / GRID_RES).astype(int).clip(0, NLAT - 1)
    jj = np.round((cat['lon'] + 179.75) / GRID_RES).astype(int).clip(0, NLON - 1)
    dens = np.array([basis[k][ii, jj] for k in range(len(SIGMAS))]) + 1e-30
    w = np.ones(len(SIGMAS)) / len(SIGMAS)
    for _ in range(iters):
        num = w[:, None] * dens
        r = (num / (num.sum(axis=0, keepdims=True) + 1e-30)).mean(axis=1)
        wn = r / r.sum()
        if np.max(np.abs(wn - w)) < 1e-8:
            w = wn
            break
        w = wn
    w = np.where(w < 0.01, 0.0, w)
    return w / w.sum()


def score(field, cat, label):
    flat = field.ravel()
    n = flat.size
    order = np.argsort(flat)
    ranks = np.empty(n, dtype=np.int64)
    ranks[order] = np.arange(n)
    ii = np.round((cat['lat'] + 89.75) / GRID_RES).astype(int).clip(0, NLAT - 1)
    jj = np.round((cat['lon'] + 179.75) / GRID_RES).astype(int).clip(0, NLON - 1)
    r = ranks[ii * NLON + jj]
    p = np.maximum(field[ii, jj], 1e-30)
    ne = len(cat['lat'])
    ig = (np.log(p).sum() - ne * np.log(1.0 / n)) / ne / np.log(2)
    res = {
        'label': label, 'n_events': int(ne),
        'median_percentile': float(np.median(100.0 * r / n)),
        'top1pct_capture': float(100.0 * np.mean(r >= n * 0.99)),
        'top5pct_capture': float(100.0 * np.mean(r >= n * 0.95)),
        'top10pct_capture': float(100.0 * np.mean(r >= n * 0.90)),
        'info_gain_bits': float(ig),
    }
    logger.info(f"[{label:14s}] n={ne:5d} 中位={res['median_percentile']:5.1f}% "
                f"Top1%={res['top1pct_capture']:5.1f}% Top5%={res['top5pct_capture']:5.1f}% "
                f"Top10%={res['top10pct_capture']:5.1f}% IG={res['info_gain_bits']:6.3f}")
    return res


def main():
    c20 = build_catalog(2000, 2026, 4.5, CACHE, end_date='2026-10-23')
    old = build_catalog(1900, 1975, 6.0, CACHE)
    mid = build_catalog(1976, 2000, 5.5, CACHE)
    cat = {k: np.concatenate([old[k], mid[k], c20[k]]) for k in c20}
    order = np.argsort(cat['time'])
    cat = {k: v[order] for k, v in cat.items()}
    logger.info(f"合并目录: {len(cat['mag'])} 事件")

    train = subset(cat, 1900.0, 1976.0, 6.0)
    tune = subset(cat, 1946.0, 1976.0, 6.0)
    test = subset(cat, 1976.0, 2026.9, 6.0)
    logger.info(f'建场 {len(train["mag"])} / 调权 {len(tune["mag"])} / 检验 {len(test["mag"])}')

    results = {}

    # 1. 均匀
    u = np.ones((NLAT, NLON)) / (NLAT * NLON)
    results['uniform'] = score(u, test, 'uniform')

    # 2. 短窗: 1946-1975 单核 σ0.5
    g_short = gaussian_filter(grid_of(tune), sigma=1.0, mode='constant')
    results['short_10y'] = score(g_short / g_short.sum(), test, 'short1946-75')

    # 3. 长窗全文目录 MSK (权重用 1946-1975 拟合, 避免样本内)
    b = basis_of(grid_of(train))
    w = fit_w(b, tune)
    long_field = np.tensordot(w, b, axes=(0, 0))
    long_field /= long_field.sum()
    logger.info(f'长窗 MSK 权重: {np.round(w, 3).tolist()}')
    results['long_msk'] = score(long_field, test, 'long1900-75')
    results['long_weights'] = [float(x) for x in w]

    # 4. 长窗 + 均匀地板
    for fl in (0.02, 0.05, 0.10):
        f = (1 - fl) * long_field + fl * u
        results[f'long_msk_floor{fl}'] = score(f, test, f'long+floor{fl}')

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       'data', 'longterm_eval.json')
    json.dump(results, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    logger.info(f'→ {out}')


if __name__ == '__main__':
    main()
