# -*- coding: utf-8 -*-
"""
断层先验场 (Fault Prior)
========================

目的
----
目录法的结构性盲区: **长复发周期的陆内断层**在几十年目录里可能一次都不活动,
空间场只能把它当"安静区"。但它在地质时间尺度上是活跃的 —— 滑动速率就是证据。

数据源
------
GEM Global Active Faults Database (GAF-DB), 16,195 条活动断层,
其中 11,229 条 (69.3%) 带首选滑动速率。中国境内 1,279 条, 含 HimaTibetMap 940 条
(青藏高原活动断层数据库) —— 正是本模型最弱的地方。

物理依据
--------
地震矩率 Ṁ₀ = μ · A · s，其中 A 为断层面积、s 为滑动速率。
在固定震级阈值下，单位断层长度的事件率近似 ∝ s × W（W 为孕震层宽度）。
因此栅格化时按 **滑动速率 × 段长** 沉积，再按离断层的距离做核平滑
(事件不都严格落在测绘迹线上 —— 定位误差 + 破裂宽度)。

与目录场的关系
--------------
不做替换，做**凸组合**: field = (1−w)·catalog + w·fault。
w 只在 VALIDATE (2017–2022) 上选，TEST (2022–2026) 只跑一次。
断层数据是地质量、与时间无关，不存在时间泄漏。

限用条件
--------
只在"有已测绘断层"的格点附近使用（coverage 掩码）。若某区域根本没有断层测绘，
强行混入会把它 30% 的概率质量搬走 —— 那是引入错误，不是引入信息。
"""
from __future__ import annotations

import io
import json
import logging
import os
import sys
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter

logger = logging.getLogger(__name__)

# 网格定义必须与 hazard_model_v2 完全一致（消费端有断言）
NLAT, NLON = 360, 720
GRID_RES = 0.5
LATS = np.linspace(-89.75, 89.75, NLAT)
LONS = np.linspace(-179.75, 179.75, NLON)

# 核平滑尺度: 事件偏离测绘迹线的典型距离（定位误差 + 破裂宽度）
SMOOTH_KM = 30.0
# coverage 掩码的膨胀半径
COVER_KM = 70.0

# 洋壳/俯冲类断层已在目录中记录得很充分（它们是全球最活跃、最不可能漏的），
# 把它们排除后得到的"陆内先验"才针对真正的盲区。
OCEANIC_TYPES = {'Subduction_Thrust', 'Spreading_Ridge'}

# 缺滑动速率时的默认值 (mm/yr)。
#
# 为什么必须有: GEM 里"目录覆盖最差的地区"恰好是"速率缺失最严重的地区" ——
# HimaTibetMap 仅 3.1% 有速率、EOS_SE_Asia 0%、Macgregor_AfricaFaults 0%、
# Andes 5%。若只保留有速率的断层, 青藏高原 (本模型最弱处) 会被整批跳过。
# 断层源 PSHA 的标准做法是给已测绘为活动的断层赋一个保守默认值。
# 取 1.0 mm/yr: 低于全球中位数 3.0、略高于 p10 的 0.1, 属保守。
DEFAULT_SLIP_RATE = 1.0

VARIANTS = ('all', 'intra', 'rated')


def _hav_km(lat1, lon1, lat2, lon2):
    r = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def _parse_rate(v) -> Optional[float]:
    """
    解析 GEM 的 net_slip_rate。注意: 它**不是**数组, 而是字符串形式 "(1.55,0.8,2.22)"
    (首选, 下限, 上限), 缺失时是 "(,,)"。按数组解析会得到 0 条有效数据。
    """
    if v is None:
        return None
    s = str(v).strip().strip('()')
    if not s:
        return None
    first = s.split(',')[0].strip()
    if not first:
        return None
    try:
        x = float(first)
    except ValueError:
        return None
    return x if x > 0 else None


def _rasterize(features, exclude_oceanic: bool, require_rate: bool = False,
               fallback: float = DEFAULT_SLIP_RATE) -> Tuple[np.ndarray, int]:
    """
    把断层按 滑动速率 × 段长 沉积到 0.5° 网格（段内 5km 加密）。

    require_rate=True 时只用有明确速率的断层（对照组）；
    否则缺失速率的断层按 fallback 计（覆盖青藏/东南亚/非洲的几何数据）。
    """
    raw = np.zeros((NLAT, NLON), dtype=np.float64)
    used = 0
    for f in features:
        props = f.get('properties') or {}
        if exclude_oceanic and props.get('slip_type') in OCEANIC_TYPES:
            continue
        rate = _parse_rate(props.get('net_slip_rate'))
        if rate is None:
            if require_rate:
                continue
            rate = fallback
        coords = (f.get('geometry') or {}).get('coordinates') or []
        if len(coords) < 2:
            continue
        used += 1
        for k in range(len(coords) - 1):
            lo1, la1 = coords[k][0], coords[k][1]
            lo2, la2 = coords[k + 1][0], coords[k + 1][1]
            d = float(_hav_km(la1, lo1, la2, lo2))
            if d <= 0 or d > 3000:
                continue
            n = max(1, int(np.ceil(d / 5.0)))
            t = np.linspace(0.0, 1.0, n + 1)
            la = la1 + t * (la2 - la1)
            lo = lo1 + t * (lo2 - lo1)
            w = rate * (d / n)          # mm/yr · km
            i = np.round((la + 89.75) / GRID_RES).astype(np.int32)
            j = np.round((lo + 179.75) / GRID_RES).astype(np.int32)
            ok = (i >= 0) & (i < NLAT) & (j >= 0) & (j < NLON)
            np.add.at(raw, (i[ok], j[ok]), w)
    return raw, used


def _smooth_periodic(grid: np.ndarray, sigma_cells: float) -> np.ndarray:
    """经度方向周期边界的高斯平滑（与空间场保持同一约定）。"""
    pad = int(np.ceil(4.0 * sigma_cells)) + 2
    g = np.concatenate([grid[:, -pad:], grid, grid[:, :pad]], axis=1)
    b = gaussian_filter(g, sigma=sigma_cells, mode='constant', truncate=4.0)
    return b[:, pad:pad + NLON]


def build_fault_grid(geojson_path: str, cache_path: str,
                     force: bool = False) -> Dict[str, np.ndarray]:
    """
    构建断层先验场并落盘。

    返回:
      density_all    : 全部断层（含俯冲/洋中脊），归一化到 Σ=1
      density_intra  : 仅陆内/板内断层（排除洋壳类），归一化到 Σ=1
      coverage       : 已测绘断层覆盖掩码（膨胀 COVER_KM）
      n_all, n_intra : 参与建场的断层条数
    """
    if not force and os.path.exists(cache_path):
        z = np.load(cache_path)
        out = {'coverage': z['coverage'],
               'variants': {v: z[f'v_{v}'] for v in VARIANTS},
               'counts': {v: int(z[f'n_{v}']) for v in VARIANTS}}
        logger.info(f'[FAULT] 命中缓存 {os.path.basename(cache_path)} '
                    f'{out["counts"]}')
        return out

    with open(geojson_path, encoding='utf-8') as f:
        gj = json.load(f)
    feats = gj['features']
    logger.info(f'[FAULT] 读取 {len(feats)} 条断层')

    jobs = {
        'all':   dict(exclude_oceanic=False, require_rate=False),
        'intra': dict(exclude_oceanic=True,  require_rate=False),
        'rated': dict(exclude_oceanic=False, require_rate=True),
    }
    sigma = SMOOTH_KM / (GRID_RES * 111.0)
    variants: Dict[str, np.ndarray] = {}
    counts: Dict[str, int] = {}
    for name, kw in jobs.items():
        raw, used = _rasterize(feats, **kw)
        if raw.sum() <= 0:
            raise RuntimeError(f'断层场 {name} 为空')
        d = _smooth_periodic(raw, sigma)
        d /= d.sum()
        variants[name] = d.astype(np.float32)
        counts[name] = used
        logger.info(f'[FAULT] {name:<6}: {used:>6} 条, Σ={d.sum():.6f}')

    # coverage: 任何已测绘活动断层所在格点，膨胀到 COVER_KM
    seen = np.zeros((NLAT, NLON), dtype=bool)
    for f in feats:
        for p in ((f.get('geometry') or {}).get('coordinates') or []):
            i = int(round((p[1] + 89.75) / GRID_RES))
            j = int(round((p[0] + 179.75) / GRID_RES))
            if 0 <= i < NLAT and 0 <= j < NLON:
                seen[i, j] = True
    rad = int(np.ceil(COVER_KM / (GRID_RES * 111.0)))
    yy, xx = np.ogrid[-rad:rad + 1, -rad:rad + 1]
    cov = binary_dilation(seen, structure=(yy * yy + xx * xx <= rad * rad))

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez_compressed(cache_path, coverage=cov,
                        **{f'v_{k}': v for k, v in variants.items()},
                        **{f'n_{k}': np.int64(v) for k, v in counts.items()})
    logger.info(f'[FAULT] 建场完成, coverage={cov.mean()*100:.1f}% 地表')

    return {'coverage': cov, 'variants': variants, 'counts': counts}


_CACHE: Optional[Dict] = None


def get_fault_grid(root: str) -> Optional[Dict]:
    """单例加载。缺数据时返回 None（调用方须能优雅退化）。"""
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    gj = os.path.join(root, 'data', 'gem', 'gem_active_faults.geojson')
    if not os.path.exists(gj):
        logger.warning('[FAULT] 未找到 GEM 数据, 断层先验不可用')
        return None
    try:
        _CACHE = build_fault_grid(
            gj, os.path.join(root, 'data', 'gem', 'fault_prior_05deg.npz'))
    except Exception as ex:
        logger.warning(f'[FAULT] 断层先验构建失败: {ex}')
        return None
    return _CACHE


if __name__ == '__main__':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    g = get_fault_grid(root)
    if g is None:
        raise SystemExit('断层先验不可用')
    for k, d in g['variants'].items():
        print(f'{k:<6}: {g["counts"][k]:>6} 条  Σ={d.sum():.6f} max={d.max():.3e} '
              f'非零格={int((d > 0).sum())}')
    print(f'coverage: {g["coverage"].mean()*100:.1f}% 地表')
    print()
    print(f'{"位置":<16} {"all":>11} {"intra":>11} {"rated":>11}  cover')
    for name, la, lo in [('圣安地列斯', 35.5, -120.5), ('龙门山', 31.2, 103.8),
                         ('喜马拉雅', 28.0, 86.0), ('阿尔金', 38.5, 90.0),
                         ('海原', 36.5, 105.5), ('鲜水河', 30.5, 101.5),
                         ('日本海沟', 38.3, 142.4), ('美国中部稳定区', 39.0, -98.0)]:
        i = int(round((la + 89.75) / GRID_RES))
        j = int(round((lo + 179.75) / GRID_RES))
        v = g['variants']
        print(f'{name:<16} {v["all"][i,j]:>11.2e} {v["intra"][i,j]:>11.2e} '
              f'{v["rated"][i,j]:>11.2e}  {bool(g["coverage"][i,j])}')
