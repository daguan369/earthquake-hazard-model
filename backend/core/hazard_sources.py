"""
第一性原理危险性源场 (Hazard Source Fields)
============================================

替代原先"10年 M≥5 目录(权重0.88) + MORVEL 刚体应变(0.07) + 均匀背景(0.05)"
的单通道空间先验, 给出四个物理上独立、失效模式互补的信息通道:

  C1 近期目录   M≥5, 近10年,  σ=1.0°   — 活跃断裂的即时指纹
  C2 历史目录   M≥6, 1900–今, σ=2.0°   — 长复发周期源的唯一线索
  C3 断层地质   KNOWN_FAULT_ZONES 滑移率 — 与目录完全独立的稳态孕震能力
  C4 修正应变率 max(MORVEL, s_fault/W)  — 陆内弥散变形的物理量

===== 为什么必须改 (根因) =====

2026-10-22 西藏那曲 M7.0 (32.38N, 93.78E) 落在模型盲区: 该网格 7天 M≥5 概率
仅 0.0195%, 全国排名 1617/8928, 特征震级仅 M6.13 (低估 0.87 级)。

根因不是参数未调, 是两条主通道同时对陆内失明:

  1) 目录通道 (权重 0.88): PRIOR_YEARS=10 只取近 10 年 M≥5 目录。
     震中 250 km 内 126 年仅有 3 次 M6+ (1934 M6.2 / 1961 M6.1 / 1975 M6.1),
     全部在 10 年窗口之外 → 被裁掉 → 先验塌到均匀背景地板 3.53e-6
     (台湾 9.94e-4, 差 282 倍)。

  2) 应变通道 (权重 0.07): MORVEL56 是**刚体板块** Euler 极模型, 藏北位于
     欧亚板块内部, 板块内相对运动恒为 0 → 应变率 2.13e-16/s
     (台湾 5.74e-15/s, 低 27 倍) → Kostrov 矩率几乎为零。

  两条通道同时归零, 5% 均匀背景是唯一兜底, 权重远不足以进入 Top-15。
  M7 复发周期 >百年, 10 年目录在结构上不可能看见 — 这是 PSHA 里
  长复发周期板内源的经典失效模式, 不是调参能解决的。

===== 第一性原理修正 =====

  - 目录窗口按复发周期分层: 小震用短窗(空间精细), 大震用长窗(概率充分)。
  - 刚体板块模型对陆内无定义, 用断层滑移率反演应变率补齐:
        对宽 W 的断层带, 连续介质等效应变率  ε̇ = s / W
    藏北: s=20 mm/yr, W=100 km → ε̇ = 2.0e-7 /yr = 6.3e-15 /s
    (与台湾 MORVEL 5.74e-15/s 同量级, 符合两者吸收 ~20–40 mm/yr 汇聚的实测)
  - 断层通道与目录完全独立: 即使某区 126 年无大震, 只要有活动断层与滑移率,
    就应保有非零的发震能力先验 (UCERF3 / GEM 断层源的标准处理)。
"""

import os
import json
import logging
import urllib.request
from datetime import datetime, timedelta
from typing import Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

GRID_RES = 0.5
USGS_QUERY = 'https://earthquake.usgs.gov/fdsnws/event/1/query'

# ===== 通道超参数 (物理含义见模块 docstring, 非对单一样本调参) =====
SIGMA_RECENT_DEG = 1.0     # C1 平滑尺度 (度) — 活跃区空间精细度
SIGMA_HISTORIC_DEG = 2.0   # C2 平滑尺度 (度) — 长窗稀疏目录需更宽核
SIGMA_FAULT_DEG = 1.5      # C3 平滑尺度 (度) — 软化断层带矩形边界

RECENT_YEARS = 10          # C1 目录窗口 (年)
HISTORIC_START = '1900-01-01'  # C2 目录起点 (USGS 全球 M≥6 仪器记录起点)

FAULT_WIDTH_KM = 100.0     # 断层带等效宽度 (陆内弥散变形带)
FAULT_SLIP_NORM = 150.0    # qfaults.fault_hazard 的归一化基准 (mm/yr)

_CACHE_TTL_DAYS = 7


# ----------------------------------------------------------------------------
# 目录抓取
# ----------------------------------------------------------------------------

def _cache_path(cache_dir: str, name: str) -> str:
    return os.path.join(cache_dir, f'hazsrc_{name}.npy')


def _cache_fresh(path: str) -> bool:
    if not os.path.exists(path):
        return False
    age = (datetime.now() - datetime.fromtimestamp(os.path.getmtime(path))).days
    return age < _CACHE_TTL_DAYS


def _fetch_events(start: str, end: Optional[str], min_mag: float) -> list:
    """USGS FDSN 查询, 单次上限 20000 条, 超出时按年切片。"""
    url = (f'{USGS_QUERY}?format=geojson&starttime={start}'
           f'&minmagnitude={min_mag}')
    if end:
        url += f'&endtime={end}'
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read()).get('features', [])


def _fetch_events_chunked(start_year: int, end_year: int, min_mag: float,
                          chunk_years: int = 10) -> list:
    """按 chunk_years 分片查询并拼接, 规避 20000 条上限。"""
    out = []
    y = start_year
    while y <= end_year:
        y2 = min(y + chunk_years - 1, end_year)
        try:
            feats = _fetch_events(f'{y}-01-01', f'{y2}-12-31', min_mag)
            out.extend(feats)
            logger.info(f'[HAZSRC] M>={min_mag} {y}-{y2}: {len(feats)} 事件')
        except Exception as e:
            logger.warning(f'[HAZSRC] M>={min_mag} {y}-{y2} 查询失败: {e}')
        y = y2 + 1
    return out


def _events_to_grid(features: list, nlat: int, nlon: int) -> np.ndarray:
    grid = np.zeros((nlat, nlon))
    for ev in features:
        try:
            lon, lat = ev['geometry']['coordinates'][0], ev['geometry']['coordinates'][1]
        except (KeyError, IndexError, TypeError):
            continue
        if lat is None or lon is None:
            continue
        i = int(round((lat + 89.75) / GRID_RES))
        j = int(round((lon + 179.75) / GRID_RES))
        if 0 <= i < nlat and 0 <= j < nlon:
            grid[i, j] += 1
    return grid


def _smooth_normalize(grid: np.ndarray, sigma_deg: float) -> np.ndarray:
    from scipy.ndimage import gaussian_filter
    sigma_cells = sigma_deg / GRID_RES
    sm = gaussian_filter(grid, sigma=sigma_cells)
    total = sm.sum()
    if total <= 0:
        return np.zeros_like(sm)
    return sm / total


# ----------------------------------------------------------------------------
# 通道 C1 / C2: 分层目录先验
# ----------------------------------------------------------------------------

def build_catalog_channels(nlat: int, nlon: int, cache_dir: str,
                           prior_end: Optional[datetime] = None,
                           tag: str = '') -> Tuple[np.ndarray, np.ndarray]:
    """
    返回 (S_recent, S_historic), 均为归一化概率分布。

    prior_end: 先验构建截止时刻。用于**严格时间分离回测** — 只允许使用
               评估窗口开始之前的数据, 否则回测就是自欺欺人。
    """
    suffix = tag or ''
    p_recent = _cache_path(cache_dir, f'cat_recent{suffix}')
    p_hist = _cache_path(cache_dir, f'cat_historic{suffix}')

    if _cache_fresh(p_recent) and _cache_fresh(p_hist):
        a, b = np.load(p_recent), np.load(p_hist)
        if a.shape == (nlat, nlon) and b.shape == (nlat, nlon):
            logger.info(f'[HAZSRC] 目录通道命中缓存{suffix}')
            return a, b

    now = prior_end or datetime.utcnow()
    start = now - timedelta(days=int(RECENT_YEARS * 365.25))

    # C1: 近 10 年 M≥5 (约 1.8 万条, 接近单次上限 → 分片)
    feats_recent = _fetch_events_chunked(start.year, now.year, 5.0, chunk_years=5)
    feats_recent = [f for f in feats_recent
                    if _ev_time(f) is not None and _ev_time(f) <= now]
    s_recent = _smooth_normalize(_events_to_grid(feats_recent, nlat, nlon),
                                 SIGMA_RECENT_DEG)

    # C2: 1900–prior_end M≥6 (约 1.45 万条, 分十年片)
    feats_hist = _fetch_events_chunked(int(HISTORIC_START[:4]), now.year, 6.0,
                                       chunk_years=10)
    feats_hist = [f for f in feats_hist
                  if _ev_time(f) is not None and _ev_time(f) <= now]
    s_hist = _smooth_normalize(_events_to_grid(feats_hist, nlat, nlon),
                               SIGMA_HISTORIC_DEG)

    try:
        np.save(p_recent, s_recent)
        np.save(p_hist, s_hist)
    except Exception as e:
        logger.warning(f'[HAZSRC] 目录通道缓存写入失败: {e}')

    logger.info(f'[HAZSRC] 目录通道{suffix}: C1(M>=5/10y)={len(feats_recent)} 事件, '
                f'C2(M>=6/1900-)={len(feats_hist)} 事件, 截止={now:%Y-%m-%d}')
    return s_recent, s_hist


def _ev_time(ev: dict) -> Optional[datetime]:
    try:
        t = ev['properties']['time']
        return datetime.utcfromtimestamp(t / 1000) if t else None
    except (KeyError, TypeError, OSError, ValueError):
        return None


# ----------------------------------------------------------------------------
# 通道 C3 / C4: 断层地质
# ----------------------------------------------------------------------------

def load_fault_hazard(nlat: int, nlon: int) -> np.ndarray:
    """读取 qfaults 断层滑移率灾害场 (0–1, 已由 slip_rate/150 归一化)。"""
    from .qfaults import get_qfault_grid
    try:
        _, hazard = get_qfault_grid(nlat, nlon)
        if hazard.shape == (nlat, nlon) and hazard.max() > 0:
            return hazard
    except Exception as e:
        logger.warning(f'[HAZSRC] 断层场加载失败, 回退到已知断层带: {e}')
    from .qfaults import build_known_fault_mask
    _, hazard = build_known_fault_mask(nlat, nlon)
    return hazard


def build_fault_channel(hazard: np.ndarray, nlat: int, nlon: int) -> np.ndarray:
    """C3: 断层滑移率 → 归一化空间分布。"""
    return _smooth_normalize(hazard.astype(float), SIGMA_FAULT_DEG)


def build_fault_strain(hazard: np.ndarray) -> np.ndarray:
    """
    C4: 由断层滑移率反演连续介质等效应变率 ε̇ = s / W, 单位 1/s。

    这是对 MORVEL 刚体板块模型在**板块内部**失效的物理补齐:
    刚体模型给出 ε̇≈0 的地方, 只要存在活动断层与滑移率, 真实地壳就在变形。
    """
    s_m_per_yr = hazard.astype(float) * (FAULT_SLIP_NORM * 1e-3)  # mm/yr → m/yr
    width_m = FAULT_WIDTH_KM * 1e3
    eps_per_yr = s_m_per_yr / width_m
    return eps_per_yr / 3.1557e7  # 1/yr → 1/s


def corrected_strain(morvel_strain: np.ndarray, fault_strain: np.ndarray) -> np.ndarray:
    """
    融合应变率场: 取两者逐格最大值。

    物理理由: 两者都是同一应变率场的估计; MORVEL 在板块边界强、板内为零,
    断层反演在陆内有效、洋中脊可能低估。取 max 等价于"任一方证据成立即采信",
    对生命安全的危险性评估应采取保守(不低估)原则。
    """
    return np.maximum(np.nan_to_num(morvel_strain), np.nan_to_num(fault_strain))


# ----------------------------------------------------------------------------
# 统一入口
# ----------------------------------------------------------------------------

def build_source_fields(nlat: int, nlon: int, cache_dir: str,
                        morvel_strain: np.ndarray,
                        weights: Dict[str, float],
                        prior_end: Optional[datetime] = None,
                        tag: str = '') -> Dict[str, object]:
    """
    构建全部源场, 返回:
      {
        'mixture': 归一化空间分布 (nlat,nlon), 和为 1
        'channels': {名: 归一化通道}
        'strain_corrected': 修正应变率场 (1/s)
        'diagnostics': {...}
      }
    """
    s_recent, s_hist = build_catalog_channels(nlat, nlon, cache_dir,
                                              prior_end=prior_end, tag=tag)
    hazard = load_fault_hazard(nlat, nlon)
    s_fault = build_fault_channel(hazard, nlat, nlon)
    fault_eps = build_fault_strain(hazard)
    strain_fix = corrected_strain(morvel_strain, fault_eps)

    # 目录通道内部合成: 短窗定精细空间型, 长窗补长复发源
    w_s = weights.get('cat_short', 0.45)
    w_h = weights.get('cat_long', 0.30)
    w_f = weights.get('fault', 0.25)

    mixture = w_s * s_recent + w_h * s_hist + w_f * s_fault
    mixture = np.maximum(mixture, 0.0)
    mixture = mixture / max(mixture.sum(), 1e-12)

    diag = {
        'events_recent': float(s_recent.sum()),
        'events_historic': float(s_hist.sum()),
        'fault_cells': int((hazard > 0).sum()),
        'strain_morvel_max': float(np.nanmax(morvel_strain)),
        'strain_corrected_max': float(np.nanmax(strain_fix)),
        'weights': {'cat_short': w_s, 'cat_long': w_h, 'fault': w_f},
    }

    return {
        'mixture': mixture,
        'channels': {'recent': s_recent, 'historic': s_hist, 'fault': s_fault},
        'strain_corrected': strain_fix,
        'diagnostics': diag,
    }
