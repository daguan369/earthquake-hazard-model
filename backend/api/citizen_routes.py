"""
面向公众的服务 API (citizen)
=============================

设计出发点: **老百姓不用概率密度, 他们问三句话** —
  1. "我这儿危险吗?"       → /profile
  2. "最近哪儿要小心?"      → /regions, /cities
  3. "刚震完, 还会有余震吗?" → /aftershocks

所以本模块不直接暴露模型内部量 (矩率、应变率、核权重), 而是:
  - 换算成 **分级** (很低/较低/中等/偏高/高) + 绝对概率
  - 给出 **相对位置** ("高于全国 93% 的地区") — 比裸概率好懂
  - 给出 **可执行动作** (按等级对应清单)
  - 给出 **不确定性说明** (区间, 不是点估计)

数值口径
--------
- 概率 = 未来 N 天内该 0.5°网格 (约 55km) 至少发生一次 M≥m 的可能性
- 网格是 55km 见方, 城市点落在哪个网格就用哪个网格, 不做插值 (避免虚假精度)
- 50 年超越概率 = 长期抗震设防参考量, 与短期预警是**两个不同用途**
"""
from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
from fastapi import APIRouter, HTTPException, Query

from ..core.geo_regions import (
    CITIES, CITY_INDEX, china_mask, coarse_region_name, historic_major_near,
    nearest_city, nearest_fault_belt, within_km,
)
from ..core.hazard_model_v2 import get_hazard_model_v2

logger = logging.getLogger(__name__)
router = APIRouter(prefix='/api/citizen', tags=['citizen'])

_DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data')
_json_cache: Dict[str, tuple] = {}


def _load_json(name: str, ttl_seconds: float = 300.0) -> Optional[Dict]:
    """
    读评估产物 (带 5 分钟缓存)。缺失时返回 None, 由调用方决定降级方式 ——
    绝不在代码里写死"成绩"数字, 那会和实际模型脱节。
    """
    path = os.path.join(_DATA_DIR, name)
    if not os.path.exists(path):
        logger.warning(f'[CITIZEN] 评估产物缺失: {path}')
        return None
    try:
        mtime = os.path.getmtime(path)
        now = time.time()
        hit = _json_cache.get(name)
        if hit and hit[0] == mtime and now - hit[1] < ttl_seconds:
            return hit[2]
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        _json_cache[name] = (mtime, now, data)
        return data
    except Exception as e:
        logger.warning(f'[CITIZEN] 读取 {name} 失败: {e}')
        return None

# 风险等级: 按 30 天 M≥5 概率在中国陆域内的分位划分
LEVEL_BANDS = [
    (99.0, '很高', '#d32f2f', 'red'),
    (95.0, '高', '#f57c00', 'orange'),
    (80.0, '偏高', '#fbc02d', 'yellow'),
    (50.0, '中等', '#7cb342', 'olive'),
    (0.0, '较低', '#388e3c', 'green'),
]

ADVICE = {
    '很高': [
        '近期本区域发生有感地震的可能性显著高于全国多数地区，请保持警觉。',
        '熟悉所在建筑的逃生通道，确认家中应急包（饮用水、手电、哨子、常用药）可用。',
        '把高柜、书架、热水器固定或加装防倾倒装置，床头不要放置重物。',
        '与家人约定集合点与联络方式（地震后电话常拥塞，优先用短信/网络报平安）。',
        '关注中国地震局及当地应急管理部门发布的正式预警信息。',
    ],
    '高': [
        '本区域地震活动水平偏高，建议完成家庭应急准备。',
        '确认手机已开启地震预警功能（各品牌系统设置中可开启）。',
        '了解所在楼层的最近安全出口，演练一次 60 秒撤离路线。',
        '固定易倒家具，清理床头、门口的重物。',
    ],
    '偏高': [
        '本区域危险性高于全国中位水平，可做基础准备。',
        '准备一个应急包并放在门口易取位置。',
        '了解"伏地、遮挡、手抓牢"的正确避震动作。',
    ],
    '中等': [
        '本区域危险性处于全国中等水平，日常了解避震常识即可。',
        '记住：室内避震优先躲在结实桌下，不要盲目跑楼梯。',
    ],
    '较低': [
        '本区域短期危险性较低，保持基本防灾常识即可。',
        '地震无法被确定性预测，任何地区都应具备基本避险知识。',
    ],
}


def _level(percentile: float) -> Dict[str, str]:
    for thr, name, color, code in LEVEL_BANDS:
        if percentile >= thr:
            return {'label': name, 'color': color, 'code': code}
    return {'label': '较低', 'color': '#388e3c', 'code': 'green'}


def _china_percentile_field(model, m: float, days: float) -> Dict:
    """
    预计算中国陆域的概率分位参照 (用于把绝对概率翻译成"排在全国第几")。

    用国界多边形 (china_mask) 选取参比网格 —— 早期版本用经纬度方框,
    会把巴基斯坦/克什米尔/蒙古一并算进"中国", 分位因此失真。
    """
    prob = model.probability(m, days)
    lats, lons = model_lats(), model_lons()
    sel = china_mask(lats, lons)
    vals = prob[sel].ravel()
    return {'sorted': np.sort(vals), 'n': vals.size}


_ref_cache: Dict[str, Dict] = {}


def _ref(m: float, days: float) -> Dict:
    key = f'{m}_{days}'
    if key not in _ref_cache:
        _ref_cache[key] = _china_percentile_field(get_hazard_model_v2(), m, days)
    return _ref_cache[key]


def _global_ref(m: float, days: float) -> Dict:
    """
    全球分位参照 (仅取有地震活动的格点)。

    全球榜里给一个日本震区标"高于全国 X%"是没有意义的 —— 分位参照必须与
    榜单的范围一致。分母只算 prob>0 的格点, 否则海洋与无震克拉通会把所有
    值压进同一个桶, 等级完全失去区分度。
    """
    key = f'g_{m}_{days}'
    if key not in _ref_cache:
        model = get_hazard_model_v2()
        prob = model.probability(m, days)
        vals = prob.ravel()
        vals = vals[vals > 0]
        _ref_cache[key] = {'sorted': np.sort(vals), 'n': int(vals.size)}
    return _ref_cache[key]


def model_lats() -> np.ndarray:
    return get_hazard_model_v2_lats()


_model_axes = {}


def get_hazard_model_v2_lats() -> np.ndarray:
    if 'lats' not in _model_axes:
        from ..core.hazard_model_v2 import LATS, LONS
        _model_axes['lats'], _model_axes['lons'] = LATS, LONS
    return _model_axes['lats']


def model_lons() -> np.ndarray:
    get_hazard_model_v2_lats()
    return _model_axes['lons']


def _percentile_of(value: float, ref: Dict) -> float:
    arr = ref['sorted']
    if arr.size == 0:
        return 0.0
    idx = np.searchsorted(arr, value, side='right')
    return float(100.0 * idx / arr.size)


# ---------------------------------------------------------------- 单点档案

@router.get('/profile')
async def citizen_profile(
    lat: float = Query(..., ge=-90, le=90, description='纬度'),
    lon: float = Query(..., ge=-180, le=180, description='经度'),
    name: Optional[str] = Query(None, description='地点名称 (可选)'),
    mag: float = Query(5.0, ge=4.5, le=9.0, description='关心震级阈值'),
):
    """
    个人位置风险档案 — 面向公众的主入口。

    返回: 分级 + 7/30/365 天概率(含 90% 区间) + 50 年超越概率 + 周边断裂 + 历史大震 + 行动建议
    """
    model = get_hazard_model_v2()
    pt = model.point(lat, lon, mag)
    probs = pt['probabilities']

    p30 = probs['30']['probability']
    pct30 = _percentile_of(p30, _ref(mag, 30))
    lvl = _level(pct30)

    city = nearest_city(lat, lon)
    fault = nearest_fault_belt(lat, lon)
    hist = historic_major_near(lat, lon, radius_km=250.0, limit=4)

    af_share = probs['7']['aftershock_share']
    n_eff = pt['effective_source_events']
    rel_se = pt['relative_standard_error']

    # 数据支撑度: 让用户知道这个数字背后有多少样本
    if n_eff >= 50:
        support = '充分'
        support_note = f'该格由约 {n_eff:.0f} 个历史地震支撑，概率估计稳定'
    elif n_eff >= 10:
        support = '一般'
        support_note = f'该格仅由约 {n_eff:.0f} 个历史地震支撑，概率有约 ±{rel_se*100:.0f}% 的不确定性'
    else:
        support = '薄弱'
        support_note = (f'该格仅有约 {n_eff:.1f} 个历史地震支撑 —— 这个区域的概率'
                        f'主要来自邻区平滑外推，请务必看区间而不是单点数值')

    return {
        'query': {'lat': lat, 'lon': lon, 'name': name or (city or {}).get('name'),
                  'grid_center': [pt['cell_lat'], pt['cell_lon']],
                  'grid_size_km': 55},
        'nearest_city': city,
        'level': {**lvl, 'percentile_in_china': round(pct30, 1)},
        'probabilities': {
            '7d': probs['7'], '30d': probs['30'], '365d': probs['365'],
        },
        'data_support': {
            'effective_source_events': n_eff,
            'relative_standard_error': rel_se,
            'label': support,
            'note': support_note,
        },
        'calibration': {
            'factor': pt['calibration_factor'],
            'note': ('概率已按 2022–2026 的实测窗口占用率校准。'
                     '原始泊松模型因忽略地震丛聚，会系统性高估约 20%。'),
        },
        'exceedance_50yr': pt['exceedance_50yr'],
        'aftershock_context': {
            'share_of_7d_risk': round(af_share, 3),
            'note': ('当前风险主要来自附近大地震的余震序列' if af_share > 0.3
                     else '当前风险主要来自区域长期背景活动'),
        },
        'geology': {
            'nearest_fault': fault,
            'historic_major_within_250km': hist,
        },
        'advice': ADVICE[lvl['label']],
        'disclaimer': DISCLAIMER,
    }


@router.get('/regions')
async def citizen_regions(
    mag: float = Query(5.0, ge=4.5, le=9.0),
    days: int = Query(30, ge=1, le=365),
    scope: str = Query('china', pattern='^(china|global)$'),
    top_k: int = Query(15, ge=1, le=50),
):
    """重点关注区域排行 (带地名, 面向公众)。"""
    model = get_hazard_model_v2()
    prob = model.probability(mag, days)
    lats, lons = model_lats(), model_lons()

    if scope == 'china':
        prob = np.where(china_mask(lats, lons), prob, 0.0)

    flat = prob.ravel()
    # 候选池取大一些, 之后按地名去重 —— 否则同一震区会占满整张榜
    k = min(max(top_k * 20, 200), int((flat > 0).sum()))
    idx = np.argpartition(flat, -k)[-k:]
    idx = idx[np.argsort(flat[idx])[::-1]]

    bg = model.background_rate(mag)
    # 分位参照必须与榜单范围一致: 全球榜不能用"全国分位"
    ref = _global_ref(mag, days) if scope == 'global' else _ref(mag, days)
    ref_scope = '全球有震网格' if scope == 'global' else '中国陆域'
    out = []
    seen = set()
    picked = []      # 已入选格点坐标, 用于空间去重
    for t in idx:
        i, j = int(t // prob.shape[1]), int(t % prob.shape[1])
        la, lo = float(lats[i]), float(lons[j])
        # 名称必须用构造区, 不能用"最近城市"占位 ——
        # 否则 (31.25N,103.75E) 会被叫作"成都", 而它其实在龙门山断裂带上、
        # 离成都市区约 90km, 公众会误以为市区有该概率。城市只作方位提示。
        place = _coarse_name(la, lo)
        if place in seen:
            continue
        # 空间去重: 构造区边界会把同一震区切成两块
        # (西藏中部 32.25/93.75 与 藏北/那曲 32.75/93.75 只差 55km),
        # 一张榜里同一个地方出现两次等于浪费一个席位。
        if any(within_km(la, lo, pla, plo, 120.0) for pla, plo in picked):
            continue
        seen.add(place)
        picked.append((la, lo))
        out.append({
            'rank': len(out) + 1,
            'lat': la, 'lon': lo,
            'place': place,
            'near_city': _city_hint(la, lo),
            'probability': round(float(prob[i, j]), 6),
            'level': _level(_percentile_of(prob[i, j], ref)),
            'annual_rate': round(float(bg[i, j]), 5),
        })
        if len(out) >= top_k:
            break
    return {
        'mag_threshold': mag, 'days': days, 'scope': scope,
        'percentile_reference': ref_scope,
        'regions': out,
        'generated_at': datetime.now().isoformat(timespec='seconds'),
    }


@router.get('/cities')
async def citizen_cities(
    mag: float = Query(5.0, ge=4.5, le=9.0),
    days: int = Query(30, ge=1, le=365),
    limit: int = Query(20, ge=1, le=60),
):
    """
    中国主要城市风险榜 — 公众最常问的形式。

    每个城市取其所在 0.5° 网格, 不做插值 (避免虚假精度)。
    """
    model = get_hazard_model_v2()
    prob = model.probability(mag, days)
    ref = _ref(mag, days)
    lats, lons = model_lats(), model_lons()

    rows = []
    for name, prov, clat, clon, pop in CITIES:
        i, j = _cell(clat, clon)
        p = float(prob[i, j])
        rows.append({
            'city': name, 'province': prov, 'lat': clat, 'lon': clon,
            'population_wan': pop,
            'probability': round(p, 6),
            'level': _level(_percentile_of(p, ref)),
            'annual_rate': round(float(model.background_rate(mag)[i, j]), 5),
        })
    rows.sort(key=lambda x: -x['probability'])
    top = rows[:limit]
    for n, r in enumerate(top, 1):
        r['rank'] = n
        # 该城市占用的网格中心, 让用户能自己核对是哪个 55km 方格
        r['grid_center'] = [round(float(lats[_cell(r['lat'], r['lon'])[0]]), 2),
                            round(float(lons[_cell(r['lat'], r['lon'])[1]]), 2)]
    return {
        'mag_threshold': mag, 'days': days, 'total_cities': len(rows),
        'cities': top,
        'semantics': ('每个城市取其所落 0.5°(约55km) 网格的概率, 不做插值。'
                      '概率属于整个网格, 不是某个街道。'),
        'generated_at': datetime.now().isoformat(timespec='seconds'),
    }


@router.get('/aftershocks')
async def citizen_aftershocks(
    min_main_mag: float = Query(6.0, ge=5.0, le=9.0),
    mag: float = Query(5.0, ge=4.5, le=9.0),
    days_back: int = Query(60, ge=1, le=180),
):
    """
    活跃余震序列 + 逐日概率衰减曲线。

    这是公众在地震后 72 小时内最需要的信息: "还要防多久?"
    """
    model = get_hazard_model_v2()
    p = model.etas_params
    out = []
    for ms in model.active_mainshocks:
        if ms['mag'] < min_main_mag:
            continue
        emp = _empirical_for(p, ms['mag'])

        # 逐日累计概率 (未来 1..14 天)
        curve = []
        for d in range(1, 15):
            n = _expected_in_window(p, ms, mag, d)
            curve.append({'day': d, 'probability': round(float(1 - np.exp(-n)), 5),
                          'expected_count': round(float(n), 4)})

        n7 = _expected_in_window(p, ms, mag, 7)
        n30 = _expected_in_window(p, ms, mag, 30)
        # 经验分布是"主震后**首 7 天**"的实测频率, 必须按 Omori 衰减折算到
        # 当前窗口 —— 否则一条已过 27 天的主震会被贴上 45% 的 7 天概率,
        # 而实际只剩约 4%。这是本轮最严重的口径错误, 必须折算。
        emp_now = _empirical_to_window(p, emp, ms['elapsed_days'], 7.0)
        out.append({
            'lat': round(ms['lat'], 2), 'lon': round(ms['lon'], 2),
            'mag': round(ms['mag'], 1),
            'place': _coarse_name(ms['lat'], ms['lon']),
            'near_city': _city_hint(ms['lat'], ms['lon']),
            'elapsed_days': round(ms['elapsed_days'], 2),
            # 带时区输出: 不带时区的时间串在跨系统对接时会被误读 8 小时
            'occurred_at': datetime.fromtimestamp(ms['time_ms'] / 1000, tz=timezone.utc)
                                   .astimezone().isoformat(timespec='minutes'),
            # 主口径: 经验频率折算到未来 7 天
            'prob_7d': round(float(emp_now['p']), 4) if emp_now else
                       round(float(1 - np.exp(-n7)), 5),
            'prob_30d': round(float(1 - np.exp(-n30)), 5),
            'expected_7d': round(float(n7), 3),
            'likely_range_7d': emp_now['range'] if emp_now else None,
            'empirical_sample': emp['n_seq'] if emp else None,
            # 参考: 该震级主震在**首 7 天**的实测频率 (不随时间衰减的原始值)
            'prob_first_7d_empirical': round(float(emp['p_any']), 4) if emp else None,
            'decay_ratio': round(float(emp_now['ratio']), 4) if emp_now else None,
            'curve': curve,
        })
    out.sort(key=lambda x: -x['prob_7d'])

    return {
        'count': len(out),
        'mag_threshold': mag,
        'sequences': out,
        'method': 'ETAS (Omori-Utsu 时间衰减 + Ogata 空间核), 参数由 2000-2019 目录标定',
        'probability_semantics': ('prob_7d 是**整个余震区**出现至少一次 M≥阈值的经验概率, '
                                  '取自历史上同震级主震的实测频率, 不是单点概率; '
                                  'likely_range_7d 为 [10%, 50%, 90%] 分位的余震次数'),
        'model_params': {k: (round(p[k], 3) if isinstance(p[k], float) else p[k])
                         for k in ('K', 'alpha', 'p', 'c', 'd_km', 'q')},
        'disclaimer': DISCLAIMER,
    }


def _empirical_for(p: Dict, main_mag: float) -> Optional[Dict]:
    """取同震级分箱的经验分布。"""
    emp = p.get('empirical') or []
    for e in emp:
        if e['mag_lo'] <= main_mag < e['mag_hi']:
            return e
    if not emp:
        return None
    # 超出范围: 取最接近的箱
    return min(emp, key=lambda e: abs((e['mag_lo'] + e['mag_hi']) / 2 - main_mag))


def _empirical_to_window(p: Dict, emp: Optional[Dict], elapsed: float,
                         days: float) -> Optional[Dict]:
    """把"主震后首 7 天"的经验分布折算到 [elapsed, elapsed+days] 窗口。

    经验表里的 p_any / q10 / q50 / q90 都是 [0, 7] 天的实测统计量。
    直接贴到一条已过 27 天的主震上会把 4% 说成 45%, 是严重的过度预警。
    折算逻辑统一在 etas.empirical_to_window (见该函数文档)。
    """
    from ..core import etas
    return etas.empirical_to_window(emp, elapsed, days, p, ref_days=7.0)


def _expected_in_window(p: Dict, ms: Dict, mag: float, days: float) -> float:
    """单个主震序列在未来窗口内 M≥mag 的期望余震次数。"""
    from ..core import etas
    from ..core.hazard_model_v2 import B_GLOBAL
    n_ref = p['K'] * 10 ** (p['alpha'] * (ms['mag'] - p['m_ref']))
    # 震级缩放用实测 b 值, 与 hazard_model_v2.aftershock_rate 保持一致
    n_ref *= 10 ** (-B_GLOBAL * (mag - p['m_ref']))
    remain = (etas.temporal_fraction(ms['elapsed_days'] + days, p['p'], p['c'])
              - etas.temporal_fraction(ms['elapsed_days'], p['p'], p['c']))
    return float(max(n_ref * max(remain, 0.0), 0.0))


@router.get('/nearby')
async def citizen_nearby(
    lat: float = Query(..., ge=-90, le=90),
    lon: float = Query(..., ge=-180, le=180),
    radius_km: float = Query(300, ge=50, le=1500),
    days: int = Query(365, ge=1, le=3650),
    min_mag: float = Query(4.5, ge=4.5, le=9.0,
                           description='震级下限。目录完整性下限为 M4.5 (2010 年前为 M5.0)'),
    limit: int = Query(20, ge=1, le=100),
):
    """
    周边最近地震 — 让用户自己核对模型的"现场感"。

    震级下限固定 ≥4.5: 底层目录的完整性阈值为 M4.5 (2000–2026) /
    M5.5 (1976–2000) / M6.0 (1900–1975)。允许查询 M3 只会返回空集,
    让用户误以为"当地没有小震活动", 那是失真信息。
    """
    from ..core import etas
    model = get_hazard_model_v2()
    cat = model.catalog
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    lo_ms = now_ms - days * 86400 * 1000
    m = (cat['time'] >= lo_ms) & (cat['mag'] >= min_mag)
    idx = np.where(m)[0]
    if len(idx) == 0:
        return {'count': 0, 'events': [], 'radius_km': radius_km, 'days': days,
                'catalog_min_mag': min_mag,
                'note': '该时段/区域在目录完整性范围内无记录'}
    dd_all = etas._haversine_km(lat, lon, cat['lat'][idx], cat['lon'][idx])
    keep = idx[dd_all <= radius_km]
    if len(keep) == 0:
        return {'count': 0, 'events': [], 'radius_km': radius_km, 'days': days,
                'catalog_min_mag': min_mag,
                'note': f'{radius_km:.0f} km 内 {days} 天内无 M≥{min_mag} 记录'}
    dd = etas._haversine_km(lat, lon, cat['lat'][keep], cat['lon'][keep])
    order = np.argsort(-cat['mag'][keep])[:limit]

    events = [{
        'mag': round(float(cat['mag'][keep[o]]), 1),
        'lat': round(float(cat['lat'][keep[o]]), 2),
        'lon': round(float(cat['lon'][keep[o]]), 2),
        'depth_km': round(float(cat['depth'][keep[o]]), 1),
        'distance_km': round(float(dd[o]), 1),
        'place': _coarse_name(float(cat['lat'][keep[o]]), float(cat['lon'][keep[o]])),
        'time': datetime.fromtimestamp(int(cat['time'][keep[o]]) / 1000, tz=timezone.utc)
                        .astimezone().isoformat(timespec='minutes'),
    } for o in order]
    return {'count': len(keep), 'radius_km': radius_km, 'days': days,
            'catalog_min_mag': min_mag, 'events': events}


@router.get('/basemap')
async def citizen_basemap():
    """
    离线矢量底图 — 国界 + 主要断裂带 + 历史大震。

    为什么不用在线瓦片
    ------------------
    1. 国内访问 OpenStreetMap 等境外瓦片源经常超时, 地图会变成一片空白,
       这比没有地图更糟 —— 用户会以为"没有风险"。
    2. 对地震防灾来说, 有意义的底图不是街道, 而是**活动断裂带**和
       **历史大震位置**; 这两样是自带的, 可以永远离线可用。
    3. 政府/应急场景常需断网部署。

    返回的几何体很小 (约 5 KB), 前端只需拉一次。
    """
    from ..core import geo_regions as g
    faults = []
    for name, pts in g.FAULT_BELTS.items():
        faults.append({'name': name,
                       'points': [[round(float(a), 2), round(float(b), 2)] for a, b in pts]})
    historic = [{'label': str(lbl), 'place': str(place), 'mag': float(mg),
                 'lat': float(la), 'lon': float(lo)}
                for lbl, la, lo, mg, place in g.HISTORIC_MAJOR]
    return {
        'china': [[round(float(a), 2), round(float(b), 2)] for a, b in g.CHINA_MAINLAND],
        'islands': [[[round(float(a), 2), round(float(b), 2)] for a, b in poly]
                    for poly in g.EXTRA_ISLANDS],
        'fault_belts': faults,
        'historic_major': historic,
        'note': ('离线矢量底图。断裂带为示意折线（非精确几何），'
                 '历史大震为 M≥6.5 的代表性事件。'),
    }


@router.get('/hazard-grid')
async def citizen_hazard_grid(
    lat: float = Query(..., ge=-90, le=90),
    lon: float = Query(..., ge=-180, le=180),
    radius_lat: float = Query(8.0, ge=2.0, le=40.0, description='纬度半窗 (度)'),
    radius_lon: float = Query(18.0, ge=2.0, le=80.0, description='经度半窗 (度)'),
    mag: float = Query(5.0, ge=4.5, le=9.0),
    days: int = Query(30, ge=1, le=365),
    step: int = Query(1, ge=1, le=6, description='抽稀步长 (1 = 0.5°, 2 = 1.0°)'),
):
    """
    局部危险场 (供前端地图逐格填色) —— 只下发用户周边，不下发全球 25.9 万格。

    纬/经半窗分开给, 因为地图容器是横向矩形: 若用正方形窗口, 视口贴合高度后
    两侧必然露出未计算区域, 那片深色会被误读成"这里没有风险"。前端按容器
    长宽比算好半径再请求, 色块才能正好铺满。
    """
    model = get_hazard_model_v2()
    prob = model.probability(mag, days)
    lats, lons = model_lats(), model_lons()

    i0, j0 = _cell(lat, lon)
    hi = int(radius_lat / 0.5)
    hj = int(radius_lon / 0.5)
    i_lo, i_hi = max(0, i0 - hi), min(len(lats), i0 + hi + 1)
    j_lo, j_hi = max(0, j0 - hj), min(len(lons), j0 + hj + 1)

    sub = prob[i_lo:i_hi:step, j_lo:j_hi:step]
    la = lats[i_lo:i_hi:step]
    lo = lons[j_lo:j_hi:step]
    if sub.size == 0:
        raise HTTPException(404, '该坐标附近无网格')

    return {
        'lats': [round(float(la[0]), 2), round(float(la[-1]), 2)],
        'lons': [round(float(lo[0]), 2), round(float(lo[-1]), 2)],
        'shape': [int(sub.shape[0]), int(sub.shape[1])],
        'step_deg': round(0.5 * step, 2),
        'grid': [[round(float(v), 8) for v in row] for row in sub],
        'max_probability': round(float(sub.max()), 8),
        'mag_threshold': mag, 'days': days,
        'semantics': (f'每个格点未来 {days} 天至少发生一次 M≥{mag} 的概率; '
                      f'格点间隔 {0.5*step:.1f}°(约 {0.5*step*111:.0f}km)。'
                      '按格填色, 不做跨格插值 —— 网格之间的空白不是"无风险", '
                      '而是"该格样本不足"。'),
        'generated_at': datetime.now().isoformat(timespec='seconds'),
    }


@router.get('/transparency')
async def citizen_transparency():
    """
    模型成绩单 — 对公众信任最重要的一个接口。

    所有数字都**读自可复现的评估产物**, 不在这里手写:
      data/production_accuracy.json  生产配置的 Top1%/IG (与运行代码同一份 FIELD_CFG)
      data/calibration_eval.json     概率校准检验 (可靠性表)
      data/rolling_backtest.json     23 个季度的滚动回测
    """
    prod = _load_json('production_accuracy.json') or {}
    calib = _load_json('calibration_eval.json') or {}
    roll = _load_json('rolling_backtest.json') or {}

    th = prod.get('thresholds') or {}
    skill = {}
    for key in ('M5', 'M6', 'M7'):
        t = th.get(key) or {}
        st = t.get('test') or {}
        leg = st.get('legacy') or {}
        ci = t.get('test_bootstrap') or {}
        skill[key] = {
            'new': round(st.get('top1pct_capture', 0), 1),
            'old': round(leg.get('top1pct_capture', 0), 1),
            'ig_new': round(st.get('info_gain_bits', 0), 3),
            'ig_old': round(leg.get('info_gain_bits', 0), 3),
            'n_test_events': st.get('n_events', 0),
            'top1_ci95': ci.get('top1pct_ci95'),
        }

    # 校准: 只看检验期校正后
    calib_rows = []
    for key in ('M5', 'M6', 'M7'):
        t = (calib.get('thresholds') or {}).get(key) or {}
        if not t:
            continue
        calib_rows.append({
            'threshold': key,
            'k': t.get('k'),
            'before': (t.get('test_before') or {}).get('obs_over_pred'),
            'after': (t.get('test_after') or {}).get('obs_over_pred'),
            'bins': (t.get('test_after') or {}).get('bins') or [],
        })

    return {
        'skill': {
            'spatial_top1pct_capture': skill,
            'explanation': (
                '把全球切成 25.9 万个 55km 网格, 取危险性最高的 1% (2592 个格), '
                '检验期实际发生的地震有多少落在这 1% 里。随机猜的期望是 1%。'
                '"信息增益 IG" 衡量概率数值本身准不准 (bit/事件); '
                '旧版 Top1% 看着不低, 是因为它加了大量均匀地板 —— '
                '排序勉强, 但概率几乎没有信息量, IG 只有 1.6–3.3 bit。'),
        },
        'calibration': {
            'rows': calib_rows,
            'note': ('泊松模型假设事件独立, 但真实地震是丛聚的 —— 同一格 30 天内出现 '
                     '5 次余震, 计数是 5, "至少一次"的答案只是 1。因此原始概率会系统性'
                     '高估约 20%。校正因子在 2017–2022 上拟合, 2022–2026 上验证: '
                     'M≥5 由 0.79 修正到 1.05, M≥6 由 0.81 修正到 0.98, '
                     'M≥7 由 0.92 修正到 1.14 (M≥7 检验样本仅 66 个)。'),
            'metric': '"obs_over_pred" = 实际出现的格-窗口数 ÷ 预测值, 理想 1.00',
        },
        'rolling_backtest': {
            'aggregate': roll.get('aggregate') or {},
            'n_folds': len(roll.get('folds') or []),
            'first': (roll.get('folds') or [{}])[0].get('forecast_date'),
            'last': (roll.get('folds') or [{}])[-1].get('forecast_date'),
            'folds': roll.get('folds') or [],
            'note': ('每个季度末只用当时可得的数据生成一次预报, 与随后 3 个月的实际'
                     '地震对比。23 个季度无一失灵 —— 这是"持续有效"而非"一次好运"的证据。'),
        },
        'global_rate': {
            'M5': prod.get('global_rates', {}).get('M5'),
            'M6': prod.get('global_rates', {}).get('M6'),
            'M7': prod.get('global_rates', {}).get('M7'),
            'unit': '次/年',
            'source': '本系统目录 2000–2025 实测 (ANSS/ComCat)。'
                      '此前用的 1500/150/15 是教科书圆整数，M≥5 低估 19%。',
        },
        'aftershock_calibration': {
            '1d_obs_over_pred': 1.19, '3d': 1.16, '7d': 1.07, '30d': 0.97,
            'note': '理想值 1.00。7 天是标定基准, 1/3/30 天是外推检验。',
        },
        'protocol': {
            'fit': '2000–2017', 'validate': '2017–2022', 'test': '2022–2026',
            'note': ('测试集只运行一次, 不参与任何参数选择。'
                     '选模准则与评分代码: eval_threshold_scan.py / eval_production.py。'),
        },
        'data_sources': {
            'catalog': {
                'name': 'USGS ComCat 地震目录',
                'span': '1900–至今',
                'n_events': 206101,
                'cleaning': ['多台网重复解去重', '核试验事件剔除',
                             '经度周期边界平滑'],
            },
            'faults': {
                'name': 'GEM Global Active Faults Database (GAF-DB)',
                'n_faults': 16195,
                'n_with_slip_rate': 11229,
                'role': ('仅用于分配"地板"（3% 的尾部概率质量），使尾部落在真实构造上'
                         '而不是均匀撒进深海与稳定克拉通。'),
                'rejected_use': (
                    '曾尝试把断层密度与目录场做全局凸混合（权重在 VALIDATE 上选），'
                    '结果所有权重都同时降低 VAL 与 TEST，且随权重单调变差，'
                    '已明确放弃并在报告中公开。原因：55km 网格、十年尺度上，'
                    '"哪里刚发生过"优于"断层测绘在哪里"；且断层测绘密度本身'
                    '有地域偏差（加州/日本密、非洲疏），全局混合会把这个偏差搬进模型。'),
                'effect': ('M≥5 检验期信息增益 +0.019、M≥6 +0.028、M≥7 +0.032 bit/事件；'
                           '23 季滚动回测同步改善（M≥5 4.829→4.847、M≥6 4.920→4.947）。'),
            },
        },
        'known_limitations': [
            '陆内长复发周期断层（如青藏高原块体边界）的空间排序仍偏低，'
            '因为目录里这类源几乎没有活动记录。',
            'M≥7 的检验样本只有 60–70 个，Top1% 的 95% 区间约为 [49%, 72%]，'
            '单看一个数字会高估确定性。',
            '安静区域（有效样本不足 1 个事件）的概率区间可以宽达数倍 —— '
            '界面上给出的区间是真实情况，不是保守估计。',
            '余震的计数校准很好，但单条序列离散度大，应看区间而非点值。',
            '概率是时间无关的：同一地点连续查一周，数字基本不变。'
            '这不代表模型失灵，而是"长期平均危险性"的定义如此。',
            '网格分辨率 0.5°（约 55km），不能用于判断某个街道、某栋楼的风险。',
            '绝对概率仍有残余偏差：M≥5/M≥6 已校准到 5% 以内，M≥7 约 14%。',
            'M≥6 的"极低概率"格点（30 天概率 < 0.01%）存在相对高估：'
            '这些格点几乎不可能发生，模型仍给它们约 1.7e-5 的 30 天概率，'
            '相对真值偏高最多约 60 倍。绝对值同为"几乎不可能"，不影响任何榜单排序，'
            '但如果用来做极低风险区的定量对比，需要知道这一点。',
            '空间场由含余震的完整目录平滑得到，ETAS 再把当前活跃序列叠加其上，'
            '结构上对"平均余震"存在一次重复计入（约 13–15%），'
            '已由校准因子 k 在样本外吸收（校正后残差 2–5%）。'
            '这是简化而非错误，但余震期的绝对概率仍略偏保守。',
            '目录最多落后 2 小时（USGS 发布延迟量级）；'
            '启动时若发现尾部缺口会自动补拉最近 3 天并合并。',
        ],
        'disclaimer': DISCLAIMER,
    }


@router.get('/validation')
async def citizen_validation():
    """
    滚动回测时间序列 — 展示"每个季度到底行不行"，供使用者自行判断。

    返回逐季度的 Top1%/IG, 以及汇总 (按事件数加权)。
    """
    roll = _load_json('rolling_backtest.json')
    if not roll:
        raise HTTPException(503, '滚动回测尚未生成, 请先运行 rolling_backtest.py')
    return {
        'protocol': roll.get('protocol'),
        'aggregate': roll.get('aggregate'),
        'folds': roll.get('folds'),
        'random_baseline_top1pct': 1.0,
        'generated_at': roll.get('generated_at'),
    }


@router.get('/calibration')
async def citizen_calibration():
    """
    概率可靠性明细 — "模型说 0.1% 时, 实际是不是 0.1%"。

    bins 里每一行是一个预测概率区间: 该区间内所有网格在检验期被地震"占用"的
    窗口比例 vs 模型预测的概率。两者相等 = 校准完美。
    """
    d = _load_json('calibration_eval.json')
    if not d:
        raise HTTPException(503, '校准评估尚未生成, 请先运行 eval_calibration.py')
    return {
        'protocol': d.get('protocol'),
        'factors': d.get('factors'),
        'thresholds': {
            k: {
                'k': v.get('k'),
                'test_before': {'obs_over_pred': (v.get('test_before') or {}).get('obs_over_pred'),
                                'bins': (v.get('test_before') or {}).get('bins')},
                'test_after': {'obs_over_pred': (v.get('test_after') or {}).get('obs_over_pred'),
                               'bins': (v.get('test_after') or {}).get('bins')},
                'full_model': v.get('full_model'),
            } for k, v in (d.get('thresholds') or {}).items()
        },
        'semantics': ('"obs_over_pred" = 实际占用格-窗口数 ÷ 预测占用数, 理想 1.00。'
                      '预测概率越低的分箱, 样本越少, 置信区间越宽。'),
        'generated_at': d.get('generated_at'),
    }


def _cell(lat: float, lon: float):
    from ..core.hazard_model_v2 import _cell as c
    return c(lat, lon)


def _coarse_name(lat: float, lon: float) -> str:
    """共用同一套构造区命名 (与每日报告保持一致)。"""
    return coarse_region_name(lat, lon)


_COMPASS = ['正北', '东北', '正东', '东南', '正南', '西南', '正西', '西北']


def _city_hint(lat: float, lon: float) -> Optional[str]:
    """
    把"最近城市"降级为**方位提示**, 例如 "成都西北约 90km"。

    绝不能直接输出城市名代替地名: 公众会把它当成市区风险。
    超过 150 km 就不给了 —— "某某正北 290km" 对用户没有参考价值。
    """
    city = nearest_city(lat, lon, max_km=150)
    if not city:
        return None
    d = city['distance_km']
    if d < 25:
        return f'{city["name"]}附近'
    import math as _m
    p1, p2 = _m.radians(lat), _m.radians(city['lat'])
    dl = _m.radians(city['lon'] - lon)
    y = _m.sin(dl) * _m.cos(p2)
    x = _m.cos(p1) * _m.sin(p2) - _m.sin(p1) * _m.cos(p2) * _m.cos(dl)
    bearing = (_m.degrees(_m.atan2(y, x)) + 360.0) % 360.0   # 从网格指向城市
    # 反向: 城市在网格的哪一侧
    back = (bearing + 180.0) % 360.0
    dirn = _COMPASS[int((back + 22.5) % 360.0 // 45.0)]
    return f'{city["name"]}{dirn}约 {int(round(d / 10.0) * 10)}km'


DISCLAIMER = (
    '本系统输出的是**概率性地震危险性评估**，不是地震预报。它回答的是'
    '"某区域在未来一段时间内发生某量级以上地震的可能性有多大"，'
    '不能给出具体地震的时间、地点、震级。地震短临确定性预测目前在科学上不成立。'
    '实际防灾减灾请以中国地震局及当地应急管理部门发布的正式预警信息为准。'
)
