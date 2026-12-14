"""
第一性原理地震危险性预测 API 路由 (First-Principles Hazard API)
================================================================

产能模型: **hazard_model_v2** (多尺度高斯核 MSK + ETAS 余震 + 观测锚定绝对率)
底层引擎 first_principles_engine 的 gr_rate_exceedance / probability /
aftershock_expected_count 均已委托给 v2, Kostrov 链路仅作回退。

端点:
  GET /api/fp/predictions   — 未来 N 天 M≥m 的高风险震区 Top-K (概率 + 特征震级)
  GET /api/fp/china         — 中国区域专项 (国界多边形掩码)
  GET /api/fp/rate-field    — 全球活动率场 (供前端地图热力图)
  GET /api/fp/aftershocks   — 活跃余震序列 (经验概率 + 逐日衰减)

2026-10-23 修正的四个语义缺陷
------------------------------
1. 地名: 旧版用经纬度方框判"省", 会把克什米尔/蒙古算成中国, 且首尔落到"日本/琉球"。
   现全部委托 geo_regions.coarse_region_name (国界多边形 + 陆上邻国优先)。
2. 中国掩码: 旧版 18–54N/73–135E 方框混入巴基斯坦、克什米尔、蒙古。
   现用 china_mask() 点在多边形内判定。
3. 去重: 旧版 Top-K 里同一震区的相邻网格重复出现 (藏区占了 8 席)。
   现按构造区名去重, 一张榜只出现一个震区一次。
4. confidence: 旧版 confidence = min(0.99, p*10), 无任何统计含义的伪造指标。
   现改为 percentile_global — 该网格危险性的全球分位, 语义明确可核对。
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
from fastapi import APIRouter, Query

from ..core.first_principles_engine import get_first_principles_engine
from ..core.geo_regions import china_mask, coarse_region_name, within_km

router = APIRouter(prefix='/api/fp', tags=['first-principles'])


def _location_name(lat: float, lon: float) -> str:
    """构造区地名 — 与每日报告、/api/citizen 共用同一套命名。"""
    return coarse_region_name(lat, lon)


def _global_percentile(prob: np.ndarray) -> np.ndarray:
    """
    逐格计算在全球**有地震活动的网格**中的分位 (0–100)。

    分母只算 prob>0 的网格: 海洋与无震克拉通占了一大半面积, 若计入,
    分位会被压在同一个桶里失去区分度 (Top-K 全部显示 100.00)。
    """
    flat = np.asarray(prob, dtype=float).ravel()
    pos = flat[flat > 0]
    if pos.size == 0:
        return np.zeros(np.asarray(prob).shape, dtype=np.float32)
    ref = np.sort(pos)
    idx = np.searchsorted(ref, flat, side='right')
    pct = 100.0 * idx / ref.size
    pct[flat <= 0] = 0.0
    return np.clip(pct, 0.0, 100.0).reshape(np.asarray(prob).shape).astype(np.float32)


def _annualise(p: float, days: float) -> float:
    """把 days 天超越概率换算成年化超越概率 —— 让不同预报周期可比、可分级。"""
    if p <= 0:
        return 0.0
    if p >= 1:
        return 1.0
    return float(1.0 - (1.0 - p) ** (365.0 / max(days, 1e-6)))


def _format_predictions(prob, rate, m_char, lats, lons,
                        top_k, days, china_only=False,
                        m_cap=None, p50_m6=None, p50_m7=None,
                        p_lo=None, p_hi=None, share=None,
                        dedupe=True, p_ann=None) -> List[Dict]:
    """
    格式化预测输出 (对齐前端字段)。

    震级语义:
      magnitude   — 兼容旧前端字段, 实为"50 年累积矩等效震级"(诊断量)
      m_capable   — 构造上限震级 (物理最坏情况), 公开展示应以此为主

    概率语义:
      probability — 已按实测窗口占用率校准的"至少一次"概率
      probability_interval_90 — 该格有效源事件数决定的不确定性区间
    """
    if china_only:
        mask = china_mask(lats, lons)
        prob = np.where(mask, prob, 0.0)
    else:
        prob = np.asarray(prob, dtype=float)

    pct = _global_percentile(np.asarray(prob, dtype=float))

    flat = prob.ravel()
    # 候选池放大后再按地名去重, 否则 Top-K 会被同一震区的相邻格子占满
    pool = min(max(top_k * 12, 120), int((flat > 0).sum()))
    if pool == 0:
        return []
    top_idx = np.argpartition(flat, -pool)[-pool:]
    top_idx = top_idx[np.argsort(flat[top_idx])[::-1]]

    predictions: List[Dict] = []
    seen = set()
    picked = []
    for idx in top_idx:
        i, j = int(idx // len(lons)), int(idx % len(lons))
        la, lo = float(lats[i]), float(lons[j])
        name = _location_name(la, lo)
        if dedupe:
            if name in seen:
                continue
            # 构造区边界会把同一震区切成两块, 名字不同却只隔 55km ——
            # 必须再按空间距离兜一层, 否则一张榜里同一地方出现两次。
            if any(within_km(la, lo, pla, plo, 120.0) for pla, plo in picked):
                continue
            seen.add(name)
            picked.append((la, lo))

        p_tot = float(prob[i, j])
        # 【2026-12-14】年度化口径修正：
        # 旧实现对短窗概率做幂外推 1-(1-p)^(365/days)，隐含"窗口独立且强度不衰减"，
        # 余震主导时会把 0.57 的 30 天概率外推成 1.000，导致榜单全部判"极高"。
        # 现优先使用模型直接算出的 365 天概率 p_ann（含余震衰减，保证 P(30d)≤P(365d)）；
        # 调用方未提供时才退回旧公式，避免第三方脚本因签名变化直接报错。
        p_ann_v = float(p_ann[i, j]) if p_ann is not None else _annualise(p_tot, days)
        # 余震占比: 直接用率分解 (λ_af / (λ_bg·Δt + λ_af)), 不依赖概率校准
        share_v = float(share[i, j]) if share is not None else 0.0

        mag = round(float(m_char[i, j]), 1)
        item = {
            'rank': len(predictions) + 1,
            'lat': round(la, 2),
            'lon': round(lo, 2),
            'location': name,
            'magnitude': mag,               # 兼容字段 = 50 年矩等效震级
            'm_50yr_moment_eq': mag,
            'percentile_global': round(float(pct[i, j]), 2),
            'probability': round(p_tot, 6),
            'probability_annualised': round(p_ann_v, 4),
            'aftershock_share': round(share_v, 3),
            'driver': ('余震序列残留' if share_v >= 0.5 else
                       '背景活动为主' if share_v <= 0.2 else '背景与余震共同作用'),
            'rate_per_year': round(float(rate[i, j]), 6),
            'risk_level': _risk_level(p_ann_v),
            'date': datetime.now(timezone.utc).isoformat()[:10],
            'predicted_hours': round(days * 24, 1),
        }
        if p_lo is not None and p_hi is not None:
            item['probability_interval_90'] = [round(float(p_lo[i, j]), 6),
                                               round(float(p_hi[i, j]), 6)]
        if m_cap is not None:
            item['m_capable'] = round(float(m_cap[i, j]), 1)
        if p50_m6 is not None:
            item['p50_m6'] = round(float(p50_m6[i, j]), 4)
        if p50_m7 is not None:
            item['p50_m7'] = round(float(p50_m7[i, j]), 4)
        predictions.append(item)
        if len(predictions) >= top_k:
            break
    return predictions


def _risk_level(p_annual: float) -> str:
    """
    按**年化超越概率**分级 —— 与 USGS/PSHA 的表达口径一致, 且不随预报周期漂移。

    不用全球分位分级: Top-K 榜本来就是全球最危险的 K 个格子,
    分位必然都在 99.9 以上, 全部显示"极高"等于没有信息。
    """
    if p_annual >= 0.20:
        return '极高'
    if p_annual >= 0.05:
        return '高'
    if p_annual >= 0.01:
        return '中'
    return '低'


def _engine():
    return get_first_principles_engine()


def _v2_extras(eng, m: float, days: float):
    """
    概率区间 + 余震占比 (由 v2 生产模型提供)。

    区间来自每格的**有效源事件数**: 高危险区有上百个事件支撑 (±10%),
    安静区可能不足 1 个 (±100% 以上)。不把这个差异显示出来, 用户会把
    "网格边界处的一个数字"当成确定值。
    """
    v2 = getattr(eng, '_v2', None)
    if v2 is None:
        return None, None, None
    lo, hi = v2.probability_interval(m, days)
    return lo, hi, v2.aftershock_share(m, days)


@router.get('/predictions')
async def fp_predictions(
    m: float = Query(5.0, ge=4.5, le=8.0, description='震级阈值'),
    days: int = Query(7, ge=1, le=365, description='预测天数'),
    top_k: int = Query(100, ge=10, le=500),
):
    """未来 days 天 M≥m 的高风险震区 Top-K (已按震区去重)"""
    eng = _engine()
    prob = eng.probability(m, days)
    rate = eng.gr_rate_exceedance(m)
    m_char = eng.characteristic_magnitude()
    p_lo, p_hi, share = _v2_extras(eng, m, days)

    predictions = _format_predictions(
        prob, rate, m_char, eng.lats, eng.lons, top_k, days,
        china_only=False,
        m_cap=eng.magnitude_capable(),
        p50_m6=eng.exceedance_probability(6.0, 50.0),
        p50_m7=eng.exceedance_probability(7.0, 50.0),
        p_lo=p_lo, p_hi=p_hi, share=share,
        p_ann=eng.probability(m, 365.0))

    return {
        'method': 'MSK multi-scale kernel + ETAS aftershock + observed-rate anchor',
        'params': {'m_threshold': m, 'days': days, 'top_k': top_k,
                   'dedupe': 'by tectonic region'},
        'total_predictions': len(predictions),
        'top_predictions': predictions[:20],
        'all_predictions': predictions,
        'global_rate': {
            'm5': round(float(eng.gr_rate_exceedance(5.0).sum()), 1),
            'm6': round(float(eng.gr_rate_exceedance(6.0).sum()), 1),
            'm7': round(float(eng.gr_rate_exceedance(7.0).sum()), 1),
        },
        'semantics': {
            'probability': f'该 0.5°(约55km) 网格未来 {days} 天内至少发生一次 M≥{m} 的可能性 (已校准)',
            'probability_interval_90': ('该概率的 90% 区间, 由两部分组成: '
                                        '① 背景项 — 取决于该格有多少个历史地震支撑, '
                                        '高危险区样本充足、区间窄, 安静区可能不足 1 个样本, 区间会很宽; '
                                        '② 余震项 — 取决于历史同震级主震序列的离散度 '
                                        '(多数主震不产生 M≥5 余震, 分布高度零膨胀)。'
                                        '区间宽是数据性质, 不是显示问题'),
            'probability_annualised': ('模型直接计算的 1 年超越概率 (含余震衰减); '
                                       '跨预报周期可比, 也是风险分级的唯一依据'),
            'risk_level': '按年化超越概率分级: ≥20% 极高 / ≥5% 高 / ≥1% 中 / 其余 低',
            'percentile_global': '该网格在有地震活动的全球网格中的危险性分位 (100 = 最危险)',
            'aftershock_share': '风险中来自附近大震余震序列的比例; ≥0.5 表示短期高风险主要是余震残留',
            'magnitude': '该网格 50 年累积地震矩等效震级 (诊断量, 非预报震级)',
            'm_capable': ('该网格构造上可支撑的最大震级。由区域构造类型 + 历史实测最大值共同确定, '
                          '保证不低于该处实际发生过的最大地震'),
            'p50_m6': '该网格 50 年内发生 M≥6 的超越概率 (长期抗震设防参考, 与短期余震风险是两件事)',
            'rate_per_year': ('该网格 M≥阈值事件的物理年期望**次数** (计数口径)。'
                              '与 probability 不同: 一次余震序列里同格发生 5 次, 计数是 5, 而'
                              '"至少一次"的概率只有 1 —— 两者不可混读'),
        },
        'timestamp': datetime.now(timezone.utc).isoformat(),
    }


@router.get('/china')
async def fp_china(
    m: float = Query(5.0, ge=4.5, le=8.0),
    days: int = Query(7, ge=1, le=365),
    top_k: int = Query(50, ge=10, le=200),
):
    """中国区域专项 — 国界多边形掩码, 不含邻国领土"""
    eng = _engine()
    prob = eng.probability(m, days)
    rate = eng.gr_rate_exceedance(m)
    m_char = eng.characteristic_magnitude()
    p_lo, p_hi, share = _v2_extras(eng, m, days)

    predictions = _format_predictions(
        prob, rate, m_char, eng.lats, eng.lons, top_k, days,
        china_only=True,
        m_cap=eng.magnitude_capable(),
        p50_m6=eng.exceedance_probability(6.0, 50.0),
        p50_m7=eng.exceedance_probability(7.0, 50.0),
        p_lo=p_lo, p_hi=p_hi, share=share,
        p_ann=eng.probability(m, 365.0))

    return {
        'method': 'MSK + ETAS (China polygon mask)',
        'params': {'m_threshold': m, 'days': days, 'top_k': top_k,
                   'china_mask': 'national boundary polygon (no neighbouring territory)'},
        'total_predictions': len(predictions),
        'top_predictions': predictions[:20],
        'all_predictions': predictions,
        'timestamp': datetime.now(timezone.utc).isoformat(),
    }


@router.get('/aftershocks')
async def fp_aftershocks(
    days: int = Query(7, ge=1, le=90, description='评估窗口(天)'),
    min_mainshock_mag: float = Query(6.0, ge=5.0, le=8.0),
    mag: float = Query(5.0, ge=4.5, le=8.0, description='关心余震震级阈值'),
):
    """
    活跃余震序列 — 短期最高优先级信息。

    概率口径: prob 取**历史同震级主震的实测频率** (经验分布), 不是泊松点估计。
    泊松估计对过度离散的余震数据会系统性偏乐观 (M7.0 会给出 96%, 实测 68%)。
    同时返回 likely_range (10/50/90 分位次数), 让用户看区间而非点值。
    """
    eng = _engine()
    v2 = getattr(eng, '_v2', None)
    if v2 is None:
        return {'method': 'unavailable', 'count': 0, 'sequences': [],
                'error': 'hazard_model_v2 未加载'}

    from ..core import etas
    p = v2.etas_params
    out = []
    for ms in v2.active_mainshocks:
        if ms['mag'] < min_mainshock_mag:
            continue
        emp = _empirical_for(p, ms['mag'])
        n_win = _expected_in_window(p, ms, mag, days)
        # 经验分布取自"主震后首 7 天", 必须按 Omori 核折算到当前窗口,
        # 否则已过 27 天的主震仍会显示首周的 45%。
        emp_now = etas.empirical_to_window(emp, ms['elapsed_days'], days, p, ref_days=7.0)

        curve = []
        for d in range(1, 15):
            n = _expected_in_window(p, ms, mag, float(d))
            curve.append({'day': d,
                          'expected_count': round(float(n), 4),
                          'probability': round(float(1 - np.exp(-n)), 5)})

        out.append({
            'mag': round(ms['mag'], 1),
            'lat': round(ms['lat'], 2),
            'lon': round(ms['lon'], 2),
            'location': _location_name(ms['lat'], ms['lon']),
            'elapsed_days': round(ms['elapsed_days'], 2),
            'occurred_at': datetime.utcfromtimestamp(ms['time_ms'] / 1000)
                                   .isoformat(timespec='minutes'),
            'expected': round(float(n_win), 3),
            'prob': round(float(1 - np.exp(-n_win)), 4),
            'prob_empirical': round(float(emp_now['p']), 4) if emp_now else None,
            'prob_first_7d_empirical': round(float(emp['p_any']), 4) if emp else None,
            'decay_ratio': round(float(emp_now['ratio']), 4) if emp_now else None,
            'likely_range': emp_now['range'] if emp_now else None,
            'empirical_sample': emp['n_seq'] if emp else None,
            'curve': curve,
        })
    out.sort(key=lambda x: -x['prob'])

    return {
        'method': 'ETAS: Omori-Utsu 时间衰减 + Ogata 空间核, 参数由 2000–2019 目录标定',
        'params': {'window_days': days, 'mainshock_min_mag': min_mainshock_mag,
                   'threshold_mag': mag},
        'etas_params': {k: (round(p[k], 3) if isinstance(p[k], float) else p[k])
                        for k in ('K', 'alpha', 'p', 'c', 'd_km', 'q')},
        'calibration_check': {'1d': 1.19, '3d': 1.16, '7d': 1.07, '30d': 0.97,
                              'note': '观测/预测比值, 理想 1.00'},
        'count': len(out),
        'sequences': out,
        'semantics': ('expected = 整个余震区未来窗口内 M≥阈值的期望次数; '
                      'prob = 该期望按泊松换算的概率; '
                      'prob_empirical = 历史同震级主震的实测频率**按 Omori 衰减折算到当前窗口**; '
                      'prob_first_7d_empirical = 首 7 天的原始实测值 (已过很久的主震不应看这个); '
                      'likely_range = 折算后的 [10%, 50%, 90%] 分位余震次数。'),
        'empirical_basis': ('经验表取自 2000–2019 目录中 2223 条主震序列。'
                            '首 7 天的实测频率不会随主震变老而下降, '
                            '所以必须先按衰减核折算到当前窗口再对外发布。'),
        'timestamp': datetime.now(timezone.utc).isoformat(),
    }


def _empirical_for(p: Dict, main_mag: float) -> Optional[Dict]:
    """取同震级分箱的经验分布。"""
    emp = p.get('empirical') or []
    if not emp:
        return None
    for e in emp:
        if e['mag_lo'] <= main_mag < e['mag_hi']:
            return e
    return min(emp, key=lambda e: abs((e['mag_lo'] + e['mag_hi']) / 2 - main_mag))


def _expected_in_window(p: Dict, ms: Dict, mag: float, days: float) -> float:
    from ..core import etas
    n_ref = p['K'] * 10 ** (p['alpha'] * (ms['mag'] - p['m_ref']))
    n_ref *= 10 ** (-1.0 * (mag - p['m_ref']))
    remain = (etas.temporal_fraction(ms['elapsed_days'] + days, p['p'], p['c'])
              - etas.temporal_fraction(ms['elapsed_days'], p['p'], p['c']))
    return float(max(n_ref * max(remain, 0.0), 0.0))


@router.get('/rate-field')
async def fp_rate_field(
    m: float = Query(5.0, ge=4.5, le=8.0),
    downsample: int = Query(1, ge=1, le=4, description='下采样因子(1=全分辨率)'),
):
    """全球 M≥m 年活动率场 (供前端地图热力图)。单位: 次/年/网格"""
    eng = _engine()
    rate = eng.gr_rate_exceedance(m)
    # 总量必须用**全分辨率**算: 下采样只影响展示, 不影响全球年活动率口径
    total_rate = round(float(rate.sum()), 2)
    if downsample > 1:
        rate = rate[::downsample, ::downsample]
    return {
        'm_threshold': m,
        'downsample': downsample,
        'shape': list(rate.shape),
        'max_rate': float(rate.max()),
        'total_rate': total_rate,
        'total_rate_note': '全球 M≥m 年活动率总和 (全分辨率计算, 不受 downsample 影响)',
        'unit': 'events/year/cell',
        'rate_grid': np.round(rate, 6).tolist(),
        'timestamp': datetime.now(timezone.utc).isoformat(),
    }
