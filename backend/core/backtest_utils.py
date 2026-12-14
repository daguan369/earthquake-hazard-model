"""
Walk-Forward 时间窗口回测工具 — 跨越式验证
v5.2: SMT v2.0 多级评估框架 — 三级分层 + 震级加权 + 时间衰减 + 基线对比

核心原则：
  预测发布于 T 时刻 → 只能匹配 T 之后 (T+ΔT) 的事件
  构建应力场用 [T-W, T) 的事件 → 绝对不能用于匹配

SMT分级体系：
  SMT-A (精确命中): 位置≤100km AND 震级误差≤0.5
  SMT-B (标准命中): 位置≤200km AND 震级误差≤1.0  (SMT-B)
  SMT-C (趋势命中): 位置≤300km AND 震级误差≤1.5

综合指标：
  - 三级 Precision / Recall / F1
  - 震级加权分 (Magnitude-Weighted SMT)
  - 时间衰减加权分 (Time-Decay SMT)
  - R-Score = SMT-HR - FAR
  - 随机基线对比 + Molchan Gain

中国区域边界: 纬度 18°N ~ 54°N, 经度 73°E ~ 135°E
"""
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Set

# 中国区域边界
CHINA_BOUNDS = {
    'min_lat': 18.0, 'max_lat': 54.0,
    'min_lon': 73.0, 'max_lon': 135.0,
}

# SMT v2.0 三级阈值定义
SMT_TIERS = {
    'A': {'dist_km': 100.0, 'mag_diff': 0.5, 'label': 'SMT-A 精确命中', 'level': 1},
    'B': {'dist_km': 200.0, 'mag_diff': 1.0, 'label': 'SMT-B 标准命中', 'level': 2},
    'C': {'dist_km': 300.0, 'mag_diff': 1.5, 'label': 'SMT-C 趋势命中', 'level': 3},
}

# 震级加权系数
MAG_WEIGHTS = [
    (7.0, 4.0, 'M≥7.0'),
    (6.0, 2.0, 'M6.0-6.9'),
    (5.0, 1.0, 'M5.0-5.9'),
    (4.0, 0.5, 'M4.0-4.9'),
]

# 时间衰减系数（基于事件发生在预测窗口内的天数）
TIME_DECAY = [
    (1.0, 1.0, '0-1天'),
    (3.0, 0.8, '1-3天'),
    (7.0, 0.5, '3-7天'),
]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """计算两点间的球面距离 (km, 使用Haversine公式)"""
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def in_china(lat: float, lon: float) -> bool:
    """判断坐标是否在中国区域内"""
    return (CHINA_BOUNDS['min_lat'] <= lat <= CHINA_BOUNDS['max_lat'] and
            CHINA_BOUNDS['min_lon'] <= lon <= CHINA_BOUNDS['max_lon'])


def parse_event_datetime(ev: dict) -> Optional[datetime]:
    """从USGS事件中提取UTC时间（无时区，统一为UTC）"""
    t = ev.get('time', None)
    if not t:
        return None
    try:
        if isinstance(t, (int, float)) or (isinstance(t, str) and str(t).isdigit()):
            # USGS API: time in ms since epoch (UTC)
            ts = float(t) / 1000.0 if float(t) > 1e12 else float(t)
            # 用utcfromtimestamp返回UTC naive datetime
            return datetime.utcfromtimestamp(ts)
        else:
            # ISO格式: "2026-06-14T08:39:46.243Z" → 去掉Z，解析为naive
            s = str(t).replace('Z', '+00:00').split('+')[0]
            dt = datetime.fromisoformat(s)
            # 如果是aware，转UTC后去掉tzinfo
            if dt.tzinfo is not None:
                dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
            return dt
    except Exception:
        return None


def _mag_weight(magnitude: float) -> float:
    """根据震级返回权重系数"""
    for threshold, weight, _ in MAG_WEIGHTS:
        if magnitude >= threshold:
            return weight
    return 0.0  # 低于最低阈值的事件不计权重


def _time_decay_factor(event_dt: datetime, forecast_start: datetime) -> float:
    """根据事件发生在预测窗口内的天数返回时间衰减系数"""
    days_elapsed = (event_dt - forecast_start).total_seconds() / 86400.0
    if days_elapsed < 0:
        return 0.0  # 事件在预测发布之前，无效
    for max_days, factor, _ in TIME_DECAY:
        if days_elapsed <= max_days:
            return factor
    return 0.3  # 超过7天，最低衰减


def build_stress_for_window(
    usgs_fetcher,
    events: List[dict],
    start: datetime,
    end: datetime,
) -> np.ndarray:
    """从时间窗口 [start, end) 内的事件构建应力场"""
    window_events = []
    for ev in events:
        dt = parse_event_datetime(ev)
        if dt and start <= dt < end:
            window_events.append(ev)
    if not window_events:
        return np.zeros((usgs_fetcher.grid.nlat, usgs_fetcher.grid.nlon))
    return usgs_fetcher.events_to_stress_grid(window_events)


def match_predictions_v2(
    predictions: List[dict],
    future_events: List[dict],
    forecast_start: Optional[datetime] = None,
) -> Dict:
    """
    SMT v2.0 多级匹配 — 三级分层 + 震级/时间加权

    Args:
        predictions: 引擎输出的预警列表
        future_events: 预测窗口内的实际事件
        forecast_start: 预测发布时间（用于时间衰减计算）

    Returns:
        {
            'hits_a': SMT-A命中数,
            'hits_b': SMT-B命中数 (含A),
            'hits_c': SMT-C命中数 (含A+B),
            'hits_spatial': 纯空间命中数 (位置≤300km任意震级),
            'weighted_score': 震级×时间加权总分,
            'max_weighted_score': 理论最大加权分 (全命中),
            'missed_events': [...],
            'false_alarms': [...],
            'wrong_reports': [...],
            'details_a': [...],  # SMT-A命中详情
            'details_b': [...],  # SMT-B命中详情 (不含A)
            'details_c': [...],  # SMT-C命中详情 (不含A+B)
        }
    """
    used = set()  # 已匹配的事件索引
    hits_a = 0
    hits_b = 0  # 累计含A
    hits_c = 0  # 累计含A+B
    hits_spatial = 0
    weighted_score = 0.0

    details_a = []
    details_b = []
    details_c = []
    spatial_only_details = []

    matched_pred_indices: Set[int] = set()
    matched_event_indices: Set[int] = set()

    for pred_idx, pred in enumerate(predictions):
        best_tier = None      # 'A', 'B', 'C', 'spatial'
        best_ev_idx = None
        best_ev = None
        best_dist = float('inf')
        best_m_diff = 0.0
        best_score = float('inf')

        for ev_idx, ev in enumerate(future_events):
            if ev_idx in used:
                continue

            ev_lat = float(ev.get('lat', 0))
            ev_lon = float(ev.get('lon', 0))
            ev_mag = ev.get('magnitude', 0)

            dist = haversine_km(pred['lat'], pred['lon'], ev_lat, ev_lon)
            m_diff = abs(pred.get('magnitude', 5.0) - ev_mag)

            # 检查属于哪个tier
            matched_tier = None
            for tier_name in ['A', 'B', 'C']:  # 从严格到宽松
                tier = SMT_TIERS[tier_name]
                if dist <= tier['dist_km'] and m_diff <= tier['mag_diff']:
                    matched_tier = tier_name
                    break

            if matched_tier:
                # 三级SMT命中：按tier优先级 + 距离最近的优先
                tier_priority = {'A': 0, 'B': 1, 'C': 2}
                score = tier_priority[matched_tier] * 10000 + dist
                if score < best_score:
                    best_score = score
                    best_tier = matched_tier
                    best_ev_idx = ev_idx
                    best_ev = ev
                    best_dist = dist
                    best_m_diff = m_diff
            elif dist <= 300.0:
                # 纯空间命中（位置在300km内但震级超标），保留距离最近的
                if best_tier in (None, 'spatial') and dist < best_dist:
                    best_tier = 'spatial'
                    best_ev_idx = ev_idx
                    best_ev = ev
                    best_dist = dist
                    best_m_diff = m_diff

        if best_tier in ('A', 'B', 'C'):
            used.add(best_ev_idx)
            matched_pred_indices.add(pred_idx)
            matched_event_indices.add(best_ev_idx)

            # 震级加权 × 时间衰减
            mag_w = _mag_weight(best_ev.get('magnitude', 0))
            if forecast_start and best_ev:
                ev_dt = parse_event_datetime(best_ev)
                if ev_dt:
                    time_w = _time_decay_factor(ev_dt, forecast_start)
                else:
                    time_w = 0.5
            else:
                time_w = 0.5
            weighted_score += mag_w * time_w

            hit_detail = {
                'tier': best_tier,
                'pred_lat': pred['lat'], 'pred_lon': pred['lon'],
                'pred_mag': pred.get('magnitude', 0),
                'actual_lat': best_ev.get('lat', 0),
                'actual_lon': best_ev.get('lon', 0),
                'actual_mag': best_ev.get('magnitude', 0),
                'actual_time': best_ev.get('time', ''),
                'actual_place': best_ev.get('place', ''),
                'actual_depth': best_ev.get('depth', 0.0),
                'dist_km': round(float(best_dist), 1),
                'mag_diff': round(float(best_m_diff), 1),
                'mag_weight': mag_w,
                'time_weight': time_w,
                'combo_weight': round(mag_w * time_w, 2),
            }

            if best_tier == 'A':
                hits_a += 1
                details_a.append(hit_detail)
            elif best_tier == 'B':
                details_b.append(hit_detail)
            else:
                details_c.append(hit_detail)

        elif best_tier == 'spatial':
            hits_spatial += 1
            used.add(best_ev_idx)
            matched_pred_indices.add(pred_idx)
            matched_event_indices.add(best_ev_idx)
            spatial_only_details.append({
                'tier': 'SPATIAL_ONLY',
                'pred_lat': pred['lat'], 'pred_lon': pred['lon'],
                'pred_mag': pred.get('magnitude', 0),
                'actual_lat': best_ev.get('lat', 0),
                'actual_lon': best_ev.get('lon', 0),
                'actual_mag': best_ev.get('magnitude', 0),
                'actual_time': best_ev.get('time', ''),
                'actual_place': best_ev.get('place', ''),
                'dist_km': round(float(best_dist), 1),
                'mag_diff': round(float(best_m_diff), 1),
            })

    # 累计算法：SMT-B含A, SMT-C含A+B
    hits_b = hits_a + len(details_b)
    hits_c = hits_b + len(details_c)

    # 理论最大加权分 = 假设所有预测全部命中 (M×T加权)
    max_weighted_score = 0.0
    for pred in predictions:
        max_w = 4.0 * 1.0  # 最优情况: M≥7 + 0-1天内
        max_weighted_score += max_w

    # 漏报
    missed_events = []
    for ev_idx, ev in enumerate(future_events):
        if ev_idx not in matched_event_indices:
            missed_events.append({
                'lat': ev.get('lat', 0),
                'lon': ev.get('lon', 0),
                'magnitude': ev.get('magnitude', 0),
                'time': ev.get('time', ''),
                'place': ev.get('place', ''),
                'depth': ev.get('depth', 0.0),
            })

    # 虚报
    false_alarms = []
    for pred_idx, pred in enumerate(predictions):
        if pred_idx not in matched_pred_indices:
            false_alarms.append({
                'lat': pred['lat'],
                'lon': pred['lon'],
                'magnitude': pred.get('magnitude', 0),
                'confidence': pred.get('confidence', 0),
            })

    # 误报 = 空间匹配但SMT不通过 + 纯空间命中
    wrong_reports = spatial_only_details

    return {
        'hits_a': hits_a,
        'hits_b': hits_b,
        'hits_c': hits_c,
        'hits_spatial': hits_spatial,
        'weighted_score': round(weighted_score, 2),
        'max_weighted_score': round(max_weighted_score, 2),
        'missed_events': missed_events,
        'false_alarms': false_alarms,
        'wrong_reports': wrong_reports,
        'details_a': details_a,
        'details_b': details_b,
        'details_c': details_c,
    }


def match_predictions_legacy(
    predictions: List[dict],
    future_events: List[dict],
    dist_km: float = 200.0,
    mag_diff: float = 1.0,
    spatial_dist_km: float = 300.0,
) -> Dict:
    """
    旧版简单SMT匹配方法 — 无贪心、无去重

    旧版逻辑：
      - SMT命中: 对每个预测，只要存在任意未来事件满足 dist≤dist_km AND |ΔM|≤mag_diff 即算命中
      - 空间命中: 对每个预测，只要存在任意未来事件满足 dist≤spatial_dist_km 即算命中（不限震级）
      - 不限制事件被重复匹配（一个事件可匹配多个预测）

    这种算法偏好密集事件区的预测，会给出更高的命中率上限。
    """
    smt_hits = 0
    spatial_hits = 0
    smt_details = []
    spatial_details = []

    for pred in predictions:
        smt_matched = False
        spatial_matched = False
        best_smt_ev = None
        best_smt_dist = float('inf')
        best_smt_m_diff = 0.0
        best_spatial_ev = None
        best_spatial_dist = float('inf')

        for ev in future_events:
            ev_lat = float(ev.get('lat', 0))
            ev_lon = float(ev.get('lon', 0))
            ev_mag = ev.get('magnitude', 0)

            dist = haversine_km(pred['lat'], pred['lon'], ev_lat, ev_lon)
            m_diff_val = abs(pred.get('magnitude', 5.0) - ev_mag)

            # SMT检查
            if dist <= dist_km and m_diff_val <= mag_diff:
                if dist < best_smt_dist:
                    smt_matched = True
                    best_smt_dist = dist
                    best_smt_m_diff = m_diff_val
                    best_smt_ev = ev

            # 空间检查
            if dist <= spatial_dist_km:
                if dist < best_spatial_dist:
                    spatial_matched = True
                    best_spatial_dist = dist
                    best_spatial_ev = ev

        if smt_matched:
            smt_hits += 1
            smt_details.append({
                'pred_lat': pred['lat'],
                'pred_lon': pred['lon'],
                'pred_mag': pred.get('magnitude', 0),
                'actual_lat': best_smt_ev.get('lat', 0),
                'actual_lon': best_smt_ev.get('lon', 0),
                'actual_mag': best_smt_ev.get('magnitude', 0),
                'actual_time': best_smt_ev.get('time', ''),
                'actual_place': best_smt_ev.get('place', ''),
                'dist_km': round(float(best_smt_dist), 1),
                'mag_diff': round(float(best_smt_m_diff), 1),
            })

        if spatial_matched:
            spatial_hits += 1
            spatial_details.append({
                'pred_lat': pred['lat'],
                'pred_lon': pred['lon'],
                'pred_mag': pred.get('magnitude', 0),
                'actual_lat': best_spatial_ev.get('lat', 0),
                'actual_lon': best_spatial_ev.get('lon', 0),
                'actual_mag': best_spatial_ev.get('magnitude', 0),
                'actual_time': best_spatial_ev.get('time', ''),
                'actual_place': best_spatial_ev.get('place', ''),
                'dist_km': round(float(best_spatial_dist), 1),
            })

    n_pred = len(predictions)
    smt_hr = round(smt_hits / n_pred * 100, 1) if n_pred > 0 else 0.0
    spatial_hr = round(spatial_hits / n_pred * 100, 1) if n_pred > 0 else 0.0

    return {
        'smt_hits': smt_hits,
        'spatial_hits': spatial_hits,
        'smt_hr': smt_hr,
        'spatial_hr': spatial_hr,
        'smt_details': smt_details,
        'spatial_details': spatial_details,
    }


def _compute_tier_metrics(hits: int, total_pred: int, total_events: int) -> Dict:
    """计算单个tier的 Precision, Recall, F1"""
    precision = round(hits / total_pred * 100, 1) if total_pred > 0 else 0.0
    recall = round(hits / total_events * 100, 1) if total_events > 0 else 0.0
    f1 = round(2 * precision * recall / (precision + recall), 1) if (precision + recall) > 0 else 0.0
    return {'precision': precision, 'recall': recall, 'f1': f1, 'hits': hits}


def _compute_random_baseline(
    n_predictions: int,
    n_future_events: int,
    dist_km: float,
    earth_surface_km2: float = 510064472.0,
) -> float:
    """
    计算随机基线命中率

    假设随机均匀散布预测点，每个预测覆盖的面积 = pi * dist_km^2
    随机命中率 ≈ n_predictions * area_per_pred / earth_area
    """
    area_per_pred = np.pi * (dist_km ** 2)
    # 考虑预测窗口内的预期命中数
    if earth_surface_km2 > 0:
        coverage_fraction = min(1.0, n_predictions * area_per_pred / earth_surface_km2)
        expected_random_hits = coverage_fraction * n_future_events
        random_hr = round(expected_random_hits / n_predictions * 100, 1) if n_predictions > 0 else 0.0
        return random_hr
    return 0.0


def walk_forward_backtest(
    usgs_fetcher,
    engine,
    days_back: int = 30,
    window_days: int = 7,
    min_magnitude: float = 4.0,
    top_k: int = 200,
    dist_km: float = 200.0,
    mag_diff: float = 1.0,
    china_only: bool = False,
) -> Dict:
    """
    跨步式时间窗口回测 v5.2 — SMT v2.0 多级评估框架

    核心逻辑：预测只能匹配未来事件，绝不泄露

    Args:
        usgs_fetcher: USGS数据获取器实例
        engine: 物理引擎实例（需已加载真实数据场）
        days_back: 回测滑动天数（默认30天）
        window_days: 预测窗口大小（1/3/7天）
        min_magnitude: 事件最小震级
        top_k: Top-K预警数量
        dist_km: 空间匹配阈值km（保留兼容，v2.0使用SMT_TIERS固定阈值）
        mag_diff: 震级匹配阈值（保留兼容）
        china_only: 是否仅统计中国区域

    Returns:
        完整的v2.0评估报告字典
    """
    now = datetime.utcnow()
    fetch_start = now - timedelta(days=days_back + window_days * 2)

    all_events = usgs_fetcher.fetch_events(
        start_time=fetch_start,
        end_time=now,
        min_magnitude=min_magnitude,
    )

    # 归一化事件格式：USGS GeoJSON → 扁平lat/lon/magnitude
    for ev in all_events:
        if 'lat' not in ev or 'lon' not in ev:
            geom = ev.get('geometry', {})
            coords = geom.get('coordinates', [0, 0, 0])
            ev['lon'] = float(coords[0])
            ev['lat'] = float(coords[1])
        if 'magnitude' not in ev:
            props = ev.get('properties', {})
            ev['magnitude'] = float(props.get('mag', ev.get('mag', 0)))

    n_windows = max(0, days_back - window_days)

    daily_results = []

    # 累加器
    total_pred = 0
    total_hits_a = 0
    total_hits_b = 0
    total_hits_c = 0
    total_hits_spatial = 0
    total_real = 0
    total_missed = 0
    total_false_alarms = 0
    total_wrong = 0
    total_weighted_score = 0.0
    total_max_weighted = 0.0

    # 旧版简单SMT累加器
    total_legacy_smt = 0
    total_legacy_spatial = 0

    # 用于计算随机基线的地球面积
    earth_km2 = 510064472.0

    for day_offset in range(n_windows):
        pred_day = now - timedelta(days=days_back - day_offset)
        stress_start = pred_day - timedelta(days=window_days)
        stress_end = pred_day
        forecast_start = pred_day
        forecast_end = pred_day + timedelta(days=window_days)

        stress = build_stress_for_window(usgs_fetcher, all_events, stress_start, stress_end)
        if not np.any(stress):
            continue
        
        # 有效应力，看预测和事件
        engine.reset_time_integration()
        cycle = engine.compute_full_cycle(stress_field=stress, dt=1.0, top_k=top_k, days=window_days)
        predictions = cycle['warnings']

        future_events = [
            ev for ev in all_events
            if ev.get('magnitude', 0) >= min_magnitude
            and parse_event_datetime(ev)
            and forecast_start <= parse_event_datetime(ev) < forecast_end
        ]
        n_future = len(future_events)

        if not future_events:
            continue

        # 中国区域过滤（必须在计数之前执行，确保分母=过滤后预测数）
        if china_only:
            predictions = [
                p for p in predictions
                if in_china(p.get('lat', 0), p.get('lon', 0))
            ]
            future_events = [
                ev for ev in future_events
                if in_china(ev.get('lat', 0), ev.get('lon', 0))
            ]

        total_pred += len(predictions)  # 审计修复：移到 china_only 过滤之后
        total_real += len(future_events)

        # SMT v2.0 匹配
        match_result = match_predictions_v2(predictions, future_events, forecast_start)

        ha = match_result['hits_a']
        hb = match_result['hits_b']
        hc = match_result['hits_c']
        hs = match_result['hits_spatial']
        missed = match_result['missed_events']
        false_alarms = match_result['false_alarms']
        wrong = match_result['wrong_reports']

        total_hits_a += ha
        total_hits_b += hb
        total_hits_c += hc
        total_hits_spatial += hs  # 纯空间命中数
        total_missed += len(missed)
        total_false_alarms += len(false_alarms)
        total_wrong += len(wrong)
        total_weighted_score += match_result['weighted_score']
        total_max_weighted += match_result['max_weighted_score']

        # 旧版简单SMT匹配（无贪心去重，与v2.0并行计算）
        legacy = match_predictions_legacy(predictions, future_events)
        total_legacy_smt += legacy['smt_hits']
        total_legacy_spatial += legacy['spatial_hits']

        n_pred = len(predictions)
        n_events = len(future_events)

        # 每日指标
        tier_a_metrics = _compute_tier_metrics(ha, n_pred, n_events)
        tier_b_metrics = _compute_tier_metrics(hb, n_pred, n_events)
        tier_c_metrics = _compute_tier_metrics(hc, n_pred, n_events)

        random_baseline_b = _compute_random_baseline(
            n_pred, n_events, SMT_TIERS['B']['dist_km'], earth_km2
        )
        molchan_gain_b = round(tier_b_metrics['precision'] / random_baseline_b, 1) if random_baseline_b > 0 else 0.0

        daily_results.append({
            'date': pred_day.strftime('%Y-%m-%d'),
            'n_predictions': n_pred,
            'n_future_events': n_events,
            # 三级命中数
            'hits_a': ha,
            'hits_b': hb,
            'hits_c': hc,
            'hits_spatial': hs,
            # 多级指标
            'tier_a': tier_a_metrics,
            'tier_b': tier_b_metrics,
            'tier_c': tier_c_metrics,
            # 加权指标
            'weighted_score': match_result['weighted_score'],
            # 传统指标
            'n_missed': len(missed),
            'n_false_alarms': len(false_alarms),
            'n_wrong': len(wrong),
            'miss_rate': round(len(missed) / n_events * 100, 1) if n_events > 0 else 0,
            'false_alarm_rate': round(len(false_alarms) / n_pred * 100, 1) if n_pred > 0 else 0,
            # 基线对比
            'random_baseline_b': random_baseline_b,
            'molchan_gain_b': molchan_gain_b,
            # 旧版简单SMT
            'legacy_smt_hits': legacy['smt_hits'],
            'legacy_spatial_hits': legacy['spatial_hits'],
            'legacy_smt_hr': legacy['smt_hr'],
            'legacy_spatial_hr': legacy['spatial_hr'],
            # 命中详情
            'details_a': match_result['details_a'],
            'details_b': match_result['details_b'],
            'details_c': match_result['details_c'],
            'missed_events': missed[:5],
            'false_alarms': false_alarms[:5],
            'wrong_reports': wrong[:5],
        })

    n_days = len(daily_results)

    # 总体指标
    summary_tier_a = _compute_tier_metrics(total_hits_a, total_pred, total_real)
    summary_tier_b = _compute_tier_metrics(total_hits_b, total_pred, total_real)
    summary_tier_c = _compute_tier_metrics(total_hits_c, total_pred, total_real)

    # 总空间命中 = SMT-C(也满足空间条件) + 纯空间命中
    total_spatial_all = total_hits_c + total_hits_spatial
    spatial_hr = round(total_spatial_all / total_pred * 100, 1) if total_pred > 0 else 0.0
    # 纯空间命中率（不含SMT-C）
    spatial_only_hr = round(total_hits_spatial / total_pred * 100, 1) if total_pred > 0 else 0.0
    w_smt = round(total_weighted_score / total_max_weighted * 100, 1) if total_max_weighted > 0 else 0.0
    r_score = round(summary_tier_b['precision'] - (total_false_alarms / total_pred * 100 if total_pred > 0 else 0), 1)

    # 随机基线
    random_b_baseline = _compute_random_baseline(
        total_pred, total_real, SMT_TIERS['B']['dist_km'], earth_km2
    )
    molchan_gain = round(summary_tier_b['precision'] / random_b_baseline, 1) if random_b_baseline > 0 else 0.0

    miss_rate = round(total_missed / total_real * 100, 1) if total_real > 0 else 0.0
    far = round(total_false_alarms / total_pred * 100, 1) if total_pred > 0 else 0.0
    wrong_rate = round(total_wrong / total_pred * 100, 1) if total_pred > 0 else 0.0

    return {
        'method': 'Walk-Forward SMT v2.0 Multi-Tier + Weighted + Baseline',
        'params': {
            'days_back': days_back,
            'window_days': window_days,
            'min_magnitude': min_magnitude,
            'top_k': top_k,
            'china_only': china_only,
            'smt_tiers': {
                'A': {'dist_km': 100, 'mag_diff': 0.5, 'desc': '精确命中'},
                'B': {'dist_km': 200, 'mag_diff': 1.0, 'desc': '标准命中（SMT-B）'},
                'C': {'dist_km': 300, 'mag_diff': 1.5, 'desc': '趋势命中'},
            },
            'magnitude_weights': [
                {'threshold': 7.0, 'weight': 4.0},
                {'threshold': 6.0, 'weight': 2.0},
                {'threshold': 5.0, 'weight': 1.0},
                {'threshold': 0.0, 'weight': 0.5},
            ],
            'time_decay': [
                {'max_days': 1, 'factor': 1.0},
                {'max_days': 3, 'factor': 0.8},
                {'max_days': 7, 'factor': 0.5},
            ],
        },
        'daily_results': daily_results,
        'summary': {
            'total_days': n_days,
            'total_predictions': total_pred,
            'total_real_events': total_real,

            # === 三级SMT指标 ===
            'tier_a': summary_tier_a,
            'tier_b': summary_tier_b,
            'tier_c': summary_tier_c,

            # === 空间命中 ===
            'spatial_hits': total_hits_spatial,           # 纯空间命中（不含SMT-C）
            'spatial_hr': spatial_hr,                     # 总空间命中率 = (SMT-C + spatial-only) / total_pred
            'total_spatial_all': total_spatial_all,       # SMT-C + 纯空间命中总数
            'spatial_only_hr': spatial_only_hr,           # 纯空间命中率

            # === 加权综合指标 ===
            'weighted_score': round(total_weighted_score, 2),
            'max_weighted_score': round(total_max_weighted, 2),
            'w_smt': w_smt,  # 加权SMT得分 (百分比)

            # === 基线对比 ===
            'random_baseline_hr': random_b_baseline,
            'molchan_gain': molchan_gain,
            'r_score': r_score,

            # === SMT 评估指标 ===
            'total_missed': total_missed,
            'miss_rate': miss_rate,
            'total_false_alarms': total_false_alarms,
            'false_alarm_rate': far,
            'total_wrong': total_wrong,
            'wrong_rate': wrong_rate,

            # === 向后兼容旧字段 ===
            'total_smt_hits': total_hits_c,  # SMT-C累计 = 最宽松的SMT
            'total_spatial_hits': total_hits_spatial,
            'smt_hr': summary_tier_b['precision'],  # 默认SMT-HR = SMT-B precision
            'smt_hr_legacy': summary_tier_b['precision'],

            # === 旧版简单SMT (200km/±1.0, 无贪心去重) ===
            'legacy': {
                'total_pred': total_pred,
                'smt_hits': total_legacy_smt,
                'spatial_hits': total_legacy_spatial,
                'smt_hr': round(total_legacy_smt / max(total_pred, 1) * 100, 1),
                'spatial_hr': round(total_legacy_spatial / max(total_pred, 1) * 100, 1),
                'dist_km': 200.0,
                'mag_diff': 1.0,
                'spatial_dist_km': 300.0,
                'desc': '旧版算法: 每预测独立匹配(无贪心去重), 200km/±1.0 SMT, 300km 空间',
            },
        },
    }
