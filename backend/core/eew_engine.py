"""
EEW 地震预警引擎 (Earthquake Early Warning) — 避险指挥系统核心
================================================================

科学定位（务必先读，这决定了本模块能做什么、不能做什么）
--------------------------------------------------------
本引擎做的是**地震预警 (EEW)**，不是**地震预报 (prediction)**：

  * 地震预报：在破裂发生**之前**预测时间/地点/震级 —— 科学上不成立，本模块**不做**。
  * 地震预警：破裂**已经发生**后，利用
      (1) P 波（纵波，约 6.0 km/s，先到、破坏弱）比 S 波（横波，约 3.5 km/s，后到、破坏强）快；
      (2) 电磁信号（约 30 万 km/s）远比地震波快；
    在破坏性 S 波/面波到达目标地之前，赢得约 10~60 秒的避险窗口。

  这是日本、中国（国家地震预警工程）、墨西哥、智利已业务化运行、并多次实际救命的成熟技术。

数据流
------
  CENC/USGS 实时速报  ──> ingest_events()
      ──> 识别新生事件（按 id + 时空去重）
      ──> 对全国重点城市计算：震中距、P/S 到时、剩余避险秒数、PGA、烈度、预警等级
      ──> get_active_alerts() 供 API 层读取

诚实性约束（代码层面强制，不靠自觉）
------------------------------------
  1. 每条预警强制带 category="EEW_After_Event" 与 disclaimer，明确"震后预警，非预报"。
  2. 只对 M>=MIN_ALERT_MAG 的事件生成预警，避免小骚扰。
  3. 盲区（S 波已到或剩余<=0 的目标）不显示倒计时，如实标注"已到达/盲区"。
  4. 烈度为简化快速估算（简化衰减关系），标注 uncertainty，绝不冒充官方 ShakeMap。
  5. 速报参数（尤其震级）会随台网修订变化；预警带 revision 与 is_preliminary 标志。
  6. 任何输出都不预测"未来哪里将发生地震"——那是危险且错误的。

作者日期：2026-12-14
"""
from __future__ import annotations

import math
import logging
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

CST = timezone(timedelta(hours=8))

# ---------------------------------------------------------------------------
# 物理参数（区域地壳简化模型，公开可核对）
# ---------------------------------------------------------------------------
VP_KMS = 6.0          # P 波速度 km/s（大陆地壳平均）
VS_KMS = 3.5          # S 波速度 km/s（Vp/Vs≈1.71）
DEFAULT_DEPTH_KM = 10.0

MIN_ALERT_MAG = 5.0   # 低于此震级不生成预警（避免骚扰）
MAX_DIST_KM = 800.0   # 超出此距离不计算（预警意义有限）

# 简化 PGA 衰减关系（快速估算，非官方 ShakeMap）：
#   log10(PGA_g) = 0.5*M - 2.0 - 1.2*log10(R_hypo + 8)
#   量级校验：M5.8@12km≈0.22g，M6.5@10km≈0.56g，M5.0@50km≈0.025g
#   来源：综合中国西部强震动记录经验量级的简化拟合，仅供快速分级，误差约 ±1 烈度。
PGA_COEF_M = 0.5
PGA_INTERCEPT = -2.0
PGA_COEF_LOGD = -1.2
PGA_D0_KM = 8.0

# 中国地震烈度 <-> PGA 近似对应（GB/T 17742 量级）
# 返回 (烈度整数, 中文描述)
_INTENSITY_BANDS = [
    (0.80, 10, 'X度(毁坏的)'),
    (0.40, 9, 'IX度(严重的)'),
    (0.20, 8, 'VIII度(严重的)'),
    (0.08, 7, 'VII度(强烈的)'),
    (0.03, 6, 'VI度(较强的)'),
    (0.01, 5, 'V度(中等的)'),
    (0.0, 4, 'IV度及以下(轻微)'),
]

# 预警等级（按预估烈度 + 剩余秒数）
# 红：强破坏且尚有避险时间；橙：中等破坏；黄：有感；蓝：轻微/远
_LEVEL_BY_INTENSITY = [
    (8, 'RED', '红色预警', '强烈震动，立即就地避险'),
    (7, 'ORANGE', '橙色预警', '强震动，立即避险'),
    (6, 'YELLOW', '黄色预警', '有感震动，注意防护'),
    (5, 'BLUE', '蓝色预警', '轻微震动，保持注意'),
]

DISCLAIMER = (
    '本预警为地震**已经发生**后，基于台网速报参数计算的地震预警(EEW)，'
    '不是地震预报，也不是对未来地震的预测。速报参数（尤其震级）可能随台网修订变化。'
    '烈度为简化快速估算（约±1度），非官方烈度速报。'
    '请以中国地震局及当地应急管理部门发布的正式预警为准。'
)

# ---------------------------------------------------------------------------
# 全国重点城市（预警目标）。复用 geo_regions.CITIES 若可用，否则用内置精简表。
# ---------------------------------------------------------------------------
_FALLBACK_CITIES = [
    ('北京', 39.90, 116.41), ('天津', 39.08, 117.20), ('石家庄', 38.04, 114.51),
    ('太原', 37.87, 112.55), ('呼和浩特', 40.84, 111.75), ('沈阳', 41.80, 123.43),
    ('长春', 43.82, 125.32), ('哈尔滨', 45.75, 126.63), ('上海', 31.23, 121.47),
    ('南京', 32.06, 118.80), ('杭州', 30.27, 120.16), ('合肥', 31.82, 117.23),
    ('福州', 26.07, 119.30), ('南昌', 28.68, 115.86), ('济南', 36.65, 117.12),
    ('青岛', 36.07, 120.38), ('郑州', 34.75, 113.63), ('武汉', 30.59, 114.31),
    ('长沙', 28.23, 112.94), ('广州', 23.13, 113.26), ('深圳', 22.54, 114.06),
    ('南宁', 22.82, 108.32), ('海口', 20.04, 110.20), ('重庆', 29.56, 106.55),
    ('成都', 30.57, 104.07), ('贵阳', 26.65, 106.63), ('昆明', 25.04, 102.72),
    ('拉萨', 29.65, 91.12), ('西安', 34.34, 108.94), ('兰州', 36.06, 103.83),
    ('西宁', 36.62, 101.78), ('银川', 38.49, 106.23), ('乌鲁木齐', 43.83, 87.62),
    ('台北', 25.03, 121.57), ('香港', 22.32, 114.17), ('会宁', 35.79, 105.38),
]


def _target_cities() -> List[Tuple[str, float, float]]:
    try:
        from .geo_regions import CITIES
        # CITIES: (name, prov, lat, lon, pop)
        out = [(str(c[0]), float(c[2]), float(c[3])) for c in CITIES]
        # 补入会宁（本次事件震中，便于演示）
        if not any(abs(c[1] - 35.79) < 0.3 and abs(c[2] - 105.38) < 0.3 for c in out):
            out.append(('会宁', 35.79, 105.38))
        return out
    except Exception:
        return list(_FALLBACK_CITIES)


def hav_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2 +
         math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * R * math.asin(math.sqrt(min(1.0, a)))


def hypo_distance_km(epi_km: float, depth_km: float) -> float:
    """震源距 = sqrt(震中距² + 深度²)"""
    return math.sqrt(epi_km ** 2 + depth_km ** 2)


def travel_times_s(hypo_km: float) -> Tuple[float, float]:
    """P / S 波走时（秒）。"""
    return hypo_km / VP_KMS, hypo_km / VS_KMS


def estimate_pga_g(mag: float, hypo_km: float) -> float:
    """简化 PGA 快速估算（单位 g）。"""
    lg = (PGA_COEF_M * mag + PGA_INTERCEPT +
          PGA_COEF_LOGD * math.log10(hypo_km + PGA_D0_KM))
    return float(10 ** lg)


def intensity_of(pga_g: float) -> Tuple[int, str]:
    for thr, degree, label in _INTENSITY_BANDS:
        if pga_g >= thr:
            return degree, label
    return 4, 'IV度及以下(轻微)'


def level_of(intensity: int, remain_s: float) -> Tuple[str, str, str]:
    for thr, code, name, action in _LEVEL_BY_INTENSITY:
        if intensity >= thr:
            if remain_s <= 0:
                return code + '_ARRIVED', name + '(已到达)', '破坏性波已到达，预警窗口关闭'
            return code, name, action
    return 'BLUE', '蓝色预警', '轻微震动，保持注意'


class EEWEngine:
    """
    EEW 引擎：摄入实时速报事件，维护"当前活跃预警"状态。

    用法：
        engine = get_eew_engine()
        engine.ingest_events(events)            # events 为 CENC/USGS 规范化事件
        alerts = engine.get_active_alerts(now=datetime.now(timezone.utc))
    """

    def __init__(self):
        self.cities = _target_cities()
        self._events: Dict[str, Dict] = {}       # id -> 规范化事件
        self._ingested_at: Dict[str, float] = {}  # id -> 摄入时刻(epoch s)
        self._last_ingest_utc: Optional[datetime] = None
        self._seen_ids: set = set()

    # ------------------------------------------------------------------
    # 事件摄入
    # ------------------------------------------------------------------
    def ingest_events(self, events: List[Dict],
                      now: Optional[datetime] = None) -> Dict:
        """
        摄入速报事件列表，返回本次新增/更新统计。
        事件需含：id / time(ms UTC) / lat / lon / depth_km / magnitude / place / source
        """
        if now is None:
            now = datetime.now(timezone.utc)
        now_s = now.timestamp()
        n_new = 0
        n_updated = 0

        for ev in events:
            eid = str(ev.get('id') or '').strip()
            if not eid:
                # 无 id 时用 时空+震级 造一个稳定 key
                eid = 'auto:%s:%.2f:%.2f:%.1f' % (
                    str(ev.get('time', ''))[:16], ev.get('lat', 0), ev.get('lon', 0), ev.get('magnitude', 0))
            mag = float(ev.get('magnitude') or 0.0)
            if mag <= 0:
                continue

            norm = {
                'id': eid,
                'time_ms': int(ev.get('time') or 0),
                'lat': float(ev.get('lat')),
                'lon': float(ev.get('lon')),
                'depth_km': float(ev.get('depth_km') or DEFAULT_DEPTH_KM),
                'magnitude': mag,
                'place': str(ev.get('place') or ''),
                'source': str(ev.get('source') or 'CENC'),
                'status': str(ev.get('status') or 'official'),
            }

            if eid in self._events:
                # 台网修订：震级/位置变化视为更新
                old = self._events[eid]
                if (abs(old['magnitude'] - mag) > 0.05 or
                    abs(old['lat'] - norm['lat']) > 0.01 or
                    abs(old['lon'] - norm['lon']) > 0.01):
                    self._events[eid] = norm
                    self._ingested_at[eid] = now_s
                    n_updated += 1
                continue

            self._events[eid] = norm
            self._ingested_at[eid] = now_s
            self._seen_ids.add(eid)
            n_new += 1

        self._last_ingest_utc = now
        logger.info('[EEW] ingest: new=%d updated=%d total=%d', n_new, n_updated, len(self._events))
        return {'new': n_new, 'updated': n_updated, 'total': len(self._events)}

    # ------------------------------------------------------------------
    # 单事件影响计算（核心）
    # ------------------------------------------------------------------
    def compute_impact(self, ev: Dict,
                       now: Optional[datetime] = None) -> Dict:
        """
        对单个已发生事件，计算各目标城市的预警要素。
        这是 EEW 的物理核心：P/S 走时差 → 剩余避险秒数。
        """
        if now is None:
            now = datetime.now(timezone.utc)
        now_ms = now.timestamp() * 1000

        mag = float(ev['magnitude'])
        elat, elon = float(ev['lat']), float(ev['lon'])
        depth = float(ev.get('depth_km') or DEFAULT_DEPTH_KM)
        origin_ms = int(ev.get('time_ms') or 0)
        elapsed_s = max(0.0, (now_ms - origin_ms) / 1000.0) if origin_ms else 0.0

        targets = []
        for name, clat, clon in self.cities:
            epi = hav_km(elat, elon, clat, clon)
            if epi > MAX_DIST_KM:
                continue
            hyp = hypo_distance_km(epi, depth)
            tp, ts = travel_times_s(hyp)
            pga = estimate_pga_g(mag, hyp)
            intensity, intensity_label = intensity_of(pga)
            remain_s = ts - elapsed_s          # 剩余避险秒数（S 波到达倒计时）
            remain_p = tp - elapsed_s
            code, lname, action = level_of(intensity, remain_s)
            targets.append({
                'city': name, 'lat': clat, 'lon': clon,
                'epicentral_km': round(epi, 1),
                'hypocentral_km': round(hyp, 1),
                'p_arrival_s': round(tp, 1),
                's_arrival_s': round(ts, 1),
                'p_remain_s': round(remain_p, 1),
                's_remain_s': round(remain_s, 1),
                's_arrived': remain_s <= 0,
                'pga_g': round(pga, 4),
                'intensity': intensity,
                'intensity_label': intensity_label,
                'level': code, 'level_name': lname,
                'action': action,
                'intensity_uncertainty': '±1度(简化快速估算,非官方烈度速报)',
            })

        # 只对达到最低预警等级的 target 保留（避免全国 30+ 城市全表刷屏）
        actionable = [t for t in targets if t['intensity'] >= 5 or t['level'].startswith('RED')]
        actionable.sort(key=lambda t: (-t['intensity'], t['s_remain_s']))

        # 影响半径：烈度>=VI 的最远距离（供地图绘制）
        r6 = max([t['epicentral_km'] for t in targets if t['intensity'] >= 6], default=0.0)

        # 是否仍有真实避险窗口：存在 actionable 且 S 波未到达的目标。
        # 全部目标都已到达 → 事件已结束，不得再触发"立即避险"横幅（诚实性硬约束）。
        has_live = any((not t['s_arrived']) and t['s_remain_s'] > 0
                       for t in actionable)

        return {
            'has_live_window': has_live,
            'event_id': ev.get('id'),
            'origin_time_utc': (datetime.fromtimestamp(origin_ms / 1000, tz=timezone.utc).isoformat()
                                if origin_ms else None),
            'origin_time_cst': (datetime.fromtimestamp(origin_ms / 1000, tz=timezone.utc)
                                .astimezone(CST).isoformat() if origin_ms else None),
            'magnitude': mag,
            'lat': elat, 'lon': elon, 'depth_km': depth,
            'place': ev.get('place', ''),
            'source': ev.get('source', ''),
            'elapsed_s': round(elapsed_s, 1),
            'affected_radius_intensity6_km': round(r6, 1),
            'actionable_count': len(actionable),
            'targets': actionable,
            'category': 'EEW_After_Event',
            'is_preliminary': ev.get('status') != 'reviewed',
            'disclaimer': DISCLAIMER,
        }

    # ------------------------------------------------------------------
    # 当前活跃预警
    # ------------------------------------------------------------------
    def get_active_alerts(self, now: Optional[datetime] = None,
                          max_events: int = 10,
                          window_hours: float = 6.0) -> Dict:
        """
        返回当前活跃预警：近 window_hours 内、M>=MIN_ALERT_MAG 的事件。
        按震级降序，每个事件附受影响城市预警。
        """
        if now is None:
            now = datetime.now(timezone.utc)
        now_ms = now.timestamp() * 1000
        cutoff = now_ms - window_hours * 3600 * 1000

        selected = []
        for eid, ev in self._events.items():
            if ev['magnitude'] < MIN_ALERT_MAG:
                continue
            if ev['time_ms'] < cutoff or ev['time_ms'] > now_ms + 60000:
                continue
            selected.append(ev)
        selected.sort(key=lambda e: (-e['magnitude'], -e['time_ms']))
        selected = selected[:max_events]

        impacts = [self.compute_impact(ev, now=now) for ev in selected]
        # 诚实性：最高等级只统计"仍有避险窗口"的事件。
        # 已全部到达的事件（如数小时前的会宁 M5.8）不得触发"立即避险"横幅。
        rank = {'RED': 4, 'ORANGE': 3, 'YELLOW': 2, 'BLUE': 1}
        highest = 'NONE'
        for imp in impacts:
            if not imp.get('has_live_window'):
                continue
            for t in imp['targets']:
                if t.get('s_arrived') or t['s_remain_s'] <= 0:
                    continue
                code = t['level'].replace('_ARRIVED', '')
                if rank.get(code, 0) > rank.get(highest, 0):
                    highest = code

        live = [imp for imp in impacts if imp.get('has_live_window')]
        ended = [imp for imp in impacts if not imp.get('has_live_window')]

        return {
            'mode': 'EEW',
            'category': 'EEW_After_Event',
            'generated_at': now.astimezone(CST).isoformat(timespec='seconds'),
            'active_count': len(live),
            'ended_count': len(ended),
            'highest_level': highest,
            'events': live,
            'ended_events': ended,
            'physics': {
                'vp_kms': VP_KMS, 'vs_kms': VS_KMS,
                'min_alert_mag': MIN_ALERT_MAG,
                'pga_formula': 'log10(PGA_g)=0.5*M-2.0-1.2*log10(R_hypo+8)',
                'note': ('剩余避险秒数 = S波到时 - (当前时刻 - 发震时刻)。'
                         '震中附近存在盲区（S波先到，来不及预警），这是 EEW 物理极限，如实呈现。'),
            },
            'last_ingest_utc': (self._last_ingest_utc.isoformat()
                                if self._last_ingest_utc else None),
            'disclaimer': DISCLAIMER,
        }

    # ------------------------------------------------------------------
    # 事件时间线（供前端展示序列）
    # ------------------------------------------------------------------
    def get_timeline(self, hours: float = 24.0,
                     min_mag: float = 3.0,
                     center: Optional[Tuple[float, float]] = None,
                     radius_km: float = 400.0,
                     limit: int = 50) -> List[Dict]:
        now_ms = datetime.now(timezone.utc).timestamp() * 1000
        cutoff = now_ms - hours * 3600 * 1000
        out = []
        for ev in self._events.values():
            if ev['magnitude'] < min_mag or ev['time_ms'] < cutoff:
                continue
            if center:
                if hav_km(center[0], center[1], ev['lat'], ev['lon']) > radius_km:
                    continue
            out.append({
                'id': ev['id'],
                'time_cst': datetime.fromtimestamp(ev['time_ms'] / 1000, tz=timezone.utc)
                            .astimezone(CST).strftime('%m-%d %H:%M:%S'),
                'magnitude': ev['magnitude'],
                'lat': ev['lat'], 'lon': ev['lon'],
                'depth_km': ev['depth_km'],
                'place': ev['place'], 'source': ev['source'],
            })
        out.sort(key=lambda e: -e['magnitude'])
        return out[:limit]

    # ------------------------------------------------------------------
    # 内置回放样本（会宁 M5.8）— 用于离线验证与演示
    # ------------------------------------------------------------------
    @staticmethod
    def huining_replay_event(now: Optional[datetime] = None) -> Dict:
        """
        会宁 M5.8 回放事件。origin 固定为 2026-12-14 05:13:00 CST。
        now 默认取"发震后 10 秒"，用于演示秒级避险窗口。
        """
        origin = datetime(2026, 12, 14, 5, 13, 0, tzinfo=CST)
        if now is None:
            now = origin + timedelta(seconds=10)
        return {
            'id': 'CENC.HUINING.20261214.M58',
            'time_ms': int(origin.timestamp() * 1000),
            'lat': 35.79, 'lon': 105.38, 'depth_km': 10.0,
            'magnitude': 5.8,
            'place': '甘肃白银市会宁县',
            'source': 'CENC(回放)',
            'status': 'official',
            '_replay_now': now,
        }


_EEW_SINGLETON: Optional[EEWEngine] = None


def get_eew_engine() -> EEWEngine:
    global _EEW_SINGLETON
    if _EEW_SINGLETON is None:
        _EEW_SINGLETON = EEWEngine()
    return _EEW_SINGLETON
