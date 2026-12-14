"""
避险指挥 API (EEW 地震预警 + 短临关注区)
================================================================

这是"避险指挥"前后端闭环的数据层。区分两类信息，绝不混淆：

  1. EEW 地震预警 (/api/alert/current)
     —— 地震**已发生**，抢在破坏波到达前给出秒级避险窗口。
     数据来自实时速报 (CENC 分钟级 + USGS)，经 eew_engine 计算。

  2. 短临关注区 (/api/alert/watch)
     —— 未来 24/72h  probabilistically 高风险区（序列/应力/FP），
     供专业布防参考，明确标注为概率性、非确定性预报。

端点:
  GET  /api/alert/current     当前活跃 EEW 预警
  GET  /api/alert/watch       短临关注区 (读 imminent_alert 产物 / 在线计算)
  GET  /api/alert/timeline    近期事件时间线
  GET  /api/alert/simulate    会宁 M5.8 回放演示 (无需实时数据)
  POST /api/alert/refresh     手动触发一次速报拉取+摄入
  GET  /api/alert/status      引擎状态与轮询健康度

诚实性：所有响应都带 disclaimer；EEW 响应带 category=EEW_After_Event。
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from typing import Dict, Optional

from fastapi import APIRouter, Query

from ..core.eew_engine import get_eew_engine, EEWEngine, DISCLAIMER

logger = logging.getLogger(__name__)
router = APIRouter(prefix='/api/alert', tags=['alert'])

_DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data')

# 后台轮询状态
_POLL_STATE = {
    'last_poll_utc': None,
    'last_poll_ok': False,
    'poll_count': 0,
    'last_error': None,
    'cenc_events': 0,
    'usgs_events': 0,
    'interval_sec': 30,
    'running': False,
}
_bg_task: Optional[asyncio.Task] = None


# ---------------------------------------------------------------------------
# 速报拉取 + 摄入（同步函数，供轮询/手动刷新共用）
# ---------------------------------------------------------------------------
def _fetch_and_ingest() -> Dict:
    """拉取 CENC + USGS 近 1 天速报，合并去重后喂给 EEW 引擎。"""
    from ..fetchers.usgs_fetcher import USGSFetcher
    from ..fetchers.cenc_fetcher import CENCEFetcher, merge_event_catalogs

    now_utc = datetime.now(timezone.utc)
    eng = get_eew_engine()
    n_cenc = n_usgs = 0
    events = []
    try:
        cenc = CENCEFetcher()
        ev_cenc = cenc.fetch_events(min_magnitude=2.0,
                                    start_time=now_utc - timedelta(days=1))
        n_cenc = len(ev_cenc)
    except Exception as e:
        logger.warning('[ALERT] CENC 拉取失败: %s', e)
        ev_cenc = []
    try:
        usgs = USGSFetcher()
        ev_usgs = usgs.fetch_events(min_magnitude=2.5,
                                    start_time=now_utc - timedelta(days=1))
        n_usgs = len(ev_usgs)
    except Exception as e:
        logger.warning('[ALERT] USGS 拉取失败: %s', e)
        ev_usgs = []

    try:
        events = merge_event_catalogs(ev_usgs, ev_cenc) if (ev_usgs or ev_cenc) else []
    except Exception:
        events = ev_cenc or ev_usgs

    ing = eng.ingest_events(events, now=now_utc)
    _POLL_STATE.update({
        'last_poll_utc': now_utc.astimezone(timezone.utc).isoformat(),
        'last_poll_ok': bool(events),
        'poll_count': _POLL_STATE['poll_count'] + 1,
        'last_error': None if events else '目录为空(可能网络不可达)',
        'cenc_events': n_cenc,
        'usgs_events': n_usgs,
    })
    return {'cenc': n_cenc, 'usgs': n_usgs, 'merged': len(events), **ing}


async def _poll_loop():
    """后台轮询：每 interval_sec 拉一次速报。首次立即执行。"""
    logger.info('[ALERT] 后台轮询启动，间隔 %ss', _POLL_STATE['interval_sec'])
    _POLL_STATE['running'] = True
    while True:
        try:
            await asyncio.to_thread(_fetch_and_ingest)
        except Exception as e:
            _POLL_STATE['last_error'] = str(e)
            logger.warning('[ALERT] 轮询异常: %s', e)
        await asyncio.sleep(_POLL_STATE['interval_sec'])


def start_polling():
    global _bg_task
    if _bg_task is None or _bg_task.done():
        _bg_task = asyncio.create_task(_poll_loop())
        logger.info('[ALERT] polling task created')
    # EMSC WebSocket 秒级事件流（推送式，延迟数十秒，优于轮询）
    try:
        from ..fetchers.emsc_ws_fetcher import start as emsc_start

        def _emsc_on_event(evs):
            eng = get_eew_engine()
            res = eng.ingest_events(evs)
            return res.get('new', 0) + res.get('updated', 0)

        emsc_start(on_event=_emsc_on_event, backfill_hours=24.0)
        logger.info('[ALERT] EMSC WebSocket 事件流已启动')
    except Exception as e:
        logger.warning('[ALERT] EMSC 启动失败(非致命, 继续用轮询): %s', e)


# ---------------------------------------------------------------------------
# 端点
# ---------------------------------------------------------------------------
@router.get('/current')
async def alert_current(
    window_hours: float = Query(6.0, ge=0.5, le=48, description='回溯窗口(小时)'),
    max_events: int = Query(10, ge=1, le=30),
):
    """当前活跃 EEW 预警（震后秒级避险窗口）。"""
    eng = get_eew_engine()
    data = eng.get_active_alerts(window_hours=window_hours, max_events=max_events)
    data['poll'] = dict(_POLL_STATE)
    return data


@router.get('/simulate')
async def alert_simulate(
    offset_sec: float = Query(10.0, ge=0, le=120,
                              description='发震后第几秒(演示用,默认10秒)'),
):
    """
    会宁 M5.8 回放演示：无需实时数据，用固定震例展示 EEW 秒级避险计算。
    明确为回放，不与真实预警混淆。
    """
    from datetime import timedelta
    origin = datetime(2026, 12, 14, 5, 13, 0, tzinfo=timezone(timedelta(hours=8)))
    now = origin + timedelta(seconds=offset_sec)
    ev = EEWEngine.huining_replay_event(now=now)
    eng = EEWEngine()
    eng.ingest_events([ev], now=now)
    imp = eng.compute_impact(ev, now=now)
    return {
        'mode': 'REPLAY',
        'replay': True,
        'replay_note': '会宁 M5.8 历史震例回放，仅用于演示 EEW 计算，非实时预警。',
        'offset_sec': offset_sec,
        **imp,
    }


@router.get('/timeline')
async def alert_timeline(
    hours: float = Query(24.0, ge=1, le=168),
    min_mag: float = Query(3.0, ge=1, le=9),
    lat: Optional[float] = Query(None, ge=-90, le=90),
    lon: Optional[float] = Query(None, ge=-180, le=180),
    radius_km: float = Query(400.0, ge=50, le=3000),
    limit: int = Query(50, ge=1, le=200),
):
    """近期事件时间线（可指定中心点筛选）。"""
    center = (lat, lon) if (lat is not None and lon is not None) else None
    eng = get_eew_engine()
    events = eng.get_timeline(hours=hours, min_mag=min_mag,
                              center=center, radius_km=radius_km, limit=limit)
    return {
        'count': len(events),
        'center': center, 'radius_km': radius_km,
        'hours': hours, 'min_mag': min_mag,
        'events': events,
        'disclaimer': DISCLAIMER,
    }


@router.get('/watch')
async def alert_watch(
    top_k: int = Query(10, ge=1, le=30),
    hours: int = Query(72, ge=24, le=168, description='短临窗口(24/72小时)'),
):
    """
    短临关注区（概率性，非确定性预报）。
    优先读 generate_imminent_alert.py 产物；缺失时返回空并说明。
    """
    path = os.path.join(_DATA_DIR, 'predictions', 'tracking')
    result = None
    if os.path.isdir(path):
        cands = [f for f in os.listdir(path)
                 if f.endswith('_imminent_alert.json')]
        if cands:
            latest = sorted(cands)[-1]
            try:
                with open(os.path.join(path, latest), 'r', encoding='utf-8') as f:
                    result = json.load(f)
            except Exception as e:
                logger.warning('[ALERT] 读短临产物失败: %s', e)

    if result is None:
        return {
            'available': False,
            'note': '短临关注区产物尚未生成，请运行 generate_imminent_alert.py。',
            'disclaimer': DISCLAIMER,
        }

    watch = result.get('china_imminent', [])
    # 按窗口过滤展示（24h 优先展示 p24，72h 展示 p72）
    key = 'p24_seq' if hours <= 24 else 'p72_seq'
    watch = sorted(watch, key=lambda c: -float(c.get(key, 0)))[:top_k]
    return {
        'available': True,
        'mode': 'SHORT_TERM_PROBABILISTIC',
        'source_file': latest,
        'generated_at': result.get('generated_at'),
        'window_hours': hours,
        'sort_key': key,
        'regions': watch,
        'score_formula': result.get('score_formula'),
        'disclaimer': ('短临关注区为概率性危险性评估，非确定性地震预报；'
                       '分数仅表示相对关注优先级，不代表某场地震将被预测。'
                       + DISCLAIMER),
    }


@router.post('/refresh')
async def alert_refresh():
    """手动触发一次速报拉取与摄入。"""
    res = await asyncio.to_thread(_fetch_and_ingest)
    return {'ok': True, 'fetch': res, 'poll': dict(_POLL_STATE)}


@router.get('/aftershock')
async def alert_aftershock(
    mag: float = Query(5.8, ge=5.0, le=9.0, description='主震震级'),
    elapsed_days: float = Query(0.25, ge=0, le=365, description='主震距今多少天'),
    target_mag: float = Query(5.0, ge=4.5, le=8.0, description='关心的余震震级阈值'),
):
    """
    公众余震避险服务（独立于冻结的生产概率模型）。
    用历史同震级主震实测频率 + Omori 衰减，给出未来1/3/7/30天余震概率。
    """
    from ..core.public_aftershock import aftershock_forecast
    return aftershock_forecast(mag, elapsed_days, target_mag)


@router.get('/huining')
async def alert_huining():
    """
    会宁 M5.8 (2026-12-14 05:13) 震后公众余震跟踪。
    发震时刻固定，elapsed 按当前时刻实时计算。
    """
    from ..core.public_aftershock import aftershock_forecast
    from datetime import datetime, timedelta, timezone
    origin = datetime(2026, 12, 14, 5, 13, 0, tzinfo=timezone(timedelta(hours=8)))
    elapsed = (datetime.now(timezone.utc) - origin).total_seconds() / 86400.0
    elapsed = max(0.0, elapsed)
    r = aftershock_forecast(5.8, elapsed, 5.0)
    r['event'] = {
        'name': '甘肃白银市会宁县 M5.8 地震',
        'origin_cst': origin.isoformat(),
        'lat': 35.79, 'lon': 105.38, 'depth_km': 10.0,
        'source': '中国地震台网正式测定',
    }
    return r


@router.get('/audit')
async def alert_audit():
    """
    前兆场预测力审计结果（透明度）。
    如实公开预注册盲测的结论——包括否定结果，不隐藏、不粉饰。
    """
    result_path = os.path.join(_DATA_DIR, 'stress_blindtest_result.json')
    if not os.path.exists(result_path):
        return {'available': False, 'note': '审计尚未运行，请运行 data/stress_blindtest.py。'}
    try:
        with open(result_path, 'r', encoding='utf-8') as f:
            r = json.load(f)
    except Exception as e:
        return {'available': False, 'note': f'审计结果读取失败: {e}'}
    return {
        'available': True,
        'protocol': r.get('protocol'),
        'protocol_sha256': r.get('protocol_sha256'),
        'catalog_sha256': r.get('catalog_sha256'),
        'test_period': r.get('test_period'),
        'main_metric': {
            'lift': r.get('test', {}).get('lift'),
            'p_one_sided': r.get('test', {}).get('p_one_sided'),
        },
        'controls': {
            'cell_fixed_effect': r.get('control_A_cell_fixed_effect'),
            'spatiotemporal_permutation': r.get('control_B_spatiotemporal_permutation'),
        },
        'verdict': r.get('verdict'),
        'interpretation': r.get('interpretation'),
        'honesty_note': (
            '本系统主动对"前兆场是否有短临预测力"做了预注册盲测并公开结果。'
            '主指标显著但控制空间混淆后无时间预测力——这说明应力场只是余震密度图，'
            '不含独立的短临预测信息。我们据此不把它包装成确定性预报能力。'
        ),
    }


@router.get('/status')
async def alert_status():
    """引擎与轮询健康状态。"""
    eng = get_eew_engine()
    emsc = {}
    try:
        from ..fetchers.emsc_ws_fetcher import status as emsc_status
        emsc = emsc_status()
    except Exception:
        emsc = {'state': 'unavailable'}
    return {
        'engine': 'EEW v1.0',
        'category': 'EEW_After_Event',
        'min_alert_mag': 5.0,
        'physics': {'vp_kms': 6.0, 'vs_kms': 3.5},
        'ingested_events': len(eng._events),
        'poll': dict(_POLL_STATE),
        'emsc': emsc,
        'data_sources': {
            'CENC': '分钟级速报目录 (轮询30s)',
            'USGS': '分钟级速报目录 (轮询30s)',
            'EMSC-WS': '秒级 WebSocket 推送 (standing_order)',
        },
        'disclaimer': DISCLAIMER,
    }
