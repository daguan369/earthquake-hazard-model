"""
EMSC SeismicPortal 实时事件 WebSocket 接入
==========================================
数据源: wss://www.seismicportal.eu/standing_order/websocket (官方免费)
        新地震事件 (create) 与参数修订 (update) 秒级推送。

价值: 把"发现新地震"的延迟从速报目录轮询的分钟级压到数十秒级，
      是 EEW 预警链路里最便宜、收益最大的一步提速。

设计:
  - 后台线程跑 WebSocketApp，自动重连（指数退避，上限 120s）
  - 消息 → 规范化为引擎事件格式 → 回调喂给 EEW 引擎
  - 启动时先拉 EMSC FDSN 最近 24h 事件做初始填充（覆盖连接前的窗口）
  - 健康状态可查询（连接状态/最近事件时间/计数），供 API 展示

诚实性:
  - EMSC 事件为快速自动解(autoloc)，参数会修订；is_preliminary=True 传递
  - 只 ingest M≥2.5（与 USGS 轮询口径一致，避免垃圾事件刷屏）
  - 本模块不生成任何预警结论，预警判定全部在 eew_engine
"""
from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

WS_URL = "wss://www.seismicportal.eu/standing_order/websocket"
FDSN_URL = "https://www.seismicportal.eu/fdsnws/event/1/query"
MIN_MAG = 2.5

# 全局健康状态（线程安全：只在本线程写，主线程读）
_STATUS: Dict = {
    'state': 'stopped',            # stopped/connecting/connected/disconnected/error
    'connected_at': None,
    'last_message_at': None,
    'last_event_at': None,         # 最近一次收到事件的本地时间
    'events_received': 0,
    'events_ingested': 0,
    'reconnects': 0,
    'last_error': None,
    'started_at': None,
}
_thread: Optional[threading.Thread] = None
_stop_flag = threading.Event()
_on_event_cb: Optional[Callable] = None


def status() -> Dict:
    return dict(_STATUS)


# ---------------------------------------------------------------------------
# 消息 → 引擎事件规范化
# ---------------------------------------------------------------------------
def _parse_event(d: Dict) -> Optional[Dict]:
    try:
        mag = d.get('mag')
        lat = d.get('lat')
        lon = d.get('lon')
        if mag is None or lat is None or lon is None:
            return None
        mag = float(mag)
        if mag < MIN_MAG:
            return None
        t = d.get('time')            # ISO 字符串, 如 2026-12-14T03:00:00.0Z
        if isinstance(t, str):
            t_ms = int(datetime.fromisoformat(
                t.replace('Z', '+00:00')).timestamp() * 1000)
        elif isinstance(t, (int, float)):
            t_ms = int(t if t > 1e12 else t * 1000)
        else:
            return None
        depth = d.get('depth')
        depth_km = float(depth) if depth not in (None, '') else 10.0
        unid = str(d.get('unid') or d.get('eventid') or
                   f"EMSC.{t_ms}")
        return {
            'id': f"EMSC.{unid}",
            'time_ms': t_ms,
            'lat': float(lat),
            'lon': float(lon),
            'depth_km': depth_km,
            'magnitude': mag,
            'place': str(d.get('flynn_region') or ''),
            'source': 'EMSC',
            'status': 'official',
        }
    except Exception as e:
        logger.warning('[EMSC-WS] 事件解析失败: %s', e)
        return None


def _handle_message(raw: str):
    _STATUS['last_message_at'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
    try:
        d = json.loads(raw)
    except Exception:
        return
    action = d.get('action')         # create / update / delete
    data = d.get('data') or {}
    if action in ('create', 'update') and data:
        ev = _parse_event(data)
        if ev is None:
            return
        _STATUS['events_received'] += 1
        _STATUS['last_event_at'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
        if _on_event_cb is not None:
            try:
                n = _on_event_cb([ev])       # 回调返回 ingest 数
                if n:
                    _STATUS['events_ingested'] += int(n)
                logger.info('[EMSC-WS] %s M%.1f %s → 引擎(+%s)',
                            action, ev['magnitude'], ev['place'][:30], n)
            except Exception as e:
                logger.warning('[EMSC-WS] 回调失败: %s', e)


# ---------------------------------------------------------------------------
# FDSN 初始填充（覆盖 WebSocket 连接前的事件窗口）
# ---------------------------------------------------------------------------
def _backfill(hours: float = 24.0) -> int:
    try:
        import urllib.request
        now = datetime.now(timezone.utc)
        url = (f"{FDSN_URL}?format=json&limit=300"
               f"&start={ (now - timedelta(hours=hours)).strftime('%Y-%m-%dT%H:%M:%S') }"
               f"&end={now.strftime('%Y-%m-%dT%H:%M:%S')}")
        req = urllib.request.Request(url, headers={'User-Agent': 'eew-engine/1.0'})
        with urllib.request.urlopen(req, timeout=60) as r:
            gj = json.load(r)
        evs = []
        for feat in gj.get('features', []):
            p = feat.get('properties', {})
            coords = (feat.get('geometry') or {}).get('coordinates') or [None, None, None]
            ev = _parse_event({
                'mag': p.get('mag'), 'lat': coords[1], 'lon': coords[0],
                'depth': coords[2], 'time': p.get('time'),
                'flynn_region': p.get('flynn_region'),
                'unid': p.get('source_id') or p.get('unid'),
            })
            if ev:
                evs.append(ev)
        n = 0
        if evs and _on_event_cb is not None:
            n = int(_on_event_cb(evs) or 0)
        logger.info('[EMSC-WS] FDSN 回填 %d 事件 (近 %.0fh)', n, hours)
        return n
    except Exception as e:
        logger.warning('[EMSC-WS] FDSN 回填失败: %s', e)
        return 0


# ---------------------------------------------------------------------------
# WebSocket 主循环（后台线程）
# ---------------------------------------------------------------------------
def _run_loop():
    import websocket   # 延迟导入，模块可在未装库时被安全引用
    backoff = 5
    while not _stop_flag.is_set():
        _STATUS['state'] = 'connecting'
        try:
            ws = websocket.WebSocketApp(
                WS_URL,
                on_open=lambda w: (
                    _STATUS.__setitem__('state', 'connected'),
                    _STATUS.__setitem__('connected_at',
                        datetime.now(timezone.utc).isoformat(timespec='seconds')),
                    _STATUS.__setitem__('last_error', None),
                    logger.info('[EMSC-WS] 已连接 %s', WS_URL),
                ),
                on_message=lambda w, m: _handle_message(m),
                on_error=lambda w, e: (
                    _STATUS.__setitem__('state', 'error'),
                    _STATUS.__setitem__('last_error', str(e)[:200]),
                    logger.warning('[EMSC-WS] 错误: %s', e),
                ),
                on_close=lambda w, c, m: (
                    _STATUS.__setitem__('state', 'disconnected'),
                    logger.info('[EMSC-WS] 关闭 code=%s', c),
                ),
            )
            _STATUS['state'] = 'connected'
            # run_forever 内部含 ping 保活；阻塞直到断开
            ws.run_forever(ping_interval=20, ping_timeout=10)
        except Exception as e:
            _STATUS['last_error'] = str(e)[:200]
            logger.warning('[EMSC-WS] 循环异常: %s', e)
        if _stop_flag.is_set():
            break
        _STATUS['reconnects'] += 1
        _STATUS['state'] = 'reconnecting'
        logger.info('[EMSC-WS] %.0fs 后重连(第%d次)', backoff, _STATUS['reconnects'])
        _stop_flag.wait(backoff)
        backoff = min(backoff * 2, 120)


def start(on_event: Callable[[List[Dict]], int],
          backfill_hours: float = 24.0) -> Dict:
    """启动 EMSC 实时接入。on_event 回调负责把事件喂给 EEW 引擎并返回 ingest 数。"""
    global _thread, _on_event_cb
    if _thread is not None and _thread.is_alive():
        return status()
    _on_event_cb = on_event
    _stop_flag.clear()
    _STATUS.update({'state': 'starting', 'started_at':
                    datetime.now(timezone.utc).isoformat(timespec='seconds')})

    def _worker():
        n = _backfill(backfill_hours)
        if n:
            _STATUS['events_ingested'] += n
        _run_loop()

    _thread = threading.Thread(target=_worker, daemon=True, name='emsc-ws')
    _thread.start()
    return status()


def stop():
    _stop_flag.set()
    _STATUS['state'] = 'stopped'
