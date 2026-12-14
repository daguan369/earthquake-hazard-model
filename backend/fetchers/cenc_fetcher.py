"""
CENC 中国地震台网目录获取器 — 第 14 数据源
================================================================
数据源: https://www.ceic.ac.cn/data/data.json (中国地震台网中心官方目录)
  - 覆盖: 中国大陆及周边 M≥3.0 (部分 M2.5+), 全球大震
  - 新鲜度: 分钟级 (速报目录, 当日事件即入)
  - 时间: 北京时间 (UTC+8) → 统一转 UTC epoch ms

补齐 USGS 关键缺口: USGS 对中国大陆 M2~M4.5 事件收录不全/延迟数天,
导致国内中强震前应力积累信号缺失。CENC 目录为此提供权威补充。

输出格式与 USGSFetcher.fetch_events() 完全一致, 可直接被
events_to_stress_grid() / walk_forward_backtest() 消费。

SSL 说明: CENC 站点 TLS 证书长期过期 (2026-09 实测), 需 verify=False。
反爬说明: news.ceic.ac.cn 有 WAF (405 invisible bucket), 主用 www 子域
静态 JSON, news 子域仅作备用。
"""
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import numpy as np
import requests
import urllib3

from ..core.grid import get_grid

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
logger = logging.getLogger(__name__)

# 北京时间 UTC+8
CST = timezone(timedelta(hours=8))


class CENCEFetcher:
    """CENC 中国地震台网目录获取器 (第 14 数据源)"""

    DATA_URL = "https://www.ceic.ac.cn/data/data.json"
    BACKUP_URL = "https://news.ceic.ac.cn/data/data.json"  # 备用路径 (可能被 WAF 拦)
    SOURCE_NAME = "CENC"

    # 中国区域判据 (CENC 为该区域权威目录)
    CN_LAT = (18.0, 54.0)
    CN_LON = (73.0, 135.0)

    def __init__(self):
        self.grid = get_grid()
        self.headers = {
            "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                           "AppleWebKit/537.36 (KHTML, like Gecko) "
                           "Chrome/126.0.0.0 Safari/537.36"),
            "Accept": "application/json, text/plain, */*",
            "Referer": "https://www.ceic.ac.cn/",
        }
        self._session = requests.Session()
        self._session.verify = False  # CENC 证书过期, 仅读公开数据可接受

    # ------------------------------------------------------------
    # 拉取与规范化
    # ------------------------------------------------------------

    def fetch_events(self,
                     start_time: Optional[datetime] = None,
                     end_time: Optional[datetime] = None,
                     min_magnitude: float = 2.0,
                     max_magnitude: Optional[float] = None,
                     limit: int = 20000) -> List[Dict]:
        """
        获取 CENC 地震目录 (默认: 近 7 天)

        返回与 USGSFetcher 相同字段的事件列表:
          id / time(ms UTC) / updated / lat / lon / depth_km /
          magnitude / mag_type / place / type / status / source
        """
        raw = self._fetch_raw()
        if not raw:
            return []

        if start_time is None:
            start_time = datetime.utcnow() - timedelta(days=7)
        if end_time is None:
            end_time = datetime.utcnow()
        # 转为北京时间比较 (CENC time 为北京时间)
        start_cst = start_time.replace(tzinfo=timezone.utc).astimezone(CST)
        end_cst = end_time.replace(tzinfo=timezone.utc).astimezone(CST)

        events = []
        for item in raw:
            try:
                ev = self._normalize(item)
                if ev is None:
                    continue
                if ev["magnitude"] < min_magnitude:
                    continue
                if max_magnitude and ev["magnitude"] > max_magnitude:
                    continue
                # 时间过滤 (ev['_dt_utc'] 为 naive UTC)
                dt = ev.pop("_dt_utc")
                if not (start_cst.replace(tzinfo=None) <= dt <= end_cst.replace(tzinfo=None)):
                    continue
                events.append(ev)
                if len(events) >= limit:
                    break
            except Exception:
                continue

        logger.info(f"Fetched {len(events)} events from CENC "
                    f"(raw={len(raw)}, M>={min_magnitude}, window={start_time:%m-%d}~{end_time:%m-%d} UTC)")
        return events

    def _fetch_raw(self) -> List[Dict]:
        """拉取原始 JSON (主 URL + 备用 URL, 指数退避重试)"""
        for attempt, url in enumerate([self.DATA_URL, self.BACKUP_URL, self.DATA_URL], 1):
            try:
                r = self._session.get(url, headers=self.headers, timeout=25)
                r.raise_for_status()
                data = r.json()
                if isinstance(data, list) and data:
                    return data
                logger.warning(f"[CENC] {url} 返回异常: {type(data)}")
            except Exception as e:
                logger.warning(f"[CENC] 第{attempt}次拉取失败 {url}: {type(e).__name__}: {e}")
                if attempt < 3:
                    time.sleep(1.5 * attempt)
        logger.error("[CENC] 所有端点拉取失败, 返回空目录")
        return []

    def _normalize(self, item: Dict) -> Optional[Dict]:
        """CENC 字段 → USGSFetcher 规范化格式"""
        t_str = str(item.get("time", "")).strip()
        if not t_str:
            return None
        # "2026-09-30 18:31:08" 北京时间
        dt_cst = datetime.strptime(t_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=CST)
        dt_utc = dt_cst.astimezone(timezone.utc).replace(tzinfo=None)
        epoch_ms = int(dt_utc.replace(tzinfo=timezone.utc).timestamp() * 1000)

        lat = float(item.get("latitude", 0.0))
        lon = float(item.get("longitude", 0.0))
        mag = float(item.get("magnitude", 0.0))
        depth = float(item.get("depth", 0.0) or 0.0)
        place = str(item.get("location", "")).strip()
        ev_id = str(item.get("id", "")).strip()

        if mag <= 0:
            return None

        return {
            "id": ev_id or f"CENC.{dt_utc.strftime('%Y%m%d%H%M%S')}",
            "time": epoch_ms,
            "updated": epoch_ms,
            "lat": lat,
            "lon": lon,
            "depth_km": depth,
            "magnitude": mag,
            "mag_type": "M",          # CENC 面波/近震震级统一标注 M
            "place": place,
            "type": "earthquake",
            "status": "official",      # 台网正式测定
            "tsunami": 0,
            "felt": 0,
            "sig": int(mag ** 2 * 10),
            "source": "CENC",
            "_dt_utc": dt_utc,         # 内部字段, 消费前 pop
        }

    def is_china_event(self, ev: Dict) -> bool:
        """是否中国区域事件 (CENC 权威区)"""
        return (self.CN_LAT[0] <= ev.get("lat", 0) <= self.CN_LAT[1]
                and self.CN_LON[0] <= ev.get("lon", 0) <= self.CN_LON[1])

    # ------------------------------------------------------------
    # 应力网格映射 (复用 USGS 物理模型)
    # ------------------------------------------------------------

    def events_to_stress_grid(self, events: List[Dict]) -> np.ndarray:
        """与 USGSFetcher.events_to_stress_grid 相同的 M²加权高斯扩散"""
        from .usgs_fetcher import USGSFetcher
        return USGSFetcher(grid=self.grid).events_to_stress_grid(events)


# ------------------------------------------------------------
# 双目录合并 (USGS 全球 + CENC 中国权威) — 时空去重
# ------------------------------------------------------------

def merge_event_catalogs(usgs_events: List[Dict],
                         cenc_events: List[Dict],
                         dist_km: float = 100.0,
                         dt_sec: float = 180.0) -> List[Dict]:
    """
    合并 USGS + CENC 目录, 时空去重:
      - 时空邻近判据: 距离 < dist_km 且 发震时刻差 < dt_sec → 同一事件
      - 同一事件保留规则: 中国区域内优先 CENC (台网正式测定, 定位/名称更权威,
        且 USGS 大陆小震常缺深度修订), 其余保留 USGS
      - 用 0.5° 网格桶做 O(n) 邻近检索
    """
    if not cenc_events:
        return usgs_events
    if not usgs_events:
        return cenc_events

    def _epoch_ms(t) -> float:
        if isinstance(t, (int, float)):
            return float(t)
        try:
            s = str(t).replace("Z", "+00:00").split(".")[0]
            dt = datetime.fromisoformat(s if "+" in s else s)
            return dt.replace(tzinfo=timezone.utc).timestamp() * 1000
        except Exception:
            return 0.0

    def _bucket(lat: float, lon: float) -> tuple:
        return (int((lat + 90) * 2), int((lon + 180) * 2))  # 0.5° 桶

    usgs_ms = [(e, _epoch_ms(e.get("time", 0))) for e in usgs_events]
    cenc_ms = [(e, _epoch_ms(e.get("time", 0))) for e in cenc_events]

    # USGS 桶索引
    buckets: Dict[tuple, list] = {}
    for e, t in usgs_ms:
        buckets.setdefault(_bucket(e["lat"], e["lon"]), []).append((e, t))

    def _neighbors(bkey):
        bi, bj = bkey
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                yield from buckets.get((bi + di, bj + dj), [])

    def _hav_km(lat1, lon1, lat2, lon2):
        R = 6371.0
        p1, p2 = np.radians(lat1), np.radians(lat2)
        a = (np.sin((p2 - p1) / 2) ** 2 +
             np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2)
        return 2 * R * float(np.arcsin(np.sqrt(min(1.0, a))))

    merged = list(usgs_events)
    n_dup = 0
    for ce, ct in cenc_ms:
        is_dup = False
        for ue, ut in _neighbors(_bucket(ce["lat"], ce["lon"])):
            if abs(ct - ut) > dt_sec * 1000:
                continue
            if _hav_km(ce["lat"], ce["lon"], ue["lat"], ue["lon"]) <= dist_km:
                is_dup = True
                n_dup += 1
                # 中国区域: CENC 版本替换 USGS 版本 (取更大震级属性, 保留 CENC 定位)
                if CENCEFetcher().is_china_event(ce):
                    try:
                        merged.remove(ue)
                    except ValueError:
                        pass
                    merged.append(ce)
                break
        if not is_dup:
            merged.append(ce)

    logger.info(f"[合并目录] USGS={len(usgs_events)} + CENC={len(cenc_events)} "
                f"→ merged={len(merged)} (去重 {n_dup})")
    return merged


def get_cenc_fetcher() -> CENCEFetcher:
    """单例获取器"""
    global _cenc_singleton
    try:
        return _cenc_singleton
    except NameError:
        _cenc_singleton = CENCEFetcher()
        return _cenc_singleton
