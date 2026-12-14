"""
USGS 地震目录数据获取器
免费公开API，无需注册
"""
import requests
import time
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import numpy as np

from ..core.config import USGS_API_BASE, USGS_REQUEST_INTERVAL
from ..core.grid import get_grid

logger = logging.getLogger(__name__)


class USGSFetcher:
    """USGS 地震事件数据获取器"""

    BASE_URL = USGS_API_BASE

    def __init__(self):
        self.last_request_time = 0
        self.grid = get_grid()

    def _rate_limit(self):
        """请求频率控制"""
        elapsed = time.time() - self.last_request_time
        if elapsed < USGS_REQUEST_INTERVAL:
            time.sleep(USGS_REQUEST_INTERVAL - elapsed)
        self.last_request_time = time.time()

    def fetch_events(self,
                     start_time: Optional[datetime] = None,
                     end_time: Optional[datetime] = None,
                     min_magnitude: float = 2.5,
                     max_magnitude: Optional[float] = None,
                     limit: int = 20000) -> List[Dict]:
        """
        获取USGS地震事件

        参数:
          start_time: 开始时间 (默认: 7天前)
          end_time: 结束时间 (默认: 现在)
          min_magnitude: 最小震级
          limit: 最大返回数
        """
        if start_time is None:
            start_time = datetime.utcnow() - timedelta(days=7)
        if end_time is None:
            end_time = datetime.utcnow()

        params = {
            'format': 'geojson',
            'starttime': start_time.strftime('%Y-%m-%dT%H:%M:%S'),
            'endtime': end_time.strftime('%Y-%m-%dT%H:%M:%S'),
            'minmagnitude': min_magnitude,
            'limit': limit,
        }

        if max_magnitude:
            params['maxmagnitude'] = max_magnitude

        self._rate_limit()

        try:
            response = requests.get(self.BASE_URL, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()

            events = []
            for feature in data.get('features', []):
                props = feature.get('properties', {})
                geom = feature.get('geometry', {})

                if geom.get('type') == 'Point':
                    coords = geom.get('coordinates', [0, 0, 0])

                    events.append({
                        'id': feature.get('id', ''),
                        'time': props.get('time', 0),
                        'updated': props.get('updated', 0),
                        'lat': coords[1],
                        'lon': coords[0],
                        'depth_km': coords[2],
                        'magnitude': props.get('mag', 0),
                        'mag_type': props.get('magType', ''),
                        'place': props.get('place', ''),
                        'type': props.get('type', ''),
                        'status': props.get('status', ''),
                        'tsunami': props.get('tsunami', 0),
                        'felt': props.get('felt', 0),
                        'sig': props.get('sig', 0),
                    })

            logger.info(f"Fetched {len(events)} events from USGS")
            return events

        except requests.exceptions.RequestException as e:
            logger.error(f"USGS API error: {e}")
            return []

    def events_to_stress_grid(self, events: List[Dict]) -> np.ndarray:
        """
        将地震事件映射到应力网格 (局部优化版)
        
        使用: σ ∝ Σ (M_i² / r_i²) 的高斯扩散模型
        M²加权放大强震信号 (M5→25 vs M3→9, 2.8x ratio)
        
        优化: 每个事件只更新 ±3° 范围内的网格点
              (sigma=50km, 300km外权重≈0, 速度提升 ~1000x)
        """
        stress_grid = np.zeros((self.grid.nlat, self.grid.nlon))
        sigma_decay = 50.0  # 影响半径 (km)

        if not events:
            return stress_grid

        # 预计算网格中心经纬度
        lat_c = self.grid.lat_centers   # (360,)
        lon_c = self.grid.lon_centers   # (720,)
        dlat_deg = self.grid.dlat       # 0.5°
        R = 6371.0

        # 影响半径: 5 x sigma_decay in degrees (~2.8°)
        n_cells = max(int(5 * sigma_decay / (dlat_deg * 111.0)) + 1, 6)

        for event in events:
            mag = event['magnitude']
            if mag <= 0:
                continue

            eq_lat = event['lat']
            eq_lon = event['lon']
            eq_lat_rad = np.radians(eq_lat)
            eq_lon_rad = np.radians(eq_lon)

            # 找到事件所在的网格索引
            lat_idx = int((eq_lat + 90) / dlat_deg)
            lon_idx = int((eq_lon + 180) / dlat_deg)

            # 只更新 ±n_cells 范围
            r0 = max(0, lat_idx - n_cells)
            r1 = min(self.grid.nlat, lat_idx + n_cells + 1)
            c0 = max(0, lon_idx - n_cells)
            c1 = min(self.grid.nlon, lon_idx + n_cells + 1)

            local_lat = lat_c[r0:r1]
            local_lon = lon_c[c0:c1]

            dlat = np.radians(local_lat[:, np.newaxis] - eq_lat)   # (nr, 1)
            dlon = np.radians(local_lon[np.newaxis, :] - eq_lon)   # (1, nc)
            a = (np.sin(dlat / 2) ** 2 +
                 np.cos(eq_lat_rad) * np.cos(np.radians(local_lat[:, np.newaxis])) *
                 np.sin(dlon / 2) ** 2)
            distance_km = 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

            weight = mag ** 2 * np.exp(-distance_km ** 2 / (2 * sigma_decay ** 2))
            stress_grid[r0:r1, c0:c1] += weight

        return stress_grid

    def get_current_stress_field(self) -> np.ndarray:
        """获取当前应力场"""
        events = self.fetch_events()
        return self.events_to_stress_grid(events)

    def get_historical_events(self, days: int = 30) -> List[Dict]:
        """获取历史地震事件 (用于回测)"""
        start = datetime.utcnow() - timedelta(days=days)
        return self.fetch_events(start_time=start, min_magnitude=4.0)
