"""
EarthScope/IRIS FDSN 数据获取器
FDSN Web Service: event + station + dataselect
免费公开, 无需认证
"""
import requests
import logging
import numpy as np
from typing import List, Dict, Optional
from datetime import datetime, timedelta

from ..core.config import IRIS_FDSN_BASE, CHARACTERISTIC_SCALES
from ..core.grid import get_grid

logger = logging.getLogger(__name__)


class EarthScopeFetcher:
    """EarthScope/IRIS FDSN 数据获取器"""

    FDSN_EVENT_URL = f"{IRIS_FDSN_BASE}/event/1/query"
    FDSN_STATION_URL = f"{IRIS_FDSN_BASE}/station/1/query"

    def __init__(self):
        self.grid = get_grid()
        self._last_fetch: Dict[str, datetime] = {}

    @property
    def is_configured(self) -> bool:
        return True  # FDSN 是公开服务

    # ========== FDSN Event 查询 ==========

    def fetch_events(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        min_magnitude: float = 4.0,
        max_magnitude: Optional[float] = None,
        min_lat: float = -90,
        max_lat: float = 90,
        min_lon: float = -180,
        max_lon: float = 180,
        limit: int = 200,
    ) -> List[Dict]:
        """
        FDSN Event 查询

        Args:
            start_time: 开始时间 (UTC)
            end_time: 结束时间 (UTC)
            min_magnitude: 最小震级
            limit: 最大返回数

        Returns:
            标准事件列表 [{"id", "time", "lat", "lon", "depth", "magnitude", ...}]
        """
        if start_time is None:
            start_time = datetime.utcnow() - timedelta(days=30)
        if end_time is None:
            end_time = datetime.utcnow()

        params = {
            "format": "geojson",
            "starttime": start_time.strftime("%Y-%m-%dT%H:%M:%S"),
            "endtime": end_time.strftime("%Y-%m-%dT%H:%M:%S"),
            "minmagnitude": min_magnitude,
            "minlatitude": min_lat,
            "maxlatitude": max_lat,
            "minlongitude": min_lon,
            "maxlongitude": max_lon,
            "limit": min(limit, 200),
            "orderby": "time",
        }

        if max_magnitude:
            params["maxmagnitude"] = max_magnitude

        try:
            resp = requests.get(self.FDSN_EVENT_URL, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()

            events = []
            for feat in data.get("features", []):
                props = feat.get("properties", {})
                geom = feat.get("geometry", {})
                coords = geom.get("coordinates", [0, 0, 0])

                events.append({
                    "id": feat.get("id", props.get("ids", "")),
                    "time": props.get("time", ""),
                    "lat": float(coords[1]),
                    "lon": float(coords[0]),
                    "depth": float(coords[2]) if coords[2] else 0.0,
                    "magnitude": float(props.get("mag", 0)),
                    "mag_type": props.get("magType", ""),
                    "place": props.get("place", ""),
                    "type": props.get("type", ""),
                    "gap": props.get("gap"),
                    "rms": props.get("rms"),
                    "source": "IRIS",
                })

            logger.info(f"IRIS FDSN: {len(events)} events (M>={min_magnitude})")
            self._last_fetch["events"] = datetime.utcnow()
            return events

        except requests.exceptions.RequestException as e:
            logger.error(f"IRIS FDSN event fetch error: {e}")
            return []

    # ========== 台站元数据 ==========

    def fetch_stations(
        self,
        network: str = "*",
        station: str = "*",
        min_lat: float = -90,
        max_lat: float = 90,
        min_lon: float = -180,
        max_lon: float = 180,
        level: str = "station",
    ) -> List[Dict]:
        """
        获取地震台站元数据

        Returns:
            [{"code", "network", "lat", "lon", "elevation", "channels", ...}]
        """
        params = {
            "format": "text",
            "network": network,
            "station": station,
            "minlatitude": min_lat,
            "maxlatitude": max_lat,
            "minlongitude": min_lon,
            "maxlongitude": max_lon,
            "level": level,
        }

        try:
            resp = requests.get(self.FDSN_STATION_URL, params=params, timeout=30)
            resp.raise_for_status()

            # FDSN station text 格式解析
            stations = self._parse_station_text(resp.text)
            logger.info(f"IRIS stations: {len(stations)} found")
            self._last_fetch["stations"] = datetime.utcnow()
            return stations

        except requests.exceptions.RequestException as e:
            logger.error(f"IRIS station fetch error: {e}")
            return []

    def _parse_station_text(self, text: str) -> List[Dict]:
        """解析 FDSN station text 格式"""
        stations = []
        current = {}
        for line in text.split("\n"):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("|")
            if len(parts) < 5:
                continue

            network, code, lat, lon, elev = parts[0], parts[1], parts[2], parts[3], parts[4]
            try:
                stations.append({
                    "network": network,
                    "code": code,
                    "lat": float(lat),
                    "lon": float(lon),
                    "elevation": float(elev) if elev else 0.0,
                })
            except (ValueError, IndexError):
                continue

        return stations

    # ========== 数据转网格 ==========

    def events_to_grid(
        self,
        events: List[Dict],
        sigma_decay_km: float = 300.0,
    ) -> np.ndarray:
        """
        将地震事件转换为 0.5° 应力/应变网格

        使用高斯扩散模型
        """
        grid = np.zeros((self.grid.nlat, self.grid.nlon))

        for event in events:
            lat, lon = event["lat"], event["lon"]
            mag = event.get("magnitude", 0)

            if mag <= 0:
                continue

            i_center, j_center = self.grid.latlon_to_idx(lat, lon)

            # 影响半径随震级增大
            radius_idx = int((mag * 50) / (111.0 * 0.5))  # 度 → 网格点
            radius_idx = max(5, min(radius_idx, 60))

            i_min = max(0, i_center - radius_idx)
            i_max = min(self.grid.nlat, i_center + radius_idx + 1)
            j_min = max(0, j_center - radius_idx)
            j_max = min(self.grid.nlon, j_center + radius_idx + 1)

            for i in range(i_min, i_max):
                for j in range(j_min, j_max):
                    dlat = (i - i_center) * 0.5
                    dlon = (j - j_center) * 0.5
                    dlat_km = dlat * 111.0
                    dlon_km = dlon * 111.0 * np.cos(np.radians(lat))
                    dist_km = np.sqrt(dlat_km**2 + dlon_km**2)

                    stress = 10.0**(1.5 * mag - 4.8)
                    grid[i, j] += stress * np.exp(-dist_km**2 / sigma_decay_km**2)

        return grid

    def fetch_stress_from_events(
        self,
        days: int = 30,
        min_magnitude: float = 4.0,
    ) -> np.ndarray:
        """一键获取应力网格 (从FDSN事件)"""
        start = datetime.utcnow() - timedelta(days=days)
        events = self.fetch_events(
            start_time=start,
            min_magnitude=min_magnitude,
        )
        return self.events_to_grid(events)

    # ========== 台站覆盖网格 (用于地磁/次声波权重掩膜) ==========

    def get_station_coverage_grid(
        self,
        max_stations: int = 500,
    ) -> np.ndarray:
        """
        获取台站覆盖密度网格

        返回 (nlat, nlon) 归一化到 [0, 1] 的台站密度
        """
        stations = self.fetch_stations(level="station")
        grid = np.zeros((self.grid.nlat, self.grid.nlon))

        for st in stations[:max_stations]:
            i, j = self.grid.latlon_to_idx(st["lat"], st["lon"])
            if 0 <= i < self.grid.nlat and 0 <= j < self.grid.nlon:
                grid[i, j] += 1

        # 高斯扩散平滑
        from scipy.ndimage import gaussian_filter
        grid = gaussian_filter(grid, sigma=3)

        if grid.max() > 0:
            grid /= grid.max()

        return grid

    # ========== 综合获取 ==========

    def fetch_all(self) -> Dict[str, np.ndarray]:
        """拉取所有 EarthScope 数据"""
        logger.info("=== EarthScope 数据获取开始 ===")

        stress = self.fetch_stress_from_events(days=30, min_magnitude=4.0)
        logger.info(f"Stress grid: range=[{stress.min():.2e}, {stress.max():.2e}]")

        coverage = self.get_station_coverage_grid()
        logger.info(f"Station coverage: {coverage.sum():.1f} total density")

        logger.info("=== EarthScope 数据获取完成 ===")
        return {"stress": stress, "station_coverage": coverage}
