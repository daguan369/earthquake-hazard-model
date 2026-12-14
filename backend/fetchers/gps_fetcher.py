"""
GPS地壳应变数据获取器 — Nevada Geodetic Lab (NGL)

数据源:
  - 台站列表: https://geodesy.unr.edu/NGLStationPages/DataHoldings.txt
  - 时间序列: https://geodesy.unr.edu/gps_timeseries/IGS20/tenv3/IGS20/{STATION}.tenv3
  - 长期速度: https://geodesy.unr.edu/velocities/midas.IGS14.txt

处理流程:
  1. 获取全球台站列表, 筛选地震活跃区(±60°纬度)
  2. 下载MIDAS长期速度场作为背景
  3. 抓取近90天位移时序, 计算与背景的偏差
  4. IDW空间插值到360×720网格 → 应变速率异常场
"""
import numpy as np
import json
import os
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from scipy.ndimage import gaussian_filter

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent.parent / 'data'
CACHE_DIR = DATA_DIR / 'cache'
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# URL模板
STATION_LIST_URL = "https://geodesy.unr.edu/NGLStationPages/DataHoldings.txt"
TENV3_URL = "https://geodesy.unr.edu/gps_timeseries/IGS20/tenv3/IGS20/{station}.tenv3"
MIDAS_URL = "https://geodesy.unr.edu/velocities/midas.IGS14.txt"

class GPSFetcher:
    """GPS位移数据获取与应变率计算"""

    def __init__(self, cache_days: int = 7):
        self.cache_days = cache_days
        self._station_cache: Optional[List[dict]] = None
        self._velocity_cache: Optional[Dict[str, dict]] = None

    # ====================================================================
    # 台站列表
    # ====================================================================

    def get_station_list(self, force_refresh: bool = False) -> List[dict]:
        """获取全球GPS台站列表, 筛选地震活跃区"""
        cache_file = CACHE_DIR / "gps_stations.json"

        if not force_refresh and cache_file.exists():
            age = datetime.now() - datetime.fromtimestamp(cache_file.stat().st_mtime)
            if age.days < self.cache_days:
                with open(cache_file, 'r') as f:
                    stations = json.load(f)
                logger.info(f"[GPS] 从缓存加载 {len(stations)} 个台站")
                return stations

        logger.info("[GPS] 下载全球台站列表...")
        import urllib.request

        try:
            with urllib.request.urlopen(STATION_LIST_URL, timeout=60) as resp:
                lines = resp.read().decode('utf-8').strip().split('\n')

            stations = []
            for line in lines[1:]:  # 跳过表头
                parts = line.split()
                if len(parts) < 10:
                    continue
                try:
                    sta_id = parts[0]
                    lat = float(parts[1])
                    lon = float(parts[2])
                    height = float(parts[3])
                    dt_end_str = parts[9]

                    # 只保留地震活跃纬度带 (±60°)
                    if abs(lat) > 60:
                        continue

                    # 只保留近年有数据的台站
                    try:
                        dt_end = datetime.strptime(dt_end_str, "%Y-%m-%d")
                        if dt_end < datetime.now() - timedelta(days=365):
                            continue
                    except:
                        pass

                    stations.append({
                        'id': sta_id, 'lat': lat, 'lon': lon, 'height': height,
                        'dt_end': dt_end_str
                    })
                except (ValueError, IndexError):
                    continue

            # 降采样: 地震活跃区每个2°格保留1个台站以减少下载量
            filtered = self._spatial_subsample(stations, grid_deg=2.0)

            with open(cache_file, 'w') as f:
                json.dump(filtered, f)
            logger.info(f"[GPS] {len(stations)} 台站 → 降采样为 {len(filtered)} 个 (2°格)")
            return filtered

        except Exception as e:
            logger.warning(f"[GPS] 台站列表下载失败: {e}, 尝试缓存...")
            if cache_file.exists():
                with open(cache_file, 'r') as f:
                    return json.load(f)
            return []

    def _spatial_subsample(self, stations: List[dict], grid_deg: float = 2.0) -> List[dict]:
        """空间降采样: 每个格点保留1个台站"""
        grid = {}
        for s in stations:
            lat_bin = int(s['lat'] / grid_deg)
            lon_bin = int(s['lon'] / grid_deg)
            key = (lat_bin, lon_bin)
            # 保留最新结束日期的台站
            if key not in grid or s.get('dt_end', '') > grid[key].get('dt_end', ''):
                grid[key] = s
        return list(grid.values())

    # ====================================================================
    # 长期速度场
    # ====================================================================

    def get_velocity_field(self, force_refresh: bool = False) -> Dict[str, dict]:
        """获取MIDAS长期速度场 (mm/yr, ENU)"""
        cache_file = CACHE_DIR / "gps_velocities.json"

        if not force_refresh and cache_file.exists():
            age = datetime.now() - datetime.fromtimestamp(cache_file.stat().st_mtime)
            if age.days < 30:  # 月度更新即可
                with open(cache_file, 'r') as f:
                    vels = json.load(f)
                logger.info(f"[GPS] 从缓存加载 {len(vels)} 个台站速度")
                return vels

        logger.info("[GPS] 下载MIDAS长期速度场...")
        import urllib.request

        try:
            with urllib.request.urlopen(MIDAS_URL, timeout=120) as resp:
                lines = resp.read().decode('utf-8').strip().split('\n')

            velocities = {}
            for line in lines:
                parts = line.split()
                if len(parts) < 12:
                    continue
                try:
                    sta_id = parts[0]
                    e_vel = float(parts[7])   # mm/yr
                    n_vel = float(parts[8])
                    u_vel = float(parts[9])
                    e_sig = float(parts[10])
                    n_sig = float(parts[11])
                    u_sig = float(parts[12])
                    velocities[sta_id] = {
                        'e_vel': e_vel, 'n_vel': n_vel, 'u_vel': u_vel,
                        'e_sig': e_sig, 'n_sig': n_sig, 'u_sig': u_sig,
                    }
                except (ValueError, IndexError):
                    continue

            with open(cache_file, 'w') as f:
                json.dump(velocities, f)
            logger.info(f"[GPS] 加载 {len(velocities)} 个台站的长期速度")
            return velocities

        except Exception as e:
            logger.warning(f"[GPS] 速度场下载失败: {e}")
            if cache_file.exists():
                with open(cache_file, 'r') as f:
                    return json.load(f)
            return {}

    # ====================================================================
    # 位移时序
    # ====================================================================

    def fetch_displacement_anomalies(self,
                                     stations: Optional[List[dict]] = None,
                                     lookback_days: int = 90,
                                     max_stations: int = 500) -> np.ndarray:
        """
        计算GPS位移速率异常场

        返回: (360, 720) 应变率异常场 (mm/yr 等价应力)
        """
        if stations is None:
            stations = self.get_station_list()

        velocities = self.get_velocity_field()

        # 优先选有长期速度的台站
        stations_with_vel = [s for s in stations if s['id'] in velocities]
        if len(stations_with_vel) > max_stations:
            import random
            random.seed(42)
            stations_with_vel = random.sample(stations_with_vel, max_stations)

        logger.info(f"[GPS] 计算 {len(stations_with_vel)} 个台站的位移异常...")

        anomaly_points = []
        import urllib.request

        for i, s in enumerate(stations_with_vel[:max_stations]):
            try:
                url = TENV3_URL.format(station=s['id'])
                with urllib.request.urlopen(url, timeout=5) as resp:
                    data = resp.read().decode('utf-8')

                lines = data.strip().split('\n')
                if len(lines) < 30:  # 至少30天数据
                    continue

                # 解析最近lookback_days的位移
                recent = []
                for line in lines[1:]:
                    parts = line.split()
                    if len(parts) < 18:
                        continue
                    try:
                        date_str = parts[1]  # YYMMMDD
                        dt = datetime.strptime(date_str, "%y%b%d")
                        east = float(parts[13])   # _east(m)
                        north = float(parts[15])  # _north(m)
                        up = float(parts[17])     # __up(m)
                        recent.append((dt, east, north, up))
                    except (ValueError, IndexError):
                        continue

                if len(recent) < 10:
                    continue

                # 只取最近lookback_days
                cutoff = datetime.now() - timedelta(days=lookback_days)
                recent = [(t, e, n, u) for t, e, n, u in recent if t > cutoff]
                if len(recent) < 7:
                    continue

                # 计算实际位移速率 (mm/yr)
                t0, e0, n0, u0 = recent[0]
                t1, e1, n1, u1 = recent[-1]
                dt_yr = (t1 - t0).days / 365.25
                if dt_yr < 0.01:
                    continue

                e_rate = (e1 - e0) * 1000 / dt_yr  # m→mm, →mm/yr
                n_rate = (n1 - n0) * 1000 / dt_yr
                u_rate = (u1 - u0) * 1000 / dt_yr

                # 长期背景速度
                v = velocities.get(s['id'], {})
                bg_e = v.get('e_vel', 0)
                bg_n = v.get('n_vel', 0)
                bg_u = v.get('u_vel', 0)

                # 异常 = 近期速率 - 长期背景
                e_anom = e_rate - bg_e
                n_anom = n_rate - bg_n
                u_anom = u_rate - bg_u

                # 合成的水平应变异常指标 (标量)
                strain_anomaly = np.sqrt(e_anom**2 + n_anom**2) + abs(u_anom) * 0.5

                # 只保留显著异常 (>5 mm/yr)
                if strain_anomaly > 0.1:
                    anomaly_points.append({
                        'lat': s['lat'], 'lon': s['lon'],
                        'anomaly': strain_anomaly,
                        'e_anom': e_anom, 'n_anom': n_anom, 'u_anom': u_anom,
                    })

            except Exception:
                continue

        logger.info(f"[GPS] {len(anomaly_points)} 个台站有显著位移异常")

        # 空间插值到360×720网格
        strain_field = self._interpolate_to_grid(anomaly_points)

        return strain_field

    def _interpolate_to_grid(self, points: List[dict], nlat: int = 360, nlon: int = 720) -> np.ndarray:
        """IDW空间插值: 离散台站→全球网格"""
        field = np.zeros((nlat, nlon))
        if not points:
            return field

        weights = np.zeros((nlat, nlon))
        lat_c = np.linspace(-89.75, 89.75, nlat)
        lon_c = np.linspace(-179.75, 179.75, nlon)

        for p in points:
            lat_p, lon_p = p['lat'], p['lon']
            anomaly = p['anomaly']

            # 高斯权重: sigma=500km
            for i in range(nlat):
                dlat = (lat_c[i] - lat_p) * 111.0  # km
                for j in range(nlon):
                    dlon = (lon_c[j] - lon_p) * 111.0 * np.cos(np.radians(lat_p))
                    dist = np.sqrt(dlat**2 + dlon**2)
                    if dist < 2000:  # 2000km影响半径
                        w = np.exp(-dist**2 / (2 * 500**2))
                        field[i, j] += anomaly * w
                        weights[i, j] += w

        # 归一化
        mask = weights > 0
        field[mask] /= weights[mask]

        # 平滑
        field = gaussian_filter(field, sigma=2.0)

        # log压缩 + 归一化到 [0, 100] 范围, 防止大值饱和EDF
        field = np.log1p(field.clip(min=0))
        if field.max() > 0:
            field = field / field.max() * 100.0

        return field.astype(np.float32)

    # ====================================================================
    # 缓存管理
    # ====================================================================

    def get_cached_strain_field(self, max_age_hours: int = 24) -> Optional[np.ndarray]:
        """获取缓存的应变场 (避免重复下载)"""
        cache_file = CACHE_DIR / 'gps_strain.npy'
        if cache_file.exists():
            age = datetime.now() - datetime.fromtimestamp(cache_file.stat().st_mtime)
            if age.total_seconds() < max_age_hours * 3600:
                field = np.load(cache_file)
                logger.info(f"[GPS] 加载缓存应变场: range=[{field.min():.2f}, {field.max():.2f}]")
                return field
        return None

    def save_strain_field(self, field: np.ndarray):
        """保存应变场到缓存"""
        np.save(CACHE_DIR / 'gps_strain.npy', field)
        logger.info(f"[GPS] 应变场已缓存: range=[{field.min():.2f}, {field.max():.2f}]")


# 全局单例
_gps_fetcher: Optional[GPSFetcher] = None

def get_gps_fetcher() -> GPSFetcher:
    global _gps_fetcher
    if _gps_fetcher is None:
        _gps_fetcher = GPSFetcher()
    return _gps_fetcher
