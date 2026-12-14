"""
0.5° x 0.5° 全球网格系统
支持坐标映射、梯度计算、涡旋中心检测
"""
import numpy as np
from .config import (
    GRID_RESOLUTION, LAT_RANGE, LON_RANGE,
    GRID_LAT_POINTS, GRID_LON_POINTS, GRID_TOTAL_POINTS
)


class Grid:
    """全球规则网格 (可配置分辨率: 0.5°/0.25°/0.1°)"""

    def __init__(self, resolution: float = None):
        self.dlat = resolution if resolution is not None else GRID_RESOLUTION
        self.dlon = self.dlat
        self.nlat = int(180.0 / self.dlat)
        self.nlon = int(360.0 / self.dlon)
        self.ntotal = self.nlat * self.nlon

        # 网格中心点坐标
        self.lat_centers = np.linspace(
            LAT_RANGE[0] + self.dlat / 2,
            LAT_RANGE[1] - self.dlat / 2,
            self.nlat
        )
        self.lon_centers = np.linspace(
            LON_RANGE[0] + self.dlon / 2,
            LON_RANGE[1] - self.dlon / 2,
            self.nlon
        )

        # 网格矩阵 (纬度, 经度)
        self.lat_grid, self.lon_grid = np.meshgrid(
            self.lat_centers, self.lon_centers, indexing='ij'
        )

    def latlon_to_idx(self, lat: float, lon: float) -> tuple:
        """将经纬度转换为网格索引"""
        lat_idx = int((lat - LAT_RANGE[0]) / self.dlat)
        lon_idx = int((lon - LON_RANGE[0]) / self.dlon)

        lat_idx = max(0, min(self.nlat - 1, lat_idx))
        lon_idx = max(0, min(self.nlon - 1, lon_idx))

        return lat_idx, lon_idx

    def idx_to_latlon(self, lat_idx: int, lon_idx: int) -> tuple:
        """将网格索引转换为经纬度"""
        lat = self.lat_centers[lat_idx]
        lon = self.lon_centers[lon_idx]
        return lat, lon

    def compute_gradient(self, field: np.ndarray) -> tuple:
        """
        计算标量场的梯度 ∇Y (度/网格步长, 与 Y₀ 校准匹配)
        
        梯度单位: Δfield / degree
        Y₀=0.1 按此单位校准
        """
        grad_lat = np.gradient(field, self.dlat, axis=0)
        grad_lon = np.gradient(field, self.dlat, axis=1)
        return grad_lat, grad_lon

    def compute_curl(self, vec_lat: np.ndarray, vec_lon: np.ndarray) -> np.ndarray:
        """
        计算矢量场的旋度 (用于涡旋中心检测)
        vec_lat, vec_lon: 矢量场的两个分量
        返回: curl (标量, 仅垂直分量)
        """
        d_lat_rad = np.radians(self.dlat)
        d_lon_rad = np.radians(self.dlon)
        R = 6371.0

        dvec_lon_dlat = np.gradient(vec_lon, d_lat_rad * R, axis=0)
        dvec_lat_dlon = np.gradient(vec_lat, d_lat_rad * R, axis=1)

        # 对纬度变化的修正: d(vec*cosθ)/dθ
        lat_rad = np.radians(self.lat_centers)
        cos_lat = np.cos(lat_rad[:, np.newaxis])

        curl = (dvec_lon_dlat - dvec_lat_dlon / cos_lat)

        return curl

    def find_vortex_centers(self, edf_field: np.ndarray, threshold: float = 0.3) -> list:
        """
        涡旋中心定位法 (震中定位)
        在EDF场中检测局部极小值涡旋中心

        原理: 震中位于|∇E|最大的区域的涡旋中心
        """
        grad_lat, grad_lon = self.compute_gradient(edf_field)
        curl = self.compute_curl(grad_lat, grad_lon)

        # 找|curl|的局部极大值
        from scipy.ndimage import maximum_filter

        curl_abs = np.abs(curl)
        local_max = maximum_filter(curl_abs, size=3)

        # 筛选: 局部极大值且超过阈值
        mask = (curl_abs == local_max) & (curl_abs > threshold * np.max(curl_abs))

        centers = []
        for i in range(self.nlat):
            for j in range(self.nlon):
                if mask[i, j]:
                    lat, lon = self.idx_to_latlon(i, j)
                    centers.append({
                        'lat': float(lat),
                        'lon': float(lon),
                        'curl': float(curl[i, j]),
                        'edf': float(edf_field[i, j]),
                        'lat_idx': i,
                        'lon_idx': j,
                    })

        # 按curl强度排序
        centers.sort(key=lambda x: abs(x['curl']), reverse=True)

        return centers


# 全局单例
_grid_instance = None


def get_grid(resolution: float = None) -> Grid:
    """获取全局网格实例 (resolution=None使用config默认值)"""
    global _grid_instance
    if resolution is not None and _grid_instance is not None:
        # 分辨率变更时重建网格
        if abs(_grid_instance.dlat - resolution) > 1e-6:
            _grid_instance = Grid(resolution)
    if _grid_instance is None:
        _grid_instance = Grid(resolution)
    return _grid_instance
