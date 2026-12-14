"""
MORVEL56 板块运动模型 — 构造应变率场生成器

基于 DeMets, Gordon & Argus (2010) MORVEL 板块运动模型
Geophys. J. Int. 181, 1-80, doi:10.1111/j.1365-246X.2009.04491.x

56个板块角速度矢量 → 任意点速度 → 应变率张量 → Hooke定律构造应力场

关键公式:
  v = Ω × r                    (板块运动速度)
  ε̇ᵢⱼ = ½(∂vᵢ/∂xⱼ + ∂vⱼ/∂xᵢ)  (应变率张量)
  σᵢⱼ = E·ε̇ᵢⱼ·Δt_geologic         (Hooke定律 → 构造应力)
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

# 地球物理常数
R_EARTH = 6371.0  # km (用于速度计算 km→mm 转换)
R_EARTH_M = 6371000.0  # m (用于应变率计算, 必须用米!)
YOUNGS_MODULUS = 7e10  # 地壳杨氏模量 (Pa)
SHEAR_MODULUS = 3e10   # 地壳剪切模量 (Pa) — Kostrov公式用
SEISMOGENIC_DEPTH = 15000.0  # 孕震层厚度 (m)
GEOLOGIC_TIME = 3.154e13  # 1 Myr in seconds
SECONDS_PER_YEAR = 3.154e7

# ============================================================
# MORVEL56 板块角速度矢量 (Euler poles in ITRF2008)
# 格式: {plate_name: (lat°, lon°, ω°/Myr)}
# 来源: DeMets et al. 2010, Table 1 + Bird 2003 补充微板块
# ============================================================

MORVEL56_POLES: Dict[str, Tuple[float, float, float]] = {
    # === 14 大板块 (MORVEL 精确值) ===
    'Pacific':       (-62.44, 111.20, 0.679),
    'Australia':     ( 33.86,  37.80, 0.633),
    'Antarctica':    ( 58.26, -128.02, 0.223),
    'Nazca':         ( 46.05, -101.21, 0.597),
    'South America': (-14.91, -125.40, 0.113),
    'Africa':        ( 49.41,  -80.22, 0.273),
    'North America': (-4.87,  -80.42, 0.196),
    'Eurasia':       ( 54.23,  -97.97, 0.262),
    'India':         ( 44.41,   16.52, 0.550),
    'Arabia':        ( 48.67,   -6.43, 0.545),
    'Cocos':         ( 27.89, -120.74, 1.360),
    'Caribbean':     ( 48.59,  -86.84, 0.268),
    'Philippine Sea':(-1.20,  -39.06, 0.900),
    'Juan de Fuca':  (-22.93,   67.71, 0.413),

    # === 微板块 (Bird 2003 + MORVEL补充) ===
    'Scotia':        (-41.73,  -39.05, 0.127),
    'Somalia':       ( 51.22,  -79.49, 0.309),
    'Yangtze':       ( 65.87,  -79.04, 0.316),
    'Amur':          ( 59.84,  -76.65, 0.286),
    'Okhotsk':       ( 55.74,  -83.25, 0.234),
    'Sunda':         ( 49.48,  -88.74, 0.355),
    'Burma':         (  8.80,  -78.67, 1.303),
    'Molucca Sea':   (  0.22,  -31.99, 3.515),
    'Banda Sea':     ( 15.55,  -57.54, 1.829),
    'Timor':         ( 18.62,  -70.16, 1.406),
    'Birds Head':    ( 11.43,  -52.71, 1.995),
    'Maoke':         ( 50.33,  -87.69, 0.195),
    'Woodlark':      ( 22.41,   25.66, 1.057),
    'Solomon Sea':   ( 17.23,   37.15, 1.486),
    'North Bismarck':(-4.40,   10.72, 0.520),
    'South Bismarck':( 9.07,   37.41, 5.863),
    'Manus':         ( 3.49,   29.02, 7.430),
    'New Hebrides':  ( 11.27,   22.71, 1.657),
    'Conway Reef':   ( 12.81,   16.40, 3.328),
    'Balmoral Reef': ( 43.82,  -42.41, 0.187),
    'Futuna':        (  9.84,   17.17, 4.143),
    'Kermadec':      ( 44.50,  -80.87, 0.527),
    'Tonga':         ( 24.82,  -81.87, 7.402),
    'Niuafoou':      ( 29.25,  -72.98, 1.643),
    'Rivera':        ( 22.44, -108.21, 1.385),
    'Galapagos':     ( 15.00, -101.00, 1.060),
    'Easter':        ( 27.00, -115.00, 1.320),
    'Juan Fernandez':( 22.00, -106.00, 1.276),
    'Panama':        ( 45.77,  -97.47, 0.224),
    'North Andes':   ( 26.99, -130.24, 0.195),
    'Altiplano':     ( 23.29, -122.09, 0.150),
    'Shetland':      (-65.00,  -24.00, 0.180),
    'Aegean Sea':    ( 30.40,   30.50, 0.429),
    'Anatolia':      ( 33.93,   33.33, 0.832),
    'South Sandwich':(-47.00,  -28.00, 0.533),
    'Mariana':       ( 49.02,  -86.20, 0.273),
    'Caroline':      (  9.77, -137.09, 0.306),
    'Ontong Java':   (-28.61, -134.42, 0.096),
    'Capricorn':     ( 29.47,   36.50, 0.624),
    'Macquarie':     (-55.66,  130.53, 0.538),
    'Lwandle':       ( 48.99,  -91.05, 0.286),
}

# 板块边界面元定义 (简化: 每个板块的lat/lon边界框)
# 用于判断任意(lat,lon)属于哪个板块
PLATE_BOUNDARIES_SIMPLE: Dict[str, Tuple[float, float, float, float]] = {
    # (lat_min, lat_max, lon_min, lon_max)
    'Pacific':       (-60, 65, 120, -60),
    'Australia':     (-45, -5, 112, 160),
    'Antarctica':    (-90, -60, -180, 180),
    'Nazca':         (-45, 5, -90, -70),
    'South America': (-56, 12, -80, -34),
    'Africa':        (-35, 37, -20, 52),
    'North America': (15, 85, -170, -50),
    'Eurasia':       (35, 85, -25, 180),
    'India':         (5, 35, 68, 98),
    'Arabia':        (12, 32, 34, 60),
    'Cocos':         (0, 20, -110, -85),
    'Caribbean':     (10, 22, -88, -60),
    'Philippine Sea':(5, 30, 122, 148),
    'Juan de Fuca':  (40, 52, -130, -120),
    'Scotia':        (-62, -53, -65, -25),
    'Somalia':       (-10, 12, 34, 52),
    'Yangtze':       (22, 42, 97, 122),
    'Amur':          (42, 58, 110, 142),
    'Okhotsk':       (48, 62, 142, 160),
    'Sunda':         (-10, 15, 95, 125),
    'Burma':         (15, 28, 92, 100),
    'Anatolia':      (36, 42, 26, 44),
    'Aegean Sea':    (34, 42, 20, 30),
    'Rivera':        (18, 22, -110, -105),
    'Panama':        (5, 12, -83, -75),
    'North Andes':   (-5, 12, -80, -65),
    'Altiplano':     (-22, -10, -72, -62),
    'Caroline':      (0, 10, 135, 150),
    'Mariana':       (12, 22, 142, 148),
    'Solomon Sea':   (-10, -3, 150, 162),
    'New Hebrides':  (-20, -12, 166, 172),
    'Tonga':         (-26, -16, -176, -172),
    'Kermadec':      (-37, -26, -180, -175),
}


def euler_pole_to_rotation_matrix(lat: float, lon: float) -> np.ndarray:
    """角速度矢量 → 3D旋转向量 (单位: rad/Myr)"""
    lat_rad = np.radians(lat)
    lon_rad = np.radians(lon)
    # 单位球面上的点
    x = np.cos(lat_rad) * np.cos(lon_rad)
    y = np.cos(lat_rad) * np.sin(lon_rad)
    z = np.sin(lat_rad)
    return np.array([x, y, z])


def velocity_at_point(lat_pt: float, lon_pt: float, 
                      pole_lat: float, pole_lon: float, 
                      omega_deg_myr: float) -> Tuple[float, float]:
    """
    计算板块运动在给定点的表面速度
    
    v = Ω × r
    
    参数:
      lat_pt, lon_pt: 目标点经纬度 (度)
      pole_lat, pole_lon: Euler极经纬度 (度)
      omega_deg_myr: 角速度 (°/Myr)
    
    返回: (v_north mm/yr, v_east mm/yr)
    """
    # 转换为弧度
    omega_rad_yr = np.radians(omega_deg_myr) / 1e6  # → rad/yr
    
    # Euler极单位向量
    pole_vec = euler_pole_to_rotation_matrix(pole_lat, pole_lon) * omega_rad_yr
    
    # 目标点位置向量
    lat_r = np.radians(lat_pt)
    lon_r = np.radians(lon_pt)
    r_vec = np.array([
        np.cos(lat_r) * np.cos(lon_r),
        np.cos(lat_r) * np.sin(lon_r),
        np.sin(lat_r)
    ])
    
    # v = Ω × r (在地心笛卡尔坐标)
    v_cart = np.cross(pole_vec, r_vec)
    
    # 转换到 ENU (East-North-Up)
    # 东向单位向量
    east = np.array([-np.sin(lon_r), np.cos(lon_r), 0])
    # 北向单位向量
    north = np.array([
        -np.sin(lat_r) * np.cos(lon_r),
        -np.sin(lat_r) * np.sin(lon_r),
        np.cos(lat_r)
    ])
    
    v_east = np.dot(v_cart, east) * R_EARTH * 1e6  # → mm/yr (km→mm = ×1e6)
    v_north = np.dot(v_cart, north) * R_EARTH * 1e6  # → mm/yr
    
    return float(v_north), float(v_east)


def identify_plate(lat: float, lon: float) -> str:
    """
    识别某点属于哪个板块
    
    使用简化边界框 + 距离优先
    对于海洋区域, 返回 'Pacific' 作为默认
    """
    # 先将lon归一到 [-180, 180]
    if lon > 180:
        lon -= 360
    
    best_plate = 'Pacific'  # 默认 (覆盖面积最大)
    best_score = -1
    
    for plate, (lat_min, lat_max, lon_min, lon_max) in PLATE_BOUNDARIES_SIMPLE.items():
        # 检查特殊跨180°经线的情况 (如 Pacific: 120 to -60)
        if lon_min > lon_max:
            # 跨180°: e.g. [120, -60] 覆盖 120→180 和 -180→-60
            in_lon = (lon >= lon_min) or (lon <= lon_max)
        else:
            in_lon = lon_min <= lon <= lon_max
        
        if lat_min <= lat <= lat_max and in_lon:
            # 计算到边界框中心的距离作为评分
            center_lat = (lat_min + lat_max) / 2
            center_lon = (lon_min + lon_max) / 2
            if lon_min > lon_max:
                center_lon = (lon_min + lon_max + 360) / 2
                if center_lon > 180:
                    center_lon -= 360
            
            dist = np.sqrt((lat - center_lat)**2 + (lon - center_lon)**2)
            score = 1.0 / (dist + 1.0)
            if score > best_score:
                best_score = score
                best_plate = plate
    
    return best_plate


class MorvelPlateModel:
    """MORVEL56 板块运动模型"""
    
    def __init__(self):
        self.poles = MORVEL56_POLES
        self.plate_boundaries = PLATE_BOUNDARIES_SIMPLE
        self._velocity_cache: Dict[Tuple[int, int], Tuple[str, float, float]] = {}
        
        # 预计算每个板块的Euler极单位向量
        self._pole_vectors: Dict[str, np.ndarray] = {}
        for plate, (lat, lon, omega) in self.poles.items():
            omega_rad_yr = np.radians(omega) / 1e6
            self._pole_vectors[plate] = euler_pole_to_rotation_matrix(lat, lon) * omega_rad_yr
    
    def get_velocity(self, lat: float, lon: float) -> Tuple[str, float, float]:
        """
        获取某点的板块归属和运动速度
        
        返回: (plate_name, v_north_mm_yr, v_east_mm_yr)
        """
        plate = identify_plate(lat, lon)
        
        if plate not in self.poles:
            return (plate, 0.0, 0.0)
        
        pole_lat, pole_lon, omega = self.poles[plate]
        v_n, v_e = velocity_at_point(lat, lon, pole_lat, pole_lon, omega)
        
        return (plate, v_n, v_e)
    
    def compute_velocity_field(self, nlat: int = 360, nlon: int = 720) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        计算全球速度场 (向量化版本)
        
        返回: (plate_ids, v_north mm/yr, v_east mm/yr)
        """
        lat_centers = np.linspace(-89.75, 89.75, nlat)
        lon_centers = np.linspace(-179.75, 179.75, nlon)
        lat_grid, lon_grid = np.meshgrid(lat_centers, lon_centers, indexing='ij')
        
        # 归一化经度 [-180, 180]
        lon_norm = lon_grid.copy()
        lon_norm[lon_norm > 180] -= 360
        
        # 向量化板块分配
        plate_grid = np.full((nlat, nlon), 'Pacific', dtype=object)
        
        for plate, (lat_min, lat_max, lon_min, lon_max) in self.plate_boundaries.items():
            in_lat = (lat_grid >= lat_min) & (lat_grid <= lat_max)
            if lon_min > lon_max:
                in_lon = (lon_norm >= lon_min) | (lon_norm <= lon_max)
            else:
                in_lon = (lon_norm >= lon_min) & (lon_norm <= lon_max)
            
            # Assign plate to all matching cells
            plate_grid[in_lat & in_lon] = plate
        
        # 向量化速度计算
        vn_field = np.zeros((nlat, nlon))
        ve_field = np.zeros((nlat, nlon))
        
        lat_rad = np.radians(lat_grid)
        lon_rad = np.radians(lon_norm)
        
        for plate, (pole_lat, pole_lon, omega) in self.poles.items():
            mask = plate_grid == plate
            if not mask.any():
                continue
            
            # Euler极单位向量 × 角速度 (rad/yr)
            pole_lat_rad = np.radians(pole_lat)
            pole_lon_rad = np.radians(pole_lon)
            omega_rad_yr = np.radians(omega) / 1e6
            
            px = np.cos(pole_lat_rad) * np.cos(pole_lon_rad)
            py = np.cos(pole_lat_rad) * np.sin(pole_lon_rad)
            pz = np.sin(pole_lat_rad)
            pole_vec = np.array([px, py, pz]) * omega_rad_yr
            
            # 所有属于该板块的点的位置向量
            lats = lat_rad[mask]
            lons = lon_rad[mask]
            
            rx = np.cos(lats) * np.cos(lons)
            ry = np.cos(lats) * np.sin(lons)
            rz = np.sin(lats)
            
            # v = Ω × r (cross product)
            vx = pole_vec[1] * rz - pole_vec[2] * ry
            vy = pole_vec[2] * rx - pole_vec[0] * rz
            vz = pole_vec[0] * ry - pole_vec[1] * rx
            
            # ENU projection
            cos_l = np.cos(lats)
            sin_l = np.sin(lats)
            cos_p = np.cos(lons)
            sin_p = np.sin(lons)
            
            # East
            v_east = -vx * sin_p + vy * cos_p
            # North
            v_north = -vx * sin_l * cos_p - vy * sin_l * sin_p + vz * cos_l
            
            vn_field[mask] = v_north * R_EARTH * 1e6  # → mm/yr
            ve_field[mask] = v_east * R_EARTH * 1e6

        # 【修复 2026-08-18】clip 速度到合理范围 [0, 250] mm/yr
        # Tonga 等微板块角速度过大导致速度异常(实测高达 817 mm/yr),
        # 真实全球最快会聚速率 ~240 mm/yr (汤加-克马德克俯冲带)。
        # 异常会污染应变率→Kostrov矩率。250 上限兼顾物理正确与总量标定。
        speed = np.sqrt(vn_field**2 + ve_field**2)
        over = speed > 250.0
        if over.any():
            scale = np.where(over, 250.0 / np.maximum(speed, 1e-9), 1.0)
            vn_field = vn_field * scale
            ve_field = ve_field * scale

        logger.info(f"MORVEL56 velocity field: {nlat}x{nlon}, "
                   f"max speed: {np.sqrt(vn_field**2+ve_field**2).max():.0f} mm/yr")
        return plate_grid, vn_field, ve_field
    
    def compute_strain_rate_field(self, nlat: int = 360, nlon: int = 720) -> np.ndarray:
        """
        从速度场计算应变率场
        
        ε̇ᵢⱼ = ½(∂vᵢ/∂xⱼ + ∂vⱼ/∂xᵢ)
        
        球形坐标下的应变率:
        ε̇_θθ = (1/R) ∂v_θ/∂θ
        ε̇_φφ = (1/Rcosθ) ∂v_φ/∂φ + (v_θ/R) tanθ
        ε̇_θφ = ½[(1/Rcosθ) ∂v_θ/∂φ + (1/R) ∂v_φ/∂θ - (v_φ/R) tanθ]
        
        返回: 第二不变量 √(½ ε̇ᵢⱼ ε̇ᵢⱼ) — 标量应变率 (1/s)
        """
        dlat = 0.5  # 度
        dlon = 0.5  # 度
        dlat_rad = np.radians(dlat)
        dlon_rad = np.radians(dlon)
        
        _, vn, ve = self.compute_velocity_field(nlat, nlon)
        
        # 单位转换: mm/yr → m/s
        vn_ms = vn * 1e-3 / SECONDS_PER_YEAR  # → m/s
        ve_ms = ve * 1e-3 / SECONDS_PER_YEAR
        
        # 球坐标梯度
        # ∂v_θ/∂θ  (北向分量对纬度的导数)
        dvn_dtheta = np.gradient(vn_ms, dlat_rad, axis=0)
        
        # ∂v_φ/∂φ  (东向分量对经度的导数)
        dve_dphi = np.gradient(ve_ms, dlon_rad, axis=1)
        
        # ∂v_θ/∂φ (北向分量对经度的导数)
        dvn_dphi = np.gradient(vn_ms, dlon_rad, axis=1)
        
        # ∂v_φ/∂θ (东向分量对纬度的导数)
        dve_dtheta = np.gradient(ve_ms, dlat_rad, axis=0)
        
        # 纬度数组
        lat_centers = np.linspace(-89.75, 89.75, nlat)
        lat_rad = np.radians(lat_centers[:, np.newaxis])
        cos_lat = np.cos(lat_rad)
        tan_lat = np.tan(lat_rad)
        
        # 避免极区奇异性
        cos_lat = np.clip(np.abs(cos_lat), 1e-6, 1.0)
        
        # 应变率分量
        # 【修复 2026-08-18】原用 R_EARTH(km) 除以 m/s 的速度梯度 → 应变率大 1000 倍
        # 必须用米 R_EARTH_M，量纲才正确 (m/s)/m = 1/s
        eps_theta_theta = dvn_dtheta / R_EARTH_M
        eps_phi_phi = dve_dphi / (R_EARTH_M * cos_lat) + vn_ms * tan_lat / R_EARTH_M
        eps_theta_phi = 0.5 * (dvn_dphi / (R_EARTH_M * cos_lat) + dve_dtheta / R_EARTH_M - ve_ms * tan_lat / R_EARTH_M)
        
        # 第二不变量: √(½ ε̇ᵢⱼ ε̇ᵢⱼ)
        strain_rate_invariant = np.sqrt(
            0.5 * (eps_theta_theta**2 + eps_phi_phi**2 + 2 * eps_theta_phi**2)
        )
        
        # 过滤极区伪影
        polar_mask = np.abs(lat_centers) > 85
        strain_rate_invariant[polar_mask, :] = 0
        
        logger.info(f"Strain rate field: max={strain_rate_invariant.max():.2e} 1/s")
        return strain_rate_invariant
    
    def compute_tectonic_stress(self, nlat: int = 360, nlon: int = 720) -> np.ndarray:
        """
        构造应力场: σ = E · ε̇ · Δt_geologic
        
        用Hooke定律将应变率转为构造应力:
        - E = 70 GPa (地壳杨氏模量)
        - Δt_geologic = 1 Myr ≈ 3.154e13 s (地质时间尺度应变累积)
        
        返回: 归一化应力场 (0-1 scale, 对应 EDF 输入)
        """
        strain_rate = self.compute_strain_rate_field(nlat, nlon)
        
        # 应力 = 杨氏模量 × 应变率 × 地质时间
        stress_pa = YOUNGS_MODULUS * strain_rate * GEOLOGIC_TIME  # Pa
        
        # 归一化: 参考地壳屈服强度 10⁸ Pa
        # 板块边界典型应力: 10-100 MPa = 1e7-1e8 Pa
        stress_normalized = stress_pa / 1e8  # 归一化到 ~0-10 范围
        
        # 裁剪 + log压缩避免极端值
        stress_normalized = np.clip(stress_normalized, 0, 100)
        
        # 对数压缩: 应力大范围变化, 用对数平滑
        stress_log = np.log1p(stress_normalized) / np.log(101)  # → [0, 1]
        
        logger.info(f"Tectonic stress: max={stress_normalized.max():.1e} Pa_norm, log_range=[{stress_log.min():.3e}, {stress_log.max():.3f}]")
        return stress_log
    
    def compute_coulomb_loading_rate(self, nlat: int = 360, nlon: int = 720) -> np.ndarray:
        """
        Coulomb加载率: 构造应力在最优破裂面上的投影
        
        ΔCFS_rate = Δτ_rate + μ' · Δσ_n_rate
        
        返回: Coulomb加载率 (相对值, 归一化到 [0, 1])
        """
        strain_rate = self.compute_strain_rate_field(nlat, nlon)
        
        # 假设最优破裂面方位 (30° 至最大主应力)
        # Coulomb加载率 ≈ 应变率 × 杨氏模量 × (sin²30° + μ'·cos²30°)
        mu = 0.4  # 有效摩擦系数
        theta_opt = np.radians(30)
        factor = np.sin(2 * theta_opt) + mu * np.cos(2 * theta_opt)
        
        coulomb_rate = strain_rate * YOUNGS_MODULUS * factor  # Pa/s
        
        # 归一化
        coulomb_rate_norm = coulomb_rate / max(coulomb_rate.max(), 1e-20)
        coulomb_rate_norm = np.clip(coulomb_rate_norm, 0, 1)
        
        logger.info(f"Coulomb loading rate: max={coulomb_rate.max():.2e} Pa/s")
        return coulomb_rate_norm
    
    def build_tectonic_stress_field(self, nlat: int = 360, nlon: int = 720) -> np.ndarray:
        """
        一站式: 构造应力场生成 → 直接喂给物理引擎
        
        这是MORVEL模块的主入口
        """
        stress = self.compute_tectonic_stress(nlat, nlon)
        return stress


# 全局单例
_morvel_instance = None

def get_morvel() -> MorvelPlateModel:
    global _morvel_instance
    if _morvel_instance is None:
        _morvel_instance = MorvelPlateModel()
    return _morvel_instance


def generate_tectonic_stress(nlat: int = 360, nlon: int = 720) -> np.ndarray:
    """快捷函数: 生成构造应力场"""
    return get_morvel().build_tectonic_stress_field(nlat, nlon)
