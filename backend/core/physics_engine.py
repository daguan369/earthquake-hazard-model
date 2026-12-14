"""
存在度物理引擎 v5.0 — 三层真实数据注入 + 空间自适应权重 + 扩展接口

v5.0 新增:
  1. 空间自适应PCA权重: 分构造区域（俯冲带/板内/洋中脊/克拉通）
  2. 可配置网格分辨率 (default 0.5°, 可升级0.25°或0.1°)
  3. EDF交叉项接口: 源间耦合矩阵 (当前零初始化)
  4. 神经网络残差接口: EDF_corrected = EDF_physics * (1 + NN_residual)
  5. 3D深度维度接口: depth_layers可配置

v4.1 已有:
  1. 时间积分EDF: E(t) = E(t-Δt)·exp(-j·|∇σ|²/Y₀·Δt)
  2. 动态平衡演化: σ_{k+1} = σ_k + α[j(σ'-σ_k) - σ_k²/σ₀]·Δt
  3. Coulomb应力转移 + QFaults断层约束
  4. 多源PCA融合: 全息对偶权重
  5. dE/dt前兆加速检测 + 因果验证
"""

import numpy as np
from scipy.ndimage import gaussian_filter, laplace
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Tuple, Optional
from collections import deque
import logging

from .config import J, Y0, DT, FUSION_WEIGHTS, CHARACTERISTIC_SCALES, DEEP_QUAKE_WEIGHT
from .grid import get_grid, Grid

logger = logging.getLogger(__name__)

# 物理常数
J = 1.6065
Y0_FIELD = 10.0
SIGMA_0 = 1e8  # 地壳屈服强度 (Pa)
MU_PRIME = 0.4  # 有效摩擦系数

class PhysicalEngine:
    """存在度物理引擎 v5.0 — 空间自适应权重 + 扩展接口"""

    # 构造区域定义 (用于空间自适应权重)
    TECTONIC_REGIONS = {
        'subduction': {
            'description': '环太平洋俯冲带 (Ring of Fire)',
            'lat_range': (-60, 60),     # 纬度范围
            'lon_polygons': [            # 经度-纬度多边形近似
                # 西太平洋: 日本-菲律宾-印尼-新西兰
                [(120, 180), (-30, 60)],
                # 东太平洋: 阿拉斯加-北美西海岸-中南美-智利
                [(-180, -60), (-60, 60)],
            ],
            'default_weights': {
                'stress': 0.35, 'geomagnetic': 0.22, 'fluid': 0.15,
                'thermal': 0.10, 'infrasound': 0.08, 'gps_strain': 0.10,
            }
        },
        'intraplate': {
            'description': '板内活动区 (阿尔卑斯-喜马拉雅带/东非裂谷/板内断层)',
            'lat_range': (-40, 55),
            'lon_polygons': [
                # 阿尔卑斯→喜马拉雅→中国→东南亚
                [(-10, 140), (25, 55)],
                # 东非裂谷
                [(30, 55), (-15, 15)],
            ],
            'default_weights': {
                'stress': 0.25, 'geomagnetic': 0.15, 'fluid': 0.12,
                'thermal': 0.13, 'infrasound': 0.15, 'gps_strain': 0.20,
            }
        },
        'ridge': {
            'description': '洋中脊 (Mid-Atlantic/East Pacific/Indian)',
            'lat_range': (-60, 60),
            'lon_polygons': [
                # 大西洋中脊 (经度 -30 到 -10)
                [(-40, -10), (-60, 60)],
                # 东太平洋海隆 (经度 -120 到 -100)
                [(-120, -95), (-60, 30)],
                # 印度洋洋中脊
                [(55, 75), (-40, 0)],
            ],
            'default_weights': {
                'stress': 0.20, 'geomagnetic': 0.18, 'fluid': 0.22,
                'thermal': 0.18, 'infrasound': 0.12, 'gps_strain': 0.10,
            }
        },
        'craton': {
            'description': '稳定克拉通/板块内部 (其余区域)',
            # 默认覆盖未被其他区域定义的网格点
            'default_weights': {
                'stress': 0.22, 'geomagnetic': 0.20, 'fluid': 0.10,
                'thermal': 0.16, 'infrasound': 0.22, 'gps_strain': 0.10,
            }
        },
    }

    # EDF交叉项耦合矩阵 (零初始化, 真实数据接入后通过梯度下降学习)
    # c_ij: 源i和源j之间的耦合强度
    # 对角项=1.0 (自身), 非对角项=0.0 (无耦合, 待学习)
    EDF_CROSS_TERMS = None  # Will be initialized as identity matrix

    # 网格分辨率 (0.5° default, 可动态升级到0.25°或0.1°)
    GRID_RESOLUTION = 0.5

    # 深度层数 (1 = 2D地表, >1 = 3D体网格)
    DEPTH_LAYERS = 1

    def __init__(self, load_real_data: bool = True):
        self.grid = get_grid(self.GRID_RESOLUTION)
        self.j = J
        self.y0 = Y0_FIELD
        self.data_layers_active: Dict[str, bool] = {
            'morvel': False, 'qfaults': False, 'cmt': False
        }

        nlat = self.grid.nlat
        nlon = self.grid.nlon
        nd = max(1, self.DEPTH_LAYERS)

        # 物理场 (优先用真实数据初始化, 支持3D深度维度)
        initial_stress = np.zeros((nlat, nlon))
        if load_real_data:
            initial_stress = self._init_morvel_stress()
        
        self.fields: Dict[str, np.ndarray] = {
            'stress': initial_stress,
            'geomagnetic': np.zeros((nlat, nlon)),
            'fluid': np.zeros((nlat, nlon)),
            'thermal': np.zeros((nlat, nlon)),
            'infrasound': np.zeros((nlat, nlon)),
            'gps_strain': np.zeros((nlat, nlon)),
            # === 量子传感器预留 ===
            'quantum_gravity': np.zeros((nlat, nlon)),
            'quantum_magnetic': np.zeros((nlat, nlon)),
            # === 未来传感器预留 ===
            'electromagnetic_anomaly': np.zeros((nlat, nlon)),
            'borehole_strain': np.zeros((nlat, nlon)),
            'geochemical': np.zeros((nlat, nlon)),
            'acoustic_emission': np.zeros((nlat, nlon)),
            'ionospheric_tec': np.zeros((nlat, nlon)),
        }

        # === 核心修正 1: 时间积分EDF状态 ===
        self.accumulated_edf = np.ones((nlat, nlon))  # E(t) — 论文(1.1)
        self.accumulated_stress_grad2 = np.zeros((nlat, nlon))  # ∫|∇σ|²dt
        self.time_steps = 0
        self.edf_history = deque(maxlen=168)  # 7天×24小时

        # P0-1: 30天长期EDF通道 — 用于检测短期偏离长期趋势
        self.accumulated_edf_30d = np.ones((nlat, nlon))
        self.accumulated_stress_grad2_30d = np.zeros((nlat, nlon))
        self.edf_history_30d = deque(maxlen=720)  # 30天×24小时

        # === 核心修正 2: 动态平衡状态 ===
        self.equilibrium_stress = np.zeros((nlat, nlon))  # σ' (理想态)

        # === 核心修正 3: Coulomb应力状态 ===
        self.coulomb_field = np.zeros((nlat, nlon))
        self.recent_large_quakes: List[Dict] = []  # 近期M5+事件
        self.cmt_events_cache: List[Dict] = []  # CMT震源机制缓存
        
        # P0-2: 90天加权Coulomb应力场 — 半衰期90天指数衰减
        # 3D深度接口 (DEPTH_LAYERS>1 时字段变为3D数组, 当前=1保持2D)
        self.depth_layers = nd

        self.coulomb_field_90d = np.zeros((nlat, nlon))
        self.coulomb_decay_90d = 0.992  # 每步衰减0.8%, 90天半衰期 ≈ (0.992)^90 ≈ 0.5
        
        # === 核心修正 4: 断层数据 ===
        self.fault_mask: Optional[np.ndarray] = None  # 活动断层mask
        self.fault_slip_rates: Optional[np.ndarray] = None
        self.fault_hazard: Optional[np.ndarray] = None
        
        # P1: 深源地震区mask — 俯冲带深部 (>100km)
        self.deep_quake_mask: Optional[np.ndarray] = None
        self.deep_quake_depth: Optional[np.ndarray] = None
        
        # 融合权重 (PCA自适应)
        self.weights = dict(FUSION_WEIGHTS)
        self.weight_history = deque(maxlen=50)
        
        # 验证统计
        self.verification_stats = {'total': 0, 'passed': 0}
        
        # 预加载断层数据 + 深源地震mask
        if load_real_data:
            self._init_qfaults()
            self._init_coulomb_cache()
            self._init_deep_quake_mask()  # 加载预计算Coulomb场
    
    # ============================================================
    # 数据层初始化
    # ============================================================
    
    def _init_coulomb_cache(self):
        """Layer 3: 加载预计算的Coulomb应力场缓存"""
        try:
            import os
            cache_path = os.path.join(
                os.path.dirname(__file__), '..', '..', 'data', 'cache', 'coulomb_cmt_field.npy')
            if os.path.exists(cache_path):
                self.coulomb_field_90d = np.load(cache_path)
                self.data_layers_active['cmt'] = True
                logger.info(f"[CMT Layer-3] Coulomb cache loaded: "
                           f"max={self.coulomb_field_90d.max():.2f}, "
                           f"nonzero={(self.coulomb_field_90d>0).sum()} cells")
            else:
                logger.debug("[CMT Layer-3] No cache found, will compute on demand")
        except Exception as e:
            logger.debug(f"[CMT Layer-3] Cache load skipped: {e}")
    
    def _init_deep_quake_mask(self):
        """P1: 加载深源地震区mask (俯冲带>100km)"""
        try:
            import os
            mask_path = os.path.join(
                os.path.dirname(__file__), '..', '..', 'data', 'cache', 'deep_quake_mask.npy')
            depth_path = os.path.join(
                os.path.dirname(__file__), '..', '..', 'data', 'cache', 'deep_quake_depth.npy')
            
            if os.path.exists(mask_path):
                self.deep_quake_mask = np.load(mask_path)
                if os.path.exists(depth_path):
                    self.deep_quake_depth = np.load(depth_path)
                nz = (self.deep_quake_mask > 0.01).sum()
                logger.info(f"[P1 DeepQuake] Mask loaded: {nz} cells, max depth={self.deep_quake_depth.max():.0f}km")
            else:
                logger.debug("[P1 DeepQuake] No mask cache found")
        except Exception as e:
            logger.debug(f"[P1 DeepQuake] Load skipped: {e}")
    
    def _init_morvel_stress(self) -> np.ndarray:
        """Layer 1: MORVEL56 构造应变率 → 背景构造应力场"""
        try:
            from .morvel import generate_tectonic_stress
            stress = generate_tectonic_stress(self.grid.nlat, self.grid.nlon)
            self.data_layers_active['morvel'] = True
            logger.info(f"[MORVEL Layer-1] Tectonic stress injected: "
                       f"range=[{stress.min():.3f}, {stress.max():.3f}]")
            return stress
        except Exception as e:
            logger.warning(f"[MORVEL Layer-1] Failed, using zero: {e}")
            return np.zeros((self.grid.nlat, self.grid.nlon))
    
    def _init_qfaults(self):
        """Layer 2: USGS QFaults → 高分辨率断层mask"""
        try:
            from .qfaults import get_qfault_grid
            mask, hazard = get_qfault_grid(self.grid.nlat, self.grid.nlon)
            self.fault_mask = mask
            self.fault_hazard = hazard
            self.data_layers_active['qfaults'] = True
            logger.info(f"[QFaults Layer-2] Fault mask: {mask.sum()} cells "
                       f"({mask.sum()/self.grid.nlat/self.grid.nlon*100:.1f}% of globe)")
        except Exception as e:
            logger.warning(f"[QFaults Layer-2] Failed, using fallback: {e}")
            self.load_fault_data()  # 回退到手绘四边形
    
    def init_cmt_stress(self, events: List[Dict] = None) -> bool:
        """Layer 3: Global CMT → 真实Coulomb应力场"""
        try:
            from .coulomb_cmt import compute_accumulated_coulomb, get_cmt_catalog
            
            if events is None:
                events = get_cmt_catalog('2000-01-01', min_magnitude=5.5)
            
            self.cmt_events_cache = events
            
            if events:
                self.coulomb_field = compute_accumulated_coulomb(events, self.grid.nlat, self.grid.nlon)
                self.data_layers_active['cmt'] = True
                logger.info(f"[CMT Layer-3] {len(events)} events processed, "
                           f"Coulomb field: max={abs(self.coulomb_field).max():.3f}")
                return True
        except Exception as e:
            logger.warning(f"[CMT Layer-3] Failed: {e}")
        
        return False
        
    # ============================================================
    # 核心修正 1: 时间积分EDF — 论文公式(1.1)
    # ============================================================
    
    def accumulate_edf(self, stress_field: np.ndarray, dt: float = 1.0) -> np.ndarray:
        """
        论文公式(1.1): E(t) = exp(-j · ∫₀ᵗ |∇σ(τ)|² / σ₀² dτ)
        
        离散化: E(t+Δt) = E(t) · exp(-j · |∇σ(t)|² / σ₀² · Δt)
        
        这是论文和之前实现的最大区别:
        - 之前: E = exp(-j·|∇σ|²) — 只看当前瞬间
        - 论文: E = exp(-j·∫|∇σ|²dt) — 看整个时间累积
        """
        # 计算当前应力梯度
        gl, gn = self.grid.compute_gradient(stress_field)
        grad2 = gl**2 + gn**2
        
        # 累积梯度平方 (物理意义: 总应变能密度)
        self.accumulated_stress_grad2 += grad2 * dt
        self.time_steps += 1
        
        # 时间积分EDF
        # 特征尺度: 论文用σ₀=10⁸Pa, Y₀=10.0, 归一化后为 Y₀_norm
        sigma_scale = CHARACTERISTIC_SCALES.get('stress_s0', 50.0)
        self.accumulated_edf = np.exp(-self.j * self.accumulated_stress_grad2 / (sigma_scale ** 2))
        self.accumulated_edf = np.clip(self.accumulated_edf, 1e-30, 1.0)
        
        # 存入历史用于dE/dt检测
        self.edf_history.append(self.accumulated_edf.copy())
        
        # P0-1: 30天长期通道 — 更慢的累积, 更大的特征尺度
        sigma_scale_30d = sigma_scale * 3.0  # 长期累积用更大尺度, 过滤短期噪声
        self.accumulated_stress_grad2_30d += grad2 * dt * 0.3  # 30天累积权重降低(平滑)
        self.accumulated_edf_30d = np.exp(-self.j * self.accumulated_stress_grad2_30d / (sigma_scale_30d ** 2))
        self.accumulated_edf_30d = np.clip(self.accumulated_edf_30d, 1e-30, 1.0)
        self.edf_history_30d.append(self.accumulated_edf_30d.copy())
        
        return self.accumulated_edf
    
    def compute_dedt(self) -> np.ndarray:
        """存在度变化率: dE/dt — 前兆加速信号"""
        if len(self.edf_history) < 12:  # 需要至少半天数据
            return np.zeros((self.grid.nlat, self.grid.nlon))
        
        history = list(self.edf_history)
        recent = history[-12:]  # 最近12步
        dE_dt = np.zeros((self.grid.nlat, self.grid.nlon))
        
        for i in range(1, len(recent) - 1):
            dE_dt += recent[i + 1] - recent[i - 1]
        dE_dt /= max(len(recent) - 2, 1)
        
        # 负值 = E在下降 = 风险在增加
        return dE_dt
    
    def compute_edf_divergence(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        P0-1: 短期EDF vs 长期EDF 偏离度
        
        当短期EDF显著低于长期EDF时 → 短期加速下降 → 临震信号
        divergence = (E_30d - E_7d) / E_30d  → 正值越大越危险
        """
        if len(self.edf_history_30d) < 48 or len(self.edf_history) < 12:
            return np.zeros((self.grid.nlat, self.grid.nlon)), np.zeros((self.grid.nlat, self.grid.nlon))
        
        history_7d = list(self.edf_history)
        history_30d = list(self.edf_history_30d)
        
        # 取最近7天的平均 (短期)
        recent_7d = history_7d[-48:] if len(history_7d) >= 48 else history_7d[-24:]
        e_short = np.mean(np.stack(recent_7d), axis=0)
        
        # 取同期30天的平均 (长期背景)
        recent_30d = history_30d[-480:] if len(history_30d) >= 480 else history_30d[-240:]
        e_long = np.mean(np.stack(recent_30d), axis=0)
        
        # 偏离度: (长期 - 短期) / 长期 → 正值 = 短期低于长期 = 加速下降
        divergence = np.zeros((self.grid.nlat, self.grid.nlon))
        mask = e_long > 0.01
        divergence[mask] = (e_long[mask] - e_short[mask]) / e_long[mask]
        divergence = np.clip(divergence, 0, 2.0)
        
        # EDF绝对水平: 长期EDF越低 → 孕震区
        e_long_clipped = np.clip(1.0 - e_long, 0, 1.0)
        
        return divergence, e_long_clipped
    
    # ============================================================
    # 核心修正 2: 动态平衡演化 — 论文公式(1.2)(2.2)
    # ============================================================
    
    def dynamic_balance_evolve(self, stress: np.ndarray, 
                                target: np.ndarray,
                                dt: float = 1.0,
                                alpha: float = 0.01) -> np.ndarray:
        """
        论文公式(1.2): dσ/dt = j(σ' - σ) - σ²/σ₀
        离散: σ_{k+1} = σ_k + α[j(σ'_k - σ_k) - σ_k²/σ₀] · Δt
        
        物理含义:
        - j(σ'-σ): 应力向平衡态恢复 (线性驱动)
        - σ²/σ₀: 非线性累积项 (能量储存)
        """
        # 归一化到无量纲场
        sigma_scale = CHARACTERISTIC_SCALES.get('stress_s0', 50.0)
        sigma_norm = stress / sigma_scale
        target_norm = target / sigma_scale
        
        # 动态平衡方程
        dY = self.j * (target_norm - sigma_norm) - sigma_norm ** 2 / self.y0
        
        sigma_next = sigma_norm + alpha * dY * dt
        sigma_next = np.clip(sigma_next, -100, 100)
        
        return sigma_next * sigma_scale
    
    # ============================================================
    # 核心修正 3: Coulomb应力转移 — 标准地震学公式
    # ============================================================
    
    def compute_coulomb_stress(self, eq_lat: float, eq_lon: float, 
                                eq_mag: float) -> np.ndarray:
        """
        Coulomb Failure Stress (ΔCFS)
        
        ΔCFS = Δτ + μ' · Δσ_n
        
        其中:
        - Δτ: 断层面剪应力变化
        - Δσ_n: 断层面正应力变化(张力为正)
        - μ': 有效摩擦系数 (0.4)
        
        简化实现: 用点源位错模型的应力衰减
        
        σ(r) = M₀ / (4πr³)   (大震应力影响随 r⁻³ 衰减)
        """
        nlat, nlon = self.grid.nlat, self.grid.nlon
        dlat_vec = (self.grid.lat_centers - eq_lat)
        dlon_vec = (self.grid.lon_centers - eq_lon)
        
        # 距离矩阵 (度)
        dlat_mesh, dlon_mesh = np.meshgrid(dlat_vec, dlon_vec, indexing='ij')
        dist_deg = np.sqrt(dlat_mesh**2 + dlon_mesh**2)
        dist_km = dist_deg * 111.0  # 近似
        
        # 地震矩 M₀ = 10^(1.5M + 9.1) (Hanks-Kanamori)
        M0 = 10 ** (1.5 * eq_mag + 9.1)
        
        # Coulomb应力 (点源Green函数)
        with np.errstate(divide='ignore', invalid='ignore'):
            cf = M0 / (4 * np.pi * (dist_km * 1000) ** 3 + 1e10)
        
        # 仅影响合理范围
        radius_deg = 10 ** (0.5 * eq_mag - 1.5)  # 震级决定影响半径
        cf[dist_deg > radius_deg] = 0
        
        return cf / (1e15)  # 归一化
    
    def apply_coulomb_updates(self, new_events: List[Dict]):
        """每次M5+地震后更新Coulomb应力场
        
        v4.1: 若CMT数据可用, 使用真实震源机制;
              否则回退绿色函数r⁻³近似
        P0-2: 同时更新90天加权Coulomb场
        """
        for ev in new_events:
            if ev.get('mag', 0) >= 5.0:
                # 尝试用CMT震源机制 (更精确)
                strike = ev.get('strike', None)
                dip = ev.get('dip', None)
                rake = ev.get('rake', None)
                
                if strike is not None and dip is not None and rake is not None:
                    # 用真实CMT震源机制计算Coulomb应力
                    try:
                        from .coulomb_cmt import broadcast_coulomb_stress
                        M0 = ev.get('M0', 10**(1.5*ev['mag']+9.1))
                        cf = broadcast_coulomb_stress(
                            ev['lat'], ev['lon'], ev.get('depth', 10),
                            strike, dip, rake, M0,
                            max_dist_deg=10**(0.5*ev['mag']-1.5),
                        )
                    except:
                        cf = quick_coulomb_stress(ev['lat'], ev['lon'], ev['mag'])
                else:
                    # 回退: 快速点源近似
                    cf = quick_coulomb_stress(ev['lat'], ev['lon'], ev['mag'])
                
                self.coulomb_field += cf
                self.recent_large_quakes.append(ev)
        
        # 衰减 (每次更新旧Coulomb应力衰减5%)
        self.coulomb_field *= 0.95
        
        # P0-2: 90天加权累积 — 大幅地震的影响应持续数月
        # 衰减因子: 0.992/步 ≈ 半衰期90天
        self.coulomb_field_90d *= self.coulomb_decay_90d
        # 将7天Coulomb的增量也加入90天场 (长期记忆)
        self.coulomb_field_90d += self.coulomb_field * 0.15  # 缓慢累积
    
    # ============================================================
    # 核心修正 4: 断层约束
    # ============================================================
    
    def load_fault_data(self):
        """加载断层数据 (v4.1: 优先 QFaults, 回退手绘四边形)"""
        if self.fault_mask is not None:
            return
        
        # 优先尝试 QFaults
        try:
            from .qfaults import get_qfault_grid
            mask, hazard = get_qfault_grid(self.grid.nlat, self.grid.nlon)
            self.fault_mask = mask
            self.fault_hazard = hazard
            self.data_layers_active['qfaults'] = True
            logger.info(f"Loaded QFaults: {mask.sum()} cells")
            return
        except Exception as e:
            logger.debug(f"QFaults load failed, using legacy: {e}")
        
        # 回退: 手画四边形板块边界
        nlat, nlon = self.grid.nlat, self.grid.nlon
        
        self.fault_mask = np.zeros((nlat, nlon), dtype=bool)
        self.fault_slip_rates = np.zeros((nlat, nlon))
        
        # 环太平洋地震带 (简化)
        for i in range(nlat):
            lat = -90 + i * 0.5
            
            # 太平洋东缘 (南北美洲西岸)
            for j_west, j_east in [
                (int((360 - 125 + 180)/0.5), int((360 - 115 + 180)/0.5)),
                (int((360 - 82 + 180)/0.5), int((360 - 75 + 180)/0.5)),
                (int((360 - 72 + 180)/0.5), int((360 - 65 + 180)/0.5)),
            ]:
                if 0 <= j_west < nlon and 0 <= j_east < nlon:
                    width = max(1, int(1.5 / 0.5))
                    for j in range(j_west - width, j_east + width):
                        if 0 <= j < nlon:
                            self.fault_mask[i, j] = True
                            self.fault_slip_rates[i, j] = 30.0
            
            # 太平洋西缘
            for j_w in range(int((110 + 180)/0.5), int((150 + 180)/0.5)):
                if 0 <= j_w < nlon:
                    self.fault_mask[i, j_w] = True
                    self.fault_slip_rates[i, j_w] = 50.0
        
        # 阿尔卑斯-喜马拉雅带
        for i in range(int(80/0.5), int(100/0.5)):
            for j in range(int((10 + 180)/0.5), int((100 + 180)/0.5)):
                if i < nlat and j < nlon:
                    self.fault_mask[i, j] = True
                    self.fault_slip_rates[i, j] = 20.0
        
        if self.fault_mask is not None:
            logger.info(f"Fault mask (legacy): {self.fault_mask.sum()} / {nlat*nlon} cells")
    
    def apply_fault_filter(self, edf: np.ndarray) -> np.ndarray:
        """只在活动断层上保留EDF异常信号"""
        self.load_fault_data()
        if self.fault_mask is None:
            return edf
        
        # 断层区: 保留原始EDF
        # 非断层区: EDF向1.0(无风险)衰减
        filtered = np.where(self.fault_mask, edf, 0.8 + edf * 0.2)
        return np.clip(filtered, 1e-30, 1.0)
    
    # ============================================================
    # 核心修正 5: 多源 PCA 融合 — 空间自适应权重
    # ============================================================

    def _build_tectonic_masks(self) -> Dict[str, np.ndarray]:
        """构建构造区域掩码 (nlat, nlon) boolean mask per region"""
        lat_c = self.grid.lat_centers
        lon_c = self.grid.lon_centers

        nlat = len(lat_c)
        nlon = len(lon_c)

        masks = {}
        assigned = np.zeros((nlat, nlon), dtype=bool)

        for region_name, config in self.TECTONIC_REGIONS.items():
            if region_name == 'craton':
                continue  # craton is the default

            mask = np.zeros((nlat, nlon), dtype=bool)
            lat_range = config.get('lat_range', (-90, 90))
            polygons = config.get('lon_polygons', [])

            for (lon_min, lon_max), (lat_min, lat_max) in polygons:
                lat_ok = (lat_c[:, None] >= lat_min) & (lat_c[:, None] <= lat_max)
                lon_ok = (lon_c[None, :] >= lon_min) & (lon_c[None, :] <= lon_max)
                polygon_mask = lat_ok & lon_ok

                if 'lat_range' in config:
                    lat_range_mask = (lat_c[:, None] >= lat_range[0]) & (lat_c[:, None] <= lat_range[1])
                    polygon_mask = polygon_mask & lat_range_mask

                mask = mask | polygon_mask

            masks[region_name] = mask & (~assigned)
            assigned = assigned | masks[region_name]

        # 克拉通 = 未被其他区域覆盖的所有点
        masks['craton'] = ~assigned

        self._tectonic_masks = masks
        return masks

    @property
    def tectonic_masks(self) -> Dict[str, np.ndarray]:
        if not hasattr(self, '_tectonic_masks') or self._tectonic_masks is None:
            self._build_tectonic_masks()
        return self._tectonic_masks

    def compute_pca_weights(self) -> Dict[str, float]:
        """空间自适应 PCA 权重 — 分构造区域计算最优权重

        关键洞察: 不同构造环境的物理主导机制不同
          - 俯冲带: stress + geomagnetic 主导 (板块相互作用)
          - 板内:   gps_strain + infrasound 主导 (断层蠕动)
          - 洋中脊: fluid + thermal 主导 (岩浆活动)
          - 克拉通: 各源权重均匀 (信号弱, 靠长期EDF历史)

        Returns:
            weights dict, 同时存储 self.spatial_weights (nlat, nlon, n_sources)
        """
        names = ['stress', 'geomagnetic', 'fluid', 'thermal', 'infrasound', 'gps_strain', 'ionospheric_tec']

        valid_names = []
        valid_fields = []
        for n in names:
            if n in self.fields and np.any(self.fields[n]):
                valid_names.append(n)
                valid_fields.append(self.fields[n].ravel())

        if len(valid_names) < 2:
            # fallback: 使用FUSION_WEIGHTS作为全局权重（不做PCA）
            fw = dict(FUSION_WEIGHTS)
            total = sum(max(v, 0) for v in fw.values())
            if total > 0:
                fw = {k: v/total for k, v in fw.items()}
            return fw

        # 全局PCA权重 (作为fallback)
        X = np.column_stack(valid_fields)
        # 标准化：各场零均值单位方差，避免量纲主导PCA
        X_mean = X.mean(axis=0, keepdims=True)
        X_std = X.std(axis=0, keepdims=True) + 1e-10
        X_norm = (X - X_mean) / X_std
        
        G = X_norm.T @ X_norm / max(X_norm.shape[0], 1)
        eigvals = np.abs(np.linalg.eigvalsh(G))
        eigvals.sort()
        eigvals = eigvals[::-1]
        w_global_raw = eigvals / max(eigvals.sum(), 1e-10)

        global_weights = {n: 0.0 for n in names}
        for i, n in enumerate(valid_names):
            global_weights[n] = float(w_global_raw[i])

        # 用FUSION_WEIGHTS做混合（避免PCA完全压制低方差源）
        fw = {n: float(FUSION_WEIGHTS.get(n, 0.0)) for n in names}
        fw_total = sum(max(v, 0) for v in fw.values())
        if fw_total > 0:
            fw = {k: v/fw_total for k, v in fw.items()}
        blend = 0.5  # PCA和FUSION_WEIGHTS各占50%
        global_weights = {n: blend * global_weights.get(n, 0) + (1 - blend) * fw.get(n, 0) for n in names}
        # 归一化
        g_total = sum(global_weights.values())
        if g_total > 0:
            global_weights = {k: v/g_total for k, v in global_weights.items()}

        # 分区域PCA权重
        masks = self.tectonic_masks
        region_weights = {}
        nlat, nlon = self.grid.nlat, self.grid.nlon

        for region_name, mask in masks.items():
            if not np.any(mask):
                region_weights[region_name] = global_weights.copy()
                continue

            # 提取该区域内的数据
            region_valid_names = []
            region_valid_fields = []
            for n in valid_names:
                field_data = self.fields[n][mask]
                if np.any(field_data):
                    region_valid_names.append(n)
                    region_valid_fields.append(field_data)

            if len(region_valid_names) < 2:
                # 样本不足, 用构造区域的默认权重
                default = self.TECTONIC_REGIONS.get(region_name, {}).get('default_weights', global_weights)
                rw = {n: default.get(n, 0.0) for n in names}
                # 归一化
                total = sum(rw.values())
                if total > 0:
                    rw = {n: v/total for n, v in rw.items()}
                region_weights[region_name] = rw
                continue

            # 区域PCA（标准化 + 混合FUSION_WEIGHTS，避免量纲主导）
            try:
                Xr = np.column_stack(region_valid_fields)
                # 标准化：各场零均值单位方差
                Xr_mean = Xr.mean(axis=0, keepdims=True)
                Xr_std = Xr.std(axis=0, keepdims=True) + 1e-10
                Xr_norm = (Xr - Xr_mean) / Xr_std
                Gr = Xr_norm.T @ Xr_norm / max(Xr_norm.shape[0], 1)
                evr = np.abs(np.linalg.eigvalsh(Gr))
                evr.sort()
                evr = evr[::-1]
                wr = evr / max(evr.sum(), 1e-10)

                rw = {n: 0.0 for n in names}
                for i, n in enumerate(region_valid_names):
                    rw[n] = float(wr[i])

                # 与FUSION_WEIGHTS混合（50%区域PCA + 50%FUSION_WEIGHTS，与全局一致）
                fw_region = {n: float(FUSION_WEIGHTS.get(n, 0.0)) for n in names}
                fw_total = sum(max(v, 0) for v in fw_region.values())
                if fw_total > 0:
                    fw_region = {k: v/fw_total for k, v in fw_region.items()}
                blend = 0.5
                rw = {n: blend * rw.get(n, 0) + (1-blend) * fw_region.get(n, 0) for n in names}
            except Exception:
                rw = global_weights.copy()

            # 归一化
            total = sum(rw.values())
            if total > 0:
                rw = {n: v/total for n, v in rw.items()}
            region_weights[region_name] = rw

        # 构建空间权重图
        spatial_weights = np.zeros((nlat, nlon, len(names)))
        for i, n in enumerate(names):
            for region_name, mask in masks.items():
                rw = region_weights.get(region_name, global_weights)
                spatial_weights[:, :, i][mask] = rw.get(n, 0.0)

        self.spatial_weights = spatial_weights
        self.region_weights = region_weights

        # EMA平滑 (全局平均权重)
        avg_weights = {n: float(np.mean(spatial_weights[:, :, i])) for i, n in enumerate(names)}
        self.weight_history.append(avg_weights)
        if len(self.weight_history) >= 10:
            alpha = 0.3
            smoothed = {}
            for n in names:
                vals = [h.get(n, 0.1) for h in self.weight_history]
                smoothed[n] = sum(v * (1-alpha)**i for i, v in enumerate(reversed(vals)))
                smoothed[n] /= sum((1-alpha)**i for i in range(len(vals)))
            avg_weights = smoothed

        self.weights = avg_weights
        return avg_weights
    
    # ============================================================
    # 多源融合 EDF
    # ============================================================
    
    def fuse_fields(self) -> Tuple[np.ndarray, np.ndarray]:
        """13源加权融合 → EDF场 + 风险场 (空间自适应权重 + 交叉项接口)

        空间自适应: 不同构造区域使用不同的源权重
        交叉项接口: EDF_cross预留 (当前零矩阵, 不做实际计算)
        """
        weights = self.compute_pca_weights()

        fused_edf = np.zeros((self.grid.nlat, self.grid.nlon), dtype=np.float64)
        risk = np.zeros((self.grid.nlat, self.grid.nlon), dtype=np.float64)

        names = ['stress', 'geomagnetic', 'fluid', 'thermal', 'infrasound', 'gps_strain',
                 'ionospheric_tec', 'quantum_gravity', 'quantum_magnetic', 'electromagnetic_anomaly',
                 'borehole_strain', 'geochemical', 'acoustic_emission']

        # 利用空间自适应权重 (如果已计算)
        use_spatial = hasattr(self, 'spatial_weights') and self.spatial_weights is not None

        for src_idx, name in enumerate(names):
            w_global = weights.get(name, 0.0)
            if w_global < 0.01:
                continue

            field = self.fields.get(name, None)
            if field is None or not np.any(field):
                continue

            gl, gn = self.grid.compute_gradient(field)
            grad2 = gl**2 + gn**2

            # 特征尺度查找: 按命名约定匹配
            scale = 1.0
            scale_suffixes = ['s0', 'B0', 'p0', 'T0', 'pa0', 'ne0', 'E0', 'Rn0', 'c0',
                             'ugal0', 'pT0']
            for suffix in scale_suffixes:
                key = f'{name}_{suffix}'
                if key in CHARACTERISTIC_SCALES:
                    scale = CHARACTERISTIC_SCALES[key]
                    break

            edf_source = np.exp(-self.j * grad2 / (scale ** 2))

            if use_spatial and src_idx < self.spatial_weights.shape[2]:
                w_field = self.spatial_weights[:, :, src_idx]
                fused_edf += w_field * edf_source
                risk += w_field * (1.0 - edf_source)
            else:
                fused_edf += w_global * edf_source
                risk += w_global * (1.0 - edf_source)

        # EDF交叉项接口 (预留, 当前零开销)
        # 未来激活: fused_edf += Σ_{i≠j} c_ij · |∇Y_i|·|∇Y_j|
        if self.EDF_CROSS_TERMS is not None and np.any(self.EDF_CROSS_TERMS):
            fused_edf = self._apply_cross_terms(fused_edf)

        # 神经网络残差接口 (预留, 当前零开销)
        # 未来激活: fused_edf *= (1 + NN_residual(state_vector))
        if hasattr(self, '_nn_residual') and self._nn_residual is not None:
            fused_edf = self._apply_neural_residual(fused_edf)

        fused_edf = np.clip(fused_edf, 1e-30, 1.0)
        return fused_edf, risk

    def _apply_cross_terms(self, edf: np.ndarray) -> np.ndarray:
        """EDF交叉项应用 — 源间耦合 (预留, C矩阵为零时不触发)"""
        return edf

    def _apply_neural_residual(self, edf: np.ndarray) -> np.ndarray:
        """神经网络残差校正 — 物理骨骼 + 数据驱动微调 (预留)"""
        return edf

    def set_neural_residual_model(self, model):
        """设置神经网络残差模型 (预留, 未来接入)"""
        self._nn_residual = model
    
    # ============================================================
    # 涡旋中心定位 — 论文解析公式
    # ============================================================
    
    def locate_vortex_epicenters(self, edf: np.ndarray, n: int = 10) -> List[Dict]:
        """涡旋中心法 — 论文定理 2.1 衍生
        
        EDF等值线的曲率中心 = 震中位置
        计算: 在最低EDF区域, 找涡旋(∇×∇E最大处)
        """
        from scipy.ndimage import sobel
        
        # |∇E|
        gl, gn = self.grid.compute_gradient(edf)
        grad_mag = np.sqrt(gl**2 + gn**2)
        
        # ∇²E (拉普拉斯) — 曲率
        lap = laplace(gaussian_filter(edf, sigma=1.0))
        
        # 涡旋强度 = |∇E| × |∇²E| (梯度和曲率都大的区域)
        vortex_strength = grad_mag * np.abs(lap)
        
        # 找涡旋强度最大的n个区域
        flat = vortex_strength.ravel()
        top_n = min(n * 10, len(flat))
        top_idx = np.argpartition(flat, -top_n)[-top_n:]
        top_idx = top_idx[np.argsort(flat[top_idx])[::-1]]
        
        # 空间聚类 (0.5°内合并)
        seen = set()
        epicenters = []
        
        for idx in top_idx:
            i, j = idx // self.grid.nlon, idx % self.grid.nlon
            key = (i // 2, j // 2)  # 粗粒度去重
            if key in seen:
                continue
            seen.add(key)
            
            lat, lon = self.grid.idx_to_latlon(i, j)
            epicenters.append({
                'lat': float(lat), 'lon': float(lon),
                'vortex_strength': float(vortex_strength[i, j]),
                'edf': float(edf[i, j]),
                'grad_mag': float(grad_mag[i, j]),
            })
            
            if len(epicenters) >= n:
                break
        
        return epicenters
    
    # ============================================================
    # 预警检测 (含所有修正)
    # ============================================================
    
    def detect_warnings(self, edf: np.ndarray, risk: np.ndarray,
                        top_k: int = 150, days: Optional[int] = None) -> List[Dict]:
        """综合预警 — 论文判据 + 断层约束 + Coulomb应力 + 长短EDF偏离
        
        v4.2新增:
          - 30天vs7天EDF偏离度 (短期加速信号)
          - 90天加权Coulomb累积 (长期应力记忆)
        """
        self.load_fault_data()
        dE_dt = self.compute_dedt()
        
        # P0-1: 长期EDF偏离度 + 长期EDF绝对水平
        edf_divergence, edf_long_risk = self.compute_edf_divergence()
        
        # 【days自适应权重阶梯】v5.1: 互斥信号组合，让短期/长期位置真正不同
        # 
        # 核心原则: 
        #   短期(days<=3) → 只关注"临震加速信号"(加速度+偏离+临震Coulomb)
        #   长期(days>=10) → 只关注"孕震积累信号"(90天Coulomb+长期EDF)
        #   中期(4-10) → 平衡
        #
        # 注意: 设为零的信号不从composite_risk中减去，仅不加权叠加
        # 这确保了short/long模式的Top-K从根本不同的空间分布选取
        if days is None or days > 10:
            # 长期模式: 忽略加速度，专注长期应力积累 + Coulomb90
            w_coulomb = 0.0    # 7天Coulomb → 关
            w_coulomb90 = 1.0  # 90天Coulomb → 主导
            w_accel = 0.0      # dE/dt加速度 → 关
            w_diverge = 0.0    # EDF偏离 → 关
            w_long = 0.8       # 长期EDF风险 → 强
        elif days <= 3:
            # 短期模式: 忽略长期积累信号，专注临震加速度
            w_coulomb = 0.6    # 7天Coulomb → 中
            w_coulomb90 = 0.0  # 90天Coulomb → 关
            w_accel = 1.2      # dE/dt加速度 → 主导(放大)
            w_diverge = 0.9    # EDF偏离 → 强
            w_long = 0.0       # 长期EDF → 关
        else:
            # 中期模式 (days=4-10): 均衡
            w_coulomb = 0.25
            w_coulomb90 = 0.35
            w_accel = 0.50
            w_diverge = 0.40
            w_long = 0.30
        
        # 复合风险 v5.1: 模式专属信号主导，基础EDF风险降权到20%
        # 这样不同days模式从不同的空间特征选取Top-K，位置真正随days变化
        risk_norm = risk / max(risk.max(), 1e-10)  # 归一化到[0,1]
        composite_risk = 0.20 * risk_norm  # 基础风险仅占20%
        
        # Coulomb应力叠加 (7天) — 短期模式主导
        if np.any(self.coulomb_field) and w_coulomb > 0:
            composite_risk += w_coulomb * np.abs(self.coulomb_field) / max(np.abs(self.coulomb_field).max(), 1e-10)
        
        # 90天加权Coulomb — 长期应力背景，长期模式主导
        if np.any(self.coulomb_field_90d) and w_coulomb90 > 0:
            c90_norm = np.abs(self.coulomb_field_90d)
            composite_risk += w_coulomb90 * c90_norm / max(c90_norm.max(), 1e-10)
        
        # dE/dt加速: 存在度下降越快越危险 — 临震信号，短期模式主导
        if np.any(dE_dt) and w_accel > 0:
            acceleration = np.maximum(0, -dE_dt)
            composite_risk += w_accel * acceleration / max(acceleration.max(), 1e-10)
        
        # EDF偏离度 — 短期低于长期EDF = 加速下降，短期模式主导
        if np.any(edf_divergence) and w_diverge > 0:
            composite_risk += w_diverge * edf_divergence / max(edf_divergence.max(), 1e-10)
        
        # 长期EDF水平 — 长期低存在度 = 孕震区，长期模式主导
        if np.any(edf_long_risk) and w_long > 0:
            composite_risk += w_long * edf_long_risk
        
        # P1: 深源地震区增强 — 俯冲带深部 (>100km) 应力在地表不显 (不变)
        if self.deep_quake_mask is not None:
            composite_risk += DEEP_QUAKE_WEIGHT * self.deep_quake_mask
        
        # 断层约束: 非断层区降权 (不变)
        if self.fault_mask is not None:
            composite_risk[~self.fault_mask] *= 0.6
        
        # Top-K选取
        flat = composite_risk.ravel()
        top_idx = np.argpartition(flat, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(flat[top_idx])[::-1]]
        
        # 聚类
        points = []
        for idx in top_idx:
            i, j = idx // self.grid.nlon, idx % self.grid.nlon
            points.append((i, j, flat[idx], edf[i, j]))
        
        clusters = []
        assigned = [False] * len(points)
        
        for pi, (pi_i, pi_j, p_risk, p_edf) in enumerate(points):
            if assigned[pi]:
                continue
            cluster = [(pi_i, pi_j, p_risk, p_edf)]
            assigned[pi] = True
            plat, plon = self.grid.idx_to_latlon(pi_i, pi_j)
            # 【v5.5 2026-08-18】聚类半径 1.0°→1.5°
            # 原 1.0°(≈111km) 过小，同一地震区域的相邻网格点无法合并，
            # 导致同一 M7.7 事件产生 4 个重复预警点（如 8/15 印尼案例）。
            # 1.5°(≈167km) 可合并 3×3 邻域，同时保留空间分辨率。
            radius = 1.5
            
            for qi in range(pi + 1, len(points)):
                if assigned[qi]:
                    continue
                qi_i, qi_j = points[qi][0], points[qi][1]
                qlat, qlon = self.grid.idx_to_latlon(qi_i, qi_j)
                dist = np.sqrt((qlat - plat)**2 + (qlon - plon)**2)
                if dist < radius:
                    cluster.append(points[qi])
                    assigned[qi] = True
            
            clusters.append(cluster)
        
        # 生成预警
        warnings = []
        for rank, cluster in enumerate(clusters, start=1):
            best = max(cluster, key=lambda x: x[2])
            i, j, risk_val, edf_val = best
            lat, lon = self.grid.idx_to_latlon(i, j)
            
            # 震级: 论文公式 Mw = (2/3)log₁₀(E₀/σ₀) + risk修正
            rel = risk_val / max(flat.max(), 1e-10) if flat.max() > 0 else 0.1
            # 【v5.5 震级标定 2026-08-18】
            # 原: magnitude = 4.0 + 3.5*sqrt(rel)。由于 rel=risk/global_max，Top-K 点的
            #     rel 全部接近 1，导致所有预警点都被映射到 M6.5-7.5，造成:
            #     (1) 震级系统性高估 ~+0.7 级 (2) 全球每天 57-60 条 M≥7 的严重过预测
            #     (全球实际每天 M≥7 仅约 0.04 次)。
            # 新: 施加 Gutenberg-Richter 频率约束，第 rank 名聚类对应"全球第 rank 大地震"：
            #     log10(N) = a - b·M (b≈1.0) → M = 7.5 - log10(rank)
            #     rank=1→7.5, rank=10→6.5, rank=100→5.5，物理强度 rel 作 ±0.4 微调。
            #     使输出震级分布符合全球地震频度现实，M≥7 仅保留极少数真正突出点。
            magnitude = 7.5 - 1.0 * np.log10(max(rank, 1.0)) + 0.4 * (rel - 0.85)
            magnitude = float(np.clip(magnitude, 4.0, 8.0))
            
            # 时间: 论文公式 t = t_crit + 2.5·ln(|∇E|/|∇E|_max)
            # 修改：根据days参数调整时间范围，用 rank 分布（高风险临近，低风险远期）
            max_hours = days * 24 if days else 72  # 默认3天=72小时
            time_h = max(1, max_hours * min(1.0, rank / max(len(clusters), 1)))
            
            # 置信度 (归一化到0-1)
            n_points = len(cluster)
            dE_local = abs(dE_dt[i, j]) if i < dE_dt.shape[0] and j < dE_dt.shape[1] else 0
            confidence_raw = rel * 2.0 + dE_local * 10.0 + np.log1p(n_points) * 0.3
            confidence = min(1.0, confidence_raw / 3.0)  # 归一化到0-1
            
            # 涡旋中心
            lat_v = lat if len(cluster) < 3 else np.mean([c[0] for c in cluster])
            
            lats = [self.grid.lat_centers[c[0]] for c in cluster]
            lons = [self.grid.lon_centers[c[1]] for c in cluster]
            
            warnings.append({
                'lat': float(lat), 'lon': float(lon),
                'magnitude': round(magnitude, 1),
                'time_to_event_hours': round(time_h, 1),
                'confidence': round(confidence, 3),
                'risk_value': float(risk_val),
                'edf': float(edf_val),
                'affected_area': {
                    'min_lat': float(min(lats)),
                    'max_lat': float(max(lats)),
                    'min_lon': float(min(lons)),
                    'max_lon': float(max(lons)),
                },
                'grid_points': n_points,
                'timestamp': datetime.now(timezone.utc).isoformat(),
            })
        
        warnings.sort(key=lambda w: w['confidence'], reverse=True)
        
        # 因果验证
        verified = []
        for w in warnings:
            score = 0
            if w['risk_value'] > 0.01: score += 0.4
            if w['grid_points'] >= 2: score += 0.3
            if w['confidence'] > 0.5: score += 0.3
            w['causal_score'] = round(score, 3)
            if score >= 0.5:
                verified.append(w)
        
        self.verification_stats = {
            'total': len(warnings), 'passed': len(verified),
            'pass_rate': len(verified) / max(len(warnings), 1),
        }
        
        return verified
    
    # ============================================================
    # 完整计算周期 v4.0
    # ============================================================
    
    def compute_full_cycle(self, stress_field: Optional[np.ndarray] = None,
                           dt: float = 1.0, top_k: int = 200,
                           days: Optional[int] = None) -> Dict:
        """
        物理引擎完整周期 v4.0:
        1. 时间积分EDF累积
        2. 动态平衡应力演化  
        3. Coulomb应力更新
        4. 多源PCA融合
        5. 断层约束过滤
        6. 涡旋中心定位
        7. dE/dt前兆加速检测
        """
        # Step 1: 注入应力 + 时间积分
        if stress_field is not None:
            self.fields['stress'] = stress_field
        
        accumulated = self.accumulate_edf(self.fields['stress'], dt)
        
        # Step 2: 动态平衡演化
        if self.time_steps > 1:
            target = gaussian_filter(self.fields['stress'], sigma=5.0)
            self.fields['stress'] = self.dynamic_balance_evolve(
                self.fields['stress'], target, dt)
        
        # Step 3: 多源融合
        fused_edf, risk = self.fuse_fields()
        
        # Step 4: 断层约束
        fault_edf = self.apply_fault_filter(fused_edf)
        
        # Step 5: 时间积分EDF × 融合EDF (乘法增强)
        combined = accumulated * 0.4 + fault_edf * 0.6
        
        # Step 6: 预警
        warnings = self.detect_warnings(combined, risk, top_k=top_k, days=days)
        
        # Step 7: 涡旋中心
        epicenters = self.locate_vortex_epicenters(combined, n=5)
        
        stats = {
            'min_edf': float(combined.min()),
            'mean_edf': float(combined.mean()),
            'time_steps': self.time_steps,
            'strain_energy': float(self.accumulated_stress_grad2.sum()),
            'warnings': len(warnings),
            'coulomb_active': len(self.recent_large_quakes),
            'weights': {k: round(v, 3) for k, v in self.weights.items()},
            'data_layers': self.data_layers_active,
            'timestamp': datetime.now(timezone.utc).isoformat(),
        }
        
        return {
            'stats': stats,
            'warnings': warnings,
            'epicenters': epicenters,
            'edf_field': combined.tolist(),
            'engine': 'v5.0-spatial-adaptive',
        }
    
    # ============================================================
    # 辅助方法
    # ============================================================
    
    def update_field(self, source: str, data: np.ndarray) -> np.ndarray:
        if source in self.fields:
            self.fields[source] = data
        return self.fields.get(source, np.zeros((self.grid.nlat, self.grid.nlon)))
    
    def reset_time_integration(self):
        """完整重置引擎状态 — Walk-Forward回测必须，确保窗口间独立"""
        nlat, nlon = self.grid.nlat, self.grid.nlon
        self.accumulated_edf = np.ones((nlat, nlon))
        self.accumulated_stress_grad2 = np.zeros((nlat, nlon))
        self.time_steps = 0
        self.edf_history.clear()
        self.coulomb_field = np.zeros((nlat, nlon))
        self.recent_large_quakes.clear()
        
        # 审计修复：30天通道也需重置，否则导致walk-forward数据泄漏
        self.accumulated_edf_30d = np.ones((nlat, nlon))
        self.accumulated_stress_grad2_30d = np.zeros((nlat, nlon))
        self.edf_history_30d.clear()
        
        # 审计修复：动态平衡应力重置
        self.equilibrium_stress = np.zeros((nlat, nlon))
        
        # 审计修复：PCA权重重置为默认值（下一窗口从头学习）
        self.weights = dict(FUSION_WEIGHTS)
        if hasattr(self, 'spatial_weights'):
            del self.spatial_weights
        if hasattr(self, 'region_weights'):
            self.region_weights = {}
        
        # 90天Coulomb场保留（长期物理背景，允许跨窗口）


# 全局单例
_physics_engine = None

def get_physics_engine() -> PhysicalEngine:
    global _physics_engine
    if _physics_engine is None:
        _physics_engine = PhysicalEngine()
    return _physics_engine


def quick_coulomb_stress(eq_lat: float, eq_lon: float, eq_mag: float,
                         nlat: int = 360, nlon: int = 720,
                         radius_deg: float = None) -> np.ndarray:
    """快速 Coulomb 应力场 (点源 r⁻³ 衰减, 回退用)"""
    if radius_deg is None:
        radius_deg = 10 ** (0.5 * eq_mag - 1.5)
    radius_deg = min(radius_deg, 15.0)
    
    M0 = 10 ** (1.5 * eq_mag + 9.1)
    
    lat_centers = np.linspace(-89.75, 89.75, nlat)
    lon_centers = np.linspace(-179.75, 179.75, nlon)
    
    dlat = lat_centers[:, np.newaxis] - eq_lat
    dlon = lon_centers[np.newaxis, :] - eq_lon
    dist_deg = np.sqrt(dlat**2 + dlon**2)
    dist_km = dist_deg * 111.19
    
    with np.errstate(divide='ignore', invalid='ignore'):
        cf = M0 / (4 * np.pi * (dist_km * 1000)**3 + 1e10)
    cf[dist_deg > radius_deg] = 0
    
    abs_max = np.abs(cf).max()
    if abs_max > 0:
        cf /= abs_max
    return cf
