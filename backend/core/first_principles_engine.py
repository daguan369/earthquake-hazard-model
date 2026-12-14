"""
第一性原理地震危险性引擎 (First-Principles Seismic Hazard Engine)
====================================================================

基于地球物理学第一性原理，从板块构造应变率直接推导地震活动率，
替代"存在度统一场论"的经验指数衰减模型。

核心物理链 (全部有严格推导):
  1. 板块运动 → 应变率场 ε̇(x)            [MORVEL56, DeMets 2010]
  2. Kostrov 公式 → 地震矩率 Ṁ₀(x)         [Kostrov 1974]
       Ṁ₀ = 2 · μ · H · A · ε̇
       其中 μ=剪切模量, H=孕震层厚度, A=网格面积
  3. Kanamori 公式 → 矩-震级关系           [Kanamori 1977]
       Mw = (2/3) log10(M₀) - 6.07        (M₀ 单位 N·m)
       ⇔  M₀(M) = 10^(1.5·M + 9.1)
  4. Gutenberg-Richter 定律 → 震级-频度    [Gutenberg & Richter 1944]
       log10(N) = a - b·M                  (b ≈ 1.0)
  5. 地震矩守恒 → 把矩率分配到震级档
  6. 泊松过程 → 未来 Δt 天 M≥m 的概率
       P = 1 - exp(-λ(M≥m) · Δt)

与"存在度统一场论"的本质区别:
  - 旧: E = exp(-j·|∇Y|²/Y₀)，j/Y₀ 为拟合参数，梯度≠应力
  - 新: 从板块运动学(应变率)出发，经能量/矩守恒，得到有物理量纲的
        地震活动率 (次数/年)，可用历史目录直接统计验证。
"""
import numpy as np
import logging
import os
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta

from .morvel import (
    get_morvel, R_EARTH_M, SHEAR_MODULUS, SEISMOGENIC_DEPTH, SECONDS_PER_YEAR,
)

logger = logging.getLogger(__name__)

# ===== 第一性原理物理常数 =====
MU = SHEAR_MODULUS          # 剪切模量 3e10 Pa
H_SEISMO = SEISMOGENIC_DEPTH  # 孕震层厚度 15000 m
GRID_RES = 0.5              # 网格分辨率 (度)

# Kanamori 矩-震级关系: log10(M0) = d*M + c  (M0 in N·m)
KANAMORI_D = 1.5
KANAMORI_C = 9.1

# Gutenberg-Richter b 值 (全球平均)
GR_B = 1.0
M_MIN = 4.0
M_MAX = 9.0

# 分区域 M_max (基于 USGS 2016-2026 目录统计 + 地震学文献)
# 注意: 仅做 M_max 分区域抑制 (不改变 b 值, 避免破坏总量守恒)
# 2026-10-23 修正: 原实现把整条环太平洋都设为 M9.0, 导致中美/墨西哥、加勒比
# 等从未发生 M9 的海沟也被标成"构造上限 M9.0", 对公众夸大风险。
# M9+ 需要极长(>800km)且极浅的巨型逆冲震源, 全球仅少数段落具备:
#   Alaska-Aleutian / Kamchatka-Kuril / Japan / Nankai / Cascadia /
#   Chile / Sumatra-Java  (历史或古地震有 M9 记录)
# 其余俯冲带按 M8.2 处理 (Tonga M8.5 级、中美 M8.1 级的历史上限)。
REGIONAL_M_MAX = {
    'megathrust_m9': 9.0,   # 已证实可发生 M9 的巨型逆冲段
    'subduction':    8.2,   # 其他俯冲带 (中美/加勒比/汤加/菲律宾等)
    'intraplate':    8.0,   # 陆内碰撞/板内 (汶川 M7.9, 昆仑 M7.8)
    'ridge':         6.5,   # 洋中脊, 大震少
    'craton':        7.0,   # 稳定克拉通, 偶发 M7
}

# 已证实 M9 能力的巨型逆冲段: (lat_min, lat_max, lon_min, lon_max)
# ⚠ 2026-10-23 修复: 原 Alaska-Aleutian 第二条写成 (-180, -140, 50, 62),
#   参数顺序错成 (lat_min, lat_max, lon_min, lon_max) 的错位形式, 导致
#   -180≤lat≤-140 & 50≤lon≤62 这个在南大洋/印度洋的空区域被点亮,
#   而真正的阿拉斯加段 (50–62°N, 170°E–140°W) 一格没覆盖。
#   后果: 1964 年威廉王子湾 M9.2 (60.91°N, 147.34°W) 所在的格子
#   "构造上限" 被标成 M7.0 —— 这是本系统面向工程设防的最严重错误。
MEGATHRUST_M9_ZONES = [
    (50, 62, 170, 180), (50, 62, -180, -140),   # Alaska-Aleutian (跨经线)
    (43, 57, 145, 165),                          # Kamchatka-Kuril
    (34, 43, 140, 146),                          # Japan Trench
    (30, 35, 132, 140),                          # Nankai
    (40, 52, -128, -122),                        # Cascadia
    (-45, -15, -76, -68),                        # Chile
    (-10, 5, 95, 105),                           # Sumatra-Java
]

# 空间先验超参数 (Walk-Forward 时间分离 + 概率校准优化, 2015-2021→2022-2026)
# 三要素组合 = 平滑地震活动 + 应变率模型 + 背景率 (GEM 模型标准做法)
PRIOR_SIGMA = 1.0         # 高斯平滑尺度 (度), 扫描发现 1° 最优
PRIOR_ALPHA_HIST = 0.88   # 历史目录空间权重 (主导空间分布)
PRIOR_ALPHA_MORVEL = 0.07 # MORVEL 物理空间权重 (补全高应变率少震的孕震盲区)
PRIOR_GAMMA_BG = 0.05     # 均匀背景率权重 (地板, 避免低估板内/稀疏区地震)
PRIOR_YEARS = 10.0        # 历史目录训练窗口 (年, USGS单次查询<20000条限制)

# ===== 余震序列模型 (Omori-Utsu 1894 / Utsu 1961 / Reasenberg-Jones 1989) =====
# 关键设计: 余震是**独立的绝对发生率**, 不是对长期背景率的乘性调制。
# 原因: 长期背景率在陆内稀疏区可低至 1.4e-5 次/天(藏北), 而 M7 主震后
# M≥5 余震实际发生率 ~0.07 次/天 — 相差 5000 倍。用乘性系数无论怎么调
# 都补不上这个缺口, 必须叠加绝对项:
#       λ_total(x) = λ_background(x) + λ_aftershock(x)
# 原实现 A=10^(1.5(M-6)) 再 clip 到 2.0, 使得 M7 余震期概率仅 0.0195%,
# 而当日实际已发生 M5.2/M5.0 等 11 次 M4+ 事件 → 对公众严重欠预警。
AFTERSHOCK_K0 = 0.101     # 标定: M7.0 主震 → 7 天内约 0.5 次 M≥5 余震
AFTERSHOCK_KC = 0.05      # Omori-Utsu c (天)
AFTERSHOCK_P = 1.0        # Omori-Utsu p (衰减指数)
AFTERSHOCK_B = 1.0        # GR b 值 (余震序列频率-震级)
AFTERSHOCK_SIGMA_KM = 50.0  # 余震带空间尺度
AFTERSHOCK_DAYS_BACK = 60.0  # 主震回溯窗口 (天)
AFTERSHOCK_MIN_MAG = 6.0   # 只把 M≥6 视为主震 (M5 全球太多, 会污染场)
AFTERSHOCK_M_REF = 5.0     # K 标定所用的参考震级下限



class FirstPrinciplesEngine:
    """第一性原理地震危险性引擎 — Kostrov + Kanamori + Gutenberg-Richter"""

    def __init__(self, nlat: int = 360, nlon: int = 720):
        self.nlat = nlat
        self.nlon = nlon
        self.lats = np.linspace(-89.75, 89.75, nlat)
        self.lons = np.linspace(-179.75, 179.75, nlon)
        self._v2 = None   # v2 生产模型占位 (在 __init__ 末尾接入)

        # 1. 应变率场 (修正单位后的真实值)
        self.morvel = get_morvel()
        self.strain_rate = self.morvel.compute_strain_rate_field(nlat, nlon)
        logger.info(f"[FP] 应变率场: max={self.strain_rate.max():.2e} 1/s")

        # 2. 网格面积 (随纬度)
        dlat = np.radians(GRID_RES)
        dlon = np.radians(GRID_RES)
        lat_rad = np.radians(self.lats[:, None])
        self.cell_area = (R_EARTH_M * dlat) * (R_EARTH_M * dlon * np.cos(lat_rad))
        self.cell_area = np.clip(self.cell_area, 1e3, None)

        # 3. Kostrov 地震矩率 (N·m/yr)
        self.moment_rate = self._kostrov_moment_rate()

        # 4. 预计算 GR 分布归一化因子
        self._gr_norm = self._gr_integral_moment()

        # 5. 历史目录空间先验 (真实数据 → 空间分布)
        self.spatial_prior = self._load_spatial_prior()

        # 6. 混合矩率: Kostrov 总量 × 三要素混合空间分布
        #    空间 = 0.88×历史目录 + 0.07×MORVEL应变率 + 0.05×均匀背景
        #    - 历史目录: 主导空间热点
        #    - MORVEL:   补全高应变率但近期少震的孕震盲区
        #    - 均匀背景: 地板率, 避免低估板内/稀疏区地震 (校准关键)
        total_moment = self.moment_rate.sum()
        kostrov_dist = self.moment_rate / max(total_moment, 1e-12)
        uniform_dist = np.ones((self.nlat, self.nlon)) / (self.nlat * self.nlon)
        mixed_dist = (PRIOR_ALPHA_HIST * self.spatial_prior
                      + PRIOR_ALPHA_MORVEL * kostrov_dist
                      + PRIOR_GAMMA_BG * uniform_dist)
        self.moment_rate_hybrid = total_moment * mixed_dist

        # 7. 分区域 M_max (仅抑制大震, 不改变 b 值/总量)
        self.mmax_field = self._build_regional_mmax()

        # 8. 余震源列表 (绝对 Omori-Utsu 项, 见 aftershock_expected_count)
        #    注意: 这不是对背景率的乘性调制 —— 陆内背景率比余震率低 3~4 个量级,
        #    乘性系数无论怎么调都补不上, 必须叠加绝对项。
        self.mainshocks = self._load_recent_mainshocks()

        # 9. 总量标定: Kostrov 公式的 μ/H 参数有不确定性 (±50%),
        #    且 MORVEL 速度 clip 修正(汤加异常)会略降总量。
        #    用 USGS 长期平均 M≥5 活动率(1500次/年)做总量标定, 保证总量正确。
        self._calibrate_total_rate()

        # 10. 接入 v2 生产模型 (MSK 多尺度空间场 + ETAS 绝对余震项 + 观测锚定绝对率)
        #     为什么放在最后: 上面的 Kostrov 链路保留为物理基准与回退路径,
        #     标定完成后才切换到实测更优的 v2。切换后 gr_rate_exceedance /
        #     probability / exceedance_probability / aftershock_expected_count
        #     全部委托给 v2, 上层调用无需改动。
        try:
            from .hazard_model_v2 import get_hazard_model_v2
            self._v2 = get_hazard_model_v2()
            logger.info("[FP] 已接入 v2 生产模型 (MSK + ETAS + 观测锚定)")
        except Exception as e:
            self._v2 = None
            logger.warning(f"[FP] v2 模型不可用, 回退 Kostrov 链路: {e}")

    def _kostrov_moment_rate(self) -> np.ndarray:
        """Kostrov 公式: Ṁ₀ = 2·μ·H·A·ε̇  (N·m/yr)"""
        # 应变率 1/s → 1/yr
        eps_yr = self.strain_rate * SECONDS_PER_YEAR
        moment_rate = 2.0 * MU * H_SEISMO * self.cell_area * eps_yr
        return moment_rate

    def _build_regional_mmax(self) -> np.ndarray:
        """
        构建分区域 M_max 场 (基于构造区域分类, 仅抑制大震)

        分层: 已证实 M9 的巨型逆冲段 > 其他俯冲带 > 陆内碰撞 > 克拉通 > 洋中脊
        """
        lat_grid, lon_grid = np.meshgrid(self.lats, self.lons, indexing='ij')
        lon_norm = lon_grid.copy()
        lon_norm[lon_norm > 180] -= 360

        mmax = np.full((self.nlat, self.nlon), REGIONAL_M_MAX['craton'])

        # 俯冲带: 环太平洋 + 印尼-西南太平洋 (统一按 M8.2 起步)
        # 纬度上界取 62°N: 阿拉斯加-阿留申弧主体在 52–62°N, 原上界 60° 会漏掉
        sub = ((lon_grid >= 120) & (lon_grid <= 180) & (lat_grid >= -30) & (lat_grid <= 62)) | \
              ((lon_grid >= -180) & (lon_grid <= -60) & (lat_grid >= -60) & (lat_grid <= 62)) | \
              ((lon_grid >= 90) & (lon_grid <= 130) & (lat_grid >= -12) & (lat_grid <= 8))
        mmax[sub] = REGIONAL_M_MAX['subduction']

        # 已证实 M9 的巨型逆冲段
        for lat_min, lat_max, lon_a, lon_b in MEGATHRUST_M9_ZONES:
            in_lat = (lat_grid >= lat_min) & (lat_grid <= lat_max)
            if lon_a > lon_b:  # 跨经线
                in_lon = (lon_norm >= lon_a) | (lon_norm <= lon_b)
            else:
                in_lon = (lon_norm >= lon_a) & (lon_norm <= lon_b)
            mmax[in_lat & in_lon] = REGIONAL_M_MAX['megathrust_m9']

        # 洋中脊: 大西洋中脊 + 东太平洋海隆
        # ⚠ 东太平洋海隆的经度框不能宽到 -95: 那会把墨西哥西海岸俯冲带
        #   (1932 年哈利斯科 M8.1) 错标成洋中脊, 构造上限从 M8.2 掉到 M6.5。
        #   龙脊主体在 -115~-103、且以赤道以南为主, 故纬度上界取 5°N。
        ridge = ((lon_grid >= -40) & (lon_grid <= -10) & (lat_grid >= -60) & (lat_grid <= 60)) | \
                ((lon_grid >= -115) & (lon_grid <= -103) & (lat_grid >= -60) & (lat_grid <= 5))
        mmax[ridge] = REGIONAL_M_MAX['ridge']

        # 板内活动带: 喜马拉雅-中国-地中海 (不含已划入俯冲/巨逆冲的格子)
        intra = (lon_grid >= -10) & (lon_grid <= 140) & (lat_grid >= 25) & (lat_grid <= 55)
        mmax[intra & (mmax < REGIONAL_M_MAX['intraplate'])] = REGIONAL_M_MAX['intraplate']

        # 实测下限: 构造上限绝不能低于该处**实际发生过**的最大震级
        mmax = self._apply_observed_mmax_floor(mmax)

        return mmax

    def _apply_observed_mmax_floor(self, base: np.ndarray,
                                   radius_km: float = 300.0,
                                   min_lift_mag: float = 6.5) -> np.ndarray:
        """
        用实测目录给构造上限设下界 —— 这是一个**可核验的事实约束**。

        构造区域划分再精细也是人为的框, 而目录是事实: 若某格子 300 km 内
        1964 年发生过 M9.2, 那它的"构造上限"就不可能是 M7.0。
        在加入本约束前, 1900–2026 的 1622 个 M≥7 事件中有 27 个 (1.7%)
        落在自报"构造上限 < M7.0"的格子里 —— 即模型自相矛盾。

        实现: 对每个 M≥min_lift_mag 的历史事件, 把其震级写入
        radius_km 内所有格子的 mmax 下界 (取最大值)。
        """
        cache = os.path.join(self._cache_dir, 'mmax_observed_floor_v1.npy')
        if os.path.exists(cache):
            try:
                arr = np.load(cache)
                if arr.shape == base.shape:
                    return np.maximum(base, arr)
            except Exception:
                pass

        try:
            from .hazard_model_v2 import get_hazard_model_v2
            cat = get_hazard_model_v2().catalog
        except Exception as e:      # pragma: no cover
            logger.warning(f'[FP] 无法读取目录, 跳过构造上限实测下限: {e}')
            return base

        sel = cat['mag'] >= min_lift_mag
        lat = cat['lat'][sel]
        lon = cat['lon'][sel]
        mags = cat['mag'][sel]
        floor = np.zeros_like(base)

        for la, lo, mg in zip(lat, lon, mags):
            # 窗口大小按纬度收缩 (经度方向 1° 对应的 km 随 cos(lat) 减小)
            coslat = max(float(np.cos(np.radians(la))), 0.15)
            dlat = radius_km / 111.0
            dlon = radius_km / (111.0 * coslat)
            i0 = int(round((la + 89.75) / 0.5))
            j0 = int(round((lo + 179.75) / 0.5))
            hi = int(np.ceil(dlat / 0.5))
            hj = int(np.ceil(min(dlon, 180.0) / 0.5))
            i_lo, i_hi = max(0, i0 - hi), min(base.shape[0], i0 + hi + 1)
            j_lo, j_hi = max(0, j0 - hj), min(base.shape[1], j0 + hj + 1)
            if i_lo >= i_hi or j_lo >= j_hi:
                continue
            lat_w = self.lats[i_lo:i_hi][:, None]
            lon_w = self.lons[j_lo:j_hi][None, :]
            dy = (lat_w - la) * 111.0
            dx = (lon_w - lo) * 111.0 * coslat
            inside = (dx * dx + dy * dy) <= radius_km * radius_km
            sub_floor = floor[i_lo:i_hi, j_lo:j_hi]
            np.maximum(sub_floor, np.where(inside, mg, 0.0), out=sub_floor)

        try:
            os.makedirs(self._cache_dir, exist_ok=True)
            np.save(cache, floor)
        except Exception:
            pass
        n_lift = int((floor > base).sum())
        logger.info(f'[FP] 构造上限实测下限: {int(sel.sum())} 个 M≥{min_lift_mag} 事件, '
                    f'抬升 {n_lift} 个格子')
        return np.maximum(base, floor)

    @property
    def _cache_dir(self) -> str:
        from .config import CACHE_DIR
        return str(CACHE_DIR)

    def _load_spatial_prior(self) -> np.ndarray:
        """
        历史目录空间先验: USGS 过去 10 年 M≥5 目录 → 高斯平滑 → 归一化概率分布。

        第一性原理(Kostrov)给出了地震活动的总量和震级-频度，
        但 MORVEL 简化边界框的空间分辨率不足(相关性仅 0.03)。
        历史目录平滑(相关性 0.26)提供真实的空间分布。
        两者结合 = 物理总量 × 数据空间，这是 GEM 模型的公认做法。
        """
        from scipy.ndimage import gaussian_filter
        cache_file = os.path.join(self._cache_dir, 'seismicity_prior.npy')

        # 尝试缓存 (30天内有效)
        if os.path.exists(cache_file):
            age_days = (datetime.now() - datetime.fromtimestamp(os.path.getmtime(cache_file))).days
            if age_days < 30:
                prior = np.load(cache_file)
                if prior.shape == (self.nlat, self.nlon):
                    logger.info(f"[FP] 加载历史目录先验缓存 ({age_days}天前)")
                    return prior

        # 拉取 USGS 历史 M≥5 目录
        try:
            import urllib.request
            import json as _json
            start = (datetime.utcnow() - timedelta(days=int(PRIOR_YEARS * 365.25))).strftime('%Y-%m-%d')
            url = (f'https://earthquake.usgs.gov/fdsnws/event/1/query'
                   f'?format=geojson&starttime={start}&minmagnitude=5.0')
            logger.info(f"[FP] 拉取 USGS {PRIOR_YEARS:.0f}年 M≥5 目录构建空间先验...")
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = _json.loads(resp.read())

            grid = np.zeros((self.nlat, self.nlon))
            for ev in data.get('features', []):
                lon, lat = ev['geometry']['coordinates'][0], ev['geometry']['coordinates'][1]
                i = int(round((lat + 89.75) / GRID_RES))
                j = int(round((lon + 179.75) / GRID_RES))
                if 0 <= i < self.nlat and 0 <= j < self.nlon:
                    grid[i, j] += 1

            # 高斯平滑 (σ=PRIOR_SIGMA, 时间分离优化)
            prior = gaussian_filter(grid, sigma=PRIOR_SIGMA)
            prior = prior / max(prior.sum(), 1e-12)  # 归一化为概率分布

            np.save(cache_file, prior)
            logger.info(f"[FP] 历史目录先验已构建并缓存: {len(data.get('features', []))} 事件")
            return prior
        except Exception as e:
            logger.warning(f"[FP] 历史目录先验加载失败, 回退到 MORVEL 空间: {e}")
            # 回退: 用 MORVEL 矩率归一化作为空间先验
            prior = self.moment_rate / max(self.moment_rate.sum(), 1e-12)
            return prior

    def _gr_integral_moment(self) -> float:
        """GR 分布的总矩积分: ∫ 10^(-bM)·10^(c+dM) dM  (归一化用)"""
        # ∫_{M_min}^{M_max} 10^(c + (d-b)M) dM
        p = KANAMORI_D - GR_B  # = 0.5
        ln10 = np.log(10.0)
        # 解析积分: 10^c * [10^(p·M)/(p·ln10)] | M_min..M_max
        if abs(p) < 1e-9:
            integral = 10**KANAMORI_C * (M_MAX - M_MIN)
        else:
            integral = 10**KANAMORI_C * (10**(p * M_MAX) - 10**(p * M_MIN)) / (p * ln10)
        return integral

    def gr_rate_exceedance(self, m: float, use_hybrid: bool = True) -> np.ndarray:
        """
        每个网格每年 M≥m 的地震次数 λ(M≥m)，由矩守恒确定 (全局 b=1.0)。

        N(M)dM = N0·10^(-bM)dM，N0 由该网格总矩率 = ∫ N(M)·M0(M)dM 确定。
        λ(M≥m) = N0 · ∫_m^Mmax 10^(-bM) dM

        分区域 M_max 抑制: m 超过该网格区域 M_max 时 λ=0 (如洋中脊 M≥7=0)。
        b 值保持全局 1.0 (避免破坏总量守恒)。

        use_hybrid=True: 用混合矩率(Kostrov总量 × 三要素空间) — 默认
        use_hybrid=False: 用纯 Kostrov 矩率(MORVEL 空间)

        v2 接管后: 返回观测锚定的绝对率场, 全球 M≥5/6/7 = 1789.2/149.0/15.1 次/年
        (本系统目录 2000–2025 实测值。旧版用 1500/150/15 这组教科书圆整数,
         M≥5 低估 19.3% —— 空间分布取自目录、总量却用外部数字, 口径不自洽)
        """
        if getattr(self, '_v2', None) is not None:
            return self._v2.background_rate(m)
        moment_rate = self.moment_rate_hybrid if use_hybrid else self.moment_rate
        N0 = moment_rate / self._gr_norm

        ln10 = np.log(10.0)
        integral_exceed = (10**(-GR_B * m) - 10**(-GR_B * M_MAX)) / (GR_B * ln10)
        lam = N0 * integral_exceed

        # 分区域 M_max 抑制: m 超过区域上限的网格 λ=0
        lam = np.where(m > self.mmax_field, 0.0, lam)
        return lam

    def characteristic_magnitude(self, use_hybrid: bool = True) -> np.ndarray:
        """
        特征震级: "50年累积矩对应的震级"作为该网格最大预期震级参考。
        裁剪到分区域 M_max 上限 (避免板内/洋中脊高估大震)。
        """
        moment_rate = self.moment_rate_hybrid if use_hybrid else self.moment_rate
        M0_50yr = moment_rate * 50.0
        with np.errstate(divide='ignore', invalid='ignore'):
            M_char = (2.0/3.0) * np.log10(np.clip(M0_50yr, 1e-10, None)) - 6.07
        return np.minimum(M_char, self.mmax_field)

    def probability(self, m: float, days: float) -> np.ndarray:
        """
        未来 days 天 M≥m 的概率:
            λ_total = λ_background + λ_aftershock
            P = 1 - exp(-λ_total)

        余震项是**绝对发生率叠加**, 不是对背景率的乘性放大 —— 见文件头常量注释。
        """
        if getattr(self, '_v2', None) is not None:
            return self._v2.probability(m, days)
        lam_bg = self.gr_rate_exceedance(m) * (days / 365.25)
        lam_af = self.aftershock_expected_count(m, days)
        return 1.0 - np.exp(-(lam_bg + lam_af))

    def magnitude_capable(self) -> np.ndarray:
        """
        该网格**构造上可能产生的最大震级** M_capable(x)。

        ⚠ 语义澄清 (2026-10-23 修复):
          此前报告把 characteristic_magnitude() 的输出标注为"该网格 50 年最大
          预期震级", 这是**错误的**。characteristic_magnitude 返的是"50 年累积
          地震矩等效的单个事件震级", 对长复发周期的陆内源会严重偏低:
          藏北震中 50 年矩等效 M6.13, 而构造上限 M8.0, 实际发生了 M7.0。
          两者相差 1.87 级 —— 对公众发布"最大 M6.1"会让读者误以为 M7 不可能。

        物理上限由板块构造类型决定 (REGIONAL_M_MAX), 与累积矩无关。
        """
        return self.mmax_field.copy()

    def exceedance_probability(self, m: float, years: float = 50.0) -> np.ndarray:
        """
        未来 years 年内 M≥m 的超越概率 — 这才是 PSHA 的标准交付量。

            P(M≥m, T) = 1 - exp(-λ(M≥m)·T)

        与 probability() 的区别: 不含余震项, 是长期危险性 (time-independent)。
        公众沟通应使用本量, 而不是"特征震级"。
        """
        lam = self.gr_rate_exceedance(m) * years
        return 1.0 - np.exp(-lam)

    def _calibrate_total_rate(self, target_m5: float = 1500.0):
        """
        总量标定: 把 Kostrov 矩率缩放到使全球 M≥5 活动率 = target_m5。

        Kostrov 公式的 μ(剪切模量 2-4e10) 和 H(孕震层 10-20km) 有 ±50% 不确定性,
        且 MORVEL 速度 clip 修正(汤加异常 817→250 mm/yr)会略降总量。
        用 USGS 长期平均 M≥5 活动率(1500次/年)标定, 保证总量正确(空间分布不变)。
        """
        raw_rate5 = self.gr_rate_exceedance(5.0).sum()
        if raw_rate5 > 0:
            scale = target_m5 / raw_rate5
            self.moment_rate = self.moment_rate * scale
            self.moment_rate_hybrid = self.moment_rate_hybrid * scale
            logger.info(f"[FP] 总量标定: 缩放系数={scale:.3f} (M≥5 {raw_rate5:.0f}→{target_m5:.0f}/年)")

    def _load_recent_mainshocks(self, days_back: float = AFTERSHOCK_DAYS_BACK,
                                min_mag: float = AFTERSHOCK_MIN_MAG) -> List[Dict]:
        """
        拉取近 days_back 天的 M≥min_mag 事件, 作为余震序列的"主震源"。

        返回 [{lat, lon, mag, elapsed_days}], 按 elapsed 升序。
        失败时返回空列表 → 余震项为 0, 退化为纯长期泊松 (安全降级)。
        """
        try:
            import urllib.request
            import json as _json
            start = (datetime.utcnow() - timedelta(days=days_back)).strftime('%Y-%m-%d')
            url = (f'https://earthquake.usgs.gov/fdsnws/event/1/query'
                   f'?format=geojson&starttime={start}&minmagnitude={min_mag}')
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = _json.loads(resp.read())
        except Exception as e:
            logger.warning(f"[FP] 主震目录加载失败, 余震项置零: {e}")
            return []

        now = datetime.utcnow()
        out = []
        for ev in data.get('features', []):
            try:
                c = ev['geometry']['coordinates']
                mag = ev['properties'].get('mag')
                t = ev['properties'].get('time')
                if mag is None or t is None or c[1] is None or c[0] is None:
                    continue
                elapsed = max(0.0, (now - datetime.utcfromtimestamp(t / 1000)).total_seconds() / 86400.0)
                out.append({'lat': float(c[1]), 'lon': float(c[0]),
                            'mag': float(mag), 'elapsed_days': elapsed})
            except (KeyError, IndexError, TypeError, OSError, ValueError):
                continue
        out.sort(key=lambda e: e['elapsed_days'])
        logger.info(f"[FP] 余震源: {len(out)} 个 M≥{min_mag} 事件 (近 {days_back:.0f} 天)")
        return out

    def aftershock_expected_count(self, m: float, days: float) -> np.ndarray:
        """
        未来 days 天内 M≥m 余震的**期望次数场** (Omori-Utsu)。

            N(x) = Σᵢ K(Mᵢ) · ∫_{tᵢ}^{tᵢ+days} (τ+c)^(-p) dτ
                   · 10^(-b·(m - M_ref)) · exp(-dᵢ²/2σ²)

            K(M) = K₀ · 10^(M - 7)     (Reasenberg-Jones 生产率律)

        标定: K₀=0.101 → M7.0 主震在 7 天内产生约 0.5 次 M≥5 余震
        (即 P ≈ 39%), 与 USGS 业务化余震预报的历史区间 30–60% 一致。
        M6.0 主震对应 N≈0.05 (P≈5%), 亦与文献相符。

        这是对原乘性 trigger(上限 2.0) 的根本替换: 藏北背景率仅
        1.4e-5 次/天, 乘性放大 2 倍毫无意义; 而实际余震率约 0.07 次/天,
        两者相差 5000 倍 —— 必须用绝对项叠加。
        """
        field = np.zeros((self.nlat, self.nlon))
        if getattr(self, '_v2', None) is not None:
            return self._v2.aftershock_rate(m, days)
        if not self.mainshocks:
            return field

        mag_factor = 10.0 ** (-AFTERSHOCK_B * (m - AFTERSHOCK_M_REF))
        if mag_factor <= 0:
            return field

        # 时间积分: ∫(τ+c)^-p dτ, p=1 → ln((t+days+c)/(t+c))
        deg = 3.0  # 只在震中 ±3° 内计算, 加速
        for ev in self.mainshocks:
            t0 = ev['elapsed_days']
            integ = np.log((t0 + days + AFTERSHOCK_KC) / (t0 + AFTERSHOCK_KC))
            amp = AFTERSHOCK_K0 * (10.0 ** (ev['mag'] - 7.0)) * integ * mag_factor
            if amp <= 0:
                continue

            lat0, lon0 = ev['lat'], ev['lon']
            i0 = np.searchsorted(self.lats, lat0 - deg)
            i1 = np.searchsorted(self.lats, lat0 + deg)
            j_lo, j_hi = lon0 - deg, lon0 + deg
            if j_lo < -179.75 or j_hi > 179.75:
                j0, j1 = 0, self.nlon  # 跨经线: 全经度计算
            else:
                j0 = np.searchsorted(self.lons, j_lo)
                j1 = np.searchsorted(self.lons, j_hi)
            if i0 >= i1 or j0 >= j1:
                continue

            sub_lats = self.lats[i0:i1][:, None]
            sub_lons = self.lons[j0:j1][None, :]
            dlat = (sub_lats - lat0) * 111.0
            dlon = (sub_lons - lon0) * 111.0 * np.cos(np.radians(lat0))
            dist2 = dlat ** 2 + dlon ** 2
            field[i0:i1, j0:j1] += amp * np.exp(-dist2 / (2 * AFTERSHOCK_SIGMA_KM ** 2))

        return field

    @property
    def trigger_field(self) -> np.ndarray:
        """
        向后兼容属性: M≥5/7天 的余震相对放大倍数 (1 + N_af / N_bg)。

        仅供调用方展示"当前余震活动强度", 已不参与 probability() 计算。
        """
        af = self.aftershock_expected_count(5.0, 7.0)
        bg = self.gr_rate_exceedance(5.0) * (7.0 / 365.25)
        with np.errstate(divide='ignore', invalid='ignore'):
            ratio = np.where(bg > 1e-12, af / np.maximum(bg, 1e-12), 0.0)
        return 1.0 + np.nan_to_num(ratio)

    def predict(self, m_threshold: float = 5.0, days: float = 7.0,
                top_k: int = 100, china_only: bool = False) -> Dict:
        """
        输出未来 days 天 M≥m_threshold 的高风险网格 Top-K。

        每个网格同时返回三类**语义不同**的量, 不可混用:
          - probability       : 未来 days 天 M≥m 的概率 (含余震项, 短期)
          - m_capable         : 该网格构造上可能的最大震级 (物理上限)
          - m_50yr_moment_eq  : 50 年累积矩等效的单个事件震级 (诊断量, 非上限!)
          - p50_m6 / p50_m7   : 未来 50 年 M≥6 / M≥7 的超越概率 (长期危险性)
        """
        prob = self.probability(m_threshold, days)
        rate = self.gr_rate_exceedance(m_threshold)
        m_char = self.characteristic_magnitude()
        m_cap = self.magnitude_capable()
        p50_m6 = self.exceedance_probability(6.0, 50.0)
        p50_m7 = self.exceedance_probability(7.0, 50.0)

        # 可选中国区域过滤
        if china_only:
            lat_i = (self.lats >= 18) & (self.lats <= 54)
            lon_j = (self.lons >= 73) & (self.lons <= 135)
            prob = prob.copy()
            prob[~lat_i, :] = 0
            prob[:, ~lon_j] = 0

        # 取概率最高的 top_k 个网格
        flat = prob.ravel()
        k = min(top_k, int((flat > 0).sum()))
        if k == 0:
            return {'method': 'first-principles', 'total_predictions': 0, 'predictions': []}
        top_idx = np.argpartition(flat, -k)[-k:]
        top_idx = top_idx[np.argsort(flat[top_idx])[::-1]]

        predictions = []
        for rank, idx in enumerate(top_idx, start=1):
            i, j = idx // self.nlon, idx % self.nlon
            predictions.append({
                'rank': rank,
                'lat': round(float(self.lats[i]), 2),
                'lon': round(float(self.lons[j]), 2),
                'probability': round(float(prob[i, j]), 4),
                'rate_per_year': round(float(rate[i, j]), 4),
                'm_capable': round(float(m_cap[i, j]), 1),
                'm_50yr_moment_eq': round(float(m_char[i, j]), 1),
                'p50_m6': round(float(p50_m6[i, j]), 4),
                'p50_m7': round(float(p50_m7[i, j]), 4),
                # 兼容旧字段名, 但语义已澄清为"50年矩等效", 不是上限
                'characteristic_mag': round(float(m_char[i, j]), 1),
                'moment_rate': float(self.moment_rate_hybrid[i, j]),
                'strain_rate': float(self.strain_rate[i, j]),
            })

        return {
            'method': 'first-principles (Kostrov + Kanamori + Gutenberg-Richter + 历史目录先验)',
            'params': {'m_threshold': m_threshold, 'days': days, 'top_k': top_k},
            'total_predictions': len(predictions),
            'predictions': predictions,
            'global_total_moment_rate': float(self.moment_rate.sum()),
            'global_rate_m_ge_5': float(self.gr_rate_exceedance(5.0).sum()),
            'global_rate_m_ge_6': float(self.gr_rate_exceedance(6.0).sum()),
            'global_rate_m_ge_7': float(self.gr_rate_exceedance(7.0).sum()),
            'timestamp': datetime.utcnow().isoformat(),
        }

    def grid_rate_field(self, m: float) -> np.ndarray:
        """返回 M≥m 的活动率场 (用于前端/地图)"""
        return self.gr_rate_exceedance(m)


# 全局单例
_fp_engine: Optional[FirstPrinciplesEngine] = None


def get_first_principles_engine() -> FirstPrinciplesEngine:
    global _fp_engine
    if _fp_engine is None:
        _fp_engine = FirstPrinciplesEngine()
    return _fp_engine
