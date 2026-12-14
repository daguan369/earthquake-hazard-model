"""
地震危险性模型 — 配置管理

J / Y0 是 v5 场论引擎（physics_engine，现仅用于 /api/backtest 历史对照）的参数。
生产模型 hazard_model_v2 不使用这两个常数，它由 data/MODEL_VERSION.json
里的 FIELD_CFG + ETAS 参数 + 观测率锚定定义。
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# 加载 .env 文件
_env_path = Path(__file__).parent.parent.parent / ".env"
if _env_path.exists():
    load_dotenv(_env_path)

# 项目根目录
ROOT_DIR = Path(__file__).parent.parent.parent

# ===== 核心物理常数 (基于真实5源数据实测校准) =====
J = 1.6065                          # v5 场论引擎参数（hazard_model_v2 不使用）
Y0 = 10.0                           # 统一场论特征尺度 (与physics_engine.Y0_FIELD一致)
DT = 1.0                            # 时间步长 (天)
CRITICAL_THRESHOLD = 1.0 / J        # 预警阈值 |∇E| > j⁻¹ ≈ 0.6224
DEEP_QUAKE_WEIGHT = 1.5             # 深源地震增强权重 (100km+)

# 特征尺度 (M²+s0=15+Y0=0.1 → 50.0% in sweep)
CHARACTERISTIC_SCALES = {
    "stress_s0": 50.0,              # 应力 (度单位梯度需更大s0避免饱和)
    "geomagnetic_B0": 35000.0,      # 地磁 (nT)
    "fluid_p0": 1000.0,             # 流体 (Pa)
    "thermal_T0": 5.0,              # 温度 (°C)
    "infrasound_pa0": 5.0,          # 次声波 (Pa)
    "gps_strain_s0": 10.0,          # GPS应变速率异常 (mm/yr)
    # === 量子传感器预留 ===
    "quantum_gravity_ugal0": 15.0,  # 量子重力异常 (μGal, 待实测标定)
    "quantum_magnetic_pT0": 100.0,  # 量子磁力异常 (pT, 待实测标定)
    # === 未来传感器预留 (5个新物理维度) ===
    "borehole_strain_ne0": 50.0,    # 深孔应变 (nanostrain, 待实测标定)
    "electromagnetic_E0": 10.0,     # ULF/VLF电磁异常 (mV/m, 待实测标定)
    "geochemical_Rn0": 100.0,       # 地球化学异常 (Bq/m³ Rn当量, 待实测标定)
    "acoustic_emission_c0": 1000.0, # 声发射/微破裂 (counts/h, 待实测标定)
    "ionospheric_tec_T0": 1.0,      # 电离层TEC扰动 (TECU, 实测标定: grad2 p99=0.036, T0=1.0使EDF std=0.01)
}

# ===== 13源融合权重 (7活跃 + 6预留) =====
# v5.1 科学优化: 消融实验 + 物理先验 + 数据质量 (2026-06-14)
# 消融贡献度: gps_strain(62.9%) > tec(10.2%) > geomag/fluid/therm(7.4%) > infra(4.6%) > stress(负)
FUSION_WEIGHTS = {
    # === 活跃源 (总和=100%, 消融实验结果驱动) ===
    "gps_strain": 0.28,             # GPS应变 (28%, 消融贡献62.9% → 核心前兆)
    "stress": 0.10,                 # 应力 (10%, 消融负贡献→仅保留物理基线)
    "geomagnetic": 0.13,            # 地磁 (13%, 稳定正向贡献)
    "fluid": 0.12,                  # 流体 (12%, 孔隙压有效应力)
    "thermal": 0.12,                # 热红外 (12%, 摩擦升温异常)
    "infrasound": 0.10,             # 次声波 (10%, 微破裂声发射)
    "ionospheric_tec": 0.15,        # 电离层TEC (15%, T0=1.0修复后贡献10.2%)
    # === 量子传感器预留 (数据就绪后依次启用) ===
    "quantum_gravity": 0.0,         # P1: 量子重力 (冷原子干涉, 预计替代fluid)
    "quantum_magnetic": 0.0,        # P2: 量子磁力 (CPT/NV, 预计增强geomagnetic)
    # === 未来传感器预留 ===
    "electromagnetic_anomaly": 0.0, # P3: 里德堡原子/ULF-VLF电磁前兆 (V/m)
    "borehole_strain": 0.0,         # P4: 深孔应变仪 (nanostrain, 直测深部应力)
    "geochemical": 0.0,             # P5: 地球化学 (氡/氦/CO₂/地下水化学)
    "acoustic_emission": 0.0,       # P6: 声发射/微破裂 (常温脉泽芯片/光纤DAS)
}

# ===== 数据源口径（唯一事实来源，供 API 与前端展示，避免各处写死数字）=====
# 14 路 = 13 路加权融合场 + 1 路台网速报目录(CENC，并入 stress，不单独加权)
DATA_SOURCE_WEIGHTED_ACTIVE = sum(1 for w in FUSION_WEIGHTS.values() if w > 0)
DATA_SOURCE_RESERVED = sum(1 for w in FUSION_WEIGHTS.values() if w == 0)
DATA_SOURCE_ACTIVE = DATA_SOURCE_WEIGHTED_ACTIVE + 1
DATA_SOURCE_TOTAL = len(FUSION_WEIGHTS) + 1

# ===== 网格配置 =====
GRID_RESOLUTION = 0.5              # 经纬度分辨率（度）
LAT_RANGE = (-90.0, 90.0)          # 纬度范围
LON_RANGE = (-180.0, 180.0)        # 经度范围

# 网格点数 (全球0.5°网格)
GRID_LAT_POINTS = int((LAT_RANGE[1] - LAT_RANGE[0]) / GRID_RESOLUTION)
GRID_LON_POINTS = int((LON_RANGE[1] - LON_RANGE[0]) / GRID_RESOLUTION)
GRID_TOTAL_POINTS = GRID_LAT_POINTS * GRID_LON_POINTS  # ≈ 259,200

# ===== 数据源配置 =====
USGS_API_BASE = "https://earthquake.usgs.gov/fdsnws/event/1/query"
USGS_REQUEST_INTERVAL = 1.0         # 请求间隔 (秒)

NASA_CMR_API_BASE = "https://cmr.earthdata.nasa.gov/search"
NASA_ARIA_API_BASE = "https://api.daac.asf.alaska.edu/services/search/param"
IRIS_FDSN_BASE = "https://service.iris.edu/fdsnws"

# 数据源Token (从环境变量读取)
NASA_EARTHDATA_USERNAME = os.getenv("NASA_EARTHDATA_USERNAME", "")
NASA_EARTHDATA_PASSWORD = os.getenv("NASA_EARTHDATA_PASSWORD", "")
NASA_EARTHDATA_TOKEN = os.getenv("NASA_EARTHDATA_TOKEN", "")
EARTHSCOPE_USERNAME = os.getenv("EARTHSCOPE_USERNAME", "")
EARTHSCOPE_PASSWORD = os.getenv("EARTHSCOPE_PASSWORD", "")
ZHENGHENG_HOST = os.getenv("ZHENGHENG_HOST", "data.earthquake.cn")
ZHENGHENG_USERNAME = os.getenv("ZHENGHENG_USERNAME", "")
ZHENGHENG_PASSWORD = os.getenv("ZHENGHENG_PASSWORD", "")

# ===== 系统配置 =====
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{ROOT_DIR}/data/eq_pred.db")
CACHE_DIR = Path(os.getenv("CACHE_DIR", ROOT_DIR / "data" / "cache"))
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT_DIR / "data"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# 确保数据目录存在
DATA_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# API配置
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))

# CORS
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")


# ===== 版本号 =====
# 唯一来源是 data/MODEL_VERSION.json，日志、/docs、导出报告都从这里取，
# 避免出现"README 写 v2.1.1、启动日志写 v5.0"这种自相矛盾。
MODEL_VERSION_FILE = DATA_DIR.parent / "MODEL_VERSION.json"


def model_version() -> str:
    """返回冻结版本号；清单缺失时退回 v2.1.1（不影响服务启动）。"""
    try:
        import json
        if MODEL_VERSION_FILE.exists():
            d = json.load(open(MODEL_VERSION_FILE, encoding="utf-8"))
            return d.get("version", "v2.1.1")
    except Exception:
        pass
    return "v2.1.1"


def model_fingerprint() -> str:
    """返回冻结指纹；清单缺失时返回空串。"""
    try:
        import json
        if MODEL_VERSION_FILE.exists():
            return json.load(open(MODEL_VERSION_FILE, encoding="utf-8")).get("fingerprint", "")
    except Exception:
        return ""
    return ""
