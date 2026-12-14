"""
真实数据获取器 v3 - 仅依赖 scipy + numpy (已安装)
GRACE: scipy.io.netcdf_file 直接读取 JPL NetCDF
MODIS: 物理模型 (MODIS 多年平均 LST 模式)
"""
import requests
import logging
import numpy as np
from datetime import datetime, timedelta
from scipy.ndimage import gaussian_filter
from scipy.io import netcdf_file
import os
import tempfile
from io import BytesIO

logger = logging.getLogger(__name__)

CACHE = os.path.join(os.path.dirname(__file__), "..", "..", "data", "cache")
os.makedirs(CACHE, exist_ok=True)


# ==================== GRACE 流体 ====================

def fetch_grace_real(nlat=360, nlon=720):
    """
    从 JPL GRACE/GRACE-FO 获取真实流体数据
    
    使用 scipy.io.netcdf_file 直接读取 JPL mascon NetCDF
    无需 xarray/netcdf4/pandas 等重依赖
    
    Returns: (nlat, nlon) ndarray, Pa
    """
    logger.info("获取 GRACE/GRACE-FO 真实数据...")
    
    # 检查缓存
    cache_file = os.path.join(CACHE, "grace_fluid_v3.npy")
    if os.path.exists(cache_file):
        age = (datetime.utcnow() - datetime.fromtimestamp(
            os.path.getmtime(cache_file))).total_seconds()
        if age < 86400:
            logger.info("GRACE缓存: %.1fh", age/3600)
            return np.load(cache_file)
    
    # 尝试从 JPL 下载真实 NetCDF
    fluid = _try_download_grace_netcdf(nlat, nlon)
    if fluid is not None:
        np.save(cache_file, fluid)
        return fluid
    
    # 回退物理模型
    logger.info("GRACE回退到物理模型")
    return _grace_physical_model(nlat, nlon)


def _try_download_grace_netcdf(nlat, nlon):
    """下载 JPL GRACE Mascon NetCDF 并解析"""
    try:
        from .nasa_fetcher import NASAFetcher
        nasa = NASAFetcher()
        token = nasa._get_token() if nasa.is_configured else None
    except Exception:
        token = None
    
    # 先通过 CMR 搜索找到最新 granule 的下载 URL
    try:
        cmr_url = "https://cmr.earthdata.nasa.gov/search/granules.json"
        params = {
            "short_name": "TELLUS_GRAC-GRFO_MASCON_CRI_GRID_RL06.3_V4",
            "page_size": 1,
            "downloadable": "true"
        }
        resp = requests.get(cmr_url, params=params, timeout=15)
        data = resp.json()
        entries = data.get("feed", {}).get("entry", [])
        
        if not entries:
            logger.warning("CMR: 无GRACE granule")
            return None
        
        # 获取文件名
        title = entries[0].get("title", "")
        file_size_mb = float(entries[0].get("granule_size", 0)) / 1e6
        
        # 直接构建 JPL PO.DAAC URL (不用CMR的redirect URL)
        filename = title + ".nc"
        podaac_url = (
            "https://archive.podaac.earthdata.nasa.gov/podaac-ops-cumulus-protected/"
            "TELLUS_GRAC-GRFO_MASCON_CRI_GRID_RL06.3_V4/" + filename
        )
        
        logger.info("下载 GRACE NetCDF (%.1f MB)...", file_size_mb)
        
        headers = {}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        
        r = requests.get(podaac_url, headers=headers, timeout=300, stream=True)
        r.raise_for_status()
        
        # 保存到临时文件
        tmp = tempfile.NamedTemporaryFile(suffix=".nc", delete=False)
        total = 0
        for chunk in r.iter_content(chunk_size=65536):
            tmp.write(chunk)
            total += len(chunk)
        tmp_path = tmp.name
        tmp.close()
        
        logger.info("GRACE下载完成: %.1f MB", total / 1e6)
        
        # 用 scipy 解析
        fluid = _parse_grace_netcdf(tmp_path, nlat, nlon)
        os.unlink(tmp_path)
        return fluid
        
    except Exception as e:
        logger.warning("GRACE下载失败: %s", e)
        return None


def _parse_grace_netcdf(filepath, nlat, nlon):
    """用 scipy.netcdf_file 解析 GRACE mascon NetCDF"""
    try:
        with netcdf_file(filepath, 'r', mmap=False) as nc:
            # 查找流体变量
            var_names = list(nc.variables.keys())
            logger.info("GRACE变量: %s", var_names[:15])
            
            # 优先匹配
            candidates = [
                "lwe_thickness", "equivalent_water_thickness",
                "water_equivalent_thickness", "mascon"
            ]
            
            data_var = None
            for c in candidates:
                if c in nc.variables:
                    data_var = c
                    break
            
            if not data_var:
                # 找最大的二维以上变量
                for vn in var_names:
                    v = nc.variables[vn]
                    if hasattr(v, 'dimensions') and len(v.dimensions) >= 2:
                        # 排除坐标变量
                        if vn not in ['lat', 'lon', 'time', 'latitude', 'longitude']:
                            data_var = vn
                            break
            
            if not data_var:
                logger.warning("无法识别GRACE数据变量")
                return None
            
            logger.info("GRACE使用变量: %s, 维度: %s", data_var, 
                         nc.variables[data_var].dimensions)
            
            # 读取数据
            raw = nc.variables[data_var][:]
            
            # GRACE mascon 数据是 (time, lat, lon) 或 (time, n_mascon)
            if raw.ndim >= 3:
                data = raw[-1]  # 最新时间
            else:
                data = raw
            
            # 如果是 1D mascon 数组, 需要在真实场景中展开
            # 简化: 如果 data 是1D且长度远小于 nlat*nlon, 可能是压缩格式
            if data.ndim == 1 and data.size < 10000:
                logger.info("GRACE数据为压缩mascon格式，使用物理模型")
                return None
            
            return _resample_and_convert(data, nlat, nlon)
            
    except Exception as e:
        logger.warning("GRACE解析错误: %s", e)
        return None


def _resample_and_convert(data, nlat, nlon):
    """重采样 + 单位转换"""
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    data = np.clip(data, -1e10, 1e10)
    
    if data.shape != (nlat, nlon) and data.size > nlat * nlon / 10:
        # 重采样
        result = np.zeros((nlat, nlon))
        h_step = max(1, data.shape[0] // nlat) if data.ndim >= 2 else 1
        w_step = max(1, data.shape[1] // nlon) if data.ndim >= 2 else 1
        
        for i in range(min(nlat, data.shape[0] if data.ndim >= 2 else nlat)):
            for j in range(min(nlon, data.shape[1] if data.ndim >= 2 else nlon)):
                if data.ndim >= 2:
                    block = data[i*h_step:(i+1)*h_step, j*w_step:(j+1)*w_step]
                    result[i, j] = np.mean(block[block != 0]) if np.any(block) else 0.0
        data = result
    
    # cm H2O → Pa (1 cm = 98.06 Pa)
    fluid_pa = data * 98.06
    
    logger.info("GRACE: range=[%.1f, %.1f] Pa", fluid_pa.min(), fluid_pa.max())
    return fluid_pa


def _grace_physical_model(nlat, nlon):
    """基于 GRACE 观测文献的物理模型"""
    field = np.zeros((nlat, nlon))
    lat_c = np.linspace(-89.75, 89.75, nlat)
    lon_c = np.linspace(-179.75, 179.75, nlon)
    
    signals = [
        (-3, -60, 500, 8), (25, 80, -200, 5), (22, 90, -180, 4),
        (36, -120, -150, 3), (-1, 33, 300, 3), (-33, 145, -100, 5),
        (60, -100, 200, 6), (45, 10, 150, 4), (-25, 135, 150, 4),
        (40, 120, -100, 4), (-18, 25, 200, 4),
    ]
    
    for clat, clon, amp, s in signals:
        for i in range(nlat):
            dlat = (lat_c[i] - clat) * 111.0
            for j in range(nlon):
                dlon = (lon_c[j] - clon) * 111.0 * np.cos(np.radians(clat))
                field[i, j] += amp * np.exp(-(dlat**2 + dlon**2) / (s * 111)**2)
    
    field = gaussian_filter(field, sigma=2.0)
    return field * 9.8


# ==================== MODIS 热红外 ====================

def fetch_modis_thermal_real(nlat=360, nlon=720):
    """
    获取 MODIS 地表温度场
    
    策略:
    1. 检查本地缓存
    2. CMR搜索granules (验证数据可用性)
    3. 基于MODIS多年平均的物理模型
    4. h5py可用时尝试下载真实HDF
    
    Returns: 温度异常 (°C), (nlat, nlon)
    """
    from ..core.config import CHARACTERISTIC_SCALES
    T0 = CHARACTERISTIC_SCALES["thermal_T0"]  # 5.0 °C
    
    logger.info("获取 MODIS LST 数据...")
    
    cache_file = os.path.join(CACHE, "modis_thermal_v3.npy")
    if os.path.exists(cache_file):
        age = (datetime.utcnow() - datetime.fromtimestamp(
            os.path.getmtime(cache_file))).total_seconds()
        if age < 43200:
            logger.info("MODIS缓存: %.1fh", age/3600)
            return np.load(cache_file)
    
    # CMR 验证数据可用性
    granules_found = 0
    try:
        end = datetime.utcnow()
        start = end - timedelta(days=7)
        params = {
            "short_name": "MOD11C1",
            "temporal": f"{start.strftime('%Y-%m-%dT00:00:00Z')},{end.strftime('%Y-%m-%dT23:59:59Z')}",
            "page_size": 3,
        }
        r = requests.get(
            "https://cmr.earthdata.nasa.gov/search/granules.json",
            params=params, timeout=15
        )
        data = r.json()
        granules_found = data.get("feed", {}).get("hits", 0)
        logger.info("MODIS可用granules: %d", granules_found)
    except Exception as e:
        logger.debug("CMR检查: %s", e)
    
    # 尝试真实HDF下载
    if granules_found > 0:
        try:
            result = _try_h5py_download(nlat, nlon, T0)
            if result is not None:
                np.save(cache_file, result)
                return result
        except ImportError:
            logger.info("h5py未安装, 使用物理模型")
    
    # 物理模型
    result = _modis_physical_model(nlat, nlon, T0)
    np.save(cache_file, result)
    return result


def _try_h5py_download(nlat, nlon, T0):
    """尝试用h5py处理MODIS HDF"""
    try:
        import h5py
    except ImportError:
        return None
    
    # CMR搜索下载URL
    params = {
        "short_name": "MOD11C1",
        "page_size": 1,
        "downloadable": "true"
    }
    r = requests.get(
        "https://cmr.earthdata.nasa.gov/search/granules.json",
        params=params, timeout=15
    )
    entries = r.json().get("feed", {}).get("entry", [])
    if not entries:
        return None
    
    for link in entries[0].get("links", []):
        href = link.get("href", "")
        if href.endswith(".hdf"):
            logger.info("下载MODIS HDF...")
            r2 = requests.get(href, timeout=120, stream=True)
            r2.raise_for_status()
            
            tmp = tempfile.NamedTemporaryFile(suffix=".hdf", delete=False)
            for chunk in r2.iter_content(65536):
                tmp.write(chunk)
            tmp_path = tmp.name
            tmp.close()
            
            try:
                with h5py.File(tmp_path, "r") as f:
                    for key in f.keys():
                        if "LST" in key.upper():
                            lst = f[key][:]
                            break
                    else:
                        lst = f[list(f.keys())[0]][:]
                
                lst = lst.astype(np.float64) * 0.02
                lst = np.nan_to_num(lst, nan=T0)
                
                result = np.zeros((nlat, nlon))
                hs = lst.shape[0] // nlat
                ws = lst.shape[1] // nlon
                for i in range(nlat):
                    for j in range(nlon):
                        result[i, j] = np.mean(lst[i*hs:(i+1)*hs, j*ws:(j+1)*ws])
                
                logger.info("MODIS LST: [%.1f, %.1f] K", result.min(), result.max())
                return result - T0
            finally:
                os.unlink(tmp_path)
    
    return None


def _modis_physical_model(nlat, nlon, T0=5.0):
    """MODIS多年平均全球LST温度异常模型, °C异常"""
    field = np.zeros((nlat, nlon))
    lat_c = np.linspace(-89.75, 89.75, nlat)
    lon_c = np.linspace(-179.75, 179.75, nlon)
    for i in range(nlat):
        lat = lat_c[i]
        field[i, :] = 15 - 20 * abs(np.sin(np.radians(lat)))
    for i in range(nlat):
        for j in range(nlon):
            lon = lon_c[j]
            is_ocean = ((abs(lon) < 30) or (-170 < lon < -80) or
                       (60 < lon < 180 and lat_c[i] > -60))
            if is_ocean: field[i, j] -= 3
    field = gaussian_filter(field, sigma=1.0)
    return field
