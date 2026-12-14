"""
API 路由 — 预测类端点统一走 production_api（hazard_model_v2），
其余端点（事件、导出、数据源状态、历史回测）保留 v5 引擎作对照。
"""
from fastapi import APIRouter, Query, HTTPException
from fastapi.responses import Response
from urllib.parse import quote
from typing import Optional, List, Dict
from datetime import datetime, timedelta

from ..core.physics_engine import get_physics_engine
from ..core.config import FUSION_WEIGHTS, CRITICAL_THRESHOLD, J, model_version
from ..core.grid import get_grid
from . import production_api
from ..fetchers.usgs_fetcher import USGSFetcher
from ..fetchers.nasa_fetcher import NASAFetcher
from ..fetchers.earthscope_fetcher import EarthScopeFetcher
import numpy as np
import logging

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")

engine = get_physics_engine()
usgs = USGSFetcher()
nasa = NASAFetcher()
earthscope = EarthScopeFetcher()
grid = get_grid()


# ============================================================
# Helper: compute_local_edf (multi-scale EDF with curvature)
# ============================================================
def _compute_local_edf(field: np.ndarray) -> np.ndarray:
    """多尺度存在度场 + 应力曲率项 (统一场论守恒律边界项)"""
    from scipy.ndimage import gaussian_filter, laplace
    edf_fused = np.zeros_like(field)
    lambda_curv = 0.3
    for sigma_s, weight in [(0, 0.5), (3, 0.3), (10, 0.2)]:
        fs = gaussian_filter(field, sigma=sigma_s) if sigma_s > 0 else field
        gl, gn = grid.compute_gradient(fs)
        gm = np.sqrt(gl**2 + gn**2)
        lap = np.abs(laplace(fs))
        combined = gm**2 + lambda_curv * lap**2
        edf_fused += weight * np.exp(-engine.j * combined / engine.y0)
    return edf_fused


def _compute_gradient_magnitude(edf: np.ndarray) -> np.ndarray:
    """计算 |<U+2207>E| 用于预警判断"""
    grad_lat, grad_lon = grid.compute_gradient(edf)
    return np.sqrt(grad_lat**2 + grad_lon**2)


def _load_all_fields():
    """确保6源真实数据 + GPS应变 + 量子预留 已加载到引擎"""
    from ..core.real_data_pipeline import get_real_data_pipeline
    pipeline = get_real_data_pipeline()

    if not bool(np.any(engine.fields.get("geomagnetic", 0))):
        engine.update_field("geomagnetic", pipeline.get_geomagnetic_field())
    if not bool(np.any(engine.fields.get("fluid", 0))):
        engine.update_field("fluid", pipeline.get_fluid_field())
    if not bool(np.any(engine.fields.get("thermal", 0))):
        engine.update_field("thermal", pipeline.get_thermal_field())
    if not bool(np.any(engine.fields.get("infrasound", 0))):
        engine.update_field("infrasound", pipeline.get_infrasound_field())
    if not bool(np.any(engine.fields.get("gps_strain", 0))):
        try:
            from ..fetchers.gps_fetcher import get_gps_fetcher
            gps = get_gps_fetcher()
            gps_strain = gps.get_cached_strain_field(max_age_hours=168)  # 缓存放宽到7天
            if gps_strain is None:
                from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
                with ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(
                        gps.fetch_displacement_anomalies, lookback_days=90, max_stations=20
                    )
                    try:
                        gps_strain = future.result(timeout=45)
                        if gps_strain is not None and np.any(gps_strain):
                            gps.save_strain_field(gps_strain)
                    except FutureTimeout:
                        logger.warning("[GPS] 在线获取超时(45s)，使用零场")
                        gps_strain = None
                    except Exception as gps_err:
                        logger.warning(f"[GPS] 在线获取失败，使用零场: {gps_err}")
                        gps_strain = None
            if gps_strain is not None and np.any(gps_strain):
                engine.update_field("gps_strain", gps_strain)
            else:
                engine.update_field("gps_strain", np.zeros((360, 720)))
        except Exception as e:
            logger.warning(f"[GPS] 应变场加载失败，使用零场: {e}")
            engine.update_field("gps_strain", np.zeros((360, 720)))


def _parse_event_time(t, cutoff=None):
    """Parse event time, optionally filtering by cutoff"""
    if not t:
        return None if cutoff is None else False
    try:
        if isinstance(t, (int, float)) or (isinstance(t, str) and t.isdigit()):
            ts = float(t) / 1000.0 if float(t) > 1e12 else float(t)
            dt = datetime.fromtimestamp(ts)
        else:
            dt = datetime.fromisoformat(t.replace("Z", "+00:00").split("+")[0])
        if cutoff is not None:
            return dt.replace(tzinfo=None) > cutoff
        return dt
    except:
        return None if cutoff is None else False


# ============================================================
# API Endpoints
# ============================================================

@router.get("/events")
async def get_events(
    days: int = Query(7, ge=1, le=90, description="查询天数"),
    min_magnitude: float = Query(2.5, ge=0, le=9.5),
):
    """获取近期USGS地震事件"""
    start = datetime.utcnow() - timedelta(days=days)
    events = usgs.fetch_events(start_time=start, min_magnitude=min_magnitude)
    return {
        "count": len(events),
        "events": events,
        "params": {
            "days": days,
            "min_magnitude": min_magnitude,
        }
    }


@router.get("/edf-field")
async def get_edf_field(
    m: float = Query(5.0, ge=4.5, le=8.0, description="震级阈值"),
    days: int = Query(365, ge=1, le=3650, description="时间窗口（天）"),
):
    """地图热力层 — 统一走 v2.1 冻结基线的超越概率场

    旧实现返回 engine.fuse_fields() 的 EDF 场（15 MB、口径独立）；
    现返回 v2 概率场并按 p99.9 归一化，语义从"存在度"改为"超越概率"，可核对。
    """
    return production_api.edf_field_payload(m=float(m), days=float(days))


@router.get("/warnings")
async def get_warnings(days: int = Query(7, ge=1, le=90)):
    """当前预警 — 统一走 v2.1 冻结基线（2026-12-14 从 physics_engine 切换）

    旧实现调用 engine.compute_full_cycle()，用的是 physics_engine 自建的第二份
    EDF 场，与 /api/fp 口径不一致；现在只保留 v2 这一个场。
    """
    return production_api.warnings_payload(days=days)


@router.get("/epicenters")
async def get_epicenters(n: int = Query(5, ge=1, le=20)):
    """震中定位 — 统一走 v2.1 冻结基线（原 locate_vortex_epicenters 已下线）"""
    return production_api.epicenters_payload(n=n)


@router.get("/simulate")
async def run_simulation(
    days: int = Query(7, ge=1, le=30),
    use_usgs: bool = Query(True, description="兼容旧参数，v2.1 不使用（目录已内置观测锚定）"),
):
    """窗口扫描（调试用）— 逐窗口给出 v2.1 高危震区数量与最高年化概率

    旧实现按天迭代 engine.compute_full_cycle()，那是"累积 EDF"状态机；
    v2.1 的概率是窗口函数而非逐日演化，故改为扫窗口，语义与 /api/fp 一致。
    """
    results = []
    for d in range(1, days + 1):
        snap = production_api.warnings_payload(days=d, top_k=10)
        st = snap["stats"]
        top = snap["warnings"][0] if snap["warnings"] else None
        results.append({
            "day": d,
            "warnings": st["active_warnings"],
            "candidate_regions": st["candidate_regions"],
            "max_probability_annual": st["max_probability_annual"],
            "top_warning": top,
        })

    return {
        "days_simulated": days,
        "model_scope": production_api.MODEL_SCOPE,
        "frozen_baseline": True,
        "summary": results,
        "details": results,
    }


@router.get("/config")
async def get_config():
    """获取系统配置信息"""
    return {
        "physics": {
            "j": J,
            "y0": engine.y0,
            "dt": 1.0,
            "critical_threshold": CRITICAL_THRESHOLD,
        },
        "fusion_weights": FUSION_WEIGHTS,
        "grid": {
            "resolution": 0.5,
            "lat_range": [-90, 90],
            "lon_range": [-180, 180],
            "total_points": grid.ntotal,
        },
        "data_sources": {
            "usgs": {"configured": True, "url": USGSFetcher.BASE_URL, "weight": 0.15},
            "nasa": {"configured": nasa.is_configured, "url": NASAFetcher.CMR_GRANULES_URL,
                     "weight": 0.24, "note": "thermal 12% + fluid 12%"},
            "earthscope": {"configured": earthscope.is_configured, "url": EarthScopeFetcher.FDSN_EVENT_URL,
                           "weight": 0.30, "note": "GPS应变 28% + 波形"},
            "igrf": {"configured": True, "url": "IGRF-13 球谐模型",
                     "weight": 0.23, "note": "geomagnetic 13% + infrasound 10%"},
        }
    }


@router.get("/data-sources/status")
async def get_data_source_status():
    """获取所有14数据源实时状态 (8活跃 + 6预留)"""
    now = datetime.utcnow()
    sources = {
        "stress": {
            "name": "USGS 地震应力场", "weight": 0.10,
            "type": "stress", "configured": True, "active": True,
            "url": USGSFetcher.BASE_URL,
            "description": "FDSN Event API, M²加权高斯扩散, 实时更新",
        },
        "cenc_catalog": {
            "name": "CENC 中国地震台网目录", "weight": 0.0,
            "type": "catalog", "configured": True, "active": True,
            "url": "https://www.ceic.ac.cn/data/data.json",
            "description": "第14源: 台网速报目录(分钟级), 补齐USGS中国区M2-M4.5缺口, 合并注入应力场",
        },
        "geomagnetic": {
            "name": "IGRF-13 地磁场", "weight": 0.13,
            "type": "geomagnetic", "configured": True, "active": True,
            "url": "IGRF-13 球谐模型 (13阶)",
            "description": "全球地磁场精确解析解, 磁盘缓存",
        },
        "fluid": {
            "name": "GRACE-FO 流体", "weight": 0.12,
            "type": "fluid", "configured": True, "active": True,
            "url": "NASA GRACE mascon",
            "description": "等效水高月解, 反映地表质量迁移",
        },
        "thermal": {
            "name": "MODIS 热红外", "weight": 0.12,
            "type": "thermal", "configured": True, "active": True,
            "url": "NASA MODIS LST v4",
            "description": "地表温度8日合成, 1km分辨率",
        },
        "infrasound": {
            "name": "CTBTO 次声波", "weight": 0.10,
            "type": "infrasound", "configured": True, "active": True,
            "url": "CTBTO IMS 台站模型",
            "description": "60个次声台站高斯扩散场",
        },
        "gps_strain": {
            "name": "GPS 地壳应变", "weight": 0.28,
            "type": "gps_strain", "configured": True, "active": True,
            "url": "Nevada Geodetic Lab",
            "description": "50站GNSS位移时序, 应变速率异常场",
        },
        "quantum_gravity": {
            "name": "量子重力仪 (预留)", "weight": 0.0,
            "type": "quantum_gravity", "configured": False, "active": False,
            "url": "中航工业 QS-AG10s / 中科大",
            "description": "冷原子干涉, μGal重力异常, 等待数据开放",
        },
        "quantum_magnetic": {
            "name": "量子磁力仪 (预留)", "weight": 0.0,
            "type": "quantum_magnetic", "configured": False, "active": False,
            "url": "中科院空间中心 / 国仪量子",
            "description": "CPT/NV色心, pT磁异常, 等待数据开放",
        },
        "electromagnetic_anomaly": {
            "name": "电磁异常 (预留)", "weight": 0.0,
            "type": "electromagnetic_anomaly", "configured": False, "active": False,
            "url": "里德堡原子 / CSES卫星 / ELF台站",
            "description": "ULF/VLF电磁前兆, 等待数据开放",
        },
        "borehole_strain": {
            "name": "深孔应变 (预留)", "weight": 0.0,
            "type": "borehole_strain", "configured": False, "active": False,
            "url": "中国地震局 YRY-4 钻孔应变仪",
            "description": "nanostrain级深部直测, 等待数据开放",
        },
        "geochemical": {
            "name": "地球化学 (预留)", "weight": 0.0,
            "type": "geochemical", "configured": False, "active": False,
            "url": "地震局地球化学台网",
            "description": "Rn/He/CO2/地下水化学, 等待数据开放",
        },
        "acoustic_emission": {
            "name": "声发射/微破裂 (预留)", "weight": 0.0,
            "type": "acoustic_emission", "configured": False, "active": False,
            "url": "纵激元科技 / 光纤DAS",
            "description": "脉泽芯片/DAS微震监测, 等待数据开放",
        },
        "ionospheric_tec": {
            "name": "电离层TEC (IGS CODE)", "weight": 0.15,
            "type": "ionospheric_tec", "configured": True, "active": True,
            "url": "ftp://ftp.aiub.unibe.ch/CODE/",
            "description": "15阶球谐系数IONEX, LAI岩石-大气-电离层耦合前兆",
        },
    }

    return {
        "sources": sources,
        "engine_status": {
            "stress": bool(np.any(engine.fields.get("stress", 0))),
            "geomagnetic": bool(np.any(engine.fields.get("geomagnetic", 0))),
            "fluid": bool(np.any(engine.fields.get("fluid", 0))),
            "thermal": bool(np.any(engine.fields.get("thermal", 0))),
            "infrasound": bool(np.any(engine.fields.get("infrasound", 0))),
            "gps_strain": bool(np.any(engine.fields.get("gps_strain", 0))),
            "ionospheric_tec": bool(np.any(engine.fields.get("ionospheric_tec", 0))),
        },
        "engine_version": f"{model_version()} / hazard_model_v2",
        "grid_resolution": engine.GRID_RESOLUTION,
        "tectonic_regions": list(engine.TECTONIC_REGIONS.keys()),
        "timestamp": now.isoformat(),
    }


@router.post("/fetch-all")
async def fetch_all_data(
    use_usgs: bool = Query(True),
    use_nasa: bool = Query(True),
    use_geomagnetic: bool = Query(True),
):
    """一键拉取所有数据源并更新引擎"""
    results = {}
    start_time = datetime.utcnow()

    if use_usgs:
        try:
            events = usgs.fetch_events(min_magnitude=2.5)
            stress = usgs.events_to_stress_grid(events)
            engine.update_field("stress", stress)
            results["usgs"] = {"events": len(events), "success": True}
            logger.info(f"USGS: {len(events)} events loaded")
        except Exception as e:
            results["usgs"] = {"error": str(e), "success": False}
            logger.error(f"USGS fetch failed: {e}")

    if use_nasa and nasa.is_configured:
        try:
            nasa_data = nasa.fetch_all()
            if "thermal" in nasa_data:
                engine.update_field("thermal", nasa_data["thermal"])
                results["nasa_thermal"] = {"success": True}
            if "fluid" in nasa_data:
                engine.update_field("fluid", nasa_data["fluid"])
                results["nasa_fluid"] = {"success": True}
            logger.info("NASA data loaded")
        except Exception as e:
            results["nasa"] = {"error": str(e), "success": False}
            logger.error(f"NASA fetch failed: {e}")
    else:
        results["nasa"] = {"skipped": "not configured or disabled"}

    if use_geomagnetic:
        try:
            from ..core.real_data_pipeline import get_real_data_pipeline
            pipeline = get_real_data_pipeline()
            engine.update_field("geomagnetic", pipeline.get_geomagnetic_field())
            results["geomagnetic"] = {"success": True, "source": "IGRF-13"}
            engine.update_field("infrasound", pipeline.get_infrasound_field())
            results["infrasound"] = {"success": True, "source": "CTBTO station model"}
            logger.info("Geomagnetic (IGRF-13) + Infrasound (station model) loaded")
        except Exception as e:
            results["geomagnetic"] = {"error": str(e), "success": False}
            logger.error(f"Geomagnetic/Infrasound load failed: {e}")

    elapsed = (datetime.utcnow() - start_time).total_seconds()
    results["elapsed_seconds"] = elapsed
    results["timestamp"] = datetime.utcnow().isoformat()

    try:
        # 刷新后回填的预警摘要同样走 v2.1，避免这里再报一套旧口径
        snap = production_api.warnings_payload(days=7, top_k=10)
        results["warnings"] = snap["stats"]["candidate_regions"]
        results["stats"] = snap["stats"]
        results["model_scope"] = snap["model_scope"]
    except Exception as e:
        results["prediction_error"] = str(e)

    return results


def _build_backtest_response(wf_result: dict, max_daily: int = 10) -> dict:
    """从walk_forward_backtest结果构建标准API返回 (v5.2 SMT v2.0)
    
    Args:
        wf_result: walk_forward_backtest() 返回结果
        max_daily: daily_breakdown最大条数（0=不截断，用于导出）
    """
    summary = wf_result['summary']
    params = wf_result['params']

    # 聚合命中详情
    all_matches_a = []
    all_matches_b = []
    all_matches_c = []
    all_missed = []
    all_false = []
    all_wrong = []
    for dr in wf_result.get('daily_results', []):
        for m in dr.get('details_a', []):
            all_matches_a.append({"date": dr["date"], **m})
        for m in dr.get('details_b', []):
            all_matches_b.append({"date": dr["date"], **m})
        for m in dr.get('details_c', []):
            all_matches_c.append({"date": dr["date"], **m})
        for miss in dr.get('missed_events', []):
            all_missed.append({"date": dr["date"], **miss})
        for fa in dr.get('false_alarms', []):
            all_false.append({"date": dr["date"], **fa})
        for wr in dr.get('wrong_reports', []):
            all_wrong.append({"date": dr["date"], **wr})

    # 精简daily breakdown
    daily_breakdown = []
    for dr in wf_result.get('daily_results', []):
        daily_breakdown.append({
            "date": dr["date"],
            "n_predictions": dr["n_predictions"],
            "n_future_events": dr["n_future_events"],
            "hits_a": dr.get("hits_a", 0),
            "hits_b": dr.get("hits_b", 0),
            "hits_c": dr.get("hits_c", 0),
            "hits_spatial": dr.get("hits_spatial", 0),
            "tier_a_p": dr.get("tier_a", {}).get("precision", 0),
            "tier_b_p": dr.get("tier_b", {}).get("precision", 0),
            "tier_c_p": dr.get("tier_c", {}).get("precision", 0),
            "tier_b_f1": dr.get("tier_b", {}).get("f1", 0),
            "weighted_score": dr.get("weighted_score", 0),
            "n_missed": dr.get("n_missed", 0),
            "n_false_alarms": dr.get("n_false_alarms", 0),
            "miss_rate": dr.get("miss_rate", 0),
            "false_alarm_rate": dr.get("false_alarm_rate", 0),
            "molchan_gain_b": dr.get("molchan_gain_b", 0),
            # 旧版简单SMT
            "legacy_smt_hits": dr.get("legacy_smt_hits", 0),
            "legacy_spatial_hits": dr.get("legacy_spatial_hits", 0),
            "legacy_smt_hr": dr.get("legacy_smt_hr", 0),
            "legacy_spatial_hr": dr.get("legacy_spatial_hr", 0),
        })

    return {
        "method": wf_result['method'],
        "version": "5.2 (SMT v2.0)",
        # 口径声明：回测仍基于 v5 physics_engine 的 walk-forward，不是 v2.1 认证指标。
        # 认证口径见 rolling_backtest.py / eval_production.py（Molchan + IG）。
        "model_scope": "legacy-v5-research (非认证口径)",
        "frozen_baseline": False,
        "certified_metrics_at": "data/rolling_backtest.json, data/production_accuracy.json",
        "params": {
            "days": params['days_back'],
            "window_days": params['window_days'],
            "min_magnitude": params['min_magnitude'],
            "top_k": params['top_k'],
            "china_only": params.get('china_only', False),
            "smt_tiers": params.get('smt_tiers', {}),
            "magnitude_weights": params.get('magnitude_weights', []),
            "time_decay": params.get('time_decay', []),
        },
        "accuracy": {
            "total_days": summary['total_days'],
            "total_predictions": summary['total_predictions'],
            "total_real_events": summary['total_real_events'],

            # === SMT v2.0 三级指标 ===
            "tier_a": {
                "hits": summary['tier_a']['hits'],
                "precision": summary['tier_a']['precision'],
                "recall": summary['tier_a']['recall'],
                "f1": summary['tier_a']['f1'],
                "desc": "精确命中 (≤100km, |ΔM|≤0.5)",
            },
            "tier_b": {
                "hits": summary['tier_b']['hits'],
                "precision": summary['tier_b']['precision'],
                "recall": summary['tier_b']['recall'],
                "f1": summary['tier_b']['f1'],
                "desc": "标准命中 (≤200km, |ΔM|≤1.0) — SMT-B 口径",
            },
            "tier_c": {
                "hits": summary['tier_c']['hits'],
                "precision": summary['tier_c']['precision'],
                "recall": summary['tier_c']['recall'],
                "f1": summary['tier_c']['f1'],
                "desc": "趋势命中 (≤300km, |ΔM|≤1.5)",
            },

            # === 空间命中 ===
            "spatial_hits": summary['spatial_hits'],
            "spatial_hr": summary['spatial_hr'],
            "total_spatial_all": summary.get('total_spatial_all', summary['spatial_hits']),
            "spatial_only_hr": summary.get('spatial_only_hr', 0),

            # === 加权综合 ===
            "weighted_score": summary['weighted_score'],
            "max_weighted_score": summary['max_weighted_score'],
            "w_smt": summary['w_smt'],
            "w_smt_desc": "震级加权×时间衰减 综合得分 (%)",

            # === 基线对比 ===
            "random_baseline_hr": summary['random_baseline_hr'],
            "molchan_gain": summary['molchan_gain'],
            "molchan_gain_desc": "SMT-B精确率 / 随机基线 (Gain>1表示优于随机)",
            "r_score": summary['r_score'],
            "r_score_desc": "R-Score = SMT-B P - FAR (技能得分)",

            # === SMT 评估指标（内部口径）===
            "total_missed": summary.get('total_missed', 0),
            "miss_rate": summary.get('miss_rate', 0),
            "total_false_alarms": summary.get('total_false_alarms', 0),
            "false_alarm_rate": summary.get('false_alarm_rate', 0),
            "total_wrong": summary.get('total_wrong', 0),
            "wrong_rate": summary.get('wrong_rate', 0),

            # === 向后兼容 (旧前端) ===
            "hits_smt": summary['tier_b']['hits'],
            "hit_rate_smt": summary['tier_b']['precision'],
            "hit_rate_spatial": summary['spatial_hr'],
            "total_hits": summary['spatial_hits'],

            # === 旧版简单SMT (200km/±1.0, 无贪心去重) — 与v2.0对比用 ===
            "legacy": summary.get('legacy', {}),
        },
        "daily_breakdown": daily_breakdown[-max_daily:] if max_daily > 0 else daily_breakdown,
        "matches_a": all_matches_a[-20:],
        "matches_b": all_matches_b[-20:],
        "matches_c": all_matches_c[-20:],
        "missed_events": all_missed[-20:],
        "false_alarms": all_false[-20:],
        "wrong_reports": all_wrong[-20:],
        "timestamp": datetime.utcnow().isoformat(),
    }


@router.post("/backtest")
async def run_backtest(body: dict):
    """Walk-Forward 时间窗口回测 — SMT 三级命中口径（内部）"""
    _load_all_fields()

    days = int(body.get("days", 30))
    window_days = int(body.get("window_days", 7))
    min_magnitude = float(body.get("min_magnitude", 4.0))
    top_k = int(body.get("top_k", 50))
    dist_km = float(body.get("dist_km", 200.0))
    mag_diff = float(body.get("mag_diff", 1.0))
    china_only = bool(body.get("china_only", False))

    days = max(7, min(365, days))
    window_days = max(1, min(30, window_days))
    min_magnitude = max(2.0, min(9.0, min_magnitude))
    top_k = max(10, min(200, top_k))
    dist_km = max(50.0, min(500.0, dist_km))
    mag_diff = max(0.5, min(3.0, mag_diff))

    from ..core.backtest_utils import walk_forward_backtest

    wf_result = walk_forward_backtest(
        usgs_fetcher=usgs,
        engine=engine,
        days_back=days,
        window_days=window_days,
        min_magnitude=min_magnitude,
        top_k=top_k,
        dist_km=dist_km,
        mag_diff=mag_diff,
        china_only=china_only,
    )

    return _build_backtest_response(wf_result)


@router.post("/backtest/china")
async def run_backtest_china(body: dict):
    """中国区域专项回测（SMT 口径）"""
    _load_all_fields()

    days = int(body.get("days", 30))
    window_days = int(body.get("window_days", 7))
    min_magnitude = float(body.get("min_magnitude", 4.0))
    top_k = int(body.get("top_k", 50))
    dist_km = float(body.get("dist_km", 200.0))
    mag_diff = float(body.get("mag_diff", 1.0))

    days = max(7, min(365, days))
    window_days = max(1, min(30, window_days))
    min_magnitude = max(2.0, min(9.0, min_magnitude))
    top_k = max(10, min(200, top_k))
    dist_km = max(50.0, min(500.0, dist_km))
    mag_diff = max(0.5, min(3.0, mag_diff))

    from ..core.backtest_utils import walk_forward_backtest

    # 中国专项回测：使用更大top_k确保中国区域有足够候选预测
    global_top_k = max(top_k * 4, 200)
    wf_result = walk_forward_backtest(
        usgs_fetcher=usgs,
        engine=engine,
        days_back=days,
        window_days=window_days,
        min_magnitude=min_magnitude,
        top_k=global_top_k,
        dist_km=dist_km,
        mag_diff=mag_diff,
        china_only=True,
    )

    return _build_backtest_response(wf_result)


@router.get("/predict/china")
async def get_predictions_china(
    top_k: int = Query(50, ge=10, le=200),
    days: Optional[int] = Query(30, ge=1, le=365, description="预测窗口（天）"),
):
    """中国区域预测 — 统一走 v2.1 冻结基线 + 国界多边形掩码

    2026-12-14 起不再自建中国网格风险场：旧实现在 18–54N/73–135E 方框内
    对 6 个场做 min-max 归一化后加权，既重复了场组装，又把巴基斯坦/克什米尔
    算进中国，且震级被硬顶在 M6.0，导致"高/极高"分级永远不可达。
    """
    return production_api.china_payload(top_k=top_k, days=int(days or 30))


@router.post("/export/backtest")
async def export_backtest(body: dict):
    """导出回测结果为格式化JSON（含漏报/虚报/误报明细，可存档核查）"""
    _load_all_fields()

    days = int(body.get("days", 30))
    window_days = int(body.get("window_days", 7))
    china_only = bool(body.get("china_only", False))
    min_magnitude = float(body.get("min_magnitude", 4.0))
    top_k = int(body.get("top_k", 50))

    from ..core.backtest_utils import walk_forward_backtest

    wf_result = walk_forward_backtest(
        usgs_fetcher=usgs,
        engine=engine,
        days_back=days,
        window_days=window_days,
        min_magnitude=min_magnitude,
        top_k=top_k,
        dist_km=200.0,
        mag_diff=1.0,
        china_only=china_only,
    )

    export_data = _build_backtest_response(wf_result)
    export_data["export_meta"] = {
        "exported_at": datetime.utcnow().isoformat(),
        "format_version": "1.0",
        "audit_ready": True,
        "signature": f"EDP-BT-{datetime.utcnow().strftime('%Y%m%d%H%M%S')}",
        "notes": "可用于内部审核与存档，含完整漏报/虚报/误报明细",
    }

    return export_data


@router.post("/export/predictions")
async def export_predictions(body: dict):
    """导出预测结果为格式化JSON（可存档核查）"""
    days = int(body.get("days", 30))
    china_only = bool(body.get("china_only", False))
    top_k = int(body.get("top_k", 50))
    days = max(1, min(365, days))
    top_k = max(10, min(200, top_k))

    # 与界面同源：导出内容直接取自 v2.1 适配层，避免"导出的数字 ≠ 屏幕上的数字"
    payload = (production_api.china_payload(top_k=top_k, days=days) if china_only
               else production_api.predictions_payload(top_k=top_k, days=days))
    all_predictions = payload["all_predictions"]

    return {
        "export_meta": {
            "exported_at": datetime.utcnow().isoformat(),
            "format_version": "1.0",
            "audit_ready": True,
            "signature": f"EDP-PRED-{datetime.utcnow().strftime('%Y%m%d%H%M%S')}",
            "notes": "可用于内部审核与存档",
        },
        "params": {
            "days": days,
            "top_k": top_k,
            "china_only": china_only,
        },
        "model_scope": payload.get("model_scope"),
        "frozen_baseline": True,
        "total_predictions": len(all_predictions),
        "predictions": all_predictions,
        "timestamp": datetime.utcnow().isoformat(),
    }


@router.post("/export/backtest-docx")
async def export_backtest_docx(body: dict):
    """导出回测报告为 Word(.docx)"""
    from ..core.docx_export import generate_backtest_docx

    days = int(body.get("days", 30))
    window_days = int(body.get("window_days", 7))
    min_magnitude = float(body.get("min_magnitude", 4.0))
    top_k = int(body.get("top_k", 50))
    china_only = bool(body.get("china_only", False))
    dist_km = float(body.get("dist_km", 200.0))
    mag_diff = float(body.get("mag_diff", 1.0))

    days = max(7, min(365, days))
    window_days = max(1, min(30, window_days))
    min_magnitude = max(2.0, min(9.0, min_magnitude))
    top_k = max(10, min(200, top_k))
    dist_km = max(50.0, min(500.0, dist_km))
    mag_diff = max(0.5, min(3.0, mag_diff))

    _load_all_fields()

    from ..core.backtest_utils import walk_forward_backtest

    # 中国回测：使用更大top_k确保有足够候选（与/api/backtest/china保持一致的4x放大逻辑）
    effective_top_k = max(top_k * 4, 200) if china_only else top_k

    wf_result = walk_forward_backtest(
        usgs_fetcher=usgs,
        engine=engine,
        days_back=days,
        window_days=window_days,
        min_magnitude=min_magnitude,
        top_k=effective_top_k,
        dist_km=dist_km,
        mag_diff=mag_diff,
        china_only=china_only,
    )

    data = _build_backtest_response(wf_result, max_daily=0)  # 导出用：不截断每日明细
    docx_bytes = generate_backtest_docx(data)

    filename = f"地震预测大模型_回测报告_{datetime.utcnow().strftime('%Y%m%d')}.docx"
    encoded_filename = quote(filename)
    return Response(
        content=docx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{encoded_filename}"},
    )


@router.post("/export/predictions-docx")
async def export_predictions_docx(body: dict):
    """导出预测报告为 Word(.docx)
    
    优先使用前端传入的 predictions_data（已显示数据），避免独立重算导致数据不吻合。
    compute_full_cycle 是带状态的（accumulate_edf 累积修改引擎内部状态），
    第二次调用结果与前端显示不一致。
    """
    from ..core.docx_export import generate_predictions_docx

    days = int(body.get("days", 7))
    top_k = int(body.get("top_k", 50))
    china_only = bool(body.get("china_only", False))
    predictions_data = body.get("predictions_data", None)

    days = max(1, min(90, days))
    top_k = max(10, min(200, top_k))

    # 【修复】优先使用前端传入的已显示数据，确保导出与界面一致
    if predictions_data and isinstance(predictions_data, dict):
        # 前端传入的数据格式来自 /api/predictions 或 /api/predict/china
        # all_predictions 包含完整列表，top_predictions 是截断的前20条
        all_preds = predictions_data.get("all_predictions", predictions_data.get("top_predictions", []))
        display_days = predictions_data.get("params", {}).get("days", days)
        data = {
            "top_predictions": all_preds,
            "total_predictions": len(all_preds),
            "days": display_days or days,
            "prediction_window": f"{display_days or days}天",
            "timestamp": predictions_data.get("timestamp", datetime.utcnow().isoformat()),
        }
    else:
        # 回退路径：未传 predictions_data 时，直接从 v2.1 适配层取（与界面同源）
        payload = (production_api.china_payload(top_k=top_k, days=days) if china_only
                   else production_api.predictions_payload(top_k=top_k, days=days))
        all_predictions = payload["all_predictions"]

        data = {
            "top_predictions": all_predictions,
            "total_predictions": len(all_predictions),
            "days": days,
            "prediction_window": f"{days}天",
            "timestamp": payload.get("timestamp", datetime.utcnow().isoformat()),
        }

    docx_bytes = generate_predictions_docx(data)

    filename = f"地震预测大模型_预测报告_{datetime.utcnow().strftime('%Y%m%d')}.docx"
    encoded_filename = quote(filename)
    return Response(
        content=docx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{encoded_filename}"},
    )


@router.get("/predictions")
async def get_predictions(
    top_k: int = Query(50, ge=10, le=200),
    days: Optional[int] = Query(30, ge=1, le=365, description="预测窗口（天）"),
):
    """未来地震高风险区 — 统一走 v2.1 冻结基线

    2026-12-14 起本端点不再调用 physics_engine.compute_full_cycle()。
    旧链路的震级来自 log10(rank) 的经验映射、时间来自 rank 线性插值，
    都是展示用合成量；现改为 v2 的真实"窗口概率 + 50 年特征震级 + 构造上限"。
    """
    return production_api.predictions_payload(top_k=top_k, days=int(days or 30))


def _approx_province(lat: float, lon: float) -> str:
    """粗略匹配中国省份（矩形框，顺序敏感）

    【修复 2026-12-14】原表有三类可复现的错标：
      1) 四川(26-35N) 排在云南前 → 昆明(25.0,102.7)以东整片被标"四川"；
      2) 贵州(24-30N,103-110E) 排在四川后 → 贵阳(26.6,106.6)被标"四川"；
      3) 黑龙江(43-54N) 排在吉林前 → 长春(43.9,125.3)被标"黑龙江"；
      4) 山西(34.5-41N) 排在河南前 → 郑州(34.7,113.6)被标"山西"。
    修法：把面积小、边界特征强的省份排在前面，并收紧越界边界
    （云南东界 105.8E、吉林北界 45.4N、贵州西界 103.6E）。仍保持"先命中先返回"，
    因为矩形重叠区本来就无法精确判定，顺序优先比面积优先更稳定（实测错误更少）。
    """
    provinces = [
        ("北京", 39.5, 41, 115.5, 117.5),
        ("天津", 38.5, 40, 117, 118.5),
        ("上海", 30.5, 32, 120.9, 122),
        ("新疆", 35, 50, 73, 97),
        ("西藏", 27, 37, 78, 100),
        ("青海", 32, 39, 89, 103),
        ("宁夏", 35, 40, 104, 108),
        ("甘肃", 33, 43, 93, 108),
        ("云南", 21, 30, 97, 105.8),
        ("重庆", 28.5, 32.5, 105, 110),
        ("贵州", 24, 30, 103.6, 110),
        ("四川", 26, 35, 97, 108.5),
        ("吉林", 42.0, 45.4, 121.6, 131.5),
        ("黑龙江", 43, 54, 122, 135),
        ("辽宁", 38.7, 43.2, 118.8, 125.5),
        ("河北", 36.9, 43, 113, 120),
        ("河南", 31, 37, 110, 116.6),
        ("内蒙古", 40.6, 54, 97, 127),
        ("山西", 34.5, 41, 110, 115),
        ("陕西", 32, 40, 105, 112),
        ("山东", 34, 39, 115, 123),
        ("湖北", 29, 34, 108, 116),
        ("海南", 18, 21, 108, 112),
        ("广西", 21, 27, 104, 110.6),
        ("广东", 20, 26, 109, 118),
        ("湖南", 25, 31, 108, 115),
        ("江西", 24, 31, 113, 119),
        ("江苏", 30.8, 36, 118, 122),
        ("安徽", 29, 35, 114, 120),
        ("浙江", 27, 32, 118, 123),
        ("福建", 23, 29, 115, 121),
        ("中国台湾", 21, 26, 119, 123),
        ("广东", 20, 26, 109, 118),
        ("广西", 21, 27, 104, 112),
        ("海南", 18, 21, 108, 112),
    ]
    for name, min_lat, max_lat, min_lon, max_lon in provinces:
        if min_lat <= lat <= max_lat and min_lon <= lon <= max_lon:
            return name
    return "边境/海域"


def _china_dominant_signal(lat: float, lon: float, eng) -> str:
    """判断中国区域某点的主导信号源"""
    from ..core.grid import get_grid as _gg
    grid = _gg()
    lat_c = grid.lat_centers
    lon_c = grid.lon_centers
    r = int(np.argmin(np.abs(lat_c - lat)))
    c = int(np.argmin(np.abs(lon_c - lon)))
    scores = {}
    for fn in ["gps_strain", "thermal", "fluid", "stress", "geomagnetic"]:
        f = eng.fields.get(fn)
        if isinstance(f, np.ndarray) and f.ndim == 2:
            fmin, fmax = f.min(), f.max()
            val = float(f[r, c])
            if fmax > fmin:
                scores[fn] = (val - fmin) / (fmax - fmin)
    if not scores:
        return "综合场"
    best = max(scores, key=scores.get)
    labels = {"gps_strain": "GPS应变", "thermal": "热红外异常", "fluid": "流体异常",
              "stress": "构造应力", "geomagnetic": "地磁异常"}
    return labels.get(best, best)


