"""
地震危险性模型 v2.1.1 — FastAPI 后端

生产模型: backend/core/hazard_model_v2.py
          (MSK 空间场 + ETAS 余震项 + 观测率锚定, 见 README 第 3 节)
单端口: API 与前端构建产物 dist 由同一进程提供
避险指挥: EEW 已发生地震影响圈 + 余震跟踪
"""
from pathlib import Path
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

import numpy as np

from ..core.config import (
    API_HOST, API_PORT, CORS_ORIGINS, LOG_LEVEL,
    CRITICAL_THRESHOLD,
    DATA_SOURCE_TOTAL, DATA_SOURCE_ACTIVE, DATA_SOURCE_RESERVED,
    model_version,
)
from ..core.physics_engine import get_physics_engine
from ..core.real_data_pipeline import get_real_data_pipeline
from ..fetchers.usgs_fetcher import USGSFetcher
from .routes import router
from .fp_routes import router as fp_router
from .citizen_routes import router as citizen_router
from .alert_routes import router as alert_router, start_polling

logging.basicConfig(level=getattr(logging, LOG_LEVEL),
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s')
logger = logging.getLogger(__name__)

engine = get_physics_engine()
pipeline = get_real_data_pipeline()


def _model_version() -> str:
    """兼容别名：版本号统一由 backend.core.config.model_version() 提供。"""
    return model_version()
usgs_fetcher = USGSFetcher()

# GPS 场新鲜度（lifespan 加载时填充，health 接口如实上报）
gps_field_age_days = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=" * 60)
    logger.info(f"地震危险性模型 {_model_version()} 启动中 ...")
    logger.info("引擎: hazard_model_v2 (MSK 空间场 + ETAS 余震 + 观测率锚定)")
    logger.info(f"网格: {engine.grid.nlat} x {engine.grid.nlon} = {engine.grid.ntotal} 点")
    logger.info(f"数据层: MORVEL={engine.data_layers_active['morvel']}, "
                f"QFaults={engine.data_layers_active['qfaults']}, "
                f"CMT={engine.data_layers_active['cmt']}")
    logger.info("=" * 60)

    # P1: 加载真实数据场 (替代合成/随机数据)
    logger.info("[P1] 加载真实数据管线...")
    data_status = pipeline.load_all_to_engine(engine)
    n_real = sum(data_status.values())
    # 分母原先硬编码为 4，实际管线有 11 路，日志出现"5/4"这种自相矛盾的输出
    logger.info(f"[P1] 真实数据场: {n_real}/{len(data_status)} ({data_status})")

    # GPS 应变场 (核心前兆, 消融贡献62.9%)
    # 加载策略（2026-12-14 修复）：
    #   1) 优先加载 7 天内的新鲜缓存；
    #   2) 无新鲜缓存时，尝试在线获取并保存；
    #   3) 在线获取失败则降级使用过期缓存（真实构造信息远优于零场），
    #      并在 health 中如实上报场的年龄，绝不假装它是新鲜的。
    # 旧实现在这里只留下一句"将在首次预测时在线获取"的空头承诺，
    # 实际从未执行，导致这个贡献 62.9% 的核心场长期为零场。
    global gps_field_age_days
    gps_field_age_days = None
    try:
        from ..fetchers.gps_fetcher import get_gps_fetcher
        gps = get_gps_fetcher()
        gps_strain = gps.get_cached_strain_field(max_age_hours=168)
        if gps_strain is not None and np.any(gps_strain):
            engine.update_field('gps_strain', gps_strain)
            gps_field_age_days = 0
            logger.info("[GPS] 加载新鲜缓存应变场 (非零)")
        else:
            # 启动时不做耗时的在线拉取（daily_update.py 有带看门狗的完整在线流程，
            # 但那是离线日更任务，可能耗时 8 分钟，不能阻塞 API 启动）。
            # 直接降级使用过期缓存：真实构造信息远优于零场，新鲜度由 health 如实上报。
            import datetime as _dt
            from ..fetchers.gps_fetcher import CACHE_DIR
            cache_file = CACHE_DIR / 'gps_strain.npy'
            if cache_file.exists():
                stale = np.load(cache_file)
                if np.any(stale):
                    engine.update_field('gps_strain', stale)
                    gps_field_age_days = (
                        _dt.datetime.now()
                        - _dt.datetime.fromtimestamp(cache_file.stat().st_mtime)
                    ).days
                    logger.warning(f"[GPS] 新鲜缓存缺失, 加载 {gps_field_age_days} 天前的缓存应变场 "
                                   f"(非零) — 由 daily_update.py 负责后台刷新; health 将如实标注")
                else:
                    logger.warning("[GPS] 缓存为零场, 未加载")
    except Exception as e:
        logger.warning(f"[GPS] 启动加载失败: {e}")

    # USGS 地震目录 → 应力场 (叠加在MORVEL构造背景上)
    try:
        events = usgs_fetcher.fetch_events(min_magnitude=2.0)
        logger.info(f"[USGS] 初始事件加载: {len(events)} 个")
        stress_field = usgs_fetcher.events_to_stress_grid(events)
        base_stress = engine.fields['stress']
        engine.update_field('stress', base_stress * 0.5 + stress_field * 0.5)
        logger.info(f"[USGS] 应力场: 构造背景 + 地震应力 → 已融合")
    except Exception as e:
        logger.warning(f"[USGS] 初始数据加载失败: {e}")

    # P1: 启动定时数据刷新 (24小时)
    pipeline.schedule_refresh(engine, interval_hours=24)

    # 初始预测
    try:
        cycle = engine.compute_full_cycle()
        logger.info(f"[预测] 初始预警: {len(cycle.get('warnings', []))} 处")
    except Exception as e:
        logger.warning(f"[预测] 初始计算失败: {e}")

    # EEW 避险指挥：启动实时速报轮询（CENC 分钟级 + USGS）
    try:
        start_polling()
        logger.info("[EEW] 避险指挥轮询已启动")
    except Exception as e:
        logger.warning(f"[EEW] 轮询启动失败: {e}")

    logger.info("=" * 60)
    logger.info(f"系统就绪 - {DATA_SOURCE_TOTAL}路数据源 "
                f"({DATA_SOURCE_ACTIVE}活跃+{DATA_SOURCE_RESERVED}预留) / 生产模型 hazard_model_v2")
    yield
    logger.info("系统关闭")


app = FastAPI(
    title="地震危险性模型 API",
    description=(
        "概率性地震危险性评估：全球 0.5° 网格（259,200 点）按未来超越概率排序，"
        "给出每个格点的 1 年超越概率与 50 年特征震级。"
        "**不是确定性地震预报**，已知限制见仓库 README 第 8 节。"
    ),
    version=_model_version().split('-')[0].lstrip('v'),
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 压缩大响应：/api/edf-field 单次约 15 MB 的 JSON，gzip 后约 1-2 MB。
# 只影响传输层，不改变任何数值，前端 axios 自动解压。
app.add_middleware(GZipMiddleware, minimum_size=1024)

# 路由
app.include_router(router)
app.include_router(fp_router)
app.include_router(citizen_router)
app.include_router(alert_router)

# 健康检查
@app.get("/api/health")
async def health_check():
    return {
        "status": "ok",
        "j": engine.j,
        "y0": engine.y0,
        "grid_points": engine.grid.ntotal,
        "grid_resolution": engine.GRID_RESOLUTION,
        "critical_threshold": CRITICAL_THRESHOLD,
        # 数据源口径统一由此输出，前端不再各自写死（历史上出现过 13/14 并存）
        "data_sources": {
            "total": DATA_SOURCE_TOTAL,
            "active": DATA_SOURCE_ACTIVE,
            "reserved": DATA_SOURCE_RESERVED,
        },
        "version": "5.0.0",
        "engine": "physics-v5 (spatial-adaptive weights, Walk-Forward SMT, 14 sources / 13 weighted fields)",
        "data_layers": engine.data_layers_active,
        "real_fields": {
            "geomagnetic": bool(np.any(engine.fields.get('geomagnetic', 0))),
            "fluid": bool(np.any(engine.fields.get('fluid', 0))),
            "thermal": bool(np.any(engine.fields.get('thermal', 0))),
            "infrasound": bool(np.any(engine.fields.get('infrasound', 0))),
            "gps_strain": bool(np.any(engine.fields.get('gps_strain', 0))),
            "ionospheric_tec": bool(np.any(engine.fields.get('ionospheric_tec', 0))),
        },
        "fault_cells": int(engine.fault_mask.sum()) if engine.fault_mask is not None else 0,
        "tectonic_regions": list(engine.TECTONIC_REGIONS.keys()),
        # 场的新鲜度如实上报（2026-12-14 加）：
        # 之前 gps_strain 因缓存过期被判 False，但磁盘上其实有 23 天前的真实场。
        # 现在启动已降级加载该场，这里如实标注其年龄，不假装新鲜、也不隐藏。
        "field_freshness": {
            "gps_strain_age_days": gps_field_age_days,
            "gps_strain_note": (
                "新鲜缓存(<7天)加载" if gps_field_age_days == 0 else
                f"降级使用 {gps_field_age_days} 天前的缓存场, 由 daily_update.py 后台刷新"
                if gps_field_age_days is not None else "未加载(零场)"
            ),
        },
    }


# ---------------------------------------------------------------------------
# 单端口托管前端构建产物 (dist) — 注册在所有 API 路由之后，避免吞掉 /api/*
# ---------------------------------------------------------------------------
_FRONTEND_DIST = Path(__file__).resolve().parents[2] / 'frontend' / 'dist'


@app.get('/', include_in_schema=False)
@app.get('/alert', include_in_schema=False)
@app.head('/', include_in_schema=False)
@app.head('/alert', include_in_schema=False)
def serve_index():
    index = _FRONTEND_DIST / 'index.html'
    if index.exists():
        return FileResponse(str(index))
    return {'message': '地震危险性模型 API 运行中；前端 dist 未构建，请执行 cd frontend && npm ci && npm run build', 'docs': '/docs'}


if (_FRONTEND_DIST / 'assets').exists():
    app.mount('/assets',
              StaticFiles(directory=str(_FRONTEND_DIST / 'assets')),
              name='assets')


def main():
    import uvicorn
    uvicorn.run(
        "backend.api.main:app",
        host=API_HOST,
        port=API_PORT,
        reload=True,
        log_level=LOG_LEVEL.lower(),
    )


if __name__ == "__main__":
    main()
