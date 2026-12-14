"""统一服务适配层 —— 所有预测类端点的唯一出口。

设计约束
--------
项目铁律：场组装只允许走 ``hazard_model_v2``，不得存在第二份实现。
历史上 ``/api/predictions``、``/api/predict/china``、``/api/warnings`` 走的是
``physics_engine.fuse_fields()`` 自建的一份 EDF 场，与经认证的 v2.1 基线
（``/api/fp/*``、``/api/citizen/*``）并存，导致"公布的成绩 ≠ 运行的模型"。

本模块把上述端点统一到 ``first_principles_engine``（其内部委托给 v2），
并**复用** ``fp_routes._format_predictions``，保证四个页面（危险性 / 预测 /
中国 / 仪表盘）输出的概率、震级、分级、地名语义完全一致。

为什么不直接改 fp_routes.py
---------------------------
``fp_routes.py``、``hazard_model_v2.py``、``first_principles_engine.py`` 都参与
冻结指纹（见 ``data/MODEL_VERSION.json`` 的 ``file_sha256``）。改动它们会使
``60989b0942e2b5f4`` 失效。适配层放在新文件里，冻结文件的哈希保持为 0 变化。

字段语义（与 fp_routes 一致，勿再引入第二套说法）
------------------------------------------------
- ``magnitude``           50 年累积矩等效震级（诊断量，不是"将发生 M7.6"）
- ``m_capable``           构造上限震级（物理最坏情况，对外展示以此为主）
- ``probability``         未来 days 天"至少一次"概率（已按窗口占用率校准）
- ``probability_annualised``  年化超越概率，跨窗口可比，也是风险分级依据
- ``percentile_global``   该格在全球有震网格中的分位（0–100）
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Tuple

import numpy as np

from .fp_routes import _format_predictions, _engine, _v2_extras

# 对外声明的模型口径，任何端点都必须原样带上，避免再次出现"数字来源不明"
MODEL_SCOPE = "v2.1-frozen (hazard_model_v2: MSK + ETAS + 观测锚定)"
MODEL_METHOD = "v2.1 hazard_model_v2 — 多尺度高斯核 + ETAS 余震 + 观测率锚定"


def _risk_summary(predictions: List[Dict]) -> Dict[str, int]:
    counts = {"极高": 0, "高": 0, "中": 0, "低": 0}
    for p in predictions:
        counts[p["risk_level"]] = counts.get(p["risk_level"], 0) + 1
    return counts


def _slim(item: Dict) -> Dict:
    """裁掉前端不用的诊断字段，同时保证 map 里没有第二套命名。"""
    out = {
        "rank": item["rank"],
        "date": item["date"],
        "lat": item["lat"],
        "lon": item["lon"],
        "location": item["location"],
        "magnitude": item["magnitude"],
        "m_capable": item.get("m_capable"),
        "probability": item["probability"],
        "probability_annualised": item["probability_annualised"],
        "percentile_global": item["percentile_global"],
        "risk_level": item["risk_level"],
        "predicted_hours": item["predicted_hours"],
        "aftershock_share": item.get("aftershock_share"),
        "driver": item.get("driver"),
    }
    if "probability_interval_90" in item:
        out["probability_interval_90"] = item["probability_interval_90"]
    return out


def build_predictions(top_k: int = 50, days: int = 30, china_only: bool = False
                      ) -> Tuple[List[Dict], np.ndarray]:
    """返回 (预测列表, 原始概率场)。概率场供警告/热力图复用，避免重复计算。"""
    eng = _engine()
    m = 5.0
    prob = eng.probability(m, days)
    rate = eng.gr_rate_exceedance(m)
    m_char = eng.characteristic_magnitude()
    m_cap = eng.magnitude_capable()
    p_lo, p_hi, share = _v2_extras(eng, m, days)

    items = _format_predictions(
        prob, rate, m_char, eng.lats, eng.lons, top_k, days,
        china_only=china_only,
        m_cap=m_cap, p_lo=p_lo, p_hi=p_hi, share=share,
        # 年度化由模型直接算 365 天概率，与 /api/fp 完全同一口径
        p_ann=eng.probability(m, 365.0),
    )
    return [_slim(i) for i in items], prob

    return [_slim(i) for i in items], prob


def predictions_payload(top_k: int = 50, days: int = 30) -> Dict:
    items, _ = build_predictions(top_k=top_k, days=days)
    max_cap = max((p.get("m_capable") or 0) for p in items) if items else 0.0
    return {
        "method": MODEL_METHOD,
        "model_scope": MODEL_SCOPE,
        "frozen_baseline": True,
        "params": {"top_k": top_k, "days": days, "mag_threshold": 5.0},
        "total_predictions": len(items),
        "risk_summary": _risk_summary(items),
        "stats": {
            "max_magnitude": round(float(max_cap), 1),
            "max_probability": round(max((p["probability"] for p in items), default=0.0), 6),
        },
        "top_predictions": items[:20],
        "all_predictions": items,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def china_payload(top_k: int = 50, days: int = 30) -> Dict:
    """中国区域：沿用 v2 概率场 + 国界多边形掩码，省份仅作辅助定位。"""
    from .routes import _approx_province  # 复用既有中文地名（带 39 城回归）

    items, _ = build_predictions(top_k=top_k, days=days, china_only=True)
    for p in items:
        p["region"] = p["location"]
        p["province"] = _approx_province(p["lat"], p["lon"])
    max_cap = max((p.get("m_capable") or 0) for p in items) if items else 0.0
    return {
        "method": MODEL_METHOD + " / 中国掩码",
        "model_scope": MODEL_SCOPE,
        "frozen_baseline": True,
        "params": {
            "top_k": top_k, "days": days, "mag_threshold": 5.0,
            "china_mask": "国界多边形 (含台湾、南海诸岛、藏南)",
        },
        "total_predictions": len(items),
        "risk_summary": _risk_summary(items),
        "stats": {"max_magnitude": round(float(max_cap), 1)},
        "top_predictions": items[:20],
        "all_predictions": items,
        "predictions": items[:30],
        "total_predictions_display": len(items[:30]),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def warnings_payload(days: int = 7, top_k: int = 10) -> Dict:
    """仪表盘"当前预警"：窗口内概率最高的构造区，按区域去重。"""
    items, prob = build_predictions(top_k=top_k, days=days)

    warnings = []
    for p in items:
        warnings.append({
            "lat": p["lat"],
            "lon": p["lon"],
            "location": p["location"],
            # 两个震级语义必须分开给，避免"构造上限 M9.0"被当成预报震级
            "magnitude": p.get("m_capable") or p["magnitude"],
            "magnitude_capable": p.get("m_capable"),
            "magnitude_50yr": p["magnitude"],
            "probability": p["probability"],
            "probability_annualised": p["probability_annualised"],
            "percentile_global": p["percentile_global"],
            "time_to_event_hours": p["predicted_hours"],
            "risk_level": p["risk_level"],
            "driver": p.get("driver"),
            "window_days": days,
        })

    active = [w for w in warnings if w["probability_annualised"] >= 0.05]
    max_annual = max((w["probability_annualised"] for w in warnings), default=0.0)
    # v2 有概率地板，全部 259,200 格都 >0，"覆盖率"恒为 100% 没有信息量；
    # 改为统计**年化**概率 ≥1% 的格点占比（与卡片文案一致，不用窗口概率冒充）。
    p_year = np.asarray(_engine().probability(5.0, 365.0), dtype=float)
    high_cells = float((p_year >= 0.01).mean()) if p_year.size else 0.0

    return {
        "method": MODEL_METHOD,
        "model_scope": MODEL_SCOPE,
        "frozen_baseline": True,
        "stats": {
            "active_warnings": len(active),
            "candidate_regions": len(warnings),
            "max_probability_annual": round(float(max_annual), 4),
            "grid_coverage": round(high_cells, 6),
            "window_days": days,
        },
        "warnings": warnings,
        "epicenters": [
            {"lat": w["lat"], "lon": w["lon"], "magnitude": w["magnitude"],
             "probability": w["probability"], "percentile_global": w["percentile_global"]}
            for w in warnings[:5]
        ],
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def epicenters_payload(n: int = 5) -> Dict:
    items, _ = build_predictions(top_k=max(n, 10), days=30)
    eps = [{"lat": p["lat"], "lon": p["lon"], "magnitude": p.get("m_capable") or p["magnitude"],
            "probability": p["probability"], "location": p["location"]} for p in items[:n]]
    return {"count": len(eps), "epicenters": eps, "model_scope": MODEL_SCOPE,
            "frozen_baseline": True}


def edf_field_payload(m: float = 5.0, days: float = 365.0) -> Dict:
    """地图热力层：1 年 M≥5 超越概率场，按 p99.9 归一化到 0–1 供着色。"""
    from ..core.grid import get_grid

    eng = _engine()
    prob = np.asarray(eng.probability(m, days), dtype=float)
    p999 = float(np.percentile(prob, 99.9)) or float(prob.max()) or 1.0
    field = np.clip(prob / p999, 0.0, 1.0).astype(np.float32)
    grid = get_grid()

    return {
        "source": "hazard_v2_probability",
        "semantics": f"未来 {days:.0f} 天 M≥{m:.1f} 超越概率，按全球 p99.9 归一化",
        "model_scope": MODEL_SCOPE,
        "frozen_baseline": True,
        "field": field.ravel().tolist(),
        "prob_max": float(prob.max()),
        "prob_p999": p999,
        "grid_info": {
            "nlat": grid.nlat,
            "nlon": grid.nlon,
            "lat_range": [-90.0, 90.0],
            "lon_range": [-180.0, 180.0],
            "resolution": 0.5,
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
