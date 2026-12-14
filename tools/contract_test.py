"""端到端契约测试：按前端的真实读取路径校验每个端点的字段。

不是"返回 200 就算通过"，而是逐字段断言前端会渲染的 key 是否存在且类型正确。
"""
import json
import sys
import urllib.request

BASE = "http://127.0.0.1:8000"
fails = []
checks = 0


def get(path, timeout=180):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def need(obj, path, typ=None, label=""):
    """断言 obj 沿 path 可取到，且类型匹配。"""
    global checks
    checks += 1
    cur = obj
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            fails.append(f"{label or path}: 缺字段 {path}")
            return None
    if typ is not None and not isinstance(cur, typ):
        fails.append(f"{label or path}: {path} 类型 {type(cur).__name__} != {typ.__name__}")
        return None
    return cur


# ---- 仪表盘 Dashboard.vue ----
w = get("/api/warnings")
need(w, "stats.active_warnings", int, "dashboard")
need(w, "stats.candidate_regions", int, "dashboard")
need(w, "stats.max_probability_annual", (int, float), "dashboard")
need(w, "stats.grid_coverage", (int, float), "dashboard")
need(w, "warnings", list, "dashboard")
if w.get("warnings"):
    it = w["warnings"][0]
    for k in ("lat", "lon", "location", "magnitude", "magnitude_capable",
              "magnitude_50yr", "probability", "probability_annualised",
              "percentile_global", "risk_level", "window_days"):
        need(it, k, label="dashboard.warning")
    if it.get("risk_level") not in ("极高", "高", "中", "低"):
        fails.append(f"dashboard: 非法 risk_level {it.get('risk_level')}")

# ---- 预测页 PredictionsView.vue ----
p = get("/api/predictions?top_k=10&days=30")
need(p, "risk_summary.极高", int, "predictions")
need(p, "stats.max_magnitude", (int, float), "predictions")
need(p, "params.days", int, "predictions")
need(p, "model_scope", str, "predictions")
need(p, "top_predictions", list, "predictions")
if p.get("top_predictions"):
    it = p["top_predictions"][0]
    for k in ("risk_level", "date", "location", "lat", "lon", "magnitude",
              "m_capable", "percentile_global", "probability"):
        need(it, k, label="predictions.row")
    if it["probability_annualised"] + 1e-9 < it["probability"]:
        fails.append("predictions: P(1y) < P(window)，嵌套被破坏")
    if it["risk_level"] == "极高" and it["probability_annualised"] < 0.20:
        fails.append("predictions: 极高但年概率 <20%，分级与阈值不一致")

# ---- 中国页 ChinaPredictionsView.vue ----
c = get("/api/predict/china?top_k=10&days=30")
need(c, "total_predictions_display", int, "china")
need(c, "predictions", list, "china")
if c.get("predictions"):
    it = c["predictions"][0]
    for k in ("rank", "risk_level", "date", "lat", "lon", "magnitude",
              "m_capable", "percentile_global", "probability", "province", "region"):
        need(it, k, label="china.row")
    la, lo = it["lat"], it["lon"]
    if not (18 <= la <= 54 and 73 <= lo <= 135):
        fails.append(f"china: 点位越界 {la},{lo}")

# ---- 地图页 MapView.vue ----
e = get("/api/edf-field")
need(e, "grid_info.nlat", int, "edf")
need(e, "grid_info.nlon", int, "edf")
need(e, "grid_info.lat_range", list, "edf")
need(e, "grid_info.lon_range", list, "edf")
need(e, "field", list, "edf")
if len(e["field"]) != e["grid_info"]["nlat"] * e["grid_info"]["nlon"]:
    fails.append("edf: field 长度与网格不一致")
if e["field"] and (max(e["field"]) > 1.0001 or min(e["field"]) < -1e-6):
    fails.append("edf: 归一化越界，热力图着色会溢出")

ep = get("/api/epicenters")
need(ep, "epicenters", list, "epicenters")
if ep.get("epicenters"):
    for k in ("lat", "lon", "magnitude", "probability"):
        need(ep["epicenters"][0], k, label="epicenters.row")

# ---- 危险性页 FirstPrinciplesView.vue ----
f = get("/api/fp/predictions?m=7&days=365&top_k=10")
need(f, "top_predictions", list, "fp")
if f.get("top_predictions"):
    for k in ("lat", "lon", "location", "probability", "probability_annualised",
              "m_capable", "risk_level"):
        need(f["top_predictions"][0], k, label="fp.row")

# ---- 公众页 CitizenView.vue ----
cit = get("/api/citizen/profile?lat=39.9&lon=116.4")
for k in ("probabilities", "exceedance_50yr", "advice", "disclaimer"):
    need(cit, k, label="citizen.profile")
reg = get("/api/citizen/regions?mag=5&days=30")
need(reg, "regions", list, "citizen.regions")

# ---- 避险指挥 AlertView.vue ----
al = get("/api/alert/current")
for k in ("mode", "events", "ended_events", "disclaimer"):
    need(al, k, label="alert.current")
tl = get("/api/alert/timeline")
need(tl, "events", list, "alert.timeline")

# ---- 数据页 DataSources.vue ----
ds = get("/api/data-sources/status")
need(ds, "sources", dict, "datasources")

# ---- 一致性：三个入口同一格点必须同值 ----
a = get("/api/fp/predictions?m=5&days=30&top_k=10")["top_predictions"]
b = get("/api/predictions?top_k=10&days=30")["top_predictions"]
if len(a) == len(b):
    for x, y in zip(a, b):
        if (x["lat"], x["lon"]) != (y["lat"], y["lon"]):
            fails.append("一致性: /api/fp 与 /api/predictions 首位不同格")
            break
        if abs(x["probability"] - y["probability"]) > 1e-9:
            fails.append("一致性: 同一格概率不同")
            break
else:
    fails.append(f"一致性: 条数不同 {len(a)} vs {len(b)}")

print(f"检查项 {checks} 个，失败 {len(fails)}")
for x in fails:
    print("  ✗", x)
sys.exit(1 if fails else 0)
