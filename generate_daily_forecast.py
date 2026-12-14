"""
每日预测报告生成 + 历史预测验证
用法: python generate_daily_forecast.py
"""
import json, sys, os
from datetime import datetime, timedelta
import urllib.request
from pathlib import Path

PROJECT_DIR = Path(__file__).parent
TRACKING_DIR = PROJECT_DIR / "data" / "predictions" / "tracking"
API_BASE = "http://localhost:8000"


def fetch_json(url, timeout=180):
    """从本地 API 获取 JSON"""
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def fetch_usgs_recent(days=7, min_mag=5.0):
    """从 USGS 获取近期地震"""
    end = datetime.utcnow()
    start = end - timedelta(days=days)
    url = (
        f"https://earthquake.usgs.gov/fdsnws/event/1/query"
        f"?format=geojson&starttime={start.strftime('%Y-%m-%d')}"
        f"&minmagnitude={min_mag}&orderby=time"
    )
    try:
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())
    except Exception as e:
        print(f"[WARN] USGS 获取失败: {e}")
        return {"features": []}


def is_china(lat, lon):
    return 18 <= lat <= 54 and 73 <= lon <= 135


def haversine_km(lat1, lon1, lat2, lon2):
    """Haversine距离"""
    import math
    R = 6371
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon/2)**2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1-a))


def match_prediction(pred, actual_events, dist_km=200, mag_tol=1.0, days_tol=1):
    """检查预测是否与实际地震匹配"""
    pred_date = datetime.strptime(pred.get('date', ''), '%Y-%m-%d')
    for event in actual_events:
        props = event['properties']
        coords = event['geometry']['coordinates']
        event_time = datetime.fromtimestamp(props['time'] / 1000)
        event_lon, event_lat = coords[0], coords[1]
        event_mag = props['mag']

        # 日期窗口检查
        date_diff = abs((event_time - pred_date).total_seconds() / 86400)
        if date_diff > days_tol:
            continue

        # 距离检查
        dist = haversine_km(pred.get('lat', 0), pred.get('lon', 0), event_lat, event_lon)
        if dist > dist_km:
            continue

        # 震级检查
        if abs(event_mag - pred.get('magnitude', 0)) > mag_tol:
            continue

        return {
            'hit': True,
            'actual_mag': event_mag,
            'actual_lat': event_lat,
            'actual_lon': event_lon,
            'actual_time': event_time.isoformat(),
            'actual_place': props.get('place', ''),
            'event_id': event.get('id', props.get('ids', '')),
            'distance_km': round(dist, 1),
        }
    return {'hit': False}


def verify_past_predictions():
    """验证历史预测"""
    tracking_files = sorted(TRACKING_DIR.glob("*_predictions.json"))
    if len(tracking_files) < 2:
        return []  # 只有今日预测，无需验证

    # 获取近30天实际地震
    usgs = fetch_usgs_recent(days=30, min_mag=4.0)
    actual_events = usgs.get('features', [])

    today_str = datetime.utcnow().strftime('%Y-%m-%d')
    results = []
    for tf in tracking_files:
        if tf.stem == f"{today_str}_predictions":
            continue  # 跳过今日预测，只验证历史
        data = json.loads(tf.read_text(encoding='utf-8'))
        forecast_date = data.get('forecast_date', '')
        if 'verification' in data and data['verification'].get('status') == 'verified':
            continue  # 已验

        china_hits = []
        global_hits = []

        # 【修复 2026-08-18】命中去重：同一实际地震事件被多个预测网格点命中时，
        # 只计一次（保留距离最近的预测点），避免虚高命中率（如 8/15 印尼 M7.7 的 4/57）。
        seen_event_ids = set()

        def _match_unique(pred_list, hit_list):
            for pred in pred_list:
                result = match_prediction(pred, actual_events)
                if not result['hit']:
                    continue
                eid = result.get('event_id', '') or (
                    result['actual_time'][:16] + f"{result['actual_lat']:.2f}{result['actual_lon']:.2f}"
                )
                if eid in seen_event_ids:
                    continue  # 同一事件已被其他预测点命中，跳过
                seen_event_ids.add(eid)
                hit_list.append({**pred, **result})

        # 验证中国 M≥5
        _match_unique(data.get('china_m5_predictions', []), china_hits)

        # 验证全球 M≥7
        _match_unique(data.get('global_m7_predictions', []), global_hits)

        # 更新验证状态
        data['verification'] = {
            'status': 'verified',
            'check_date': datetime.utcnow().isoformat(),
            'china_hits': len(china_hits),
            'china_misses': len(data.get('china_m5_predictions', [])) - len(china_hits),
            'global_m7_hits': len(global_hits),
            'global_m7_misses': len(data.get('global_m7_predictions', [])) - len(global_hits),
            'matched_events': china_hits + global_hits,
            'unique_event_hits': len(seen_event_ids),
        }
        tf.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')

        results.append({
            'forecast_date': forecast_date,
            'china_hits': len(china_hits),
            'china_total': len(data.get('china_m5_predictions', [])),
            'global_hits': len(global_hits),
            'global_total': len(data.get('global_m7_predictions', [])),
            'details': data['verification'],
        })

    return results


def generate_forecast():
    """生成今日预报"""
    today = datetime.utcnow().strftime('%Y-%m-%d')
    today_iso = datetime.utcnow().isoformat()

    print(f"=== 地震预测大模型 每日预报生成 ===")
    print(f"时间: {today_iso}")
    print()

    # 1. 获取中国预测
    china_url = f"{API_BASE}/api/predict/china?days=7&top_k=100"
    china_data = fetch_json(china_url, timeout=180)
    china_all = china_data.get('all_predictions', china_data.get('top_predictions', []))
    china_m5 = sorted(
        [p for p in china_all if p.get('magnitude', 0) >= 5.0],
        key=lambda x: x.get('magnitude', 0), reverse=True
    )[:15]

    # 2. 获取全球预测
    global_url = f"{API_BASE}/api/predictions?days=30&top_k=200"
    global_data = fetch_json(global_url, timeout=180)
    global_all = global_data.get('all_predictions', global_data.get('top_predictions', []))
    global_m7 = sorted(
        [p for p in global_all if p.get('magnitude', 0) >= 7.0],
        key=lambda x: x.get('magnitude', 0), reverse=True
    )

    # 3. 保存预测到 tracking
    prediction_record = {
        "forecast_date": today_iso,
        "forecast_window_days": 7,
        "forecast_window_end": (datetime.utcnow() + timedelta(days=7)).isoformat(),
        "model_version": "v5.4",
        "active_fields": ["gps_strain", "geomagnetic", "fluid", "thermal", "infrasound", "ionospheric_tec"],
        "global_m7_predictions": [{
            "rank": p.get("rank"), "date": p.get("date"),
            "magnitude": p.get("magnitude"), "lat": p.get("lat"), "lon": p.get("lon"),
            "location": p.get("location", ""), "confidence": p.get("confidence"),
            "risk": p.get("risk_level"), "predicted_hours": p.get("predicted_hours"),
        } for p in global_m7],
        "china_m5_predictions": [{
            "rank": p.get("rank"), "date": p.get("date"),
            "magnitude": p.get("magnitude"), "lat": p.get("lat"), "lon": p.get("lon"),
            "province": p.get("province", ""), "confidence": p.get("confidence"),
            "risk": p.get("risk_level"), "region": p.get("region", ""),
        } for p in china_m5],
        "verification": {"status": "pending", "check_date": None,
                         "china_hits": 0, "china_misses": 0,
                         "global_m7_hits": 0, "global_m7_misses": 0, "matched_events": []},
        "stats": {
            "china_total_m5": len([p for p in china_all if p.get('magnitude', 0) >= 5.0]),
            "china_extreme_risk": china_data.get("risk_summary", {}).get("极高", 0),
            "china_high_risk": china_data.get("risk_summary", {}).get("高", 0),
            "global_total_m7": len(global_m7),
        },
    }
    tracking_path = TRACKING_DIR / f"{today}_predictions.json"
    tracking_path.write_text(json.dumps(prediction_record, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"✅ 预测记录已保存: {tracking_path}")

    # 4. 验证历史预测
    verify_results = verify_past_predictions()
    
    # 5. 输出摘要
    print()
    print(f"📊 今日预测统计:")
    print(f"  全球 M≥7: {len(global_m7)} 条")
    print(f"  中国 M≥5: {prediction_record['stats']['china_total_m5']} 条 (筛选Top15)")
    print(f"  极高风险: {prediction_record['stats']['china_extreme_risk']} 条")
    print()

    if global_m7:
        print("🔴 全球 M≥7 重点关注:")
        for p in global_m7:
            print(f"  {p['date']} M{p['magnitude']} {p.get('location','?')} ({p['lat']},{p['lon']}) conf={p.get('confidence',0)*100:.0f}%")
    else:
        print("🟢 全球 M≥7: 未来30天无明显信号")

    print()
    print("🇨🇳 中国 M≥5 Top 15:")
    for p in china_m5:
        print(f"  {p['date']} M{p['magnitude']} {p.get('province','?')} ({p['lat']},{p['lon']}) {p['risk_level']}")

    # 6. 验证结果
    if verify_results:
        print()
        print("📋 历史预测验证:")
        for vr in verify_results:
            print(f"  {vr['forecast_date'][:10]}: 中国 {vr['china_hits']}/{vr['china_total']} 命中 | 全球 {vr['global_hits']}/{vr['global_total']} 命中")
    else:
        print()
        print("📋 暂无历史预测需要验证（首次运行）")

    return prediction_record, verify_results


if __name__ == "__main__":
    generate_forecast()
