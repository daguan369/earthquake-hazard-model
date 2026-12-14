"""每日应力更新脚本 — cron/automation 调用
v4: Walk-Forward时间窗口回测 (Space+Magnitude+Time联合验证)
    + HTTP回退: 如果服务器已在运行则通过HTTP验证
"""
import sys; sys.path.insert(0,'.')
import numpy as np, json, os, asyncio
from datetime import datetime, timedelta
from pathlib import Path
from backend.fetchers.usgs_fetcher import USGSFetcher
from backend.core.physics_engine import get_physics_engine
from backend.core.backtest_utils import walk_forward_backtest, parse_event_datetime

def _parse(t,c):
    try:
        if isinstance(t,(int,float)): dt=datetime.utcfromtimestamp(t/1000 if t>1e12 else t)
        else: dt=datetime.fromisoformat(str(t).replace('Z','+00:00').split('+')[0])
        return dt.replace(tzinfo=None)>c
    except: return False

CACHE = Path("data/cache")
PREDICTIONS = Path("data/predictions")
LOGS = Path("data/logs")
for d in [CACHE, PREDICTIONS, LOGS]: d.mkdir(parents=True, exist_ok=True)

today = datetime.utcnow().strftime("%Y-%m-%d")
log_file = LOGS / f"{today}.log"

def log(msg):
    ts = datetime.utcnow().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(line + "\n")

# ============================================================
# API 回测: 方案1=直接调用路由函数 (秒级) / 方案2=HTTP回退
# ============================================================
API_PORT = int(os.getenv("API_PORT", "8001"))

async def _api_backtest_direct(days=30, min_magnitude=4.0, top_k=200):
    """方案1: 直接调用 routes.run_backtest() — 无需启动服务器
    引擎单例已在本进程中加载完毕, 路由函数复用同一实例
    v5.1: run_backtest 接受 POST body dict"""
    from backend.api.routes import run_backtest, _load_all_fields
    _load_all_fields()
    result = await run_backtest({
        "days": int(days), "min_magnitude": float(min_magnitude),
        "top_k": int(top_k), "window_days": 7,
        "dist_km": 200.0, "mag_diff": 1.0,
    })
    return result

def _api_backtest_http(days=30, min_magnitude=4.0, top_k=200):
    """方案2: 如果服务器已在运行, 通过HTTP验证 (仅作备用)"""
    import urllib.request, urllib.error
    url = f"http://127.0.0.1:{API_PORT}/api/backtest"
    body = json.dumps({
        "days": days, "min_magnitude": min_magnitude, "top_k": top_k,
        "window_days": 7, "dist_km": 200.0, "mag_diff": 1.0,
    }).encode("utf-8")
    try:
        req = urllib.request.Request(url, data=body, method="POST",
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None

def api_backtest(days=30, min_magnitude=4.0, top_k=200):
    """API回测验证 — 直接调用路由函数, 秒级完成, 无需服务器"""
    try:
        # 方案1: 直接调用路由函数 (推荐, 零等待)
        log("  方案1: 直接调用路由函数 run_backtest()...")
        result = asyncio.run(_api_backtest_direct(days, min_magnitude, top_k))
        acc = result.get("accuracy", {})
        log(f"  ✓ API回测成功: {acc.get('total_predictions',0)}p "
            f"A={acc.get('tier_a',{}).get('hits',0)}/"
            f"B={acc.get('tier_b',{}).get('hits',0)}/"
            f"C={acc.get('tier_c',{}).get('hits',0)}h/ "
            f"{acc.get('total_real_events',0)}e "
            f"SMT-B={acc.get('hit_rate_smt',0)}% "
            f"B-F1={acc.get('tier_b',{}).get('f1',0)} "
            f"W-SMT={acc.get('w_smt',0)}% "
            f"Gain={acc.get('molchan_gain',0)}x")
        return result
    except Exception as e1:
        log(f"  方案1失败: {e1}")
        # 方案2: 检查是否有已运行的服务器
        log(f"  方案2: 尝试HTTP回退 (localhost:{API_PORT})...")
        result = _api_backtest_http(days, min_magnitude, top_k)
        if result:
            acc = result.get("accuracy", {})
            log(f"  ✓ HTTP回测成功: {acc.get('total_predictions',0)}p "
                f"{acc.get('hits',0)}h/{acc.get('total_real_events',0)}e "
                f"HR={acc.get('hit_rate',0)}%")
            return result
        else:
            log("  ✗ HTTP回退也失败 (服务器未运行)")
            return None


# ============================================================
# 主流程
# ============================================================
log("="*50)
log(f"每日应力更新开始: {today}")

try:
    usgs = USGSFetcher()
    
    # 1. Fetch latest USGS events + CENC (第14数据源) — 双目录时空去重合并
    #    CENC 补齐 USGS 中国大陆 M2-M4.5 收录缺口 (分钟级速报)
    log("Step 1/6: 拉取 USGS + CENC 最新事件 (双目录合并)...")
    events_full = usgs.fetch_events(min_magnitude=2.0)
    log(f"  USGS: {len(events_full)} events")
    cenc_events = []
    try:
        from backend.fetchers.cenc_fetcher import CENCEFetcher, merge_event_catalogs
        cenc = CENCEFetcher()
        cenc_events = cenc.fetch_events(min_magnitude=2.0)
        log(f"  CENC: {len(cenc_events)} events")
        events_full = merge_event_catalogs(events_full, cenc_events)
        n_cn_cenc = sum(1 for e in cenc_events if cenc.is_china_event(e))
        log(f"  合并目录: {len(events_full)} events (CENC 中国区新增/替换 {n_cn_cenc})")
    except Exception as cenc_err:
        log(f"  ⚠ CENC 拉取失败 (非致命, 降级为 USGS 单源): {cenc_err}")
    log(f"  Got {len(events_full)} events (merged)")
    
    # 2. Split by recency for daily evolution
    log("Step 2/6: 构建逐日应力演化...")
    stress_day = np.zeros((360,720))
    stress_3day = np.zeros((360,720))
    stress_7day = np.zeros((360,720))
    
    now = datetime.utcnow()
    for ev in events_full:
        t = _parse(ev.get('time',''), now - timedelta(days=30))
        if t is None: continue
        try:
            if isinstance(ev.get('time',''),(int,float)) or str(ev.get('time','')).isdigit():
                ts = float(ev['time'])/1000 if float(ev['time'])>1e12 else float(ev['time'])
                ev_time = datetime.utcfromtimestamp(ts)  # UTC纪元→naive UTC (修复原fromtimestamp本地时区8h偏移)
            else:
                ev_time = datetime.fromisoformat(str(ev['time']).replace('Z','+00:00').split('+')[0])
            age_days = (now - ev_time.replace(tzinfo=None)).total_seconds() / 86400
            
            if age_days <= 1:
                stress_day += usgs.events_to_stress_grid([ev])
            if age_days <= 3:
                stress_3day += usgs.events_to_stress_grid([ev])
            if age_days <= 7:
                stress_7day += usgs.events_to_stress_grid([ev])
        except: pass
    
    log(f"  1d stress: max={stress_day.max():.1f} nz={np.count_nonzero(stress_day)}")
    log(f"  3d stress: max={stress_3day.max():.1f} nz={np.count_nonzero(stress_3day)}")
    log(f"  7d stress: max={stress_7day.max():.1f} nz={np.count_nonzero(stress_7day)}")
    
    # Save stress fields
    np.save(CACHE / "stress_1day.npy", stress_day)
    np.save(CACHE / "stress_3day.npy", stress_3day)
    np.save(CACHE / "stress_7day.npy", stress_7day)
    
    # 3. Load engine with REAL data (5 sources + GPS strain)
    log("Step 3/6: 引擎预测 (加载真实数据 + GPS应变)...")
    e = get_physics_engine()
    from backend.core.real_data_pipeline import get_real_data_pipeline
    pipeline = get_real_data_pipeline()
    load_status = pipeline.load_all_to_engine(e)
    real_count = sum(load_status.values())
    log(f"  真实数据场: {real_count}/4 ({load_status})")

    # 3b. GPS地壳应变 (第6源, Nevada Geodetic Lab) — 硬超时看门狗
    #     根因治理: 网络拉取可能挂死整个夜间管线 (2026-09-30实测>14min),
    #     GPS为非致命增强步骤, 超时后回退最近缓存, 保证主链路必达
    try:
        from backend.fetchers.gps_fetcher import get_gps_fetcher
        import threading
        gps_result = {}

        def _gps_job():
            try:
                gps = get_gps_fetcher()
                g = gps.get_cached_strain_field(max_age_hours=24)
                if g is None:
                    log("  首次计算GPS应变速率异常 (50站, 约需2分钟)...")
                    g = gps.fetch_displacement_anomalies(lookback_days=90, max_stations=50)
                    gps.save_strain_field(g)
                gps_result['field'] = g
            except Exception as ge:
                gps_result['err'] = ge

        th = threading.Thread(target=_gps_job, daemon=True)
        th.start()
        th.join(timeout=480)  # 8分钟硬上限
        if th.is_alive():
            raise TimeoutError("GPS拉取看门狗超时(>480s)")
        if 'err' in gps_result:
            raise gps_result['err']
        gps_strain = gps_result['field']
        e.update_field('gps_strain', gps_strain)
        log(f"  GPS应变: max={gps_strain.max():.1f} mm/yr nz={np.count_nonzero(gps_strain)}")
    except Exception as gps_err:
        log(f"  GPS应变在线拉取失败 (非致命): {gps_err}")
        try:
            stale = np.load(CACHE / 'gps_strain.npy')
            e.update_field('gps_strain', stale)
            log(f"  GPS应变回退缓存: max={stale.max():.1f} nz={np.count_nonzero(stale)}")
        except Exception:
            log("  GPS应变无可用缓存, 跳过")
    
    results = {}
    for window_name, stress in [("1day", stress_day), ("3day", stress_3day), ("7day", stress_7day)]:
        if np.any(stress):
            cycle = e.compute_full_cycle(stress_field=stress, dt=1.0, top_k=50)
            warnings = cycle['warnings']
            edf = np.array(cycle['edf_field']).reshape(360, 720)
            results[window_name] = {
                'n_warnings': len(warnings),
                'top_warnings': [{
                    'lat': w['lat'], 'lon': w['lon'],
                    'magnitude': w['magnitude'],
                    'confidence': w['confidence'],
                    'risk_level': '极高' if w['confidence']>1.5 else '高' if w['confidence']>1.0 else '中'
                } for w in warnings[:10]],
                'edf_min': float(edf.min()),
                'edf_max': float(edf.max()),
            }
            log(f"  {window_name}: {len(warnings)} warnings, E=[{edf.min():.4f},{edf.max():.4f}]")
    
    # 4. Walk-Forward 时间窗口回测 (SMT v2.0 多级评估)
    log("Step 4/6: Walk-Forward回测 (SMT v2.0 多级评估)...")
    backtest_results = {}
    for window_name, w_days in [("1day", 1), ("3day", 3), ("7day", 7)]:
        wf = walk_forward_backtest(
            usgs_fetcher=usgs,
            engine=e,
            days_back=30,
            window_days=w_days,
            min_magnitude=4.0,
            top_k=200,
            dist_km=200.0,
            mag_diff=1.0,
        )
        summary = wf['summary']
        backtest_results[window_name] = summary
        
        ta = summary.get('tier_a', {})
        tb = summary.get('tier_b', {})
        tc = summary.get('tier_c', {})
        leg = summary.get('legacy', {})
        log(f"  {window_name}: {summary['total_days']}d窗口 "
            f"SMT-A(100km/0.5)={ta.get('precision',0)}% "
            f"SMT-B(200km/1.0)={tb.get('precision',0)}% "
            f"SMT-C(300km/1.5)={tc.get('precision',0)}% | "
            f"B-F1={tb.get('f1',0)} "
            f"W-SMT={summary.get('w_smt',0)}% | "
            f"Gain={summary.get('molchan_gain',0)}x "
            f"({summary['total_predictions']}p "
            f"A={ta.get('hits',0)}/B={tb.get('hits',0)}/C={tc.get('hits',0)}h/ "
            f"{summary['total_real_events']}e)")
        if leg:
            log(f"    [旧版算法] SMT-HR={leg.get('smt_hr',0)}% ({leg.get('smt_hits',0)}h) "
                f"Spatial-HR={leg.get('spatial_hr',0)}% ({leg.get('spatial_hits',0)}h) "
                f"vs v2.0 SMT-B={tb.get('precision',0)}% Spatial={summary.get('spatial_hr',0)}%")
    
    # 使用7day结果作为backtest主指标
    backtest = backtest_results.get("7day", {})
    
    # 5. API backtest — 直接调用路由函数 (使用相同的walk-forward逻辑)
    log("Step 5/6: API回测验证 (walk-forward)...")
    api_result = api_backtest(days=30, min_magnitude=4.0, top_k=200)
    if api_result is None:
        log("  ⚠ API回测未执行 (路由调用+HTTP回退均失败)")
    
    # 6. Save all results
    log("Step 6/6: 保存结果...")
    output = {
        'date': today,
        'timestamp': now.isoformat(),
        'event_counts': {
            'total': len(events_full),
            'm45': len([e for e in events_full if e.get('magnitude',0)>=4.5]),
            'm6': len([e for e in events_full if e.get('magnitude',0)>=6.0]),
        },
        'predictions': results,
        'backtest': {
            'method': 'Walk-Forward (Space+Magnitude+Time)',
            '1day': backtest_results.get('1day', {}),
            '3day': backtest_results.get('3day', {}),
            '7day': backtest_results.get('7day', {}),
        },
        'api_backtest': {
            'success': api_result is not None,
            'accuracy': api_result.get('accuracy', {}) if api_result else {},
        } if api_result else {'success': False, 'accuracy': {}},
    }
    with open(PREDICTIONS / f"{today}.json", 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    
    log(f"完成! 结果: {PREDICTIONS}/{today}.json")
    
    # 7. 累计历史统计 (用于长期趋势分析)
    history_dir = Path("data/history"); history_dir.mkdir(parents=True, exist_ok=True)
    history_file = history_dir / "daily_stats.jsonl"
    
    top_areas = []
    for w_name in ["1day","3day","7day"]:
        tws = results.get(w_name,{}).get("top_warnings",[])
        if tws: top_areas.append(f"{w_name}:({tws[0]['lat']:.1f},{tws[0]['lon']:.1f})M{tws[0]['magnitude']}")
    
    api_acc = output.get('api_backtest', {}).get('accuracy', {})
    stats_line = {
        "date": today, "events_total": len(events_full),
        "m45": len([e for e in events_full if e.get('magnitude',0)>=4.5]),
        "m6": len([e for e in events_full if e.get('magnitude',0)>=6.0]),
        "stress_1d_nz": int(np.count_nonzero(stress_day)),
        "stress_3d_nz": int(np.count_nonzero(stress_3day)),
        "stress_7d_nz": int(np.count_nonzero(stress_7day)),
        "warnings_1d": results.get("1day",{}).get("n_warnings",0),
        "warnings_3d": results.get("3day",{}).get("n_warnings",0),
        "warnings_7d": results.get("7day",{}).get("n_warnings",0),
        "wf_1d_smt_b_hr": backtest_results.get("1day",{}).get("tier_b",{}).get("precision", 0),
        "wf_1d_smt_c_hr": backtest_results.get("1day",{}).get("tier_c",{}).get("precision", 0),
        "wf_1d_b_f1": backtest_results.get("1day",{}).get("tier_b",{}).get("f1", 0),
        "wf_1d_spatial_hr": backtest_results.get("1day",{}).get("spatial_hr", 0),
        "wf_3d_smt_b_hr": backtest_results.get("3day",{}).get("tier_b",{}).get("precision", 0),
        "wf_3d_smt_c_hr": backtest_results.get("3day",{}).get("tier_c",{}).get("precision", 0),
        "wf_3d_b_f1": backtest_results.get("3day",{}).get("tier_b",{}).get("f1", 0),
        "wf_3d_spatial_hr": backtest_results.get("3day",{}).get("spatial_hr", 0),
        "wf_7d_smt_b_hr": backtest_results.get("7day",{}).get("tier_b",{}).get("precision", 0),
        "wf_7d_smt_c_hr": backtest_results.get("7day",{}).get("tier_c",{}).get("precision", 0),
        "wf_7d_b_f1": backtest_results.get("7day",{}).get("tier_b",{}).get("f1", 0),
        "wf_7d_w_smt": backtest_results.get("7day",{}).get("w_smt", 0),
        "wf_7d_gain": backtest_results.get("7day",{}).get("molchan_gain", 0),
        "wf_7d_spatial_hr": backtest_results.get("7day",{}).get("spatial_hr", 0),
        "wf_7d_pred_n": backtest_results.get("7day",{}).get("total_predictions", 0),
        "wf_7d_smt_hits": backtest_results.get("7day",{}).get("tier_b",{}).get("hits", 0),
        "wf_7d_events": backtest_results.get("7day",{}).get("total_real_events", 0),
        "api_smt_hr": api_acc.get("hit_rate_smt", None),
        "api_b_f1": api_acc.get("tier_b",{}).get("f1", None),
        "api_w_smt": api_acc.get("w_smt", None),
        "top_areas": top_areas,
    }
    # 按日期 upsert: 同一天重跑(UTC跨日/补跑)时覆盖旧行, 避免 daily_stats 出现重复 date
    existing = []
    if history_file.exists():
        with open(history_file, "r", encoding="utf-8") as hf:
            for ln in hf:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    rec = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if rec.get("date") != today:
                    existing.append(rec)
    existing.append(stats_line)
    existing.sort(key=lambda r: r.get("date", ""))
    with open(history_file, "w", encoding="utf-8") as hf:
        for rec in existing:
            hf.write(json.dumps(rec, ensure_ascii=False) + "\n")
    log(f"历史统计已写入(按日期去重): {history_file} 共{len(existing)}条")

except Exception as e:
    log(f"ERROR: {e}")
    import traceback
    log(traceback.format_exc())
