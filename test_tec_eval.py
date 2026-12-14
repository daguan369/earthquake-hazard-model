import sys, json, time, numpy as np
from datetime import datetime, timedelta
sys.path.insert(0, '.')

from backend.fetchers.usgs_fetcher import USGSFetcher
from backend.core.physics_engine import PhysicalEngine
from backend.core.real_data_pipeline import RealDataPipeline
from backend.core.backtest_utils import build_stress_for_window, parse_event_datetime
from backend.core import config

usgs = USGSFetcher()
pipe = RealDataPipeline()
engine = PhysicalEngine()
pipe.load_all_to_engine(engine)
tec_true = engine.fields.get('ionospheric_tec')

# 获取近60天M>=4.0事件
now = datetime.utcnow()
events_all = usgs.fetch_events(
    start_time=now - timedelta(days=67),
    end_time=now,
    min_magnitude=4.0
)
print(f'Fetched {len(events_all)} events (M>=4.0, 67d)')

# 过滤有效事件
valid_events = []
for ev in events_all:
    dt = parse_event_datetime(ev)
    if dt is None:
        continue
    coords = ev.get('geometry', {}).get('coordinates', [0,0,0])
    lat = float(coords[1])
    lon = float(coords[0])
    mag = ev.get('properties', {}).get('mag', 0)
    valid_events.append({'ev': ev, 'dt': dt, 'lat': lat, 'lon': lon, 'mag': mag})

print(f'Valid events: {len(valid_events)}')

# 7维标准权重
WEIGHTS_7D = {
    'stress': 0.27, 'geomagnetic': 0.16, 'fluid': 0.15,
    'thermal': 0.12, 'infrasound': 0.13, 'gps_strain': 0.10,
    'ionospheric_tec': 0.07,
    'quantum_gravity': 0.0, 'quantum_magnetic': 0.0,
    'electromagnetic_anomaly': 0.0, 'borehole_strain': 0.0,
    'geochemical': 0.0, 'acoustic_emission': 0.0,
}

# 6维权重（归一化）
w6 = {k: WEIGHTS_7D[k] for k in ['stress','geomagnetic','fluid','thermal','infrasound','gps_strain']}
tot6 = sum(w6.values())
WEIGHTS_6D = dict(WEIGHTS_7D)
WEIGHTS_6D['ionospheric_tec'] = 0.0
for k in w6:
    WEIGHTS_6D[k] = w6[k] / tot6

# 测试
results = []
for i, item in enumerate(valid_events[:40]):
    ev = item['ev']
    ev_dt = item['dt']
    ev_lat = item['lat']
    ev_lon = item['lon']
    ev_mag = item['mag']

    # 应力场（事件前7天）
    stress_start = ev_dt - timedelta(days=7)
    stress_end = ev_dt
    stress = build_stress_for_window(usgs, events_all, stress_start, stress_end)
    if not np.any(stress):
        continue

    # 6D测试
    engine.fields['ionospheric_tec'] = np.zeros((360, 720), dtype=np.float32)
    config.FUSION_WEIGHTS = dict(WEIGHTS_6D)
    engine.reset_time_integration()
    c6 = engine.compute_full_cycle(stress_field=stress, dt=1.0, top_k=50, days=7)
    risk6 = c6.get('risk', c6.get('fused_field'))
    if risk6 is None:
        continue
    gi = max(0, min(359, int((90.0 - ev_lat) / 0.5)))
    gj = max(0, min(719, int((180.0 + ev_lon) / 0.5)))
    r6v = float(risk6[gi, gj])

    # 7D测试
    if tec_true is not None:
        engine.fields['ionospheric_tec'] = tec_true
    config.FUSION_WEIGHTS = dict(WEIGHTS_7D)
    engine.reset_time_integration()
    c7 = engine.compute_full_cycle(stress_field=stress, dt=1.0, top_k=50, days=7)
    risk7 = c7.get('risk', c7.get('fused_field'))
    if risk7 is None:
        continue
    r7v = float(risk7[gi, gj])

    results.append({'mag': ev_mag, 'lat': ev_lat, 'lon': ev_lon,
                   'r6': r6v, 'r7': r7v, 'delta': r7v - r6v})
    if i < 5:
        print(f'  [{i}] M{ev_mag:.1f} ({ev_lat:.1f},{ev_lon:.1f}) 6D={r6v:.4f} 7D={r7v:.4f} d={r7v-r6v:+.4f}')

# 统计
print()
print('=' * 60)
print('  TEC因果评估: 7维 vs 6维（风险评分差值）')
print('=' * 60)
if not results:
    print('NO RESULTS')
else:
    r6s = [r['r6'] for r in results]
    r7s = [r['r7'] for r in results]
    deltas = [r['delta'] for r in results]
    n_pos = sum(1 for d in deltas if d > 0.001)
    n_neg = sum(1 for d in deltas if d < -0.001)
    mean6 = float(np.mean(r6s))
    mean7 = float(np.mean(r7s))
    mean_d = float(np.mean(deltas))
    print(f'  事件数: {len(results)}')
    print(f'  6D平均风险: {mean6:.4f}')
    print(f'  7D平均风险: {mean7:.4f}')
    print(f'  平均提升: {mean_d:+.4f}')
    print(f'  TEC正面: {n_pos}/{len(results)} ({n_pos/len(results)*100:.0f}%)')
    print(f'  TEC负面: {n_neg}/{len(results)} ({n_neg/len(results)*100:.0f}%)')
    print()
    print('  明细（前10）:')
    for r in results[:10]:
        arrow = '↑' if r['delta'] > 0.001 else ('↓' if r['delta'] < -0.001 else '=')
        print(f'    M{r["mag"]:.1f} ({r["lat"]:.1f},{r["lon"]:.1f}) 6D={r["r6"]:.4f} 7D={r["r7"]:.4f} {arrow} d={r["delta"]:+.4f}')
