"""
6D vs 7D 回测对比脚本 — 量化电离层TEC对预测准确率的贡献
用法: python compare_6d_7d.py
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.core.config import FUSION_WEIGHTS
from backend.core.physics_engine import PhysicalEngine
from backend.core.real_data_pipeline import get_real_data_pipeline
from backend.fetchers.usgs_fetcher import USGSFetcher
from backend.core.backtest_utils import walk_forward_backtest
import numpy as np


def _load_all_fields(engine):
    """注入全部真实数据场（与routes.py /api/predict逻辑一致）"""
    pipeline = get_real_data_pipeline()

    field_map = {
        "geomagnetic": pipeline.get_geomagnetic_field,
        "fluid": pipeline.get_fluid_field,
        "thermal": pipeline.get_thermal_field,
        "infrasound": pipeline.get_infrasound_field,
    }
    for name, fn in field_map.items():
        if not bool(np.any(engine.fields.get(name, 0))):
            try:
                engine.update_field(name, fn())
            except Exception as e:
                print(f"  [WARN] {name} load failed: {e}")

    # GPS strain (独立fetcher)
    if not bool(np.any(engine.fields.get("gps_strain", 0))):
        try:
            from backend.fetchers.gps_fetcher import get_gps_fetcher
            gps = get_gps_fetcher()
            gps_strain = gps.get_cached_strain_field(max_age_hours=48)
            if gps_strain is None:
                gps_strain = gps.fetch_displacement_anomalies(lookback_days=90, max_stations=200)
                gps.save_strain_field(gps_strain)
            engine.update_field("gps_strain", gps_strain)
        except Exception as e:
            print(f"  [WARN] gps_strain load failed: {e}")

    # TEC (独立fetcher)
    if not bool(np.any(engine.fields.get("ionospheric_tec", 0))):
        try:
            tec_field = pipeline.get_ionospheric_tec_field()
            if tec_field is not None and np.any(tec_field):
                engine.update_field("ionospheric_tec", tec_field)
        except Exception as e:
            print(f"  [WARN] ionospheric_tec load failed: {e}")


def run_backtest_with_weights(weights_override, label):
    """临时替换 FUSION_WEIGHTS 后运行回测"""
    # 保存原始权重
    original = dict(FUSION_WEIGHTS)

    # 临时覆盖
    for k, v in weights_override.items():
        FUSION_WEIGHTS[k] = v

    print(f"\n{'='*60}")
    print(f"  回测: {label}")
    active = {k: v for k, v in FUSION_WEIGHTS.items() if v > 0}
    print(f"  活跃权重: {active}")
    print(f"{'='*60}")

    # 重建引擎（使用新权重）
    engine = PhysicalEngine(load_real_data=True)
    _load_all_fields(engine)

    # 验证哪些场有数据
    for name in ['stress', 'geomagnetic', 'fluid', 'thermal', 'infrasound', 'gps_strain', 'ionospheric_tec']:
        has = bool(np.any(engine.fields.get(name, 0)))
        w = FUSION_WEIGHTS.get(name, 0)
        print(f"  {name}: {'✓' if has else '✗'} (weight={w})")

    usgs_fetcher = USGSFetcher()

    t0 = time.time()
    result = walk_forward_backtest(
        usgs_fetcher=usgs_fetcher,
        engine=engine,
        days_back=30,
        window_days=7,
        min_magnitude=4.0,
        top_k=200,
        china_only=False,
    )
    elapsed = time.time() - t0

    # 恢复原始权重
    for k in original:
        FUSION_WEIGHTS[k] = original[k]

    return result, elapsed


def main():
    # === 6D 权重（关闭TEC，重新归一化到1.0）===
    weights_6d = {
        "stress": 0.29,
        "geomagnetic": 0.17,
        "fluid": 0.16,
        "thermal": 0.13,
        "infrasound": 0.14,
        "gps_strain": 0.11,
        "ionospheric_tec": 0.0,
    }

    # === 7D 权重（当前生产配置）===
    weights_7d = {
        "stress": 0.27,
        "geomagnetic": 0.16,
        "fluid": 0.15,
        "thermal": 0.12,
        "infrasound": 0.13,
        "gps_strain": 0.10,
        "ionospheric_tec": 0.07,
    }

    # 运行6D回测
    result_6d, t6 = run_backtest_with_weights(weights_6d, "6维（无TEC）")

    # 运行7D回测
    result_7d, t7 = run_backtest_with_weights(weights_7d, "7维（含TEC）")

    # === 汇总对比 ===
    print("\n" + "="*70)
    print("  6D vs 7D 回测对比结果")
    print("="*70)

    def extract_metrics(r):
        """从回测结果中提取关键指标"""
        summary = r.get('summary', {})
        return {
            '总预测': summary.get('total_predictions', 0),
            '实际地震': summary.get('total_real_events', 0),
            'SMT-A命中': summary.get('tier_a', {}).get('hits', 0),
            'SMT-A精确率%': summary.get('tier_a', {}).get('precision', 0),
            'SMT-B命中': summary.get('tier_b', {}).get('hits', 0),
            'SMT-B精确率%': summary.get('tier_b', {}).get('precision', 0),
            'SMT-B召回率%': summary.get('tier_b', {}).get('recall', 0),
            'SMT-C命中': summary.get('tier_c', {}).get('hits', 0),
            'SMT-C精确率%': summary.get('tier_c', {}).get('precision', 0),
            '空间命中': summary.get('spatial_hits', 0),
            '空间命中率%': summary.get('spatial_hr', 0),
            '漏报': summary.get('total_missed', 0),
            '误报率%': summary.get('false_alarm_rate', 0),
            '加权得分': summary.get('weighted_score', 0),
        }

    m6 = extract_metrics(result_6d)
    m7 = extract_metrics(result_7d)

    # 打印表格
    header = f"{'指标':<16} {'6D(无TEC)':>12} {'7D(含TEC)':>12} {'变化':>12}"
    print(header)
    print("-" * len(header))

    for key in m6:
        v6, v7 = m6[key], m7[key]
        if isinstance(v6, (int, float)):
            diff = v7 - v6
            sign = "+" if diff > 0 else ""
            if isinstance(v6, float):
                print(f"{key:<16} {v6:>12.4f} {v7:>12.4f} {sign}{diff:>11.4f}")
            else:
                print(f"{key:<16} {v6:>12d} {v7:>12d} {sign}{diff:>11d}")

    # 核心提升计算
    smt_b_6 = m6.get('SMT-B', 0)
    smt_b_7 = m7.get('SMT-B', 0)
    if smt_b_6 > 0:
        pct = (smt_b_7 - smt_b_6) / smt_b_6 * 100
        print(f"\n>>> SMT-B 核心提升: {smt_b_6:.4f} → {smt_b_7:.4f} ({'+' if pct>=0 else ''}{pct:.2f}%)")
    else:
        print(f"\n>>> SMT-B: 6D={smt_b_6:.4f}, 7D={smt_b_7:.4f}")

    # 耗时
    print(f"\n回测耗时: 6D={t6:.1f}s, 7D={t7:.1f}s")

    # 保存JSON
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "backtest_6d_vs_7d.json")
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump({
            "6d": result_6d,
            "7d": result_7d,
            "metrics_6d": m6,
            "metrics_7d": m7,
        }, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n详细结果已保存到: {out_path}")


if __name__ == "__main__":
    main()
