# -*- coding: utf-8 -*-
"""
版本冻结清单 (Freeze Manifest)
==============================

把一个"版本"变成可核对的实体: 参数 + 文件指纹 + 评估成绩 + 认证结论。
日后若有人问"交付的是哪一版", 用 sha256 比对即可, 不靠记忆。

产出 data/MODEL_VERSION.json
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

ROOT = os.path.dirname(os.path.abspath(__file__))

FILES = [
    'backend/core/catalog_store.py',
    'backend/core/hazard_model_v2.py',
    'backend/core/etas.py',
    'backend/core/geo_regions.py',
    'backend/core/fault_prior.py',
    'backend/core/first_principles_engine.py',
    'backend/api/citizen_routes.py',
    'backend/api/fp_routes.py',
    'eval_production.py',
    'eval_calibration.py',
    'eval_stratified.py',
    'eval_threshold_scan.py',
    'rolling_backtest.py',
    'eval_fault_blend.py',
    'eval_fault_targeted.py',
    'audit_full.py',
    'freeze_certification.py',
    'generate_fp_forecast.py',
    'frontend/src/views/CitizenView.vue',
    'frontend/src/views/FirstPrinciplesView.vue',
]

DATA = [
    'data/production_accuracy.json',
    'data/calibration_eval.json',
    'data/stratified_calibration.json',
    'data/rolling_backtest.json',
    'data/threshold_scan.json',
    'data/etas_calibration.json',
    'data/freeze_certification.json',
    'data/fault_blend_scan.json',
    'data/fault_targeted_scan.json',
]
# 说明：断层先验 data/gem/fault_prior_05deg.npz 由使用者本地运行
# tools/fetch_gem_faults.py 生成（GEM 数据为 CC-BY-SA，不随本仓库分发），
# 故此文件不进入评估哈希清单——否则任何人重新生成后哈希不同，
# 会被误判成"基线被改动"。断层规模的溯源由 MODEL_VERSION 的 data_sources 记录。


def sha256(p: str) -> str:
    """按 LF 归一化后取哈希。

    仓库用 .gitattributes 统一为 eol=lf，但 Windows 检出或编辑可能留下 CRLF，
    使同一份内容在不同机器上算出不同哈希，指纹随之无法复算。
    这里先把 CRLF 折成 LF 再计算，让哈希只取决于内容本身。
    """
    with open(p, 'rb') as f:
        data = f.read().replace(b'\r\n', b'\n')
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    from backend.core.hazard_model_v2 import (
        AFTERSHOCK_DAYS, AFTERSHOCK_MIN_MAIN_MAG, FIELD_CFG,
        OBSERVED_GLOBAL_RATES, WEIGHT_HOLDOUT_YEARS, get_hazard_model_v2,
    )
    model = get_hazard_model_v2()
    p = model.etas_params
    _ = model.spatial_field(6.0)     # 触发断层先验加载, 以便记录条数
    from backend.core import hazard_model_v2 as _H
    fault_counts = ((_H._FAULT_CACHE or {}).get('counts')) or {}

    floats = {f: sha256(os.path.join(ROOT, f)) for f in FILES
              if os.path.exists(os.path.join(ROOT, f))}
    # 参数 + 评估文件一起构成版本指纹
    fp_src = json.dumps({
        'files': floats,
        'field_cfg': {str(k): v for k, v in FIELD_CFG.items()},
        'rates': {str(k): v for k, v in OBSERVED_GLOBAL_RATES.items()},
        'etas': {k: (round(v, 6) if isinstance(v, float) else v)
                 for k, v in p.items() if isinstance(v, (int, float, str))},
    }, sort_keys=True, ensure_ascii=False)
    fingerprint = hashlib.sha256(fp_src.encode()).hexdigest()[:16]

    def load(f):
        q = os.path.join(ROOT, f)
        return json.load(open(q, encoding='utf-8')) if os.path.exists(q) else None

    prod = load('data/production_accuracy.json')
    cal = load('data/calibration_eval.json')
    strat = load('data/stratified_calibration.json')
    roll = load('data/rolling_backtest.json')
    cert = load('data/freeze_certification.json')

    thresholds = {}
    for mk in ('M5', 'M6', 'M7'):
        cfg = FIELD_CFG[float(mk[1:])]
        v = (prod or {}).get('thresholds', {}).get(mk, {})
        ev = v.get('test', {})
        va = v.get('validate', {})
        thresholds[mk] = {
            'field_cfg': cfg,
            'validate': {'top1pct': va.get('top1pct_capture'),
                         'info_gain': va.get('info_gain_bits')},
            'test': {'n_events': ev.get('n_events'),
                     'top1pct': ev.get('top1pct_capture'),
                     'top5pct': ev.get('top5pct_capture'),
                     'info_gain': ev.get('info_gain_bits'),
                     'molchan_alpha': ev.get('molchan_alpha'),
                     'top1pct_ci95': (v.get('test_bootstrap') or {}).get('top1pct_ci95')},
            'legacy_baseline': {'top1pct': (ev.get('legacy') or {}).get('top1pct_capture'),
                                'info_gain': (ev.get('legacy') or {}).get('info_gain_bits')},
            'calibration_k': (cal or {}).get('factors', {}).get(f'{float(mk[1:]):.1f}'),
            'calibration_test_obs_over_pred': ((cal or {}).get('thresholds', {})
                                               .get(mk, {}).get('test_after', {})
                                               .get('obs_over_pred')),
            'head_calibration': (strat or {}).get(mk, {}).get('head_calibration'),
        }

    manifest = {
        'version': f'v2.1.1-frozen-20261214',
        'fingerprint': fingerprint,
        'frozen_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'status': 'FROZEN' if (cert or {}).get('verdict') == 'PASS' else 'NOT_CERTIFIED',
        'certification': {
            'n_checks': (cert or {}).get('n_checks'),
            'n_failed': (cert or {}).get('n_failed'),
            'verdict': (cert or {}).get('verdict'),
        },
        'catalog': {
            'n_events': int(len(model.catalog['mag'])),
            'span': '1900–至今',
            'min_mag': 4.5,
            'cleaning': ['多台网去重', '核试验剔除', '尾部增量补齐 (≤2h 陈旧度)'],
        },
        'data_sources': {
            'catalog': {'name': 'USGS ComCat', 'n_events': int(len(model.catalog['mag'])),
                        'span': '1900–至今'},
            'faults': {
                'name': 'GEM Global Active Faults Database (GAF-DB)',
                'source': 'github.com/GEMScienceTools/gem-global-active-faults',
                'n_faults': (fault_counts or {}).get('all'),
                'n_intra': (fault_counts or {}).get('intra'),
                'n_rated': (fault_counts or {}).get('rated'),
                'role': 'floor-tail allocation only (global convex blend was tested and REJECTED)',
            },
        },
        'parameters': {
            'observed_global_rates_per_year': OBSERVED_GLOBAL_RATES,
            'weight_holdout_years': WEIGHT_HOLDOUT_YEARS,
            'aftershock_days': AFTERSHOCK_DAYS,
            'aftershock_min_main_mag': AFTERSHOCK_MIN_MAIN_MAG,
            'etas': {k: (round(v, 6) if isinstance(v, float) else v)
                     for k, v in p.items() if isinstance(v, (int, float, str))},
        },
        'thresholds': thresholds,
        'rolling_backtest': (roll or {}).get('aggregate'),
        'file_sha256': floats,
        'evaluation_files_sha256': {f: sha256(os.path.join(ROOT, f))
                                    for f in DATA if os.path.exists(os.path.join(ROOT, f))},
        'verification_protocol': {
            'grid_build': '≤2013',
            'weight_fit': '2013–2017',
            'model_select': 'VALIDATE 2017–2022',
            'final_test': 'TEST 2022–2026（只跑一次，不参与任何选择）',
        },
    }

    out = os.path.join(ROOT, 'data', 'MODEL_VERSION.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)

    print(f'版本      : {manifest["version"]}')
    print(f'指纹      : {fingerprint}')
    print(f'状态      : {manifest["status"]}')
    print(f'认证      : {cert.get("n_checks")} 项 / 失败 {cert.get("n_failed")}')
    print(f'目录      : {manifest["catalog"]["n_events"]} 事件')
    print()
    print(f"{'阈值':<6} {'TEST Top1%':>11} {'IG':>7} {'校准k':>7} {'头部top100':>10} {'遗留IG':>8}")
    for mk, v in thresholds.items():
        t = v['test']
        hc = v['head_calibration'] or {}
        print(f"{mk:<6} {t['top1pct']:>11} {t['info_gain']:>7} "
              f"{v['calibration_k']:>7} {str(hc.get('top100')):>10} {v['legacy_baseline']['info_gain']:>8}")
    print()
    print(f'清单 → data/MODEL_VERSION.json')


if __name__ == '__main__':
    main()
