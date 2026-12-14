import json
import hashlib
import os
import sys

sys.path.insert(0, '.')
from backend.core.hazard_model_v2 import (  # noqa: E402
    FIELD_CFG, OBSERVED_GLOBAL_RATES, get_hazard_model_v2,
)

model = get_hazard_model_v2()
p = model.etas_params
_ = model.spatial_field(6.0)

FILES = [
    'backend/core/catalog_store.py', 'backend/core/hazard_model_v2.py',
    'backend/core/etas.py', 'backend/core/geo_regions.py',
    'backend/core/fault_prior.py', 'backend/core/first_principles_engine.py',
    'backend/api/citizen_routes.py', 'backend/api/fp_routes.py',
    'eval_production.py', 'eval_calibration.py', 'eval_stratified.py',
    'eval_threshold_scan.py', 'rolling_backtest.py', 'eval_fault_blend.py',
    'eval_fault_targeted.py', 'audit_full.py', 'freeze_certification.py',
    'generate_fp_forecast.py', 'frontend/src/views/CitizenView.vue',
    'frontend/src/views/FirstPrinciplesView.vue',
]


def sha(path):
    # 与 freeze_manifest.sha256 保持一致：先归一化 CRLF，再取哈希。
    with open(path, 'rb') as f:
        data = f.read().replace(b'\r\n', b'\n')
    return hashlib.sha256(data).hexdigest()


floats = {f: sha(f) for f in FILES if os.path.exists(f)}
fp_src = json.dumps({
    'files': floats,
    'field_cfg': {str(k): v for k, v in FIELD_CFG.items()},
    'rates': {str(k): v for k, v in OBSERVED_GLOBAL_RATES.items()},
    'etas': {k: (round(v, 6) if isinstance(v, float) else v)
             for k, v in p.items() if isinstance(v, (int, float, str))},
}, sort_keys=True, ensure_ascii=False)

print('重算指纹:', hashlib.sha256(fp_src.encode()).hexdigest()[:16])
print('清单指纹:', json.load(open('data/MODEL_VERSION.json', encoding='utf-8'))['fingerprint'])
