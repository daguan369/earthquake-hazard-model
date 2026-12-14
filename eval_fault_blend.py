# -*- coding: utf-8 -*-
"""
断层先验混合权重选模 (Fault Prior Blend Selection)
==================================================

严格协议
--------
  网格构建 ≤2013 → 核权重 2013–2017 → **选模 2017–2022** → 检验 2022–2026 只跑一次

候选
----
  variant ∈ {all, intra, rated}   —— 三类断层子集
  w       ∈ {0.10, 0.20, 0.30, 0.40}
  w=0 为基线（纯目录模型，本轮改造前行为）

为什么分三个变体
----------------
  all   : 全部 16,195 条（含俯冲/洋中脊，这些目录本来记得很好）
  intra : 排除 Subduction_Thrust / Spreading_Ridge 的 12,820 条
          —— 针对真正的盲区：长复发周期的陆内断层
  rated : 仅 11,229 条**有明确滑动速率**的（对照组，检验"补默认速率"是否有害）

判据
----
与既有选模一致: score = IG + 0.02 × Top1%
同时报告 TEST，但**TEST 不参与任何选择**。
"""
from __future__ import annotations

import io
import json
import logging
import os
import sys
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.core import hazard_model_v2 as H
from backend.core.catalog_store import subset, to_utc_year
from backend.core.hazard_model_v2 import NLAT, NLON, GRID_RES, LATS, LONS

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger('FBLEND')

PERIODS = {'validate': (2017.0, 2022.0), 'test': (2022.0, 2026.81)}
CAND_W = [0.10, 0.20, 0.30, 0.40]
VARIANTS = ['all', 'intra', 'rated']


def cell_idx(lat, lon):
    i = np.round((np.asarray(lat) + 89.75) / GRID_RES).astype(np.int32)
    j = np.round((np.asarray(lon) + 179.75) / GRID_RES).astype(np.int32)
    return np.clip(i, 0, NLAT - 1), np.clip(j, 0, NLON - 1)


def score(field: np.ndarray, lat, lon) -> Dict:
    """Top1%/Top5%/Top10% 捕获率 + 信息增益 + Molchan α。"""
    i, j = cell_idx(lat, lon)
    p = field[i, j]
    n = field.size
    flat = np.sort(field.ravel())[::-1]
    out = {'n_events': int(len(p))}
    for frac in (0.01, 0.05, 0.10):
        k = max(1, int(round(n * frac)))
        thr = flat[k - 1]
        out[f'top{int(frac * 100)}pct_capture'] = round(float((p >= thr).mean() * 100), 3)
    # 信息增益 (bit/事件), 相对均匀分布
    p = np.maximum(p, 1e-300)
    out['info_gain_bits'] = round(float(np.mean(np.log2(p * n))), 4)
    # Molchan α: 阈值扫描
    order = np.argsort(p)[::-1]
    ranks = np.empty(len(p), dtype=np.int64)
    ranks[order] = np.arange(len(p))
    a = np.sort(1.0 - ranks / max(len(p) - 1, 1))
    alarm = np.concatenate([[0.0], a, [1.0]])
    miss = np.concatenate([[1.0], 1.0 - np.arange(1, len(p) + 1) / len(p), [0.0]])
    auc = float(np.trapezoid(miss, alarm))
    out['molchan_alpha'] = round((0.5 - auc) / 0.5, 4)
    return out


def main():
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    model = H.get_hazard_model_v2()
    cat = model.catalog
    logger.info(f'目录 {len(cat["mag"])} 事件')
    logger.info(f'断层场: '
                + ', '.join(f'{k}={v}' for k, v in
                            ((model and H._FAULT_CACHE or {}).get('counts') or {}).items())
                if H._FAULT_CACHE else '断层场首次加载中')

    out = {}
    for target in (5.0, 6.0, 7.0):
        base = model._build_catalog_field(target)
        floor = H.FIELD_CFG[target]['floor']
        ev = {k: subset(cat, *v, target) for k, v in PERIODS.items()}

        logger.info('')
        logger.info('=' * 104)
        logger.info(f'M≥{target:.0f}   基线(VAL IG) = '
                    f'{score((1-floor)*base + floor/base.size, ev["validate"]["lat"], ev["validate"]["lon"])["info_gain_bits"]:.4f}')
        logger.info('=' * 104)
        logger.info(f'{"变体":<8} {"w":>5} {"VAL Top1%":>10} {"VAL IG":>9} '
                    f'{"TEST Top1%":>11} {"TEST IG":>9} {"TEST α":>8}')

        rows = {}
        cands = [('none', 0.0)] + [(v, w) for v in VARIANTS for w in CAND_W]
        for variant, w in cands:
            if w > 0:
                fp = H._fault_density(variant)
                cov = H._fault_coverage()
                if fp is None or cov is None:
                    continue
                alpha = w * cov
                field = (1 - alpha) * base + alpha * fp
                field = field / max(field.sum(), 1e-300)
            else:
                field = base
            if floor > 0:
                field = (1 - floor) * field + floor / field.size

            sv = score(field, ev['validate']['lat'], ev['validate']['lon'])
            st = score(field, ev['test']['lat'], ev['test']['lon'])
            key = f'{variant}_w{w:.2f}'
            rows[key] = {'variant': variant, 'w': w,
                         'validate': sv, 'test': st}
            logger.info(f'{variant:<8} {w:>5.2f} {sv["top1pct_capture"]:>10.2f} '
                        f'{sv["info_gain_bits"]:>9.4f} {st["top1pct_capture"]:>11.2f} '
                        f'{st["info_gain_bits"]:>9.4f} {st["molchan_alpha"]:>8.3f}')

        best = max(rows, key=lambda k: rows[k]['validate']['info_gain_bits']
                   + 0.02 * rows[k]['validate']['top1pct_capture'])
        b = rows[best]
        base_v = rows['none_w0.00']
        logger.info('-' * 104)
        logger.info(f'★ VALIDATE 选中 {best}')
        logger.info(f'   VAL IG  {base_v["validate"]["info_gain_bits"]:.4f} → '
                    f'{b["validate"]["info_gain_bits"]:.4f}  '
                    f'(Δ{b["validate"]["info_gain_bits"] - base_v["validate"]["info_gain_bits"]:+.4f})')
        logger.info(f'   TEST IG {base_v["test"]["info_gain_bits"]:.4f} → '
                    f'{b["test"]["info_gain_bits"]:.4f}  '
                    f'(Δ{b["test"]["info_gain_bits"] - base_v["test"]["info_gain_bits"]:+.4f})')
        logger.info(f'   TEST Top1% {base_v["test"]["top1pct_capture"]:.2f} → '
                    f'{b["test"]["top1pct_capture"]:.2f}')

        out[f'M{int(target)}'] = {'candidates': rows, 'selected': best,
                                  'selected_cfg': {'variant': b['variant'], 'w': b['w']},
                                  'gain_test_ig': round(
                                      b['test']['info_gain_bits']
                                      - base_v['test']['info_gain_bits'], 4)}

    with open('data/fault_blend_scan.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    logger.info('')
    logger.info('结果 → data/fault_blend_scan.json')
    logger.info('采纳配置:')
    for k, v in out.items():
        logger.info(f'  {k}: {v["selected_cfg"]}  (TEST IG {v["gain_test_ig"]:+.4f})')


if __name__ == '__main__':
    main()
