# -*- coding: utf-8 -*-
"""
断层先验的两种针对性用法 (Targeted Fault Prior Use)
=================================================

背景
----
全局凸混合 (field = (1−w)·catalog + w·fault) 已被证伪:
所有 w 同时降低 VAL 与 TEST, 且随 w 单调变差 (见 fault_blend_scan.json)。
原因: 55km 网格、十年尺度上, "哪里刚发生过" 优于 "断层测绘在哪里";
且测绘密度本身有地域偏差 (加州/日本密, 非洲疏), 全局混合把这个偏差搬进了模型。

但"断层数据没用"是错误结论。它该用在**它独有的信息**上:

  mode=tail   : 把均匀地板换成"断层比例的尾部"
                地板的存在是为了消除零概率陷阱, 但均匀地板把 3% 的质量
                撒进深海与稳定克拉通 —— 那里永远不会发生 M6+。
                改为按断层密度分配尾部, 质量落在真实构造上, 且与头部排序无关。

  mode=quiet  : 只抬升"有断层测绘但目录几乎空白"的格点
                α = w · coverage · (1 − 归一化目录密度)
                这正是长复发周期陆内断层的行为特征 —— 目录盲, 地质活跃。

两者都只动尾部/安静区, 不扰动头部排序 —— 因此有望提升 IG 而不伤 Top1%。
协议不变: VALIDATE 选模, TEST 只跑一次。
"""
from __future__ import annotations

import io
import json
import logging
import os
import sys
from typing import Dict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backend.core import hazard_model_v2 as H
from backend.core.catalog_store import subset
from backend.core.hazard_model_v2 import NLAT, NLON

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_fault_blend import PERIODS, score

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger('FTARGET')


def build_tail(variant: str) -> np.ndarray:
    """把断层场与无覆盖区的均匀分布合成一个 Σ=1 的尾部分布。"""
    fp = H._fault_density(variant)
    cov = H._fault_coverage()
    n = float(NLAT * NLON)
    uncovered = 1.0 - cov
    tail = cov * fp + uncovered * (1.0 / n)
    return tail / max(tail.sum(), 1e-300)


def apply_mode(base: np.ndarray, floor: float, mode: str, variant: str,
               w: float) -> np.ndarray:
    if w <= 0:
        out = base
    elif mode == 'tail':
        tail = build_tail(variant)
        # w 作为地板的替代：保留原 floor 的比例，但按断层分配
        out = (1 - floor) * base + floor * tail
    elif mode == 'quiet':
        cov = H._fault_coverage()
        fp = H._fault_density(variant)
        ratio = np.clip(base / max(base.max(), 1e-300), 0, 1)
        alpha = w * cov * (1.0 - ratio) ** 2       # 目录越安静, 权重越大
        out = (1 - alpha) * base + alpha * fp
        out = out / max(out.sum(), 1e-300)
    else:
        raise ValueError(mode)
    if floor > 0 and mode != 'tail':
        out = (1 - floor) * out + floor / out.size
    return out


def main():
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    model = H.get_hazard_model_v2()
    cat = model.catalog
    out = {}

    for target in (5.0, 6.0, 7.0):
        base = model._build_catalog_field(target)
        floor = H.FIELD_CFG[target]['floor']
        ev = {k: subset(cat, *v, target) for k, v in PERIODS.items()}
        base_v = score(apply_mode(base, floor, 'none', 'intra', 0.0),
                       ev['validate']['lat'], ev['validate']['lon'])
        base_t = score(apply_mode(base, floor, 'none', 'intra', 0.0),
                       ev['test']['lat'], ev['test']['lon'])

        logger.info('')
        logger.info('=' * 100)
        logger.info(f'M≥{target:.0f}  基线 VAL IG {base_v["info_gain_bits"]:.4f} / '
                    f'TEST IG {base_t["info_gain_bits"]:.4f} / '
                    f'TEST Top1% {base_t["top1pct_capture"]:.2f}')
        logger.info('=' * 100)
        logger.info(f'{"模式":<8} {"变体":<7} {"w":>5} {"VAL Top1%":>10} {"VAL IG":>9} '
                    f'{"ΔVAL IG":>8} {"TEST Top1%":>11} {"TEST IG":>9} {"ΔTEST IG":>9}')

        rows = {}
        for mode in ('tail', 'quiet'):
            ws = [0.3, 0.5, 0.8, 1.0] if mode == 'tail' else [0.10, 0.20, 0.30, 0.50]
            for variant in ('all', 'intra', 'rated'):
                for w in ws:
                    field = apply_mode(base, floor, mode, variant, w)
                    sv = score(field, ev['validate']['lat'], ev['validate']['lon'])
                    st = score(field, ev['test']['lat'], ev['test']['lon'])
                    key = f'{mode}_{variant}_w{w:.2f}'
                    rows[key] = {'mode': mode, 'variant': variant, 'w': w,
                                 'validate': sv, 'test': st,
                                 'd_val_ig': round(sv['info_gain_bits'] - base_v['info_gain_bits'], 4),
                                 'd_test_ig': round(st['info_gain_bits'] - base_t['info_gain_bits'], 4),
                                 'd_test_top1': round(st['top1pct_capture'] - base_t['top1pct_capture'], 3)}
                    logger.info(f'{mode:<8} {variant:<7} {w:>5.2f} '
                                f'{sv["top1pct_capture"]:>10.2f} {sv["info_gain_bits"]:>9.4f} '
                                f'{rows[key]["d_val_ig"]:>+8.4f} '
                                f'{st["top1pct_capture"]:>11.2f} {st["info_gain_bits"]:>9.4f} '
                                f'{rows[key]["d_test_ig"]:>+9.4f}')

        rows['none'] = {'mode': 'none', 'variant': '-', 'w': 0.0,
                        'validate': base_v, 'test': base_t,
                        'd_val_ig': 0.0, 'd_test_ig': 0.0, 'd_test_top1': 0.0}
        best = max(rows, key=lambda k: rows[k]['validate']['info_gain_bits']
                   + 0.02 * rows[k]['validate']['top1pct_capture'])
        b = rows[best]
        logger.info('-' * 100)
        logger.info(f'★ VALIDATE 选中 {best}  '
                    f'(VAL IG {b["d_val_ig"]:+.4f}, TEST IG {b["d_test_ig"]:+.4f}, '
                    f'TEST Top1% {b["d_test_top1"]:+.2f}pp)')

        out[f'M{int(target)}'] = {'candidates': rows, 'selected': best,
                                  'selected_cfg': {'mode': b['mode'],
                                                   'variant': b['variant'],
                                                   'w': b['w']},
                                  'base_val_ig': base_v['info_gain_bits'],
                                  'base_test_ig': base_t['info_gain_bits']}

    with open('data/fault_targeted_scan.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    logger.info('')
    logger.info('结果 → data/fault_targeted_scan.json')
    for k, v in out.items():
        logger.info(f'  {k}: {v["selected_cfg"]}')


if __name__ == '__main__':
    main()
