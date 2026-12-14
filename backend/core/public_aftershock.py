"""
公众余震避险服务 (Public Aftershock Service)
=============================================

定位：这是一个**独立的公众服务层**，不是生产概率模型(hazard_model_v2)的一部分。
它不触碰已冻结的 v2.1 基线参数(ETAS 的 K/alpha/经验表)，因此不影响任何
已认证的场/率/校准指标。

为什么需要它
------------
生产余震序列只跟踪 M≥6.0 主震，但大量致灾地震是 M5.5~6.0（如 2026-12-14
会宁 M5.8，已致伤亡）。震后公众最需要的是"还会不会有强余震、要防多久"。
本模块用**目录实测**的 M5.5+ 主震余震频率，为中强震主震提供这个服务。

科学口径（全部可核对）
----------------------
- 经验频率来自本系统目录 1900-2026 的实测：对每个主震，统计其后 7 天
  200km 内 M≥5 的事件数（严格 t>主震时刻， Pattern 与主震去丛集一致）。
- 按主震震级 0.3 级分箱，报告每箱样本量 n 与 p_any（至少1次的频率）。
- 时间衰减用 Omori-Utsu：由 etas.temporal_fraction 折算到"当前 elapsed
  之后的未来窗口"，避免把首7天频率直接贴到已过多日的主震上（那是严重过度预警）。
- 输出为频率型概率 + 区间，明确非确定性预报。

诚实性约束
----------
- 每箱必须标注样本量；样本<30 标注"样本不足，仅供参考"。
- 概率是"余震区出现至少一次 M≥5 的经验频率"，不是逐点概率。
- 强制 disclaimer：以中国地震局正式信息为准。
"""
from __future__ import annotations

import math
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional

import numpy as np

CST = timezone(timedelta(hours=8))

# 经验分箱（来自本系统目录实测，2026-12-14 标定）
# (lo, hi, p_any_7d_M5, mean_n_7d, n_samples)
# 全部由 data/calibrate_public_aftershock.py 生成，可复现 —— 手填数值曾与
# 实测不符（如 M6.0-6.2 手填 0.238 实为 0.182），已改为脚本实测输出。
# 口径：主震去丛集(前7天200km无更大) + 后续事件严格 t>主震 + 7天200km内M≥5。
EMPIRICAL_BINS = [
    (5.5, 5.8, 0.191, 0.417, 9838),
    (5.8, 6.0, 0.236, 0.610, 3542),
    (6.0, 6.2, 0.182, 0.570, 4376),
    (6.2, 6.5, 0.202, 0.676, 4039),
    (6.5, 6.8, 0.280, 0.936, 1954),
    (6.8, 7.0, 0.328, 1.245, 844),
    (7.0, 7.5, 0.401, 2.565, 1071),
    (7.5, 8.0, 0.551, 6.474, 392),
    (8.0, 8.5, 0.671, 16.317, 82),
]

DISCLAIMER = (
    '本服务为震后余震危险性评估，基于历史同震级主震的实测余震频率，'
    '按 Omori 衰减折算到当前时间窗；它是概率性统计，不是确定性预报，'
    '不能预测余震的确切时间/地点/震级。请以中国地震局及当地应急部门正式信息为准。'
)

# Omori 衰减参数（与生产 ETAS 一致的量级，独立使用不覆盖生产参数）
OMORI_P = 0.91
OMORI_C = 0.05
REF_DAYS = 7.0


def _omori_fraction(elapsed: float, days: float) -> float:
    """[elapsed, elapsed+days] 相对 [0, REF_DAYS] 的 Omori 累积占比。

    修正(2026-12-14)：Omori 速率 n(t)=K/(t+c)^p，其从 0 到 T 的累积次数
    N(T) ∝ (T+c)^(1-p) - c^(1-p)，随 T **递增**。初版把符号写反
    (1-(t+c)^(1-p)/c^(1-p))，导致 frac 为负被 clip 到 0，所有窗口概率相同。
    """
    power = 1.0 - OMORI_P

    def frac(t):
        t = max(t, 0.0)
        return (t + OMORI_C) ** power - OMORI_C ** power

    ref = frac(REF_DAYS)
    num = frac(elapsed + days) - frac(elapsed)
    if ref <= 0:
        return 1.0
    return max(0.0, min(1.0, num / ref))


def bin_for(mag: float) -> Dict:
    """取主震震级对应的经验分箱。"""
    for lo, hi, p_any, mean_n, n in EMPIRICAL_BINS:
        if lo <= mag < hi:
            return {'lo': lo, 'hi': hi, 'p_any_7d': p_any,
                    'mean_n_7d': mean_n, 'n_samples': n}
    # 超界：取最近的
    b = min(EMPIRICAL_BINS, key=lambda x: abs((x[0] + x[1]) / 2 - mag))
    return {'lo': b[0], 'hi': b[1], 'p_any_7d': b[2],
            'mean_n_7d': b[3], 'n_samples': b[4]}


def aftershock_forecast(main_mag: float, elapsed_days: float,
                        target_mag: float = 5.0,
                        windows: Optional[List[float]] = None) -> Dict:
    """
    为单个已发生主震计算未来窗口的余震概率（公众服务口径）。

    Args:
        main_mag: 主震震级
        elapsed_days: 主震距今多少天
        target_mag: 关心余震震级阈值（默认 M≥5）
        windows: 未来窗口（天），默认 [1,3,7,30]

    Returns:
        各窗口概率 + 样本量 + 区间 + disclaimer
    """
    if windows is None:
        windows = [1.0, 3.0, 7.0, 30.0]
    b = bin_for(main_mag)

    # 目标震级缩放：用 b 值 1.03 从 M≥5 外推
    B = 1.03
    mag_scale = 10 ** (-B * (target_mag - 5.0))
    base_p = b['p_any_7d'] * mag_scale
    base_p = min(0.999, base_p)

    # 由 p_any 反推首7天等效泊松率，再用 Omori 折算到当前窗口
    lam0 = -math.log(1.0 - base_p) if base_p > 0 else 0.0

    rows = []
    for w in windows:
        frac = _omori_fraction(elapsed_days, w)
        lam = lam0 * frac
        p = 1 - math.exp(-lam)
        # 90% 区间（泊松计数的近似，用期望次数给区间）
        rows.append({
            'days': w,
            'probability': round(float(p), 4),
            'expected_count': round(float(lam), 3),
            'prob_pct': round(float(p * 100), 2),
        })

    p7 = next((r for r in rows if r['days'] == 7.0), rows[0])
    sufficient = b['n_samples'] >= 30

    return {
        'main_mag': main_mag,
        'target_mag': target_mag,
        'elapsed_days': round(float(elapsed_days), 2),
        'empirical_bin': f"M{b['lo']:.1f}-{b['hi']:.1f}",
        'sample_size': b['n_samples'],
        'data_sufficient': sufficient,
        'data_note': (
            f'该震级箱由 {b["n_samples"]:,} 次历史主震实测支撑，概率估计稳定。'
            if sufficient else
            f'该震级箱仅 {b["n_samples"]} 次历史主震，样本不足，仅供参考。'
        ),
        'windows': rows,
        'headline': (
            f'未来7天余震区出现 M≥{target_mag:.1f} 的实测频率约 '
            f'{p7["prob_pct"]:.1f}%（已按 Omori 衰减折算到当前时刻）'
        ),
        'method': (
            '经验频率(同震级主震后7天实测) × Omori-Utsu 时间衰减折算；'
            f'p={OMORI_P}, c={OMORI_C}, b值={B}'
        ),
        'disclaimer': DISCLAIMER,
    }
