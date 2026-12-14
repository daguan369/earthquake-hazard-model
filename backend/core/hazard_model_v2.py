"""
生产模型 v2 — MSK 空间场 + ETAS 余震 + 观测锚定绝对率
=====================================================

三个组件, 各自有独立的验证证据
------------------------------
1. **空间分布 (MSK)**
   多尺度高斯核的凸组合, 权重由最大似然在**留出时段**拟合 (目标函数对权重是凹的,
   有唯一全局最优)。检验集证据 (2022-2026, 只跑一次):
     M≥5  Top1% 56.9% → 59.4%,  信息增益 3.514 → 4.605 bit (+31%)
     M≥6  Top1% 57.3% → 61.5%,  信息增益 3.295 → 4.575 bit (+39%)
     M≥7  Top1% 52.2% → 52.2%,  信息增益 3.632 → 4.141 bit (+14%)

2. **短期余震 (ETAS)**
   绝对发生率叠加 λ = λ_bg + λ_af, Omori-Utsu 时间衰减 + Ogata 空间核。
   参数由 2000-2019 目录标定, 2019-2026 样本外校验:
     1天 观测/预测 = 1.19 | 3天 1.16 | 7天 1.07(拟合基准) | 30天 0.97

3. **绝对率 (观测锚定)**
   GR 关系的总量改用观测锚点 N(M≥5/6/7) = 1500/150/15 次/年。
   旧实现由 Kostrov 矩积分反推, M≥7 得 13.3, 系统性低估 11%。
   总量是地震学里**观测最可靠**的量, 不该由模型假设去覆盖它;
   Kostrov/MORVEL 保留用于**空间分配** (它有物理意义), 不用于定总量。

三者组合:  λ_total(x, m, Δt) = λ_bg(x, m)·Δt + λ_af(x, m, Δt)
          P(x, m, Δt) = 1 − exp(−λ_total)
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter

from . import etas
from .catalog_store import build_catalog, subset, to_utc_year

logger = logging.getLogger(__name__)


def utc_now() -> datetime:
    """
    带时区的当前时间。

    ⚠ 绝不能用 `datetime.utcnow().timestamp()` —— `utcnow()` 返回的是
    **naive** datetime, 而 `.timestamp()` 会按**本地时区**解释它。
    在东八区的机器上, 这一行会让"现在"早 8 小时: 余震的已过天数偏小 0.33 天,
    60 天主震窗口错位, 所有余震概率偏高。它不报错、不掉测试, 只让数字错。
    """
    return datetime.now(timezone.utc)

NLAT, NLON = 360, 720
GRID_RES = 0.5
LATS = np.linspace(-89.75, 89.75, NLAT)
LONS = np.linspace(-179.75, 179.75, NLON)

# 多尺度核阶梯 (度) — 与 eval_accuracy_v2.SIGMA_LADDER 一致
SIGMA_LADDER = (0.2, 0.3, 0.45, 0.7, 1.0, 1.5, 2.2, 3.0)

# 观测锚点: 全球 M≥m 年发生次数
# ⚠ 2026-10-23 修正: 原用 1500/150/15 这组教科书圆整数, 但它们是 2000 年代初
#   全球台网探测能力下的水平。本系统自己的目录 (ANSS/ComCat, 2000–2025) 实测:
#       M≥5  1789.2 次/年   (原 1500 → 低估 19.3%)
#       M≥6   149.0 次/年   (原 150 → 高估 0.7%)
#       M≥7    15.1 次/年   (原  15 → 高估 0.7%)
#   空间分布就取自这份目录, 总量却用另一组外部数字, 属于口径不自洽。
#   M≥5 的 19% 系统性低估会直接压低每一个对外发布的概率。
OBSERVED_GLOBAL_RATES = {5.0: 1789.2, 6.0: 149.0, 7.0: 15.1}

# 全球 b 值 — 用 M≥5.5 目录实测 (2000–2025, Aki-Utsu + 0.05 分箱修正) 得 1.03。
# 为什么取 M≥5.5: b 值随完整性阈值变化, M≥4.5 处因近年探测能力提升而虚高
# (1.06 → 1.23), 而 M≥5.5 在三个时段稳定在 1.00–1.05。审计项会重算比对。
B_GLOBAL = 1.03

# 每个预报阈值的空间场配置 — 由 eval_threshold_scan.py 在 VALIDATE(2017–2022)
# 上选模, TEST(2022–2026) 只跑一次。选模原则统一为:
#   **用该阈值以下 1.0 级的目录 + 全部可用历史**, 而不是设一个任意窗口。
#   理由: 大震复发周期是数十到数百年, 30 年窗口只看到 2–3 个循环, 空间分布
#   会被最近几次大震的余震带主导。
#
# ⚠ 必须知道的目录异质性: 三个历史分片的完整性阈值不同 ——
#   1900–1975 为 M≥6.0, 1976–2000 为 M≥5.5, 2000 起为 M≥4.5。
#   因此"M≥5.0 / 130 年"实际是: 1900–1975 只贡献 M≥6, 1976–2000 贡献 M≥5.5,
#   2000 后才真正是 M≥5.0。这不是缺陷而是取舍: 老年代只贡献大事件, 正好刻画
#   主干构造带; 近年代贡献小事件, 提供空间细节。validate 与 test 都支持这个取舍。
#
# 地板 (uniform floor) 不是装饰:
#   ① 消除"零概率陷阱" —— 无地板时安静区概率恰为 0, 一旦发生事件,
#      信息增益会被 log(0) 拖成 -inf, 整个评分失效;
#   ② 让不同阈值的场在安静区自动满足物理嵌套 (λ6 ≤ λ5)。
#   代价是峰值被轻微压低, 所以放在 VALIDATE 上选。
FIELD_CFG = {
    5.0: {'cat_min_mag': 5.0, 'years_back': 130.0, 'floor': 0.03,
          'note': 'VAL IG 4.576 / TEST Top1% 61.7 IG 4.696'},
    6.0: {'cat_min_mag': 5.5, 'years_back': 130.0, 'floor': 0.03,
          'note': 'VAL IG 4.710 / TEST Top1% 65.7 IG 4.802'},
    7.0: {'cat_min_mag': 6.0, 'years_back': 130.0, 'floor': 0.02,
          'note': 'VAL IG 4.439 / TEST Top1% 60.9 IG 4.428；'
                  '地板 0.02 而非 0：cost 仅 −0.024 VAL IG（噪声内），'
                  '但消除了 50441 个（19.5%）零概率格点'},
}

# 权重拟合的留出期 (与网格构建期严格分离)
WEIGHT_HOLDOUT_YEARS = 4.0

# 断层先验混合配置: {阈值: {'variant': 'all'|'intra'|'rated', 'w': 权重}}
# 由 eval_fault_blend.py 在 VALIDATE(2017–2022) 上选模, TEST(2022–2026) 只跑一次。
# 空字典 = 不启用（退化为纯目录模型，是本轮改造前的基线行为）。
#
# ⚠ 实测结论: **全局凸混合被证伪**。所有 w 同时降低 VAL 与 TEST, 且随 w 单调变差
#   (见 data/fault_blend_scan.json)。原因: 55km 网格、十年尺度上, "哪里刚发生过"
#   优于"断层测绘在哪里"; 且测绘密度有地域偏差(加州/日本密, 非洲疏), 全局混合
#   把这个偏差搬进了模型。因此本配置保持为空 —— 不要因为"接了新数据"就启用它。
FAULT_BLEND: Dict[float, Dict] = {}

# 断层尾部分布: 用断层密度替代均匀地板（{阈值: variant}，None = 均匀）。
#
# 这是断层数据**唯一被证伪检验支持**的用法 (见 data/fault_targeted_scan.json):
#   M5: VAL IG +0.0130 / TEST IG +0.0184 / TEST Top1% +0.19pp
#   M6: VAL IG +0.0090 / TEST IG +0.0290 / TEST Top1% −0.32pp(噪声内)
# 机理: 地板本用于消除零概率陷阱, 但均匀地板把 3% 的质量撒进深海与稳定克拉通 ——
# 那里永远不会发生 M6+。改按断层密度分配后, 尾部质量落回真实构造。
#
# ⚠ 三个阈值必须用**同一个**尾部基。曾让 M7 用均匀、M5/M6 用断层, 结果审计发现
#   555 个格点 λ(M≥7) > λ(M≥6) —— 物理上 7 级不可能比 6 级更容易发生。
#   选模准则在 M7 上只偏爱均匀 0.0031 IG (Top1% 项抵消), 属噪声级差异;
#   一致性是硬约束, 优先于噪声级的分数差。
TAIL_VARIANT = 'intra'
FAULT_TAIL: Dict[float, Optional[str]] = {5.0: TAIL_VARIANT, 6.0: TAIL_VARIANT,
                                          7.0: TAIL_VARIANT}

def assemble_field(base_field: np.ndarray, t: float) -> np.ndarray:
    """
    场的最终组装：纯目录场 → 断层混合（若启用）→ 地板分配。

    这是**唯一**的组装入口。评估脚本必须调用它，否则"公布的成绩"与"运行的模型"
    会分叉 —— 本项目历史上已经踩过这个坑（评估脚本自带一份同构实现，改动生产
    代码后成绩不变，悄无声息）。
    """
    field = np.array(base_field, dtype=np.float64, copy=True)
    field = field / max(field.sum(), 1e-300)

    # ---- 断层先验混合（按覆盖率逐格门控）----
    fb = FAULT_BLEND.get(t) or {}
    wf = float(fb.get('w', 0.0))
    if wf > 0:
        fp = _fault_density(fb.get('variant', 'intra'))
        cov = _fault_coverage()
        if fp is not None and cov is not None:
            alpha = wf * cov
            field = (1.0 - alpha) * field + alpha * fp
            field = field / max(field.sum(), 1e-300)

    cfg = FIELD_CFG[min(FIELD_CFG, key=lambda k: abs(k - t))]
    if cfg['floor'] > 0:
        tail = _tail_distribution(FAULT_TAIL.get(t))
        field = (1 - cfg['floor']) * field + cfg['floor'] * tail
    return field


_FAULT_CACHE: Optional[Dict] = None
_TAIL_CACHE: Dict[Optional[str], np.ndarray] = {}


def _fault_density(variant: str) -> Optional[np.ndarray]:
    """取断层先验场（单例）。数据缺失时返回 None，模型优雅退化。"""
    global _FAULT_CACHE
    if _FAULT_CACHE is None:
        from .fault_prior import get_fault_grid
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        _FAULT_CACHE = get_fault_grid(root) or {}
    v = (_FAULT_CACHE.get('variants') or {}).get(variant)
    if v is None:
        return None
    v = np.asarray(v, dtype=np.float64)
    if v.shape != (NLAT, NLON):
        logger.warning(f'[HAZ2] 断层场形状不符 {v.shape} != {(NLAT, NLON)}')
        return None
    return v


def _tail_distribution(variant: Optional[str]) -> np.ndarray:
    """
    地板的分配基（Σ=1）。

    variant=None → 均匀；否则按"断层密度 + 无覆盖区均匀"合成。
    合成时必须给无覆盖区保留均匀份额，否则断层未测绘的地区会拿到精确 0，
    零概率陷阱又会从后门回来。
    """
    if variant in _TAIL_CACHE:
        return _TAIL_CACHE[variant]
    n = float(NLAT * NLON)
    if not variant:
        t = np.full((NLAT, NLON), 1.0 / n)
    else:
        fp = _fault_density(variant)
        cov = _fault_coverage()
        if fp is None or cov is None:
            t = np.full((NLAT, NLON), 1.0 / n)
        else:
            t = cov * fp + (1.0 - cov) * (1.0 / n)
            t = t / max(t.sum(), 1e-300)
            # 必须保留一层极小均匀底: 覆盖掩码是膨胀得到的, 掩码内仍可能落在
            # 断层平滑后恰为 0 的格点上 —— 实测会出现零概率格 (M≥6 曾出现 4 个),
            # 零概率陷阱会从后门回来。2% 的均匀底对分布形状无可测影响。
            t = 0.98 * t + 0.02 / n
            logger.info(f'[HAZ2] 地板改用断层尾部 (variant={variant}, '
                        f'覆盖 {cov.mean()*100:.1f}%)')
    _TAIL_CACHE[variant] = t
    return t


def _fault_coverage() -> Optional[np.ndarray]:
    """已测绘活动断层的覆盖掩码。没有它就无法安全地做门控混合。"""
    global _FAULT_CACHE
    if _FAULT_CACHE is None:
        _ = _fault_density('all')
    cov = (_FAULT_CACHE or {}).get('coverage')
    if cov is None:
        return None
    cov = np.asarray(cov, dtype=np.float64)
    return cov if cov.shape == (NLAT, NLON) else None

# 余震触发窗口 (天)
AFTERSHOCK_DAYS = 60.0
AFTERSHOCK_MIN_MAIN_MAG = 6.0

# 主震序列缓存刷新周期 (秒)。见 active_mainshocks 的说明:
# 不刷新会让长跑进程的 elapsed_days 冻结, 系统性高估余震概率。
MS_REFRESH_SEC = 600


# 余震项的经验离散带 (相对点估计的倍率)
# 来源: ETAS 标定的 2223 条主震序列 —— 逐序列 观测/预测 比值的分布是
# **零膨胀**的: 均值 1.0 但中位数只有 0.37 (多数主震根本不产生 M≥5 余震),
# 10% 分位接近 0, 90% 分位约 2.5–3. 因此余震主导的格点, 其概率区间
# 一定很宽 —— 这是数据的性质, 不能靠收窄区间来"好看"。
AF_SHARE_LO, AF_SHARE_HI = 0.05, 3.0


class HazardModelV2:
    """面向生产的地震危险性模型。所有场在首次调用时惰性构建并缓存。"""

    def __init__(self, cache_dir: str, params_path: Optional[str] = None):
        self.cache_dir = str(cache_dir)
        _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.params_path = params_path or os.path.join(_root, 'data', 'etas_calibration.json')
        self.calib_path = os.path.join(_root, 'data', 'calibration_map.json')
        self._cat: Optional[Dict[str, np.ndarray]] = None
        self._fields: Dict[float, np.ndarray] = {}
        self._base_fields: Dict[float, np.ndarray] = {}
        self._weights: Dict[float, np.ndarray] = {}
        self._n_src: Dict[float, int] = {}
        self._etas: Optional[Dict] = None
        self._mainshocks: Optional[List[Dict]] = None
        self._ms_computed_at: Optional[int] = None
        self._calib: Optional[Dict[float, float]] = None
        self._nested_cache: Dict[Tuple[float, int], np.ndarray] = {}

    # ------------------------------------------------------------ 数据

    @property
    def catalog(self) -> Dict[str, np.ndarray]:
        if self._cat is None:
            now = utc_now()
            cur_year = now.year
            self._cat = build_catalog(2000, cur_year, 4.5, self.cache_dir,
                                      end_date=now.strftime('%Y-%m-%d'))
            extra = [('cat_1976_2000_m5.5_v2.npz', ('lat', 'lon', 'mag', 'time', 'depth')),
                     ('cat_1900_1975_m6_v2.npz', ('lat', 'lon', 'mag', 'time', 'depth'))]
            for fname, keys in extra:
                p = os.path.join(self.cache_dir, fname)
                if not os.path.exists(p):
                    continue
                z = np.load(p)
                add = {k: z[k] for k in keys}
                merged = {k: np.concatenate([add[k], self._cat[k]]) for k in self._cat}
                order = np.argsort(merged['time'])
                self._cat = {k: v[order] for k, v in merged.items()}
                logger.info(f'[HAZ2] 并入 {fname}: 合计 {len(self._cat["mag"])} 事件')
            # 分片来自不同批次的历史拉取, 各自可能含多台网重复解与核试验记录 ——
            # 必须在合并后再清洗一次, 否则重复事件抬高速率、核爆造假高危热点。
            from .catalog_store import dedupe_events, exclude_nuclear_tests
            self._cat = exclude_nuclear_tests(dedupe_events(self._cat))
        return self._cat

    @property
    def etas_params(self) -> Dict:
        if self._etas is None:
            self._etas = self._load_or_calibrate_etas()
        return self._etas

    def _load_or_calibrate_etas(self) -> Dict:
        if os.path.exists(self.params_path):
            try:
                d = json.load(open(self.params_path, encoding='utf-8'))
                p = d.get('params', d)
                if all(k in p for k in ('K', 'alpha', 'p', 'c', 'd_km', 'q')):
                    logger.info(f"[HAZ2] 加载 ETAS 标定: K={p['K']:.4f} α={p['alpha']:.3f} "
                                f"p={p['p']:.3f} d={p['d_km']:.1f}km")
                    return p
            except Exception as e:
                logger.warning(f'[HAZ2] ETAS 参数读取失败, 重新标定: {e}')

        # 用当前目录最近 6 年之前的样本标定 (留出最近 6 年作校验)
        yr = to_utc_year(self.catalog['time'])
        cut = float(yr.max()) - 6.0
        train = subset(self.catalog, float(yr.min()), cut, 4.5)
        p = etas.calibrate(train, main_min_mag=AFTERSHOCK_MIN_MAIN_MAG, m_ref=5.0)
        return p

    # ------------------------------------------------------------ 空间场

    def _build_catalog_field(self, t: float) -> np.ndarray:
        """纯目录 MSK 场（归一化、未加地板、未混断层先验）。结果缓存。"""
        if t in self._base_fields:
            return self._base_fields[t]

        cfg = FIELD_CFG[t]
        cat = self.catalog
        now_year = float(to_utc_year(cat['time']).max())
        build_end = now_year - WEIGHT_HOLDOUT_YEARS

        # 网格: 只用 build_end 之前的数据
        lo = build_end - cfg['years_back']
        sub = subset(cat, max(lo, float(to_utc_year(cat['time']).min())),
                     build_end, cfg['cat_min_mag'])
        if len(sub['mag']) < 100:
            sub = subset(cat, lo, build_end, cfg['cat_min_mag'] - 0.5)
        g = _events_to_grid(sub['lat'], sub['lon'])
        basis = _build_basis(g)

        # 权重: 用 build_end 之后的留出时段拟合
        hold = subset(cat, build_end, now_year, cfg['cat_min_mag'])
        w = _fit_weights(basis, hold['lat'], hold['lon'])

        field = np.tensordot(w, basis, axes=(0, 0))
        field = field / max(field.sum(), 1e-300)

        self._base_fields[t] = field
        self._weights[t] = w
        self._n_src[t] = int(len(sub['mag']))
        logger.info(f"[HAZ2] M>={t:.0f} 目录场: {len(sub['mag'])} 事件建场, "
                    f"{len(hold['mag'])} 事件拟合权重 {np.round(w, 2).tolist()}")
        return field

    def spatial_field(self, target_mag: float) -> np.ndarray:
        """
        归一化的 M≥target_mag 空间概率分布。

        三步: 纯目录场 → 混入断层先验（若已启用）→ 加均匀地板。
        断层先验的权重只在 VALIDATE 上选，见 eval_fault_blend.py。
        """
        t = min(FIELD_CFG, key=lambda k: abs(k - target_mag))
        if t in self._fields:
            return self._fields[t]

        cfg = FIELD_CFG[t]
        field = self._build_catalog_field(t)
        field = assemble_field(field, t)
        self._fields[t] = field
        return field

    def spatial_field_for(self, m: float) -> np.ndarray:
        """任意震级的空间场: 在锚点阈值间按 log 率线性插值。"""
        keys = sorted(FIELD_CFG)
        if m <= keys[0]:
            return self.spatial_field(keys[0])
        if m >= keys[-1]:
            return self.spatial_field(keys[-1])
        for a, b in zip(keys[:-1], keys[1:]):
            if a <= m <= b:
                t = (m - a) / (b - a)
                return (1 - t) * self.spatial_field(a) + t * self.spatial_field(b)
        return self.spatial_field(keys[0])

    # ------------------------------------------------------------ 长期场

    def long_field(self, m: float = 6.0) -> np.ndarray:
        """
        50 年超越概率专用空间场 — 用 1900 年以来的**世纪目录**构建。

        为什么不复用短期场
        ------------------
        短期 (7–30 天) 危险性由近期地震丛集主导, 用近几十年目录最有效;
        50 年超越概率是抗震设防量, 需要采样更完整的复发周期。
        同一个场回答两个问题属于建模错误。

        检验证据 (eval_longterm.py, 真·50 年超前):
          建场 1900–1975, 检验 1976–2026 (7359 个 M≥6 事件)
            均匀分布        Top1% = 0.0%    IG =  0.00
            短窗 1946–1975  Top1% = 53.5%   IG = +1.48
            世纪窗 MSK      Top1% = 53.0%   IG = -0.11 (无地板, 零概率陷阱)
            世纪窗 + 5% 地板 Top1% = 53.0%   IG = +3.57  ← 采用
        结论: 长窗不提升排序技巧, 但**必须有均匀地板**, 否则 IG 归零。

        权重用 1996 年后的数据拟合, 网格用 1995 年前的数据构建 (无泄漏)。
        """
        if 'long' in self._fields:
            return self._fields['long']

        cat = self.catalog
        yr = to_utc_year(cat['time'])
        now_year = float(yr.max())
        build_end = now_year - 30.0   # 1996 前后

        sub = subset(cat, 1900.0, build_end, 6.0)
        if len(sub['mag']) < 200:
            return self.spatial_field(6.0)
        basis = _build_basis(_events_to_grid(sub['lat'], sub['lon']))

        hold = subset(cat, build_end, now_year, 6.0)
        w = _fit_weights(basis, hold['lat'], hold['lon'])
        field = np.tensordot(w, basis, axes=(0, 0))
        field = field / max(field.sum(), 1e-300)
        field = 0.95 * field + 0.05 / field.size   # 5% 均匀地板 (验证必需)

        self._fields['long'] = field
        logger.info(f'[HAZ2] 长期场: {len(sub["mag"])} 事件(1900–{build_end:.0f}), '
                    f'权重 {np.round(w, 2).tolist()}, 含 5% 地板')
        return field

    # ------------------------------------------------------------ 绝对率

    @staticmethod
    def global_rate(m: float) -> float:
        """
        全球 M≥m 年发生次数。

        锚点区间内按 log 线性插值; 区间外用 Gutenberg-Richter 定律外推
        (b = B_GLOBAL)。**外推方向必须是双向的** —— 早期实现把 m<5 的查询
        直接返回 M5 的率, 于是查 M≥4.5 会得到与 M≥5 完全相同的数 (差约 3 倍),
        这是一个不会报错但会给出错误量级的缺陷。
        """
        keys = sorted(OBSERVED_GLOBAL_RATES)
        if m in OBSERVED_GLOBAL_RATES:
            return OBSERVED_GLOBAL_RATES[m]
        if m <= keys[0]:
            return OBSERVED_GLOBAL_RATES[keys[0]] * 10 ** (B_GLOBAL * (keys[0] - m))
        if m >= keys[-1]:
            return OBSERVED_GLOBAL_RATES[keys[-1]] * 10 ** (-B_GLOBAL * (m - keys[-1]))
        for a, b in zip(keys[:-1], keys[1:]):
            if a <= m <= b:
                t = (m - a) / (b - a)
                la = np.log10(OBSERVED_GLOBAL_RATES[a])
                lb = np.log10(OBSERVED_GLOBAL_RATES[b])
                return float(10 ** (la + t * (lb - la)))
        return 0.0

    def background_rate(self, m: float) -> np.ndarray:
        """
        每网格背景**年发生次数** λ_bg(x, M≥m) = 全球实测率 × 空间分布。

        这是"计数"口径: Σ_x λ_bg = 全球年发生次数, 可核验。
        概率口径见 probability(), 它需要额外乘一个校准因子 (见下)。
        """
        return self.global_rate(m) * self.spatial_field_for(m)

    # ------------------------------------------------------------ 校准

    @property
    def calibration(self) -> Dict[float, float]:
        """
        概率校准因子 k (按阈值), 由 eval_calibration.py 在 VALIDATE 期拟合,
        TEST 期验证。默认 1.0 (即不做校准)。

        为什么需要
        ----------
        泊松模型假设事件独立, 但真实地震是**丛聚**的。给定相同的平均次数,
        丛聚会减小"该格该窗口内至少发生一次"的概率 (质量更集中在少数窗口)。
        因此 1−exp(−λ) 会系统性高估占用概率, 且高估幅度随 λ 增大而增大。

        拟合方式: 把 2022–2026 按 30 天窗口切开, 逐格比较
        "预测的至少一次概率" vs "实际出现事件的窗口比例", 求使两者相等的
        全局率缩放因子。只用 VALIDATE 期数据拟合, TEST 期只用于验证。
        """
        if self._calib is None:
            self._calib = {float(k): 1.0 for k in FIELD_CFG}
            if os.path.exists(self.calib_path):
                try:
                    d = json.load(open(self.calib_path, encoding='utf-8'))
                    for k, v in (d.get('factors') or {}).items():
                        if float(k) in self._calib and v and v > 0:
                            self._calib[float(k)] = float(v)
                    logger.info(f'[HAZ2] 概率校准因子: '
                                f'{ {f"M{int(k)}": round(v,3) for k,v in self._calib.items()} }')
                except Exception as e:
                    logger.warning(f'[HAZ2] 校准表读取失败, 使用 1.0: {e}')
        return self._calib

    def calibration_factor(self, m: float) -> float:
        keys = sorted(self.calibration)
        t = min(keys, key=lambda k: abs(k - m))
        return self.calibration[t]

    def occupancy_rate(self, m: float, days: float) -> np.ndarray:
        """
        概率计算所用的等效发生率 (已含丛聚校准与余震项), **并强制物理嵌套**。

        嵌套性为什么是硬约束
        --------------------
        {M≥6} 是 {M≥5} 的子集, 所以任何格点上 λ(M≥6) ≤ λ(M≥5) 必须成立。
        但本模型的 M≥5 与 M≥6 空间场各自独立归一化 (M5 用 M≥4.5/40年目录,
        M6 用 M≥5.5/130年目录), 两条曲线在安静区会交叉 —— 审计发现有大量格点
        出现 λ(M≥6) > λ(M≥5), 等于宣称"6 级以上比 5 级以上更容易发生"。
        这不是调参问题, 是必须由构造保证的一致性。
        """
        key = (round(float(m), 2), int(round(days)))
        if key in self._nested_cache:
            return self._nested_cache[key]

        r = self._raw_occupancy_rate(m, days)
        # 与所有更低的锚点阈值逐级比较并截断
        for a in sorted(FIELD_CFG):
            if a < m - 1e-9:
                r = np.minimum(r, self._raw_occupancy_rate(a, days))
        self._nested_cache[key] = r
        return r

    def _raw_occupancy_rate(self, m: float, days: float) -> np.ndarray:
        """未施加嵌套约束的占用当量率。"""
        k = self.calibration_factor(m)
        return (self.background_rate(m) * (days / 365.25)
                + self.aftershock_rate(m, days)) * k

    def nesting_diagnostics(self, days: float = 30.0) -> Dict:
        """
        量化嵌套截断的代价: 被截掉的率质量占比, 用来判断这个约束是否合理。
        若代价很小, 说明原场只是个别格点交叉; 若很大, 说明两个场的形状本身冲突,
        需要回头检查建场配置而不是靠截断掩盖。
        """
        out = {}
        prev = None
        for m in sorted(FIELD_CFG):
            raw = self._raw_occupancy_rate(m, days)
            nested = self.occupancy_rate(m, days)
            rec = {'raw_sum': float(raw.sum()), 'nested_sum': float(nested.sum()),
                   'removed_frac': float((raw - nested).sum() / max(raw.sum(), 1e-30)),
                   'n_cells_clipped': int((nested < raw - 1e-15).sum())}
            if prev is not None:
                rec['n_cells_above_prev'] = int((raw > prev + 1e-15).sum())
            prev = raw
            out[f'M{int(m)}'] = rec
        return out

    # ------------------------------------------------------------ 不确定性

    def effective_source_count(self, m: float) -> np.ndarray:
        """
        每个网格的**有效源事件数** — 用于给出速率的置信区间。

        空间场是概率分布, field(x) 就是"落在该格的那一份样本占比"。因此
        建场用了 N 个事件时, 该格实际由 N·field(x) 个事件支撑, 其相对标准误
        约为 1/√(N·field(x))。高危险区有上百个事件支撑 (±10%), 安静区
        可能不足 1 个 (±100% 以上) —— 这个差异必须让用户看见。
        """
        t = min(FIELD_CFG, key=lambda k: abs(k - m))
        if t not in self._n_src:
            self.spatial_field(t)
        n = max(self._n_src.get(t, 1), 1)
        return n * self.spatial_field_for(m)

    def probability_interval(self, m: float, days: float,
                             level: float = 0.90) -> Tuple[np.ndarray, np.ndarray]:
        """
        概率场的 level 置信区间 (逐格)。

        两个来源必须分别处理, 不能混为一谈:
          · **背景项**: 每格的有效源事件数 n_eff(x) = N · field(x)。
            把 n_eff 当泊松计数, chi-square 精确法给速率区间。高危险区 n_eff
            上百 → 区间窄; 安静区 n_eff < 1 → 区间宽到数倍。
          · **余震项**: 依据逐序列实测的零膨胀离散带 [AF_SHARE_LO, AF_SHARE_HI]。
            若只按背景样本量算区间, 余震主导的格会得到 [0, 95%] 这种毫无信息
            的区间 —— 那等于没算。
        """
        from scipy.stats import chi2
        k = self.calibration_factor(m)
        frac = days / 365.25
        bg = self.background_rate(m) * frac
        af = self.aftershock_rate(m, days)
        n = np.maximum(self.effective_source_count(m), 1e-6)
        a = (1.0 - level) / 2.0

        r_lo = np.where(n < 1e-3, 0.0, chi2.ppf(a, 2.0 * n) / (2.0 * n))
        r_hi = chi2.ppf(1.0 - a, 2.0 * (n + 1.0)) / (2.0 * n)

        lam_lo = (bg * r_lo + af * AF_SHARE_LO) * k
        lam_hi = (bg * r_hi + af * AF_SHARE_HI) * k
        return (1.0 - np.exp(-np.clip(lam_lo, 0, 50)),
                1.0 - np.exp(-np.clip(lam_hi, 0, 50)))

    def aftershock_share(self, m: float, days: float) -> np.ndarray:
        """风险中来自余震序列的比例 (按率分解, 与是否校准无关)。"""
        bg = self.background_rate(m) * (days / 365.25)
        af = self.aftershock_rate(m, days)
        tot = bg + af
        return np.where(tot > 1e-12, af / np.maximum(tot, 1e-12), 0.0)

    def rate_interval(self, m: float, lat: float, lon: float,
                      level: float = 0.90) -> Tuple[float, float]:
        """
        单点年发生率的泊松区间 (chi-square 精确法)。

        输入是有效样本数 n_eff, 输出是该点潜在地震活动率的 level 置信区间。
        n_eff < 1 时区间会宽到几乎无信息 —— 这是**真实情况**, 不是缺陷。
        """
        from scipy.stats import chi2
        i, j = _cell(lat, lon)
        n_eff = float(max(self.effective_source_count(m)[i, j], 1e-6))
        a = (1.0 - level) / 2.0
        lo = 0.0 if n_eff < 1e-3 else float(chi2.ppf(a, 2.0 * n_eff) / 2.0)
        hi = float(chi2.ppf(1.0 - a, 2.0 * (n_eff + 1.0)) / 2.0)
        lam = float(self.background_rate(m)[i, j])
        # 换算成"同一单位"的率
        base = max(n_eff, 1e-12)
        return (lam * lo / base, lam * hi / base)

    # ------------------------------------------------------------ 余震

    @property
    def active_mainshocks(self) -> List[Dict]:
        """
        当前活跃的主震序列。

        必须**随时间刷新**: 早期实现只在首次访问时算一次并永久缓存, 于是
        长跑进程的 elapsed_days 冻结在启动时刻 —— 一条 M7 过了 3 天仍显示
        "刚发生 0 天", 余震概率被系统性地高估。服务跑得越久, 偏差越大。
        刷新周期 10 分钟: 对应 elapsed_days 误差 < 0.007 天, 概率影响可忽略。
        """
        now_ms = int(utc_now().timestamp() * 1000)
        stale = (self._ms_computed_at is None
                 or (now_ms - self._ms_computed_at) > MS_REFRESH_SEC * 1000)
        if self._mainshocks is None or stale:
            self._mainshocks = self._find_mainshocks()
            self._ms_computed_at = now_ms
        return self._mainshocks

    def _find_mainshocks(self) -> List[Dict]:
        cat = self.catalog
        now_ms = int(utc_now().timestamp() * 1000)
        lo_ms = now_ms - int(AFTERSHOCK_DAYS * 86400 * 1000)
        m = (cat['time'] >= lo_ms) & (cat['mag'] >= AFTERSHOCK_MIN_MAIN_MAG)
        idx = np.where(m)[0]
        out = []
        for a in idx:
            ta = cat['time'][a]
            # 只保留"主震": 前 7 天内 200km 内没有更大事件
            prev = np.where((cat['time'] < ta) & (cat['time'] >= ta - 7 * 86400_000)
                            & (cat['mag'] > cat['mag'][a]))[0]
            if len(prev):
                d = etas._haversine_km(cat['lat'][a], cat['lon'][a],
                                       cat['lat'][prev], cat['lon'][prev])
                if np.any(d < 200):
                    continue
            elapsed = (now_ms - ta) / 1000.0 / 86400.0
            out.append({
                'lat': float(cat['lat'][a]), 'lon': float(cat['lon'][a]),
                'mag': float(cat['mag'][a]), 'elapsed_days': float(elapsed),
                'time_ms': int(ta), 'computed_at_ms': int(now_ms),
            })
        out.sort(key=lambda x: -x['mag'])
        return out

    def aftershock_rate(self, m: float, days: float,
                        now: Optional[datetime] = None) -> np.ndarray:
        """
        未来 days 天内 M≥m 余震的期望次数场。

        对每个活跃主震: N(M_main, m, days) 分布到网格上用 Ogata 空间核,
        核在受影响的局部窗口内归一化 (避免全球归一化导致近场被稀释)。
        """
        rate = np.zeros((NLAT, NLON))
        p = self.etas_params
        if not self.active_mainshocks:
            return rate

        for ms in self.active_mainshocks:
            # 7 天基准下的全域期望数 (震级缩放), 再乘"未来区间"的 Omori 占比
            # 震级缩放用实测 b 值 (B_GLOBAL=1.03), 不是硬编码的 1.0:
            # 从 M5 外推到 M7 时, b=1.0 与 1.03 相差 13%。
            n_ref = p['K'] * 10 ** (p['alpha'] * (ms['mag'] - p['m_ref']))
            n_ref *= 10 ** (-B_GLOBAL * (m - p['m_ref']))
            remain = (etas.temporal_fraction(ms['elapsed_days'] + days, p['p'], p['c'])
                      - etas.temporal_fraction(ms['elapsed_days'], p['p'], p['c']))
            n_exp = n_ref * max(remain, 0.0)
            if n_exp <= 1e-6:
                continue

            _deposit_kernel(rate, ms['lat'], ms['lon'], n_exp, p['d_km'], p['q'])
        return rate

    # ------------------------------------------------------------ 概率

    def rate_field(self, m: float, days: float) -> np.ndarray:
        """
        未来 days 天 M≥m 的**期望发生次数** (计数口径, 背景 + 余震)。

        Σ_x rate_field = 全球该时段期望事件数, 可直接与目录实测对数。
        注意这不是概率: 概率见 probability()。
        """
        return self.background_rate(m) * (days / 365.25) + self.aftershock_rate(m, days)

    def probability(self, m: float, days: float) -> np.ndarray:
        """
        未来 days 天该格**至少发生一次** M≥m 的概率 (占用口径, 已校准)。

        与 rate_field 的区别必须讲清楚:
          · 一次大余震序列会让同一格在 30 天内出现 5 次事件 —— 计数是 5,
            但"至少一次"的答案只是 1。泊松公式把它们当独立事件, 因此高估。
          · 校准因子 k 就是用实测的"窗口占用率"去校正这个偏差。
        """
        lam = self.occupancy_rate(m, days)
        return 1.0 - np.exp(-np.clip(lam, 0, 50))

    # ------------------------------------------------------------ 单点

    def point(self, lat: float, lon: float, m: float = 5.0) -> Dict:
        """单点危险性: 多窗口概率 + 不确定性区间 + 构造上限 + 50 年超越概率。"""
        i, j = _cell(lat, lon)
        bg = self.background_rate(m)
        k = self.calibration_factor(m)
        n_eff = float(max(self.effective_source_count(m)[i, j], 1e-6))
        rel_se = float(1.0 / np.sqrt(n_eff)) if n_eff > 0 else 1.0

        out = {
            'lat': float(LATS[i]), 'lon': float(LONS[j]),
            'cell_lat': float(LATS[i]), 'cell_lon': float(LONS[j]),
            'magnitude_threshold': m,
            'annual_rate': float(bg[i, j]),
            'annual_prob': float(1 - np.exp(-bg[i, j] * k)),
            'effective_source_events': round(n_eff, 2),
            'relative_standard_error': round(min(rel_se, 3.0), 3),
            'calibration_factor': round(k, 4),
            'probabilities': {},
        }

        # 区间的两个来源: 背景按有效样本数 (泊松), 余震按逐序列实测离散带
        from scipy.stats import chi2
        a2 = 0.05
        n_c = max(n_eff, 1e-6)
        r_lo = 0.0 if n_c < 1e-3 else float(chi2.ppf(a2, 2.0 * n_c) / (2.0 * n_c))
        r_hi = float(chi2.ppf(1.0 - a2, 2.0 * (n_c + 1.0)) / (2.0 * n_c))

        # 余震率按窗口只算一次 —— 旧实现每个窗口调 3 次 (rate_field/aftershock_rate/
        # occupancy_rate 各自重复), 单点查询要 1.5s。现在固定为 3 次。
        af_by_window = {d: self.aftershock_rate(m, d) for d in (7, 30, 365)}
        for d in (7, 30, 365):
            frac = d / 365.25
            lam_bg = float(bg[i, j]) * frac
            lam_af = float(af_by_window[d][i, j])
            p_tot = (lam_bg + lam_af) * k
            lam_lo = (lam_bg * r_lo + lam_af * AF_SHARE_LO) * k
            lam_hi = (lam_bg * r_hi + lam_af * AF_SHARE_HI) * k
            out['probabilities'][str(d)] = {
                'probability': float(1 - np.exp(-p_tot)),
                # 90% 区间: 安静区受样本量限制、余震区受序列离散度限制, 都会很宽 —— 这是真实情况
                'probability_interval_90': [
                    float(1 - np.exp(-max(lam_lo, 0))),
                    float(1 - np.exp(-max(lam_hi, 0))),
                ],
                'expected_count': float(lam_bg + lam_af),
                'aftershock_share': float(lam_af / (lam_bg + lam_af))
                                    if (lam_bg + lam_af) > 1e-12 else 0.0,
            }
        # 50 年超越概率 (PSHA 标准交付量)
        # 用 M≥6 的 **130 年空间场**, 而不是历史上单独的 long_field(1900–1996 建场)。
        # 原因: FIELD_CFG[6.0] 改成 130 年目录后, 这个场本身已经是世纪尺度的长期场,
        # 而且检验集 Top1% 65.9% 有实证支撑; 再用一套 1996 年截断的场, 等于人为
        # 丢掉最近 30 年的信息, 并让同一份报告里出现两个不同口径的"50 年概率"。
        # 实测差异: 龙门山 7.6% → 38.1% (2008 汶川 M7.9 所在), 苏门答腊 80% → 97%。
        lf = self.spatial_field(6.0)
        bg_share = lf / max(lf.sum(), 1e-300)
        out['exceedance_50yr'] = {
            str(mm): float(1 - np.exp(-self.global_rate(mm) * bg_share[i, j] * 50))
            for mm in (5.0, 6.0, 7.0)
        }
        return out


# ---------------------------------------------------------------- 工具

def _cell(lat: float, lon: float) -> Tuple[int, int]:
    i = int(round((lat + 89.75) / GRID_RES))
    j = int(round((lon + 179.75) / GRID_RES))
    return min(max(i, 0), NLAT - 1), min(max(j, 0), NLON - 1)


def _events_to_grid(lat, lon, weights=None) -> np.ndarray:
    g = np.zeros((NLAT, NLON))
    w = np.ones(len(lat)) if weights is None else weights
    i = np.round((np.asarray(lat) + 89.75) / GRID_RES).astype(np.int32)
    j = np.round((np.asarray(lon) + 179.75) / GRID_RES).astype(np.int32)
    ok = (i >= 0) & (i < NLAT) & (j >= 0) & (j < NLON)
    np.add.at(g, (i[ok], j[ok]), w[ok])
    return g


# 经度方向的周期性填充宽度 (格数)。
# 地球是闭合的: lon=179.75 与 lon=-179.75 是相邻格。若不平移填充,
# 环太平洋最活跃的汤加-克马德克、斐济、阿留申会被切成两条"边缘",
# 每条只拿到半个核, 该处概率被系统性压低。
_PAD_LON = int(np.ceil(4.0 * max(SIGMA_LADDER) / GRID_RES)) + 2


def _build_basis(grid: np.ndarray) -> np.ndarray:
    """
    多尺度高斯基 (经度方向周期边界)。

    做法: 先在经度两端各贴一段从对面卷过来的数据, 再滤波, 最后裁回原宽。
    填充宽度取 4σ_max (共 26 格), 大于最大核半径, 因此裁剪边界不受零填充影响。
    纬度方向不做周期处理 —— 极点附近没有地震活动, 且极点在几何上不可卷绕。
    """
    pad = _PAD_LON
    g = np.concatenate([grid[:, -pad:], grid, grid[:, :pad]], axis=1)
    basis = np.empty((len(SIGMA_LADDER), NLAT, NLON))
    for k, s in enumerate(SIGMA_LADDER):
        b = gaussian_filter(g, sigma=s / GRID_RES, mode='constant', truncate=4.0)
        b = b[:, pad:pad + NLON]
        tot = b.sum()
        basis[k] = b / tot if tot > 0 else 1.0 / b.size
    return basis


def _fit_weights(basis: np.ndarray, lat, lon, iters: int = 200) -> np.ndarray:
    """最大似然拟合多尺度核权重 (目标对权重凹, EM 收敛到全局最优)。"""
    n_sig = basis.shape[0]
    if len(lat) < 30:
        return np.ones(n_sig) / n_sig
    ii = np.array([_cell(a, b)[0] for a, b in zip(lat, lon)])
    jj = np.array([_cell(a, b)[1] for a, b in zip(lat, lon)])
    dens = np.array([basis[k][ii, jj] for k in range(n_sig)]) + 1e-30

    w = np.ones(n_sig) / n_sig
    for _ in range(iters):
        num = w[:, None] * dens
        resp = (num / (num.sum(axis=0, keepdims=True) + 1e-30)).mean(axis=1)
        w_new = resp / resp.sum()
        if np.max(np.abs(w_new - w)) < 1e-8:
            w = w_new
            break
        w = w_new
    w = np.where(w < 0.01, 0.0, w)
    return w / w.sum()


def _deposit_kernel(rate: np.ndarray, lat: float, lon: float, total: float,
                    d_km: float, q: float, radius_deg: float = 6.0) -> None:
    """
    把 total 个期望余震按 Ogata 核 g(r)=(q−1)/(πd²)(1+r²/d²)^{−q}
    铺到局部网格 (radius_deg 窗口内), 窗口内归一化后乘 total。

    经度按周期处理: 窗口跨 ±180 时索引取模, 距离也归化到 [-180,180)。
    否则跨日期变更线的余震序列 (汤加、斐济、阿留申) 会被劈成两半。
    """
    i0, j0 = _cell(lat, lon)
    half = int(radius_deg / GRID_RES)
    i_lo, i_hi = max(0, i0 - half), min(NLAT, i0 + half + 1)
    rows = np.arange(i_lo, i_hi)
    cols = np.arange(j0 - half, j0 + half + 1) % NLON

    lat_g = LATS[rows][:, None]
    lon_g = LONS[cols][None, :]
    dlat = (lat_g - lat) * 111.0
    dlon = (lon_g - lon + 180.0) % 360.0 - 180.0
    dlon = dlon * 111.0 * np.cos(np.radians(lat))
    r2 = dlat ** 2 + dlon ** 2
    g = (1.0 + r2 / (d_km ** 2)) ** (-q)
    s = g.sum()
    if s <= 0:
        return
    idx = np.ix_(rows, cols)
    rate[idx] = rate[idx] + total * g / s


_singleton: Optional[HazardModelV2] = None


def get_hazard_model_v2() -> HazardModelV2:
    global _singleton
    if _singleton is None:
        from .config import CACHE_DIR
        _singleton = HazardModelV2(str(CACHE_DIR))
    return _singleton
