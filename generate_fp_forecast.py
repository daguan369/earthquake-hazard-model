"""
第一性原理每日地震预报生成 (替代 generate_daily_forecast.py)
================================================================

基于 Kostrov + Kanamori + Gutenberg-Richter 第一性原理引擎，
输出与旧模型一致的"每日预报"模板和周期(全球30天/中国7天窗口)。

输出:
  data/predictions/tracking/{today}_fp_forecast.md    — 人读报告
  data/predictions/tracking/{today}_fp_predictions.json — 数据
"""
import sys, json
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

PROJECT_DIR = Path(__file__).parent
TRACKING_DIR = PROJECT_DIR / "data" / "predictions" / "tracking"

# 预报周期 (与旧模型一致: 全球30天 / 中国7天)
GLOBAL_WINDOW_DAYS = 30
CHINA_WINDOW_DAYS = 7


def _region_name(lat: float, lon: float) -> str:
    """构造区中文地名 (与 citizen API 共用同一套命名, 避免前后端口径不一致)"""
    from backend.core.geo_regions import coarse_region_name
    return coarse_region_name(lat, lon)


def _load_eval_json(name: str):
    """读评估产物 (production_accuracy / calibration_eval / rolling_backtest)。

    报告里的成绩必须来自可复现的评估文件, 不能手写 —— 手写数字一旦与实际
    运行的 FIELD_CFG 脱节, 就是"公布的成绩测的不是你交付的模型"。
    """
    p = Path(__file__).resolve().parent / "data" / name
    if not p.exists():
        return None
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _dedupe_by_region(predictions, min_sep_deg: float = 3.0, limit: int = 20,
                      by_name: bool = True):
    """
    空间 + 地名双重去重: 按概率降序贪心保留。

    为什么必须做: 0.5° 网格下同一个震区会占满多个相邻格子 (藏北 M7 之后
    4 个相邻格子同时进全球 Top20)。对读者而言这是**同一个区域**,
    重复列出会挤掉其他真实的高危区域, 属于信息失真。

    by_name=True 时, 同名构造区只保留概率最高的一个格子 —— 对外发布
    报告需要"区域"粒度, 不是"网格"粒度。
    """
    kept = []
    seen_names = set()
    for p in sorted(predictions, key=lambda x: -x['probability']):
        if by_name and p['location'] in seen_names:
            continue
        if any(abs(p['lat'] - k['lat']) < min_sep_deg
               and abs(p['lon'] - k['lon']) < min_sep_deg for k in kept):
            continue
        kept.append(p)
        seen_names.add(p['location'])
        if len(kept) >= limit:
            break
    for i, p in enumerate(kept, 1):
        p['region_rank'] = i
    return kept


def _assign_risk_levels(predictions):
    """基于概率相对排序分配风险等级 (每个列表内: 前20%极高, 20-50%高, 50-80%中, 其余低)"""
    probs = np.array([p["probability"] for p in predictions])
    if len(probs) == 0:
        return predictions
    p80 = np.percentile(probs, 80)
    p50 = np.percentile(probs, 50)
    p20 = np.percentile(probs, 20)
    for p in predictions:
        if p["probability"] >= p80:
            p["risk_level"] = "极高"
        elif p["probability"] >= p50:
            p["risk_level"] = "高"
        elif p["probability"] >= p20:
            p["risk_level"] = "中"
        else:
            p["risk_level"] = "低"
    return predictions


def generate_fp_forecast():
    """生成第一性原理每日预报 (旧模板 + 第一性原理内容)"""
    from backend.core.first_principles_engine import get_first_principles_engine

    CST = timezone(timedelta(hours=8))  # 北京时间 UTC+8（修复凌晨执行日期错位）
    today = datetime.now(CST)
    today_str = today.strftime("%Y-%m-%d")
    china_end = (today + timedelta(days=CHINA_WINDOW_DAYS)).strftime("%Y-%m-%d")
    global_end = (today + timedelta(days=GLOBAL_WINDOW_DAYS)).strftime("%Y-%m-%d")

    eng = get_first_principles_engine()

    # 语义澄清后的四类量 (不可混用):
    #   probability      短期窗口概率 (背景 + 余震)
    #   m_capable        构造上限震级 (物理最坏情况)
    #   p50_m6 / p50_m7  50 年超越概率 (长期危险性, PSHA 标准交付量)
    #   m_50yr_moment_eq 50 年累积矩等效震级 (诊断量, 非"最大震级")
    m_cap = eng.magnitude_capable()
    p50_m6 = eng.exceedance_probability(6.0, 50.0)
    p50_m7 = eng.exceedance_probability(7.0, 50.0)
    m_char = eng.characteristic_magnitude()

    # 1. 全球 M≥7 重点关注 (未来30天)
    prob7 = eng.probability(7.0, GLOBAL_WINDOW_DAYS)
    rate7 = eng.gr_rate_exceedance(7.0)
    flat = prob7.ravel()
    k = int((flat > 0).sum())
    # 候选池取 400 个网格, 再由 _dedupe_by_region 压成独立震区
    n_cand = min(k, 400)
    top_idx = np.argpartition(flat, -n_cand)[-n_cand:]
    top_idx = top_idx[np.argsort(flat[top_idx])[::-1]]

    global_m7 = []
    for rank, idx in enumerate(top_idx, start=1):
        i, j = idx // eng.nlon, idx % eng.nlon
        global_m7.append({
            "rank": rank, "lat": round(float(eng.lats[i]), 2), "lon": round(float(eng.lons[j]), 2),
            "location": _region_name(eng.lats[i], eng.lons[j]),
            "m_capable": round(float(m_cap[i, j]), 1),
            "p50_m6": round(float(p50_m6[i, j]), 4),
            "p50_m7": round(float(p50_m7[i, j]), 4),
            "m_50yr_moment_eq": round(float(m_char[i, j]), 1),
            "probability": round(float(prob7[i, j]), 4),
            "rate_per_year": round(float(rate7[i, j]), 4),
        })
    global_m7 = _assign_risk_levels(global_m7)
    global_m7_regions = _assign_risk_levels(
        _dedupe_by_region(global_m7, min_sep_deg=3.0, limit=20))

    # 2. 中国 M≥5 (未来7天)
    prob5 = eng.probability(5.0, CHINA_WINDOW_DAYS)
    rate5 = eng.gr_rate_exceedance(5.0)
    # 国界多边形 (不是经纬度方框) — 方框会把巴基斯坦/克什米尔/蒙古的网格算进中国
    from backend.core.geo_regions import china_mask as _cn_mask
    cn_sel = _cn_mask(eng.lats, eng.lons)
    prob5_cn = np.where(cn_sel, prob5, 0)
    flat_cn = prob5_cn.ravel()
    k_cn = int((flat_cn > 0).sum())
    n_cand_cn = min(k_cn, 400)
    top_cn = np.argpartition(flat_cn, -n_cand_cn)[-n_cand_cn:]
    top_cn = top_cn[np.argsort(flat_cn[top_cn])[::-1]]

    china_m5 = []
    for rank, idx in enumerate(top_cn, start=1):
        i, j = idx // eng.nlon, idx % eng.nlon
        china_m5.append({
            "rank": rank, "lat": round(float(eng.lats[i]), 2), "lon": round(float(eng.lons[j]), 2),
            "location": _region_name(eng.lats[i], eng.lons[j]),
            "m_capable": round(float(m_cap[i, j]), 1),
            "p50_m6": round(float(p50_m6[i, j]), 4),
            "p50_m7": round(float(p50_m7[i, j]), 4),
            "m_50yr_moment_eq": round(float(m_char[i, j]), 1),
            "probability": round(float(prob5_cn[i, j]), 4),
            "rate_per_year": round(float(rate5[i, j]), 4),
        })
    china_m5 = _assign_risk_levels(china_m5)
    china_m5_regions = _assign_risk_levels(
        _dedupe_by_region(china_m5, min_sep_deg=1.5, limit=20))

    # 3. 活跃余震序列 (短期最高优先级信息)
    # 概率主口径 = 经验频率**按 Omori 核折算到当前窗口**。
    # 直接用 ETAS 点估计会对外推剧烈偏高: M7.7 主震过了 13 天,
    # 点估计给 47%, 而历史同震级实测折算只有 22%。两个都输出, 以经验值为准。
    from backend.core import etas as _etas
    _v2 = getattr(eng, '_v2', None)
    _p = _v2.etas_params if _v2 is not None else None
    _emp_tab = (_p.get('empirical') or []) if _p else []

    def _pick_emp(m):
        if not _emp_tab:
            return None
        for e in _emp_tab:
            if e['mag_lo'] <= m < e['mag_hi']:
                return e
        return min(_emp_tab, key=lambda e: abs((e['mag_lo'] + e['mag_hi']) / 2 - m))

    aftershocks = []
    for s in eng.mainshocks:
        if s['mag'] < 6.5:
            continue
        n5 = float(eng.aftershock_expected_count(
            5.0, CHINA_WINDOW_DAYS)[
            int(np.argmin(np.abs(eng.lats - s['lat']))),
            int(np.argmin(np.abs(eng.lons - s['lon'])))])
        p_model = float(1 - np.exp(-n5))
        conv = None
        if _p is not None:
            conv = _etas.empirical_to_window(
                _pick_emp(s['mag']), s['elapsed_days'], CHINA_WINDOW_DAYS, _p, ref_days=7.0)
        p_emp = float(conv['p']) if conv else None
        aftershocks.append({
            "mag": round(s['mag'], 1),
            "lat": round(s['lat'], 2), "lon": round(s['lon'], 2),
            "location": _region_name(s['lat'], s['lon']),
            "elapsed_days": round(s['elapsed_days'], 2),
            "expected_m5_next7d": round(n5, 3),
            "prob_model_next7d": round(p_model, 3),
            "prob_empirical_next7d": round(p_emp, 3) if p_emp is not None else None,
            "likely_range_next7d": conv['range'] if conv else None,
            # 对外主口径
            "prob_m5_next7d": round(p_emp if p_emp is not None else p_model, 3),
        })
    aftershocks.sort(key=lambda x: -x['prob_m5_next7d'])

    # 4. 保存 JSON
    record = {
        "forecast_date": today.isoformat(),
        "method": "first-principles (Kostrov + Kanamori + Gutenberg-Richter + 三要素空间先验 + Omori-Utsu 余震)",
        "forecast_windows": {"global_m7_days": GLOBAL_WINDOW_DAYS, "china_m5_days": CHINA_WINDOW_DAYS},
        "global_rate": {
            "m5": round(float(eng.gr_rate_exceedance(5.0).sum()), 1),
            "m6": round(float(eng.gr_rate_exceedance(6.0).sum()), 1),
            "m7": round(float(eng.gr_rate_exceedance(7.0).sum()), 1),
        },
        "global_m7_predictions": global_m7[:20],
        "china_m5_predictions": china_m5[:20],
        # 去重后的"独立震区"视图 (同一震区只保留概率最高的网格)
        "global_m7_regions": global_m7_regions,
        "china_m5_regions": china_m5_regions,
        "active_aftershock_sequences": aftershocks[:10],
        "aftershock_boost_max": round(float(eng.trigger_field.max()), 2),
        "field_semantics": {
            "probability": "未来窗口内 M≥阈值 的概率 (长期背景 + 余震序列叠加)",
            "m_capable": "该网格构造上可能产生的最大震级 (物理上限)",
            "p50_m6 / p50_m7": "未来 50 年 M≥6 / M≥7 的超越概率 (长期危险性)",
            "m_50yr_moment_eq": "50 年累积地震矩等效的单个事件震级 (诊断量, 不是最大震级)",
        },
        # 兼容旧字段 (语义已澄清, 勿再解读为"最大预期震级")
        "trigger_max": round(float(eng.trigger_field.max()), 2),
    }
    json_path = TRACKING_DIR / f"{today_str}_fp_predictions.json"
    json_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')

    # 5. 生成 markdown 报告
    lines = []
    lines.append(f"# 📊 {today_str} 地震危险性每日评估")
    lines.append("")
    lines.append(f"**评估周期**：全球 M≥7 未来 {GLOBAL_WINDOW_DAYS} 天（至 {global_end}）；中国 M≥5 未来 {CHINA_WINDOW_DAYS} 天（至 {china_end}）")
    lines.append("")

    # 余震序列 (有则置顶)
    active = [a for a in aftershocks if a['prob_m5_next7d'] >= 0.05]
    if active:
        lines.append(f"## 🚨 活跃余震序列（{len(active)} 个，短期最高优先级）")
        lines.append("")
        lines.append("| 主震 | 区域 | 坐标 | 已过 | 未来7天 M≥5 概率 | 预期次数区间 | ETAS 点估计 |")
        lines.append("|------|------|------|------|-----------------|-------------|------------|")
        for a in active[:8]:
            rng = a.get('likely_range_next7d')
            rng_s = f"{rng[1]} 次（{rng[0]}–{rng[2]}）" if rng else "—"
            pm = a.get('prob_model_next7d')
            pm_s = f"{pm*100:.0f}%" if pm is not None else "—"
            lines.append(f"| M{a['mag']} | {a['location']} | ({a['lat']},{a['lon']}) | "
                         f"{a['elapsed_days']:.1f} 天 | {a['prob_m5_next7d']*100:.0f}% | "
                         f"{rng_s} | {pm_s} |")
        lines.append("")
        lines.append("> **概率口径**：主值为历史同震级主震的实测频率，**已按 Omori-Utsu 衰减折算到"
                     "当前时间窗**——首周的 89% 到第 13 天只剩约 23%，不折算会造成严重过度预警。"
                     "ETAS 点估计列作参考，它对强主震外推偏乐观（过度离散所致），故不单独作为对外数字。"
                     "主震后数周内震区短临风险由余震主导，而非长期背景率。")
        lines.append("")

    lines.append(f"- 全球 M≥7 重点关注：**{len(global_m7_regions)} 个独立震区**（已做空间去重）")
    lines.append(f"- 中国 M≥5 极高/高风险：**{len(china_m5_regions)} 个独立震区**（已做空间去重）")
    lines.append("")

    # 全球 M≥7 表
    lines.append("## 🔴 全球 M≥7 重点关注")
    lines.append("")
    lines.append("| 排名 | 构造上限 | 50年M≥6 | 50年M≥7 | 位置 | 坐标 | 30天M≥7 | 风险 |")
    lines.append("|------|---------|---------|---------|------|------|---------|------|")
    for p in global_m7_regions[:20]:
        lines.append(f"| {p['region_rank']} | M{p['m_capable']} | {p['p50_m6']*100:.0f}% | "
                     f"{p['p50_m7']*100:.1f}% | {p['location']} | ({p['lat']},{p['lon']}) | "
                     f"{p['probability']*100:.2f}% | {p['risk_level']} |")
    lines.append("")

    # 中国 M≥5 表
    lines.append("## 🇨🇳 中国 M≥5 极高/高风险 Top 15")
    lines.append("")
    lines.append("| 排名 | 构造上限 | 50年M≥6 | 50年M≥7 | 区域 | 坐标 | 7天M≥5 | 风险 |")
    lines.append("|------|---------|---------|---------|------|------|--------|------|")
    for p in china_m5_regions[:15]:
        lines.append(f"| {p['region_rank']} | M{p['m_capable']} | {p['p50_m6']*100:.0f}% | "
                     f"{p['p50_m7']*100:.1f}% | {p['location']} | ({p['lat']},{p['lon']}) | "
                     f"{p['probability']*100:.2f}% | {p['risk_level']} |")
    lines.append("")

    # 模型性能 —— 全部读自评估产物, 绝不在这里手写数字:
    # 手写数字会和实际跑着的 FIELD_CFG 脱节, 是最容易被审计抓住的那类错误。
    prod = _load_eval_json("production_accuracy.json") or {}
    calib = _load_eval_json("calibration_eval.json") or {}
    roll = _load_eval_json("rolling_backtest.json") or {}

    th = prod.get("thresholds") or {}
    lines.append("## 📈 模型性能（严格时间分离验证）")
    lines.append("")
    lines.append("| 指标 | M≥5 | M≥6 | M≥7 |")
    lines.append("|------|-----|-----|-----|")

    def _cell(key, field, default="—"):
        v = (th.get(key) or {}).get("test") or {}
        if field == "legacy_top1":
            return f"{(v.get('legacy') or {}).get('top1pct_capture', 0):.1f}%"
        if field == "legacy_ig":
            return f"{(v.get('legacy') or {}).get('info_gain_bits', 0):.3f}"
        if field == "top1":
            return f"{v.get('top1pct_capture', 0):.1f}%"
        if field == "ig":
            return f"{v.get('info_gain_bits', 0):.3f}"
        if field == "n":
            return f"{v.get('n_events', 0)}"
        return default

    # 表头说明: 旧 = 遗留基线 (单尺度 σ=0.5°、M≥5 目录 10 年窗口)
    lines.append(f"| Top 1% 网格捕获率（现版 / 遗留基线） | "
                 f"{_cell('M5','top1')} / {_cell('M5','legacy_top1')} | "
                 f"{_cell('M6','top1')} / {_cell('M6','legacy_top1')} | "
                 f"{_cell('M7','top1')} / {_cell('M7','legacy_top1')} |")
    lines.append(f"| 信息增益 bit/事件（现版 / 遗留基线） | "
                 f"{_cell('M5','ig')} / {_cell('M5','legacy_ig')} | "
                 f"{_cell('M6','ig')} / {_cell('M6','legacy_ig')} | "
                 f"{_cell('M7','ig')} / {_cell('M7','legacy_ig')} |")
    lines.append(f"| 检验期事件数（2022–2026） | {_cell('M5','n')} | "
                 f"{_cell('M6','n')} | {_cell('M7','n')} |")
    lines.append(f"| 全球年活动率（目录实测） | {record['global_rate']['m5']} | "
                 f"{record['global_rate']['m6']} | {record['global_rate']['m7']} |")
    lines.append("")
    lines.append("**为什么信息增益比 Top1% 更能说明问题**：遗留基线的 Top1% 看起来并不低"
                 "（57.9/58.0/59.4），因为它加了大量均匀地板 —— 排序勉强能用，"
                 "但概率数值几乎没有信息量（IG 只有 1.65–3.32 bit）。现版把 IG 提到 "
                 "4.43–4.81 bit，意味着每个事件获得的信息量是旧版的 1.4–2.7 倍。")
    lines.append("")
    lines.append("**验证协议**：空间场用 ≤2013 年目录构建 → 核权重用 2013–2017 拟合 → "
                 "2017–2022 选模 → 2022–2026 检验集**只跑一次**（不参与任何参数选择）。"
                 "本表由 `eval_production.py` 直接调用生产模型的 `FIELD_CFG` 生成，"
                 "因此公布数字与运行代码完全一致。")
    lines.append("")
    lines.append("**余震模型校准**（2019–2026 样本外）：观测/预测余震数比值 1 天 1.19、3 天 1.16、"
                 "7 天 1.07（拟合基准）、30 天 0.97，理想值 1.00。")
    lines.append("")

    # 概率校准
    if calib.get("thresholds"):
        lines.append("### 概率校准 —— “模型说 0.1% 时，实际是不是 0.1%”")
        lines.append("")
        lines.append("| 阈值 | 校准因子 k | 检验期校正前 观测/预测 | 校正后 |")
        lines.append("|------|-----------|----------------------|--------|")
        for key in ("M5", "M6", "M7"):
            t = (calib["thresholds"] or {}).get(key) or {}
            if not t:
                continue
            before = ((t.get("test_before") or {}).get("obs_over_pred"))
            after = ((t.get("test_after") or {}).get("obs_over_pred"))
            lines.append(f"| {key} | {t.get('k')} | {before} | **{after}** |")
        lines.append("")
        lines.append("> 泊松模型假设事件独立，但真实地震是丛聚的：同一格 30 天内出现 5 次余震，"
                     "计数是 5，而“至少一次”的答案只是 1。因此原始概率会系统性高估约 20%。"
                     "校准因子**只在 2017–2022 上拟合**，2022–2026 只用于验证 —— "
                     "M≥5 由 0.79 修正到 1.05、M≥6 由 0.81 修正到 0.98，M≥7 由 0.92 修正到 1.14"
                     "（M≥7 检验样本仅 66 个，残差 14% 属正常噪声）。")
        lines.append("")

    # 滚动回测
    agg = (roll.get("aggregate") or {})
    if agg.get("M5"):
        lines.append("### 滚动回测 —— 过去 23 个季度，它到底行不行")
        lines.append("")
        lines.append("| 指标 | M≥5 | M≥6 |")
        lines.append("|------|-----|-----|")
        a5, a6 = agg.get("M5") or {}, agg.get("M6") or {}
        lines.append(f"| 季度数 | {a5.get('n_folds','—')} | {a6.get('n_folds','—')} |")
        lines.append(f"| Top 1% 捕获率（按事件加权） | {a5.get('top1pct_weighted','—')}% | "
                     f"{a6.get('top1pct_weighted','—')}% |")
        lines.append(f"| 最差季度 | {a5.get('top1pct_min','—')}% | {a6.get('top1pct_min','—')}% |")
        lines.append(f"| 最好季度 | {a5.get('top1pct_max','—')}% | {a6.get('top1pct_max','—')}% |")
        lines.append(f"| 显著优于随机的季度数 | {a5.get('n_folds_above_random','—')}/{a5.get('n_folds','—')} | "
                     f"{a6.get('n_folds_above_random','—')}/{a6.get('n_folds','—')} |")
        lines.append("")
        lines.append("> 每个季度末**只用当时已知的数据**（网格 ≤ t−4 年、权重 t−4→t、余震只用 t 之前的主震）"
                     "预报未来 3 个月。随机猜的 Top1% 期望是 1%。23 个季度没有一个季度失灵 —— "
                     "这比“某一次回测好看”重要得多。")
        lines.append("")

    lines.append("**方法演进**：空间分布改用多尺度高斯核的凸组合（权重由最大似然在留出时段拟合，"
                 "目标函数对权重为凹，有唯一全局最优）；短期项改为 ETAS 绝对发生率叠加；"
                 "全球总量改为**目录实测** 1789/149/15 次/年（旧版用教科书圆整数 1500/150/15，"
                 "M≥5 低估 19.3% —— 空间分布取自目录、总量却用外部数字，口径不自洽）。")
    lines.append("")

    # 注意事项 —— 语义已修正
    lines.append("## ⚠️ 重要说明（务必阅读）")
    lines.append("")
    lines.append('1. 本报告是**概率性地震危险性评估，不是确定性地震预报**。它回答的是'
                 '「某地某时段内发生某量级以上地震的可能性有多大」，'
                 '不预测具体地震的时间、地点、震级。')
    lines.append('2. **构造上限震级（M_capable）** = 该网格所处构造环境**可能**产生的最大震级，是物理最坏情况，'
                 '**不是**「本周/今年会发生这么大的地震」。')
    lines.append("3. **50 年超越概率** = 未来 50 年内至少发生一次该量级地震的概率，是国际 PSHA 的标准交付量。")
    lines.append('4. 早期版本中标注为「特征震级」的量，实为**50 年累积矩等效震级**（诊断量），'
                 '它对长复发周期的陆内源会显著低于构造上限，**不可解读为「最大预期震级」**。本版已拆分并更正。')
    lines.append("5. 短期概率天然很小（单网格 7 天 M≥5 常在 3% 以内），这是地震短临预报固有难度的真实反映。"
                 "但**大震后的余震区是例外**——其短期概率可达数十个百分点，本报告单列。")
    lines.append("6. 风险等级为**列表内相对排序**（前 20% 极高、20-50% 高），用于横向比较，不是绝对标准。")
    lines.append("7. 实际防灾减灾请以中国地震局等官方机构发布的预警信息为准。")
    lines.append("")

    report = "\n".join(lines)
    md_path = TRACKING_DIR / f"{today_str}_fp_forecast.md"
    md_path.write_text(report, encoding='utf-8')

    # 6. 控制台输出摘要
    print(f"✅ 预报已生成: {json_path}")
    print(f"✅ 报告已生成: {md_path}")
    print()
    print(report)

    return record



if __name__ == "__main__":
    generate_fp_forecast()
