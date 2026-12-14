"""
短临关注清单生成器 (24h / 72h 窗口)
================================================================
用途: 在 24/72 小时尺度上给出需要重点关注的区域排序, 供应急值守参考。
      输出是概率性关注度, 不是撤离指令, 也不能替代官方预警。

与每日预报 (generate_fp_forecast.py, 30天/7天) 的分工:
  - 本脚本聚焦 短临窗口 (72h/24h), 事件驱动、可每小时刷新
  - 依赖 CENC 第14数据源 (分钟级速报) — 中国区域 M3+ 当日即入目录
  - 信号源: ① 前震/震群序列加速  ② M²能量加权应力注入 (含CENC)
            ③ 第一性原理引擎短期概率 (Kostrov+Kanamori+G-R)

科学判据 (透明可审计):
  1. 序列活跃度 A = Σ exp(-age_hours/12)        (12h半衰期时间衰减)
  2. 能量项   E = M_max² / 25                   (与应力注入同标度)
  3. FP概率项 P = probability(M_char, 72h)      (长期危险性先验)
  4. 应力项   S = stress_7d[i,j] / 参考值        (近7天M²应力残留)
  imminent_score = 2.0·A + 3.0·E + 300·P + 0.5·S

⚠️ 本输出为概率性地震危险性评估, 非确定性预报; 撤离等应急决策
   请以中国地震局官方预警信息为准。

输出:
  data/predictions/tracking/{today}_imminent_alert.json
  data/predictions/tracking/{today}_imminent_alert.md
"""
import sys, json, math
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

PROJECT_DIR = Path(__file__).parent
TRACKING_DIR = PROJECT_DIR / "data" / "predictions" / "tracking"

CST = timezone(timedelta(hours=8))

# 临震窗口
W_24H = 1.0
W_72H = 3.0

# 中国区域 (CENC 权威区 + 撤离决策相关区)
CN_LAT = (18.0, 54.0)
CN_LON = (73.0, 135.0)

# 省份参考名 (报告展示)
PROVINCES = [
    ("新疆", 35, 50, 73, 97), ("西藏", 27, 37, 78, 100),
    ("青海", 32, 39, 89, 103), ("四川", 26, 35, 97, 109),
    ("云南", 21, 30, 97, 107), ("台湾", 21, 26, 119, 123),
    ("甘肃", 32, 43, 92, 109), ("内蒙古", 37, 53, 97, 127),
    ("河北/北京/天津", 36, 43, 113, 120), ("山西", 34, 41, 110, 115),
    ("宁夏", 35, 40, 104, 107), ("广东/广西", 20, 26, 104, 118),
    ("贵州", 24, 30, 103, 110), ("安徽/江苏", 30, 35, 114, 122),
]


def province_name(lat, lon):
    for name, a, b, c, d in PROVINCES:
        if a <= lat <= b and c <= lon <= d:
            return name
    return "中国及周边区域"


def hav_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2 +
         math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * R * math.asin(math.sqrt(min(1.0, a)))


def _to_utc_dt(ev):
    t = ev.get("time", 0)
    if isinstance(t, (int, float)) and t > 0:
        return datetime.utcfromtimestamp(t / 1000 if t > 1e11 else t)
    return None


def generate_imminent_alert():
    from backend.fetchers.usgs_fetcher import USGSFetcher
    from backend.fetchers.cenc_fetcher import CENCEFetcher, merge_event_catalogs
    from backend.core.first_principles_engine import get_first_principles_engine

    now_cst = datetime.now(CST)
    now_utc = datetime.utcnow()
    today_str = now_cst.strftime("%Y-%m-%d")

    print(f"[临震预警] 生成开始 {now_cst.isoformat(timespec='seconds')}")

    # ------------------------------------------------------------
    # 1. 拉取双目录 (CENC 分钟级速报 — 短临的命脉)
    # ------------------------------------------------------------
    usgs = USGSFetcher()
    cenc = CENCEFetcher()
    ev_usgs = usgs.fetch_events(min_magnitude=2.5, start_time=now_utc - timedelta(days=7))
    ev_cenc = cenc.fetch_events(min_magnitude=2.0, start_time=now_utc - timedelta(days=7))
    events = merge_event_catalogs(ev_usgs, ev_cenc)
    n_cn = sum(1 for e in events if cenc.is_china_event(e))
    print(f"  合并目录(近7天): {len(events)} 事件 (USGS {len(ev_usgs)} + CENC {len(ev_cenc)}, 中国区 {n_cn})")
    if not events:
        print("  ⚠ 目录为空, 退出")
        return None

    # ------------------------------------------------------------
    # 2. 重建 7 天应力场 (含 CENC 事件, M²加权高斯扩散)
    # ------------------------------------------------------------
    stress7 = usgs.events_to_stress_grid(events)
    stress_ref = max(np.percentile(stress7[stress7 > 0], 90) if np.any(stress7 > 0) else 1.0, 1e-6)

    # ------------------------------------------------------------
    # 3. FP 引擎短期概率
    # ------------------------------------------------------------
    eng = get_first_principles_engine()
    m_char = eng.characteristic_magnitude()
    p72 = eng.probability(5.0, W_72H)   # 网格 72h M≥5 概率
    p24 = eng.probability(5.0, W_24H)

    # ------------------------------------------------------------
    # 4. 序列簇识别 + 临震评分 (中国区域)
    # ------------------------------------------------------------
    i0, i1 = int((CN_LAT[0] + 90) / 0.5), int((CN_LAT[1] + 90) / 0.5)
    j0, j1 = int((CN_LON[0] + 180) / 0.5), int((CN_LON[1] + 180) / 0.5)

    # 网格聚合事件
    grid_events = {}
    for ev in events:
        dt = _to_utc_dt(ev)
        if dt is None:
            continue
        age_h = (now_utc - dt).total_seconds() / 3600.0
        if age_h > 24 * 7:
            continue
        i = int((ev["lat"] + 90) / 0.5)
        j = int((ev["lon"] + 180) / 0.5)
        if not (i0 <= i <= i1 and j0 <= j <= j1):
            continue
        g = grid_events.setdefault((i, j), [])
        g.append({"age_h": age_h, "mag": ev["magnitude"], "ev": ev})

    candidates = []
    for (i, j), evs in grid_events.items():
        n24 = sum(1 for x in evs if x["age_h"] <= 24)
        n72 = sum(1 for x in evs if x["age_h"] <= 72)
        m24 = max((x["mag"] for x in evs if x["age_h"] <= 24), default=0.0)
        m72 = max(x["mag"] for x in evs)
        # 簇触发判据: 24h 内 M≥3, 或 72h 内 ≥2 次 M≥3.5, 或 72h 内 M≥4.5 (单发强信号)
        if not (m24 >= 3.0 or (n72 >= 2 and m72 >= 3.5) or m72 >= 4.5):
            continue
        # 评分四项
        A = sum(math.exp(-x["age_h"] / 12.0) for x in evs)          # 序列活跃度
        E = (m24 if m24 > 0 else m72) ** 2 / 25.0                    # 能量项
        P = float(p72[i, j])                                         # FP 72h 概率
        S = float(stress7[i, j]) / stress_ref                        # 应力项
        score = 2.0 * A + 3.0 * E + 300.0 * P + 0.5 * S
        # 24h/72h 主余震条件概率估计 (经验 Omori 型: 主震后短期跟随概率提升)
        base72 = float(eng.probability(max(m_char[i, j] - 1.0, 4.5), W_72H)[i, j])
        seq_boost = min(0.5, 0.10 * A + 0.15 * E)                    # 序列增强项 (封顶50%)
        p72_seq = min(0.95, base72 + seq_boost)
        p24_seq = p72_seq * (1.0 - math.exp(-24.0 / 72.0 * 1.5))     # 24h ≈ 41% of 72h
        candidates.append({
            "lat": round(float(eng.lats[i]), 2),
            "lon": round(float(eng.lons[j]), 2),
            "province": province_name(eng.lats[i], eng.lons[j]),
            "char_mag": round(float(m_char[i, j]), 1),
            "n24": n24, "n72": n72, "m24": round(m24, 1), "m72": round(m72, 1),
            "score": round(score, 2),
            "p24_base": round(float(p24[i, j]) * 100, 3),
            "p72_base": round(P * 100, 3),
            "p72_seq": round(p72_seq * 100, 2),
            "p24_seq": round(p24_seq * 100, 2),
            "stress7": round(S, 2),
        })

    candidates.sort(key=lambda c: c["score"], reverse=True)

    # 事件时间线 (每簇附最近 3 次事件)
    for c in candidates:
        i = int((c["lat"] + 90) / 0.5)
        j = int((c["lon"] + 180) / 0.5)
        evs = grid_events.get((i, j), [])
        recent = sorted(evs, key=lambda x: x["age_h"])[:3]
        c["recent_events"] = []
        for x in recent:
            dt_utc = _to_utc_dt(x["ev"])
            t_local = dt_utc.replace(tzinfo=timezone.utc).astimezone(CST) if dt_utc else None
            c["recent_events"].append({
                "time": t_local.strftime("%m-%d %H:%M") if t_local else "?",
                "mag": x["mag"],
                "place": x["ev"].get("place", ""),
                "source": x["ev"].get("source", "USGS"),
            })

    # ------------------------------------------------------------
    # 5. 分级 (评分 + 保守触发条件)
    # ------------------------------------------------------------
    for c in candidates:
        if c["m24"] >= 4.0 and c["score"] >= 6.0:
            c["level"], c["level_name"] = "RED", "🔴 红色关注"
        elif c["m24"] >= 3.5 or c["score"] >= 4.5:
            c["level"], c["level_name"] = "ORANGE", "🟠 橙色关注"
        elif c["m24"] >= 3.0 or c["n72"] >= 2:
            c["level"], c["level_name"] = "YELLOW", "🟡 黄色关注"
        else:
            c["level"], c["level_name"] = "BLUE", "⚪ 背景"
    candidates.sort(key=lambda c: ({"RED": 0, "ORANGE": 1, "YELLOW": 2, "BLUE": 3}[c["level"]],
                                   -c["score"]))

    result = {
        "alert_date": today_str,
        "generated_at": now_cst.isoformat(timespec="seconds"),
        "windows": {"imminent_24h": True, "short_72h": True},
        "catalog": {
            "usgs_7d": len(ev_usgs), "cenc_7d": len(ev_cenc),
            "merged_7d": len(events), "china_7d": n_cn,
            "cenc_freshness": "分钟级速报目录",
        },
        "disclaimer": "概率性地震危险性评估(非确定性预报); 特征震级为50年最大预期; "
                      "撤离等应急决策请以中国地震局官方预警为准",
        "china_imminent": candidates,
        "score_formula": "score = 2.0*Σexp(-age/12h) + 3.0*Mmax²/25 + 300*P_fp72h + 0.5*S7d",
    }

    # ------------------------------------------------------------
    # 6. Markdown 报告
    # ------------------------------------------------------------
    def lvl_order(c):
        return {"RED": 0, "ORANGE": 1, "YELLOW": 2, "BLUE": 3}[c["level"]]

    md = []
    md.append(f"# ⏰ 临震预警速报 ({today_str})")
    md.append("")
    md.append(f"**生成时间**: {now_cst.strftime('%Y-%m-%d %H:%M')} 北京时间 | "
              f"**窗口**: 24h / 72h | **目录**: USGS {len(ev_usgs)} + CENC {len(ev_cenc)} "
              f"(中国区 {n_cn} 事件, 分钟级速报)")
    md.append("")
    md.append("> ⚠️ 本报告为**概率性地震危险性评估**, 非确定性预报。"
              "序列增强概率为经验估计 (Omori 型衰减 + 主震能量标度)。"
              "**撤离等应急决策请以中国地震局官方预警为准。**")
    md.append("")
    if candidates:
        md.append("## 🇨🇳 中国区域临震关注清单 (按等级/评分排序)")
        md.append("")
        md.append("| 等级 | 区域 | 坐标 | 近24h | 近72h | M_max(24h) | "
                  "24h序列概率 | 72h序列概率 | 特征震级 | 应力 | 评分 |")
        md.append("|------|------|------|-------|-------|------------|"
                  "------------|------------|----------|------|------|")
        for c in candidates[:20]:
            md.append(
                f"| {c['level_name']} | {c['province']} | ({c['lat']},{c['lon']}) "
                f"| {c['n24']}次 | {c['n72']}次 | M{c['m24']} "
                f"| {c['p24_seq']}% | {c['p72_seq']}% | M{c['char_mag']} "
                f"| {c['stress7']} | {c['score']} |")
        md.append("")
        md.append("### 各簇近 3 次事件 (最新在前为时间线参考)")
        md.append("")
        for c in candidates[:10]:
            ev_line = " → ".join(f"{e['time']} M{e['mag']}[{e['source']}]"
                                 for e in c["recent_events"]) or "(无)"
            md.append(f"- **{c['province']}** ({c['lat']},{c['lon']}) {c['level_name']}: {ev_line}")
    else:
        md.append("## 🇨🇳 中国区域: 当前无临震序列簇")
        md.append("")
        md.append("近 7 天中国区域无满足触发判据的地震序列 (24h 内 M≥3 / "
                  "72h 内 ≥2 次 M≥3.5 / 72h 内 M≥4.5)。")

    # 全球 M≥7 72h 背景关注 (Top3, 长期危险性格局)
    md.append("")
    md.append("## 🌍 全球 M≥7 72h 背景关注 (Top 3, 长期危险性格局)")
    md.append("")
    prob72_g = eng.probability(7.0, W_72H)
    flat = prob72_g.ravel()
    top = np.argpartition(flat, -3)[-3:]
    top = top[np.argsort(flat[top])[::-1]]
    for idx in top:
        i, j = int(idx) // eng.nlon, int(idx) % eng.nlon
        md.append(f"- ({eng.lats[i]:.2f}, {eng.lons[j]:.2f}) "
                  f"特征 M{m_char[i, j]:.1f} | 72h 概率 {prob72_g[i, j]*100:.3f}% "
                  f"(30天参考 {eng.probability(7.0, 30)[i, j]*100:.3f}%)")

    md.append("")
    md.append("---")
    md.append(f"*评分公式: {result['score_formula']}*")

    # ------------------------------------------------------------
    # 7. 保存
    # ------------------------------------------------------------
    TRACKING_DIR.mkdir(parents=True, exist_ok=True)
    json_path = TRACKING_DIR / f"{today_str}_imminent_alert.json"
    md_path = TRACKING_DIR / f"{today_str}_imminent_alert.md"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    print(f"  中国区域簇: {len(candidates)} 个 "
          f"(红 {sum(1 for c in candidates if c['level']=='RED')} / "
          f"橙 {sum(1 for c in candidates if c['level']=='ORANGE')} / "
          f"黄 {sum(1 for c in candidates if c['level']=='YELLOW')})")
    print(f"  已保存: {json_path.name} / {md_path.name}")
    return result


if __name__ == "__main__":
    generate_imminent_alert()
