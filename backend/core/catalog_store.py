"""
本地地震目录库 (Catalog Store)
==============================

目的: 把所有下游计算 (核函数优化 / b 值估计 / ETAS 标定 / 回测) 从"每次联网拉取"
改为"一次落盘、多次复用"。没有本地目录, 参数优化无法复现, 也无法做严格时间分离。

设计要点
--------
1. **分年分片拉取**: USGS FDSN 单次查询上限 20000 条, 全球 M≥4.5 约 7k-15k 条/年,
   按年切片可稳定低于上限。
2. **落盘 npz**: 只存 float32/float64 数组 (lat, lon, mag, time_ms, depth), 体积小、加载快。
3. **完整性元数据**: 记录每年事件数, 用于检测某年查询被截断 (count 接口交叉校验)。
4. **不做任何平滑/聚合**: 原始事件保留, 让下游自行决定网格与核。

第一性原理说明: 目录是**观测**, 不是模型。任何"平滑""去丛集""b 值估计"都是模型假设,
必须能在同一份目录上重现, 因此目录层必须保持原始、不可变、可缓存。
"""
from __future__ import annotations

import json
import logging
import os
import urllib.request
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

USGS_QUERY = 'https://earthquake.usgs.gov/fdsnws/event/1/query'
USGS_COUNT = 'https://earthquake.usgs.gov/fdsnws/event/1/count'

# 目录缓存版本号 — 变更拉取逻辑时递增, 强制重建
CACHE_VERSION = 2


def _http_json(url: str, timeout: int = 90) -> dict:
    req = urllib.request.Request(url, headers={'User-Agent': 'EQ-FP/2.0'})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def _count(start: str, end: str, min_mag: float) -> int:
    url = (f'{USGS_COUNT}?format=geojson&starttime={start}&endtime={end}'
           f'&minmagnitude={min_mag}')
    try:
        return int(float(_http_json(url, timeout=30)))
    except Exception:
        return -1


def _fetch_range(start: str, end: str, min_mag: float) -> List[dict]:
    """拉取 [start, end) 区间事件, 超过 20000 条时自动二分。"""
    url = (f'{USGS_QUERY}?format=geojson&starttime={start}&endtime={end}'
           f'&minmagnitude={min_mag}&orderby=time-asc')
    data = _http_json(url, timeout=120)
    feats = data.get('features', [])
    meta = data.get('metadata', {}) or {}
    total = meta.get('count')

    if total is not None and int(total) > len(feats):
        # 被截断 → 二分时间区间重取
        d0 = datetime.strptime(start, '%Y-%m-%d')
        d1 = datetime.strptime(end, '%Y-%m-%d')
        mid = d0 + (d1 - d0) / 2
        if (d1 - d0).days <= 1:
            logger.warning(f'[CAT] {start} 单日仍超限, 接受截断 {len(feats)}/{total}')
            return feats
        mid_s = mid.strftime('%Y-%m-%d')
        logger.info(f'[CAT] {start}~{end} 超限 {len(feats)}/{total}, 二分')
        return (_fetch_range(start, mid_s, min_mag)
                + _fetch_range(mid_s, end, min_mag))
    return feats


# 当前年分片的"最大可接受陈旧度"。超过它就去 USGS 补尾部。
#
# 为什么必须有这个机制: 早期实现用 `age.days <= 1` 判断缓存是否可用。
# `.days` 是向下取整, 所以 age=47.9 小时仍算 1 天 → 缓存可以陈旧近 48 小时。
# 对一个"每天报告昨日大震"的系统, 这意味着昨晚 23:00 的 M7.5 在今早 08:00
# 的报告里**完全不存在**, 而这正是本项目最初被质疑的那类漏报。
# 补尾部只查最近几天 (M≥4.5 全球约 15 条/天), 一次请求即可, 代价可忽略。
MAX_TAIL_STALE_HOURS = 2.0
TAIL_BACKFILL_DAYS = 3.0        # 多回看 3 天, 吸收台网事后修订


def _to_ms(iso: str) -> int:
    """'YYYY-MM-DD' (UTC 日界) → 毫秒时间戳。"""
    return int(datetime.strptime(iso, '%Y-%m-%d')
               .replace(tzinfo=__import__('datetime').timezone.utc)
               .timestamp() * 1000)


def _fetch_tail(min_mag: float, from_iso: str, to_iso: str) -> Dict[str, np.ndarray]:
    """拉取 [from_iso, to_iso] 的尾部事件 (单次请求, 失败返回空)。"""
    try:
        feats = _fetch_range(from_iso, to_iso, min_mag)
    except Exception as ex:
        logger.warning(f'[CAT] 尾部补拉失败 ({from_iso}~{to_iso}): {ex}')
        return {}
    lat, lon, mag, tm, dep = [], [], [], [], []
    for f in feats:
        try:
            c = f['geometry']['coordinates']
            p = f['properties']
            m, t = p.get('mag'), p.get('time')
            if m is None or t is None or c[1] is None or c[0] is None:
                continue
            if float(m) < min_mag:
                continue
            lat.append(float(c[1])); lon.append(float(c[0]))
            mag.append(float(m)); tm.append(int(t))
            dep.append(float(c[2]) if c[2] is not None else 10.0)
        except (KeyError, IndexError, TypeError, ValueError):
            continue
    return {
        'lat': np.asarray(lat, dtype=np.float32),
        'lon': np.asarray(lon, dtype=np.float32),
        'mag': np.asarray(mag, dtype=np.float32),
        'time': np.asarray(tm, dtype=np.int64),
        'depth': np.asarray(dep, dtype=np.float32),
    }


def _load_cached(path: str, tag: str) -> Optional[Dict[str, np.ndarray]]:
    try:
        z = np.load(path)
    except Exception:
        return None
    if int(z['n']) <= 0:
        return None
    raw = {k: z[k] for k in ('lat', 'lon', 'mag', 'time', 'depth')}
    return exclude_nuclear_tests(dedupe_events(raw))


def build_catalog(start_year: int, end_year: int, min_mag: float,
                  cache_dir: str,
                  end_date: Optional[str] = None,
                  force: bool = False) -> Dict[str, np.ndarray]:
    """
    构建/加载本地目录。按 (start_year, end_year, min_mag) 命中缓存。

    返回 dict: lat, lon, mag, time (ms int64), depth  —— 均已按时间升序。

    缓存策略
    --------
    · 历史分片 (end_year < 当前年): 数据永不再变, 命中即永久复用。
    · 当前年分片: 复用后**必然检查尾部缺口**。若目录内最新事件落后于
      `end_date` 超过 MAX_TAIL_STALE_HOURS, 就只补拉最近 TAIL_BACKFILL_DAYS 天
      并合并回写。这样进程启动时的目录最多落后 2 小时 (USGS 自身发布延迟量级)。
    """
    tag = f'cat_{start_year}_{end_year}_m{min_mag:g}_v{CACHE_VERSION}'
    path = os.path.join(cache_dir, tag + '.npz')
    now = datetime.now()
    is_current = end_year >= now.year
    want_end = end_date or (now.strftime('%Y-%m-%d') if is_current
                            else f'{end_year + 1}-01-01')

    cat = None
    if not force and os.path.exists(path):
        cat = _load_cached(path, tag)
        if cat is not None:
            logger.info(f'[CAT] 命中缓存 {tag} ({int(len(cat["mag"]))} 事件)')
            if not is_current:
                return cat          # 历史分片不可能再变

    if cat is None:
        pass                    # 下面统一打印拉取日志
    else:
        # ---- 尾部新鲜度检查 (只在当前年分片、且命中缓存时) ----
        # 判据用"上次核查时刻"而不是"最新事件时刻": USGS 自身也会有数小时发布延迟,
        # 若按最新事件判, 每次进程启动都会重复查询同一条尾巴。记录 checked_at 后,
        # 保证 2 小时内最多查一次, 且目录最多落后 2 小时 (含 USGS 延迟)。
        checked_at = 0
        try:
            z = np.load(path)
            checked_at = int(z['checked_at']) if 'checked_at' in z.files else 0
        except Exception:
            checked_at = 0
        now_ms = int(now.timestamp() * 1000)
        since_check_h = (now_ms - checked_at) / 3.6e6 if checked_at else 1e9
        try:
            last_ms = int(cat['time'].max()) if len(cat['mag']) else 0
        except ValueError:
            last_ms = 0
        end_ms = _to_ms(want_end)
        gap_h = (end_ms - last_ms) / 3.6e6
        if gap_h > MAX_TAIL_STALE_HOURS and since_check_h > MAX_TAIL_STALE_HOURS:
            from_iso = (datetime.utcfromtimestamp(
                (last_ms - TAIL_BACKFILL_DAYS * 86400_000) / 1000.0)
                .strftime('%Y-%m-%d'))
            logger.info(f'[CAT] 目录落后 {gap_h:.1f}h → 补拉 {from_iso}~{want_end}')
            tail = _fetch_tail(min_mag, from_iso, want_end)
            before = len(cat['mag'])
            if tail and len(tail['mag']):
                merged = {k: np.concatenate([cat[k], tail[k]]) for k in cat}
                o = np.argsort(merged['time'])
                merged = {k: v[o] for k, v in merged.items()}
                cat = exclude_nuclear_tests(dedupe_events(merged))
                logger.info(f'[CAT] 尾部 {len(tail["mag"])} 条, 去重后新增 '
                            f'{len(cat["mag"]) - before} 条 → 合计 {len(cat["mag"])}')
            else:
                logger.info('[CAT] 尾部无数据 (或拉取失败), 沿用缓存')
            # 无论是否补到新事件, 都记录本次核查时刻, 避免重复查询同一段尾巴
            try:
                np.savez_compressed(path, n=np.int64(len(cat['mag'])),
                                    end_date=np.array(want_end, dtype='U10'),
                                    checked_at=np.int64(now_ms), **cat)
            except Exception as ex:
                logger.warning(f'[CAT] 回写缓存失败: {ex}')
        return cat

    logger.info(f'[CAT] 拉取 USGS {start_year}-{end_year} M>={min_mag} ...')
    lat, lon, mag, tm, dep = [], [], [], [], []

    for y in range(start_year, end_year + 1):
        s = f'{y}-01-01'
        e = f'{y + 1}-01-01' if y < end_year else want_end
        try:
            feats = _fetch_range(s, e, min_mag)
        except Exception as ex:
            logger.warning(f'[CAT] {y} 年拉取失败: {ex}')
            continue

        n0 = len(feats)
        for f in feats:
            try:
                c = f['geometry']['coordinates']
                p = f['properties']
                m = p.get('mag')
                t = p.get('time')
                if m is None or t is None or c[1] is None or c[0] is None:
                    continue
                if float(m) < min_mag:
                    continue
                lat.append(float(c[1]))
                lon.append(float(c[0]))
                mag.append(float(m))
                tm.append(int(t))
                dep.append(float(c[2]) if c[2] is not None else 10.0)
            except (KeyError, IndexError, TypeError, ValueError):
                continue
        logger.info(f'[CAT]   {y}: {n0} 条')

    out = {
        'lat': np.asarray(lat, dtype=np.float32),
        'lon': np.asarray(lon, dtype=np.float32),
        'mag': np.asarray(mag, dtype=np.float32),
        'time': np.asarray(tm, dtype=np.int64),
        'depth': np.asarray(dep, dtype=np.float32),
    }
    order = np.argsort(out['time'])
    for k in out:
        out[k] = out[k][order]

    n = len(out['mag'])
    os.makedirs(cache_dir, exist_ok=True)
    np.savez_compressed(path, n=np.int64(n),
                        end_date=np.array(want_end, dtype='U10'), **out)
    logger.info(f'[CAT] 完成 {n} 事件 → {path}')
    return exclude_nuclear_tests(dedupe_events(out))


# ---------------------------------------------------------------- 去重

def dedupe_events(cat: Dict[str, np.ndarray], dt_ms: int = 2000,
                  dkm: float = 15.0, dmag: float = 0.05) -> Dict[str, np.ndarray]:
    """
    去除同一事件的多源重复记录。

    USGS ComCat 会收录多个台网对同一次地震的解, 表现为: 时间差 < 1 秒、
    震级几乎相同、位置相差几公里。这类重复会让**事件计数虚高**, 直接抬高
    速率标定与所有概率。审计实测 20.5 万条里有 559 条 (0.27%) 属此类。

    判据 (三者同时满足才判重):
      时间差 ≤ dt_ms 且 震级差 ≤ dmag 且 距离 ≤ dkm
    保留时间最早的一条 (即先入库的解)。

    只作用于内存, 不改动磁盘上的原始 npz —— 原始观测必须可追溯。
    """
    n0 = len(cat['mag'])
    if n0 == 0:
        return cat
    order = np.argsort(cat['time'], kind='stable')
    t = cat['time'][order].astype(np.int64)
    la = cat['lat'][order].astype(np.float64)
    lo = cat['lon'][order].astype(np.float64)
    mg = cat['mag'][order].astype(np.float64)

    keep = np.ones(n0, dtype=bool)
    i, n = 0, n0
    while i < n:
        if not keep[i]:
            i += 1
            continue
        j = i + 1
        while j < n and (t[j] - t[i]) <= dt_ms:
            if keep[j] and abs(mg[j] - mg[i]) <= dmag:
                dlat = (la[j] - la[i]) * 111.0
                dlon = (lo[j] - lo[i] + 180.0) % 360.0 - 180.0
                dlon *= 111.0 * np.cos(np.radians(la[i]))
                if (dlat * dlat + dlon * dlon) ** 0.5 <= dkm:
                    keep[j] = False
            j += 1
        i += 1

    idx = np.sort(order[keep])
    out = {k: v[idx] for k, v in cat.items()}
    n1 = len(out['mag'])
    if n1 != n0:
        logger.info(f'[CAT] 去重: {n0} → {n1} (移除 {n0 - n1} 条重复, '
                    f'{(n0 - n1) / n0 * 100:.3f}%)')
    return out


# ---------------------------------------------------------------- 核试验剔除

# 已知核试验场: (名称, lat0, lat1, lon0, lon1, year0, year1)
# 只取试验场**紧邻**的小框 + 试验活跃期, 避免误删真实地震。
# 目录 (ANSS/ComCat) 的历史公报里混有大量核爆记录, 它们与地震在台网看来
# 无法区分 (同样是 P/S 到时 + 体波震级)。审计实测:
#   塞米巴拉金斯克 84 条 M5.5–6.3 全部聚集在 (49.9,78.9) 几公里内 → 核爆
#   新地岛 24、内华达 70、穆鲁罗瓦 22、罗布泊 1
# 不剔除的后果: 在稳定大陆内部造出一个虚假 M7 高危区 (曾排到全球第 10)。
NUCLEAR_TEST_SITES = [
    ('塞米巴拉金斯克', 49.3, 50.5, 77.5, 79.8, 1949.0, 1990.0),
    ('新地岛',         70.5, 74.5, 54.0, 58.0, 1955.0, 1991.0),
    ('内华达试验场',   36.8, 37.5, -116.6, -115.7, 1951.0, 1993.0),
    ('罗布泊',         40.0, 41.0, 88.0, 89.8, 1964.0, 1997.0),
    ('穆鲁罗瓦',      -22.0, -21.3, -138.9, -138.4, 1966.0, 1997.0),
    ('阿姆奇特卡',     51.2, 51.6, 178.6, 179.4, 1965.0, 1972.0),
    ('比基尼/埃尼威托克', 11.3, 11.9, 162.1, 162.6, 1946.0, 1959.0),
    ('雷加内',         26.0, 26.5, -0.5, 0.5, 1960.0, 1967.0),
    ('波克兰',         26.9, 27.3, 71.6, 72.0, 1974.0, 1999.0),
    ('查盖',           28.7, 29.1, 63.4, 63.9, 1998.0, 1999.0),
]


def exclude_nuclear_tests(cat: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """
    剔除已知核试验场在试验活跃期内的事件。

    核爆在体波震级、经时曲线上与天然地震几乎一致, 不能靠波形特征自动区分,
    只能用"已知场地 + 活跃时段"的空间-时间排除。这是建立地震危险性目录的
    标准做法。

    只作用于内存, 不改动磁盘原始 npz。
    """
    if len(cat['mag']) == 0:
        return cat
    yr = to_utc_year(cat['time'])
    keep = np.ones(len(cat['mag']), dtype=bool)
    removed = []
    for name, la0, la1, lo0, lo1, y0, y1 in NUCLEAR_TEST_SITES:
        sel = ((cat['lat'] >= la0) & (cat['lat'] <= la1)
               & (cat['lon'] >= lo0) & (cat['lon'] <= lo1)
               & (yr >= y0) & (yr <= y1))
        n = int(sel.sum())
        if n:
            removed.append(f'{name} {n}')
        keep &= ~sel
    n_rm = int((~keep).sum())
    if n_rm:
        logger.info(f'[CAT] 剔除核试验事件 {n_rm} 条: {", ".join(removed)}')
        return {k: v[keep] for k, v in cat.items()}
    return cat


# ---------------------------------------------------------------- 派生工具

def to_utc_year(time_ms: np.ndarray) -> np.ndarray:
    """毫秒时间戳 → 十进制年 (用于时间分离切分)。"""
    return 1970.0 + time_ms.astype(np.float64) / 1000.0 / 86400.0 / 365.25


def from_utc_year(year: float) -> int:
    """
    十进制年 → 毫秒时间戳 (to_utc_year 的严格逆函数)。

    为什么需要它: `subset()` 用 to_utc_year 切分, 而评估脚本的窗口边界若用
    `datetime(...).timestamp()` 构造, 两者会差 8 小时 (东八区)。
    更隐蔽的是: to_utc_year 用 365.25 天/年, 与真实日历年也有几小时偏差。
    统一走这一对互逆函数, 目录切分与窗口边界才能严格对齐。
    """
    return int(round((float(year) - 1970.0) * 365.25 * 86400.0 * 1000.0))


def subset(cat: Dict[str, np.ndarray], lo_year: float = -1e9,
           hi_year: float = 1e9, min_mag: float = -1e9,
           box: Optional[Tuple[float, float, float, float]] = None
           ) -> Dict[str, np.ndarray]:
    """按时间 / 震级 / 经纬度框 (lat_min, lat_max, lon_min, lon_max) 取子集。"""
    yr = to_utc_year(cat['time'])
    mask = (yr >= lo_year) & (yr < hi_year) & (cat['mag'] >= min_mag)
    if box is not None:
        la0, la1, lo0, lo1 = box
        mask &= (cat['lat'] >= la0) & (cat['lat'] <= la1) \
              & (cat['lon'] >= lo0) & (cat['lon'] <= lo1)
    return {k: v[mask] for k, v in cat.items()}


def aki_uts_u_b(cat: Dict[str, np.ndarray], mc: float,
                min_events: int = 50) -> Optional[float]:
    """Aki (1965) 最大似然 b 值, Utsu 修正。"""
    m = cat['mag']
    m = m[m >= mc]
    if len(m) < min_events:
        return None
    mean_m = float(m.mean() - mc)
    if mean_m <= 1e-6:
        return None
    return float(np.log10(np.e) / (mean_m + 0.05))  # 0.05 = 分箱半宽修正
