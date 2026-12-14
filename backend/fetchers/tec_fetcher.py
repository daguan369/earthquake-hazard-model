"""
电离层TEC (Total Electron Content) Fetcher v2
从CODE (欧洲定轨中心) FTP下载球谐系数IONEX，重建全球TEC网格

数据来源: ftp://ftp.aiub.unibe.ch/CODE/{year}/
文件格式: COD0OPSFIN_{year}DDD0000_01D_01H_GIM.ION.gz
物理量: TEC异常偏离 (TECU)
"""
import os, re, gzip, logging
import numpy as np
import urllib.request
from pathlib import Path
from datetime import datetime, timezone, timedelta

logger = logging.getLogger(__name__)

FTP_BASE = "ftp://ftp.aiub.unibe.ch/CODE"


class TECFetcher:
    """CODE球谐系数IONEX TEC获取器"""

    def __init__(self, cache_dir: str = "data/cache", nlat: int = 360, nlon: int = 720):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.nlat = nlat
        self.nlon = nlon
        self._tec_cache = None
        self._tec_cache_date = None

    def _find_latest(self, date: datetime = None):
        """在FTP目录中查找最新的 GIM.ION.gz"""
        if date is None:
            date = datetime.now(timezone.utc) - timedelta(days=1)
        year = date.year
        try:
            req = urllib.request.Request(f'{FTP_BASE}/{year}/')
            resp = urllib.request.urlopen(req, timeout=15)
            listing = resp.read().decode()
        except Exception as e:
            logger.error(f"[TEC] FTP列表失败: {e}")
            return None, None

        matches = []
        for line in listing.split('\n'):
            m = re.search(r'COD0OPSFIN_(\d{4})(\d{3})0000_01D_01H_GIM\.ION\.gz', line)
            if m:
                matches.append((int(m.group(1)), int(m.group(2)), m.group(0)))
        if not matches:
            logger.error("[TEC] 未找到GIM.ION.gz文件")
            return None, None
        matches.sort(key=lambda x: (x[0], x[1]))
        yr, doy, fname = matches[-1]
        url = f'{FTP_BASE}/{yr}/{fname}'
        cache_name = self.cache_dir / fname.replace('.gz', '')
        logger.info(f"[TEC] 最新IONEX: Y{yr} DOY{doy} ({fname})")
        return url, cache_name

    def _download(self, date: datetime = None):
        """下载IONEX (FTP→gzip解压→文本)"""
        url, cache_path = self._find_latest(date)
        if url is None:
            raise RuntimeError("IONEX文件不可用")
        if cache_path and cache_path.exists():
            mtime = datetime.fromtimestamp(cache_path.stat().st_mtime, tz=timezone.utc)
            if (datetime.now(timezone.utc) - mtime).total_seconds() < 86400:
                logger.info(f"[TEC] 缓存命中: {cache_path.name}")
                return cache_path.read_text(encoding='utf-8', errors='ignore')
        logger.info(f"[TEC] 下载: {url}")
        req = urllib.request.Request(url)
        resp = urllib.request.urlopen(req, timeout=45)
        raw = resp.read()
        text = gzip.decompress(raw).decode('utf-8', errors='ignore')
        cache_path.write_text(text, encoding='utf-8')
        logger.info(f"[TEC] 已缓存: {cache_path.name} ({len(text)//1024}KB)")
        return text

    def _parse_coefs(self, text: str):
        """解析球谐系数 → [(epoch_h, {(n,m): (Cnm,Snm)}), ...]"""
        lines = text.split('\n')
        max_deg, p_lat, p_lon = 15, 80.85, -72.82

        for i, line in enumerate(lines):
            if 'MAXIMUM DEGREE' in line:
                try: max_deg = int(line.split()[-1])
                except: pass
            if 'LATITUDE OF NORTH GEOMAGNETIC POLE' in line and i + 1 < len(lines):
                try:
                    p = lines[i + 1].split()
                    p_lat, p_lon = float(p[0]), float(p[1])
                except: pass

        epochs = []
        cur_epoch, cur_coef, in_data = None, {}, False

        for line in lines:
            m = re.search(r':\s+(\d{4})\s+(\d{2})\s+(\d{2})\s+(\d{2})\s+(\d{2})\s+(\d{2})', line)
            if m:
                if cur_coef and cur_epoch is not None:
                    epochs.append((cur_epoch, cur_coef))
                cur_epoch = int(m.group(4)) + int(m.group(5)) / 60.0
                cur_coef, in_data = {}, False
                continue
            if 'DEGREE' in line and 'ORDER' in line and 'VALUE' in line:
                in_data = True; continue
            if not in_data or cur_epoch is None:
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                n, m, val = int(parts[0]), int(parts[1]), float(parts[2])
                if m >= 0:
                    old_c, old_s = cur_coef.get((n, m), (0.0, 0.0))
                    cur_coef[(n, m)] = (val, old_s)
                else:
                    am = abs(m)
                    old_c, old_s = cur_coef.get((n, am), (0.0, 0.0))
                    cur_coef[(n, am)] = (old_c, val)
            except (ValueError, IndexError):
                continue

        if cur_coef and cur_epoch is not None:
            epochs.append((cur_epoch, cur_coef))
        logger.info(f"[TEC] 解析: {len(epochs)} epochs, max_deg={max_deg}")
        return epochs, max_deg, p_lat, p_lon

    def _reconstruct(self, coef: dict, max_deg: int,
                     pole_lat: float, pole_lon: float, epoch_h: float) -> np.ndarray:
        """球谐系数→TEC网格 (coarse 180×360 → zoom → full 360×720)"""
        nc, mc = 180, 360  # coarse grid
        lat_c = np.linspace(-90, 90, nc, dtype=np.float64)
        lon_c = np.linspace(-180, 180, mc, dtype=np.float64)
        LAT, LON = np.meshgrid(lat_c, lon_c, indexing='ij')

        # 地理→地磁
        lat_r = np.radians(LAT); lon_r = np.radians(LON)
        plr, pln_r = np.radians(pole_lat), np.radians(pole_lon)
        sin_b = np.clip(np.sin(lat_r) * np.sin(plr) +
                         np.cos(lat_r) * np.cos(plr) * np.cos(lon_r - pln_r), -1, 1)
        # Sun-fixed longitude
        lam_s = np.pi * (1.0 - epoch_h / 12.0)
        cos_lm = np.cos(lat_r) * np.sin(lon_r - pln_r)
        sin_lm = np.sin(lat_r) * np.cos(plr) - np.cos(lat_r) * np.sin(plr) * np.cos(lon_r - pln_r)
        s = np.arctan2(cos_lm, sin_lm) - lam_s

        # Legendre per latitude
        sin_b_row = sin_b[:, 0]
        P = self._plm(max_deg, sin_b_row)  # (15+1, 15+1, nc)

        tec = np.zeros((nc, mc), dtype=np.float64)
        for n in range(max_deg + 1):
            for m_val in range(n + 1):
                k = (n, m_val)
                if k not in coef:
                    continue
                Cnm, Snm = coef[k]
                if abs(Cnm) < 1e-10 and abs(Snm) < 1e-10:
                    continue
                Prow = P[n, m_val, :, np.newaxis]
                if m_val == 0:
                    tec += Cnm * Prow
                else:
                    tec += Prow * (Cnm * np.cos(m_val * s) + Snm * np.sin(m_val * s))

        from scipy.ndimage import zoom
        tec_fine = zoom(tec.astype(np.float32),
                         (self.nlat / nc, self.nlon / mc), order=1)
        return tec_fine

    def _plm(self, nmax: int, x: np.ndarray):
        """归一化缔合勒让德函数 P̃_nm(x) — shape (nmax+1, nmax+1, len(x))"""
        x = np.atleast_1d(x).astype(np.float64)
        nx = len(x)
        P = np.zeros((nmax + 1, nmax + 1, nx), dtype=np.float64)
        if nmax >= 0:
            P[0, 0] = 1.0
        x2 = x * x
        sqrt1mx2 = np.sqrt(np.maximum(1.0 - x2, 1e-30))
        for nn in range(1, nmax + 1):
            P[nn, nn] = np.sqrt((2.0 * nn + 1) / max(2 * nn, 1)) * sqrt1mx2 * P[nn - 1, nn - 1]
            if nn >= 1:
                P[nn, nn - 1] = np.sqrt(2.0 * nn + 1) * x * P[nn - 1, nn - 1]
            for m in range(nn - 1):
                a = (nn - m) * (nn + m)
                b = max((2 * nn - 3) * (2 * nn - 1), 1)
                c = max((nn - 1 + m) * (nn - 1 - m), 0)
                fac = np.sqrt((2 * nn + 1) * (2 * nn - 1) / a)
                fac2 = np.sqrt(c / b)
                P[nn, m] = fac * (x * P[nn - 1, m] - fac2 * P[nn - 2, m])
        return P

    def get_tec_field(self, max_age_hours: int = 24):
        """完整流程: FTP下载→解析球谐系数→重建TEC→异常场"""
        now = datetime.now(timezone.utc)
        if self._tec_cache is not None and self._tec_cache_date is not None:
            if (now - self._tec_cache_date).total_seconds() / 3600 < max_age_hours:
                logger.info(f"[TEC] 内存缓存命中")
                return self._tec_cache
        try:
            text = self._download()
            epochs, max_deg, p_lat, p_lon = self._parse_coefs(text)
            if not epochs:
                raise RuntimeError("未找到球谐系数")
            # 只用第一个epoch (00UT)，足够代表日特征
            epoch_h, coef = epochs[0]
            logger.info(f"[TEC] 重建TEC网格 (epoch={epoch_h:.1f}h, deg={max_deg})...")
            tec_grid = self._reconstruct(coef, max_deg, p_lat, p_lon, epoch_h)
            # 异常场
            gmean = float(np.mean(tec_grid))
            anom = tec_grid - gmean
            std = float(np.std(anom))
            if std > 0:
                anom = np.clip(anom / std, -3.0, 3.0)
            nz = int(np.count_nonzero(np.abs(anom) > 0.1))
            logger.info(f"[TEC] 完成: TEC=[{tec_grid.min():.0f},{tec_grid.max():.0f}] TECU, "
                        f"anom_nz={nz}, dmean={gmean:.1f}")
            self._tec_cache = anom.astype(np.float32)
            self._tec_cache_date = now
            return self._tec_cache
        except Exception as e:
            logger.error(f"[TEC] 失败: {e}")
            if self._tec_cache is not None:
                return self._tec_cache
            return np.zeros((self.nlat, self.nlon), dtype=np.float32)


def get_tec_fetcher():
    global _tec_fetcher
    if _tec_fetcher is None:
        from backend.core.config import GRID_RESOLUTION
        nlat = int(180 / GRID_RESOLUTION); nlon = int(360 / GRID_RESOLUTION)
        _tec_fetcher = TECFetcher(nlat=nlat, nlon=nlon)
    return _tec_fetcher


_tec_fetcher = None
