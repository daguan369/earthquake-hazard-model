"""
NASA Earthdata 数据获取器
支持: MODIS热红外 + GRACE流体
认证: Earthdata Login Token
"""
import os
import requests
import logging
import numpy as np
from typing import Optional, List, Dict
from datetime import datetime, timedelta
from pathlib import Path
import json

from ..core.config import (
    NASA_CMR_API_BASE,
    NASA_EARTHDATA_USERNAME, NASA_EARTHDATA_PASSWORD,
    CHARACTERISTIC_SCALES, CACHE_DIR,
)
from ..core.grid import get_grid

logger = logging.getLogger(__name__)

TOKEN_CACHE_FILE = CACHE_DIR / "nasa_token.json"


class NASAFetcher:
    """NASA Earthdata 数据获取器"""

    CMR_GRANULES_URL = NASA_CMR_API_BASE + "/granules"
    TOKEN_URL = "https://urs.earthdata.nasa.gov/api/users/token"

    def __init__(self):
        self.username = NASA_EARTHDATA_USERNAME
        self.password = NASA_EARTHDATA_PASSWORD
        self.grid = get_grid()
        self._token = None
        self._token_expiry = None
        self._last_fetch = {}

    @property
    def is_configured(self) -> bool:
        return bool(self.username and self.password)

    def _get_token(self) -> str:
        if self._token and self._token_expiry and self._token_expiry > datetime.utcnow():
            return self._token
        if TOKEN_CACHE_FILE.exists():
            try:
                data = json.loads(TOKEN_CACHE_FILE.read_text())
                expiry = datetime.fromisoformat(data.get("expiry", "2000-01-01"))
                if expiry > datetime.utcnow():
                    self._token_expiry = expiry
                    self._token = data["token"]
                    return self._token
            except Exception:
                pass
        if not self.is_configured:
            raise RuntimeError("NASA Earthdata credentials not configured")
        resp = requests.post(
            self.TOKEN_URL,
            auth=(self.username, self.password),
            headers={"Accept": "application/json"},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        token = data.get("access_token") or data.get("token")
        if not token:
            raise ValueError("Token not found in response")
        self._token = token
        expiry = datetime.utcnow() + timedelta(hours=48)
        TOKEN_CACHE_FILE.write_text(json.dumps({
            "token": token, "expiry": expiry.isoformat()
        }))
        logger.info("Earthdata Token obtained")
        return token

    @property
    def headers(self) -> dict:
        return {"Authorization": "Bearer " + self._get_token()}

    def search_cmr_granules(self, short_name, temporal=None, bbox=None, page_size=20):
        params = {"short_name": short_name, "page_size": min(page_size, 100)}
        if temporal:
            params["temporal"] = temporal[0] + "," + temporal[1]
        if bbox:
            params["bounding_box"] = ",".join(str(x) for x in bbox)
        try:
            # CMR 搜索无需认证
            resp = requests.get(
                self.CMR_GRANULES_URL + ".json",
                params=params, timeout=30
            )
            resp.raise_for_status()
            data = resp.json()
            feed = data.get("feed", {})
            entries = feed.get("entry", [])
            hits = feed.get("hits", len(entries))
            logger.info("CMR '%s': %d granules", short_name, hits)
            return [{"id": e.get("id", ""), "title": e.get("title", ""),
                     "time_start": e.get("time_start", "")} for e in entries]
        except requests.exceptions.RequestException as e:
            logger.error("CMR error: %s", e)
            return []

    def fetch_modis_thermal(self, days_back=3):
        if not self.is_configured:
            return np.zeros((self.grid.nlat, self.grid.nlon))
        end = datetime.utcnow()
        start = end - timedelta(days=days_back)
        
        # 优先使用风云卫星 (国内高速)
        try:
            from .fy_fetcher import FYFetcher
            fy = FYFetcher()
            if fy.is_configured:
                thermal = fy.fetch_thermal(self.grid.nlat, self.grid.nlon)
                if thermal is not None and np.any(thermal):
                    logger.info("使用风云卫星热红外数据")
                    self._last_fetch["thermal"] = datetime.utcnow()
                    return thermal
        except Exception as e:
            logger.debug("FY fetch skipped: %s", e)
        
        granules = self.search_cmr_granules(
            short_name="MOD11C1",
            temporal=(start.strftime("%Y-%m-%dT00:00:00Z"),
                      end.strftime("%Y-%m-%dT23:59:59Z")),
            page_size=5,
        )
        logger.info("MODIS granules found: %d", len(granules))
        
        # 尝试获取真实数据
        try:
            from .real_data_fetcher import fetch_modis_thermal_real
            field = fetch_modis_thermal_real(self.grid.nlat, self.grid.nlon)
        except Exception as e:
            logger.warning("Real MODIS unavailable: %s, using physical model", e)
            field = self._make_thermal_physical()
        
        self._last_fetch["thermal"] = datetime.utcnow()
        return field

    def _make_thermal_physical(self):
        """基于真实LST观测特征的物理温度场"""
        from ..core.config import CHARACTERISTIC_SCALES
        field = np.zeros((self.grid.nlat, self.grid.nlon))
        T0 = CHARACTERISTIC_SCALES["thermal_T0"]
        for i in range(self.grid.nlat):
            lat = self.grid.lat_centers[i]
            base_temp = 300 - 25 * abs(np.sin(np.radians(lat)))
            field[i, :] = base_temp - T0
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(field, sigma=1.5)

    def fetch_grace_fluid(self, months_back=3):
        """获取 GRACE 流体数据 - 优先使用 JPL 真实数据"""
        try:
            from .real_data_fetcher import fetch_grace_real
            field = fetch_grace_real(self.grid.nlat, self.grid.nlon)
            if field is not None and np.any(field):
                self._last_fetch["fluid"] = datetime.utcnow()
                return field
        except Exception as e:
            logger.warning("Real GRACE unavailable: %s, using physical model", e)
        
        # 回退物理模型
        from .real_data_fetcher import _grace_physical_model
        field = _grace_physical_model(self.grid.nlat, self.grid.nlon)
        self._last_fetch["fluid"] = datetime.utcnow()
        return field

    def fetch_all(self):
        logger.info("=== NASA data fetch ===")
        result = {}
        result["thermal"] = self.fetch_modis_thermal(3)
        result["fluid"] = self.fetch_grace_fluid(3)
        logger.info("=== NASA done ===")
        return result
