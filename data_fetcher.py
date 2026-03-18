"""
股票技术分析系统 - 数据获取模块
通过 Tushare Pro 获取 A 股和港股的日线、小时线行情数据。
"""

import logging
import os
from datetime import datetime, timedelta
from typing import List, Optional, Tuple

import pandas as pd
import tushare as ts

from config import DataConfig, DEFAULT_CONFIG
from utils import (
    Market, Interval,
    normalize_symbol,
    to_ts_code,
    from_ts_code,
    format_date,
    standardize_tushare_df,
    TUSHARE_DAILY_MAP, TUSHARE_MIN_MAP, TUSHARE_HK_DAILY_MAP,
)

logger = logging.getLogger(__name__)


def _load_token() -> str:
    """
    加载 Tushare token，优先级:
    1. 环境变量 TUSHARE_TOKEN
    2. .env 文件
    3. tushare 本地缓存 (ts.set_token 设置过的)
    """
    token = os.environ.get("TUSHARE_TOKEN", "").strip()
    if token:
        return token

    # 尝试从 .env 文件读取
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("TUSHARE_TOKEN="):
                    token = line.split("=", 1)[1].strip()
                    if token:
                        return token

    return ""


def _get_pro_api():
    """获取 Tushare Pro API 实例"""
    token = _load_token()
    if not token:
        raise RuntimeError(
            "未找到 Tushare token。请设置环境变量 TUSHARE_TOKEN 或在 .env 文件中配置。"
        )
    # set_token 全局设置，pro_bar() 等 SDK 函数需要
    ts.set_token(token)
    return ts.pro_api(token)


class DataFetcher:
    """行情数据获取器，基于 Tushare Pro"""

    def __init__(self, config: Optional[DataConfig] = None):
        self.config = config or DEFAULT_CONFIG.data
        self._pro = None
        self._stock_basic_cache: Optional[pd.DataFrame] = None
        self._hk_basic_cache: Optional[pd.DataFrame] = None

    @property
    def pro(self):
        if self._pro is None:
            self._pro = _get_pro_api()
        return self._pro

    # ----------------------------------------------------------
    # 公共入口
    # ----------------------------------------------------------

    def fetch(
        self,
        symbol: str,
        market: str,
        interval: str,
    ) -> pd.DataFrame:
        """
        获取指定股票的行情数据，返回列名已标准化的 DataFrame。
        """
        market = Market.validate(market)
        interval = Interval.validate(interval)
        ts_code = to_ts_code(symbol, market)

        if market == Market.A_SHARE:
            if interval == Interval.DAILY:
                return self._fetch_a_daily(ts_code)
            else:
                return self._fetch_a_hourly(ts_code)
        else:
            if interval == Interval.DAILY:
                return self._fetch_hk_daily(ts_code)
            else:
                return self._fetch_hk_hourly(ts_code)

    def fetch_stock_name(self, symbol: str, market: str) -> str:
        """获取股票中文名称"""
        market = Market.validate(market)
        try:
            if market == Market.A_SHARE:
                return self._get_a_share_name(symbol)
            else:
                return self._get_hk_name(symbol)
        except Exception as e:
            logger.warning(f"获取股票名称失败: {e}")
            return normalize_symbol(symbol, market)

    # ----------------------------------------------------------
    # A 股日线 (使用 pro_bar 支持复权)
    # ----------------------------------------------------------

    def _fetch_a_daily(self, ts_code: str) -> pd.DataFrame:
        """获取 A 股日线数据"""
        end = format_date(datetime.now())
        start = format_date(
            datetime.now() - timedelta(days=self.config.daily_lookback_days)
        )

        try:
            df = self.pro.daily(
                ts_code=ts_code,
                start_date=start,
                end_date=end,
            )
        except Exception as e:
            raise RuntimeError(f"获取 {ts_code} 日线数据失败: {e}") from e

        if df is None or df.empty:
            raise ValueError(f"股票 {ts_code} 日线数据为空，请检查代码是否正确")

        return standardize_tushare_df(df, TUSHARE_DAILY_MAP)

    # ----------------------------------------------------------
    # A 股小时线
    # ----------------------------------------------------------

    def _fetch_a_hourly(self, ts_code: str) -> pd.DataFrame:
        """获取 A 股 60 分钟线数据"""
        end_dt = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        start_dt = (
            datetime.now() - timedelta(days=self.config.hourly_lookback_days)
        ).strftime("%Y-%m-%d %H:%M:%S")

        try:
            df = self.pro.stk_mins(
                ts_code=ts_code,
                freq="60min",
                start_date=start_dt,
                end_date=end_dt,
            )
        except Exception as e:
            raise RuntimeError(
                f"获取 {ts_code} 小时线数据失败 (stk_mins 需要 5000 积分): {e}"
            ) from e

        if df is None or df.empty:
            raise ValueError(f"股票 {ts_code} 小时线数据为空")

        return standardize_tushare_df(df, TUSHARE_MIN_MAP)

    # ----------------------------------------------------------
    # 港股日线
    # ----------------------------------------------------------

    def _fetch_hk_daily(self, ts_code: str) -> pd.DataFrame:
        """获取港股日线数据"""
        end = format_date(datetime.now())
        start = format_date(
            datetime.now() - timedelta(days=self.config.daily_lookback_days)
        )

        try:
            df = self.pro.hk_daily(
                ts_code=ts_code,
                start_date=start,
                end_date=end,
            )
        except Exception as e:
            raise RuntimeError(f"获取港股 {ts_code} 日线数据失败: {e}") from e

        if df is None or df.empty:
            raise ValueError(
                f"港股 {ts_code} 日线数据为空（hk_daily 需要 2000 积分）"
            )

        return standardize_tushare_df(df, TUSHARE_HK_DAILY_MAP)

    # ----------------------------------------------------------
    # 港股小时线
    # ----------------------------------------------------------

    def _fetch_hk_hourly(self, ts_code: str) -> pd.DataFrame:
        """获取港股 60 分钟线数据"""
        end_dt = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        start_dt = (
            datetime.now() - timedelta(days=self.config.hourly_lookback_days)
        ).strftime("%Y-%m-%d %H:%M:%S")

        try:
            df = self.pro.hk_mins(
                ts_code=ts_code,
                freq="60min",
                start_date=start_dt,
                end_date=end_dt,
            )
        except Exception as e:
            raise RuntimeError(
                f"获取港股 {ts_code} 小时线数据失败: {e}"
            ) from e

        if df is None or df.empty:
            raise ValueError(f"港股 {ts_code} 小时线数据为空")

        return standardize_tushare_df(df, TUSHARE_MIN_MAP)

    # ----------------------------------------------------------
    # 股票名称（支持中文）
    # ----------------------------------------------------------

    def _get_a_share_name(self, symbol: str) -> str:
        if self._stock_basic_cache is None:
            try:
                self._stock_basic_cache = self.pro.stock_basic(
                    exchange="",
                    list_status="L",
                    fields="ts_code,symbol,name",
                )
            except Exception:
                # 积分不足时降级
                return normalize_symbol(symbol, Market.A_SHARE)

        code = normalize_symbol(symbol, Market.A_SHARE)
        ts_code = to_ts_code(symbol, Market.A_SHARE)
        row = self._stock_basic_cache[
            self._stock_basic_cache["ts_code"] == ts_code
        ]
        if not row.empty:
            return str(row.iloc[0]["name"])
        return code

    def _get_hk_name(self, symbol: str) -> str:
        if self._hk_basic_cache is None:
            try:
                self._hk_basic_cache = self.pro.hk_basic()
            except Exception:
                return normalize_symbol(symbol, Market.HK)

        ts_code = to_ts_code(symbol, Market.HK)
        row = self._hk_basic_cache[
            self._hk_basic_cache["ts_code"] == ts_code
        ]
        if not row.empty:
            return str(row.iloc[0]["name"])
        return normalize_symbol(symbol, Market.HK)

    # ----------------------------------------------------------
    # 按名称搜索
    # ----------------------------------------------------------

    def search_by_name(
        self,
        name: str,
        market: Optional[str] = None,
    ) -> List[Tuple[str, str, str]]:
        """
        根据股票中文名称模糊搜索，返回匹配结果列表。

        Returns
        -------
        list of (code, stock_name, market)
        """
        results: List[Tuple[str, str, str]] = []

        markets_to_search = (
            [Market.validate(market)] if market else [Market.A_SHARE, Market.HK]
        )

        for mkt in markets_to_search:
            try:
                if mkt == Market.A_SHARE:
                    results.extend(self._search_a_share(name))
                else:
                    results.extend(self._search_hk(name))
            except Exception as e:
                logger.warning(f"搜索 {mkt} 市场失败: {e}")

        return results[:10]

    def _search_a_share(self, name: str) -> List[Tuple[str, str, str]]:
        if self._stock_basic_cache is None:
            try:
                self._stock_basic_cache = self.pro.stock_basic(
                    exchange="",
                    list_status="L",
                    fields="ts_code,symbol,name",
                )
            except Exception as e:
                logger.warning(f"获取 A 股列表失败 (可能积分不足): {e}")
                return []

        mask = self._stock_basic_cache["name"].str.contains(name, na=False)
        matched = self._stock_basic_cache[mask].head(10)
        return [
            (row["symbol"], row["name"], Market.A_SHARE)
            for _, row in matched.iterrows()
        ]

    def _search_hk(self, name: str) -> List[Tuple[str, str, str]]:
        if self._hk_basic_cache is None:
            try:
                self._hk_basic_cache = self.pro.hk_basic()
            except Exception as e:
                logger.warning(f"获取港股列表失败 (可能积分不足): {e}")
                return []

        mask = self._hk_basic_cache["name"].str.contains(name, na=False)
        matched = self._hk_basic_cache[mask].head(10)
        results = []
        for _, row in matched.iterrows():
            code = str(row["ts_code"]).replace(".HK", "")
            results.append((code, row["name"], Market.HK))
        return results


def fetch_all_intervals(
    symbol: str,
    market: str,
    intervals: list[str],
    config: Optional[DataConfig] = None,
) -> dict[str, pd.DataFrame]:
    """
    批量获取多个周期的数据。
    """
    fetcher = DataFetcher(config)
    result: dict[str, pd.DataFrame] = {}
    for interval in intervals:
        try:
            df = fetcher.fetch(symbol, market, interval)
            result[interval] = df
            logger.info(f"成功获取 {symbol} {interval} 数据: {len(df)} 条")
        except Exception as e:
            logger.warning(f"获取 {symbol} {interval} 数据失败: {e}")
    return result
