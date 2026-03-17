"""
股票技术分析系统 - 数据获取模块
通过 yfinance 获取 A 股和港股的日线、小时线行情数据。
"""

import logging
from datetime import datetime, timedelta
from typing import List, Optional, Tuple

import pandas as pd
import yfinance as yf

from config import DataConfig, DEFAULT_CONFIG
from utils import (
    Market, Interval,
    normalize_symbol,
    to_yfinance_symbol,
    from_yfinance_symbol,
    standardize_yfinance_df,
)

logger = logging.getLogger(__name__)


class DataFetcher:
    """行情数据获取器，基于 yfinance"""

    def __init__(self, config: Optional[DataConfig] = None):
        self.config = config or DEFAULT_CONFIG.data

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

        Parameters
        ----------
        symbol : str  股票代码（原始输入，内部自动转换为 yfinance 格式）
        market : str  "A" 或 "HK"
        interval : str  "1d" 或 "1h"

        Returns
        -------
        pd.DataFrame  标准化后的行情数据，按日期升序排列
        """
        market = Market.validate(market)
        interval = Interval.validate(interval)
        yf_symbol = to_yfinance_symbol(symbol, market)

        if interval == Interval.DAILY:
            return self._fetch_daily(yf_symbol)
        else:
            return self._fetch_hourly(yf_symbol)

    def fetch_stock_name(self, symbol: str, market: str) -> str:
        """获取股票名称"""
        market = Market.validate(market)
        yf_symbol = to_yfinance_symbol(symbol, market)
        try:
            ticker = yf.Ticker(yf_symbol)
            info = ticker.info
            # 优先 shortName，再 longName
            name = info.get("shortName") or info.get("longName") or yf_symbol
            return name
        except Exception as e:
            logger.warning(f"获取股票名称失败: {e}")
            return normalize_symbol(symbol, market)

    # ----------------------------------------------------------
    # 日线
    # ----------------------------------------------------------

    def _fetch_daily(self, yf_symbol: str) -> pd.DataFrame:
        """获取日线数据"""
        end = datetime.now()
        start = end - timedelta(days=self.config.daily_lookback_days)

        try:
            ticker = yf.Ticker(yf_symbol)
            df = ticker.history(
                start=start.strftime("%Y-%m-%d"),
                end=end.strftime("%Y-%m-%d"),
                interval="1d",
                repair=True,
            )
        except Exception as e:
            raise RuntimeError(f"获取 {yf_symbol} 日线数据失败: {e}") from e

        if df is None or df.empty:
            raise ValueError(f"股票 {yf_symbol} 日线数据为空，请检查代码是否正确")

        df = standardize_yfinance_df(df)
        return df

    # ----------------------------------------------------------
    # 小时线
    # ----------------------------------------------------------

    def _fetch_hourly(self, yf_symbol: str) -> pd.DataFrame:
        """获取 60 分钟线数据（yfinance 小时线最多回溯 730 天）"""
        end = datetime.now()
        # yfinance 1h 数据最多 730 天，取配置值和 730 的较小值
        lookback = min(self.config.hourly_lookback_days, 729)
        start = end - timedelta(days=lookback)

        try:
            ticker = yf.Ticker(yf_symbol)
            df = ticker.history(
                start=start.strftime("%Y-%m-%d"),
                end=end.strftime("%Y-%m-%d"),
                interval="1h",
                repair=True,
            )
        except Exception as e:
            raise RuntimeError(f"获取 {yf_symbol} 小时线数据失败: {e}") from e

        if df is None or df.empty:
            raise ValueError(f"股票 {yf_symbol} 小时线数据为空")

        df = standardize_yfinance_df(df)
        return df

    # ----------------------------------------------------------
    # 按名称搜索股票代码
    # ----------------------------------------------------------

    def search_by_name(
        self,
        name: str,
        market: Optional[str] = None,
    ) -> List[Tuple[str, str, str]]:
        """
        根据股票名称搜索，返回匹配结果列表。

        Parameters
        ----------
        name : str     股票名称关键词，如 "茅台"、"腾讯"、"moutai"
        market : str   限定市场 "A"/"HK"，为 None 时搜索所有

        Returns
        -------
        list of (code, stock_name, market)  如 [("600519", "KWEICHOW MOUTAI", "A")]
        """
        results: List[Tuple[str, str, str]] = []

        try:
            search = yf.Search(name, max_results=20)
            quotes = search.quotes if hasattr(search, 'quotes') else []
        except Exception as e:
            logger.warning(f"yfinance 搜索失败: {e}")
            return results

        for q in quotes:
            yf_sym = q.get("symbol", "")
            short_name = q.get("shortname") or q.get("longname") or yf_sym
            exchange = q.get("exchange", "")

            # 筛选 A 股和港股
            is_a_share = yf_sym.endswith(".SS") or yf_sym.endswith(".SZ")
            is_hk = yf_sym.endswith(".HK")

            if not is_a_share and not is_hk:
                continue

            code, mkt = from_yfinance_symbol(yf_sym)

            if market and Market.validate(market) != mkt:
                continue

            results.append((code, short_name, mkt))

        # 去重
        seen = set()
        deduped = []
        for item in results:
            if item[0] not in seen:
                seen.add(item[0])
                deduped.append(item)

        return deduped[:10]


def fetch_all_intervals(
    symbol: str,
    market: str,
    intervals: list[str],
    config: Optional[DataConfig] = None,
) -> dict[str, pd.DataFrame]:
    """
    批量获取多个周期的数据。

    Returns
    -------
    dict  键为 interval（如 "1d"），值为 DataFrame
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
