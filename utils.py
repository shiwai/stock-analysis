"""
股票技术分析系统 - 工具函数
提供市场代码适配、数据校验等公用功能。
"""

from datetime import datetime
from typing import Optional

import pandas as pd


# ============================================================
# 市场类型枚举
# ============================================================

class Market:
    A_SHARE = "A"
    HK = "HK"

    VALID = {A_SHARE, HK}

    @staticmethod
    def validate(market: str) -> str:
        market = market.upper()
        if market not in Market.VALID:
            raise ValueError(f"不支持的市场类型: {market}，请使用 'A' 或 'HK'")
        return market


class Interval:
    DAILY = "1d"
    HOURLY = "1h"

    VALID = {DAILY, HOURLY}

    @staticmethod
    def validate(interval: str) -> str:
        interval = interval.lower()
        if interval not in Interval.VALID:
            raise ValueError(f"不支持的周期: {interval}，请使用 '1d' 或 '1h'")
        return interval


# ============================================================
# 代码格式化
# ============================================================

def normalize_a_share_symbol(symbol: str) -> str:
    """
    标准化 A 股代码为 6 位纯数字。
    支持输入: "600519", "sh600519", "SH600519", "600519.SH", "600519.SS"
    """
    symbol = symbol.strip().upper()
    for prefix in ("SH", "SZ", "BJ"):
        if symbol.startswith(prefix):
            symbol = symbol[len(prefix):]
    for suffix in (".SH", ".SZ", ".BJ", ".SS"):
        if symbol.endswith(suffix):
            symbol = symbol[: -len(suffix)]
    symbol = symbol.strip()
    if not symbol.isdigit() or len(symbol) != 6:
        raise ValueError(f"无效的 A 股代码: {symbol}，应为 6 位数字")
    return symbol


def normalize_hk_symbol(symbol: str) -> str:
    """
    标准化港股代码为纯数字（去前缀后缀）。
    支持输入: "00700", "700", "0700", "HK00700", "0700.HK"
    """
    symbol = symbol.strip().upper()
    for prefix in ("HK",):
        if symbol.startswith(prefix):
            symbol = symbol[len(prefix):]
    for suffix in (".HK",):
        if symbol.endswith(suffix):
            symbol = symbol[: -len(suffix)]
    symbol = symbol.strip()
    if not symbol.isdigit():
        raise ValueError(f"无效的港股代码: {symbol}，应为纯数字")
    return symbol.zfill(4)


def normalize_symbol(symbol: str, market: str) -> str:
    """统一适配股票代码（返回纯数字形式）"""
    market = Market.validate(market)
    if market == Market.A_SHARE:
        return normalize_a_share_symbol(symbol)
    else:
        return normalize_hk_symbol(symbol)


def to_yfinance_symbol(symbol: str, market: str) -> str:
    """
    将标准化代码转换为 yfinance 格式。

    A 股: 6xxxxx → 6xxxxx.SS (沪), 0xxxxx/3xxxxx/002xxx → xxxxxx.SZ (深)
    港股: 0700 → 0700.HK
    """
    market = Market.validate(market)
    symbol = normalize_symbol(symbol, market)

    if market == Market.A_SHARE:
        # 沪市: 6xx, 9xx 开头; 深市: 0xx, 1xx, 2xx, 3xx 开头
        if symbol.startswith(("6", "9")):
            return f"{symbol}.SS"
        else:
            return f"{symbol}.SZ"
    else:
        return f"{symbol}.HK"


def from_yfinance_symbol(yf_symbol: str) -> tuple[str, str]:
    """
    从 yfinance 格式解析出 (纯数字代码, 市场)。
    "600519.SS" → ("600519", "A")
    "0700.HK"  → ("0700", "HK")
    """
    if yf_symbol.endswith(".SS") or yf_symbol.endswith(".SZ"):
        return yf_symbol.split(".")[0], Market.A_SHARE
    elif yf_symbol.endswith(".HK"):
        return yf_symbol.split(".")[0], Market.HK
    else:
        return yf_symbol, Market.A_SHARE


# ============================================================
# 日期工具
# ============================================================

def format_date(dt: datetime, fmt: str = "%Y%m%d") -> str:
    return dt.strftime(fmt)


def format_datetime(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M:%S")


# ============================================================
# yfinance DataFrame 列名映射
# ============================================================

# yfinance 返回的列名 → 标准列名
YFINANCE_COLUMN_MAP = {
    "Open": "open",
    "Close": "close",
    "High": "high",
    "Low": "low",
    "Volume": "volume",
}


def standardize_yfinance_df(df: pd.DataFrame) -> pd.DataFrame:
    """将 yfinance 返回的 DataFrame 转换为标准格式"""
    df = df.copy()
    df.rename(columns=YFINANCE_COLUMN_MAP, inplace=True)

    # yfinance 的 DatetimeIndex → date 列
    if df.index.name == "Date" or df.index.name == "Datetime":
        df = df.reset_index()
        df.rename(columns={"Date": "date", "Datetime": "date"}, inplace=True)
    elif "Date" in df.columns:
        df.rename(columns={"Date": "date"}, inplace=True)
    elif "Datetime" in df.columns:
        df.rename(columns={"Datetime": "date"}, inplace=True)

    # 确保 date 列存在
    if "date" not in df.columns and df.index.dtype == "datetime64[ns]":
        df = df.reset_index()
        df.columns = ["date"] + list(df.columns[1:])

    # 去掉不需要的列
    keep_cols = ["date", "open", "close", "high", "low", "volume"]
    extra_cols = [c for c in df.columns if c in keep_cols]
    df = df[extra_cols]

    df["date"] = pd.to_datetime(df["date"])
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)

    return df


def validate_dataframe(df: Optional[pd.DataFrame], min_rows: int = 60) -> bool:
    """校验 DataFrame 是否有效且数据量足够"""
    if df is None or df.empty:
        return False
    if len(df) < min_rows:
        return False
    required = ["date", "open", "close", "high", "low", "volume"]
    for col in required:
        if col not in df.columns:
            return False
    return True


def clamp(value: float, min_val: float = 0.0, max_val: float = 100.0) -> float:
    """将数值限制在指定范围内"""
    return max(min_val, min(max_val, value))
