"""
股票技术分析系统 - 技术指标计算模块
所有指标仅使用截至当前时点的数据，不使用未来函数。
"""

from typing import Dict, Any, Optional

import numpy as np
import pandas as pd

from config import IndicatorConfig, DEFAULT_CONFIG


class TechnicalIndicators:
    """技术指标计算器"""

    def __init__(self, config: Optional[IndicatorConfig] = None):
        self.config = config or DEFAULT_CONFIG.indicators

    def compute_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        计算所有技术指标并添加到 DataFrame。
        要求 df 已包含标准列: date, open, close, high, low, volume
        """
        df = df.copy()
        df = self._compute_ma(df)
        df = self._compute_ema(df)
        df = self._compute_macd(df)
        df = self._compute_rsi(df)
        df = self._compute_kdj(df)
        df = self._compute_bollinger(df)
        df = self._compute_atr(df)
        df = self._compute_volume_ma(df)
        df = self._compute_obv(df)
        df = self._compute_wr(df)
        df = self._compute_adx(df)
        return df

    def get_latest_values(self, df: pd.DataFrame) -> Dict[str, Any]:
        """提取最新一行的所有指标值"""
        if df.empty:
            return {}
        last = df.iloc[-1]
        result: Dict[str, Any] = {}

        # 基础行情
        for col in ["date", "open", "close", "high", "low", "volume"]:
            if col in last.index:
                val = last[col]
                result[col] = val if not isinstance(val, (np.floating, np.integer)) else float(val)

        # MA
        for p in self.config.ma.periods:
            key = f"ma_{p}"
            if key in last.index:
                result[key] = _safe_float(last[key])

        # EMA
        for key in [f"ema_{self.config.ema.fast}", f"ema_{self.config.ema.slow}"]:
            if key in last.index:
                result[key] = _safe_float(last[key])

        # MACD
        for key in ["macd", "macd_signal", "macd_hist"]:
            if key in last.index:
                result[key] = _safe_float(last[key])

        # RSI
        if "rsi" in last.index:
            result["rsi"] = _safe_float(last["rsi"])

        # KDJ
        for key in ["kdj_k", "kdj_d", "kdj_j"]:
            if key in last.index:
                result[key] = _safe_float(last[key])

        # 布林带
        for key in ["boll_upper", "boll_mid", "boll_lower", "boll_width"]:
            if key in last.index:
                result[key] = _safe_float(last[key])

        # ATR
        if "atr" in last.index:
            result["atr"] = _safe_float(last["atr"])
        if "atr_pct" in last.index:
            result["atr_pct"] = _safe_float(last["atr_pct"])

        # 成交量均线
        for p in self.config.volume.ma_periods:
            key = f"vol_ma_{p}"
            if key in last.index:
                result[key] = _safe_float(last[key])
        if "volume_ratio" in last.index:
            result["volume_ratio"] = _safe_float(last["volume_ratio"])

        # OBV
        if "obv" in last.index:
            result["obv"] = _safe_float(last["obv"])
        if "obv_ma" in last.index:
            result["obv_ma"] = _safe_float(last["obv_ma"])

        # WR
        if "wr" in last.index:
            result["wr"] = _safe_float(last["wr"])

        # ADX
        for key in ["adx", "plus_di", "minus_di"]:
            if key in last.index:
                result[key] = _safe_float(last[key])

        return result

    # ===========================================================
    # 以下为各指标计算实现
    # ===========================================================

    def _compute_ma(self, df: pd.DataFrame) -> pd.DataFrame:
        """简单移动平均线"""
        for p in self.config.ma.periods:
            df[f"ma_{p}"] = df["close"].rolling(window=p, min_periods=p).mean()
        return df

    def _compute_ema(self, df: pd.DataFrame) -> pd.DataFrame:
        """指数移动平均线"""
        df[f"ema_{self.config.ema.fast}"] = df["close"].ewm(
            span=self.config.ema.fast, adjust=False
        ).mean()
        df[f"ema_{self.config.ema.slow}"] = df["close"].ewm(
            span=self.config.ema.slow, adjust=False
        ).mean()
        return df

    def _compute_macd(self, df: pd.DataFrame) -> pd.DataFrame:
        """MACD: DIF, DEA, 柱体"""
        cfg = self.config.macd
        ema_fast = df["close"].ewm(span=cfg.fast, adjust=False).mean()
        ema_slow = df["close"].ewm(span=cfg.slow, adjust=False).mean()
        df["macd"] = ema_fast - ema_slow  # DIF
        df["macd_signal"] = df["macd"].ewm(span=cfg.signal, adjust=False).mean()  # DEA
        df["macd_hist"] = (df["macd"] - df["macd_signal"]) * 2  # 柱体
        return df

    def _compute_rsi(self, df: pd.DataFrame) -> pd.DataFrame:
        """RSI 相对强弱指数"""
        period = self.config.rsi.period
        delta = df["close"].diff()
        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)
        avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        df["rsi"] = 100 - (100 / (1 + rs))
        return df

    def _compute_kdj(self, df: pd.DataFrame) -> pd.DataFrame:
        """KDJ 随机指标"""
        cfg = self.config.kdj
        low_min = df["low"].rolling(window=cfg.k_period, min_periods=cfg.k_period).min()
        high_max = df["high"].rolling(window=cfg.k_period, min_periods=cfg.k_period).max()

        rsv = (df["close"] - low_min) / (high_max - low_min).replace(0, np.nan) * 100

        # K, D 使用 EWM 平滑
        df["kdj_k"] = rsv.ewm(com=cfg.d_period - 1, adjust=False).mean()
        df["kdj_d"] = df["kdj_k"].ewm(com=cfg.j_period - 1, adjust=False).mean()
        df["kdj_j"] = 3 * df["kdj_k"] - 2 * df["kdj_d"]

        return df

    def _compute_bollinger(self, df: pd.DataFrame) -> pd.DataFrame:
        """布林带"""
        cfg = self.config.bollinger
        mid = df["close"].rolling(window=cfg.period, min_periods=cfg.period).mean()
        std = df["close"].rolling(window=cfg.period, min_periods=cfg.period).std()

        df["boll_mid"] = mid
        df["boll_upper"] = mid + cfg.std_dev * std
        df["boll_lower"] = mid - cfg.std_dev * std
        df["boll_width"] = (df["boll_upper"] - df["boll_lower"]) / df["boll_mid"]

        return df

    def _compute_atr(self, df: pd.DataFrame) -> pd.DataFrame:
        """ATR 真实波幅"""
        period = self.config.atr.period
        high = df["high"]
        low = df["low"]
        prev_close = df["close"].shift(1)

        tr = pd.concat([
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ], axis=1).max(axis=1)

        df["atr"] = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
        # ATR 占价格百分比
        df["atr_pct"] = df["atr"] / df["close"] * 100

        return df

    def _compute_volume_ma(self, df: pd.DataFrame) -> pd.DataFrame:
        """成交量均线和量比"""
        for p in self.config.volume.ma_periods:
            df[f"vol_ma_{p}"] = df["volume"].rolling(window=p, min_periods=p).mean()

        # 量比 = 当前成交量 / 5 日均量
        vol_ma_key = f"vol_ma_{self.config.volume.ma_periods[0]}"
        df["volume_ratio"] = df["volume"] / df[vol_ma_key].replace(0, np.nan)

        return df

    def _compute_obv(self, df: pd.DataFrame) -> pd.DataFrame:
        """OBV 能量潮"""
        direction = np.sign(df["close"].diff())
        df["obv"] = (direction * df["volume"]).cumsum()
        df["obv_ma"] = df["obv"].rolling(
            window=self.config.obv.ma_period,
            min_periods=self.config.obv.ma_period,
        ).mean()

        return df

    def _compute_wr(self, df: pd.DataFrame) -> pd.DataFrame:
        """威廉指标 WR"""
        period = self.config.wr.period
        high_max = df["high"].rolling(window=period, min_periods=period).max()
        low_min = df["low"].rolling(window=period, min_periods=period).min()

        df["wr"] = (high_max - df["close"]) / (high_max - low_min).replace(0, np.nan) * (-100)

        return df

    def _compute_adx(self, df: pd.DataFrame) -> pd.DataFrame:
        """ADX 趋势强度"""
        period = self.config.adx.period

        high = df["high"]
        low = df["low"]
        prev_high = high.shift(1)
        prev_low = low.shift(1)
        prev_close = df["close"].shift(1)

        # +DM / -DM
        plus_dm = (high - prev_high).clip(lower=0)
        minus_dm = (prev_low - low).clip(lower=0)
        # 如果 +DM <= -DM，则 +DM = 0，反之亦然
        plus_dm[plus_dm <= minus_dm] = 0
        minus_dm[minus_dm <= plus_dm] = 0

        # TR
        tr = pd.concat([
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ], axis=1).max(axis=1)

        # 平滑
        atr = tr.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
        plus_di = 100 * plus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr.replace(0, np.nan)
        minus_di = 100 * minus_dm.ewm(alpha=1 / period, min_periods=period, adjust=False).mean() / atr.replace(0, np.nan)

        dx = (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan) * 100
        adx = dx.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

        df["plus_di"] = plus_di
        df["minus_di"] = minus_di
        df["adx"] = adx

        return df


def _safe_float(val: Any) -> Optional[float]:
    """安全转换为 float，NaN 返回 None"""
    if val is None:
        return None
    try:
        f = float(val)
        if np.isnan(f) or np.isinf(f):
            return None
        return round(f, 4)
    except (TypeError, ValueError):
        return None
