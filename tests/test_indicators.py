"""
技术指标计算模块单元测试
使用构造的样本数据验证指标计算的正确性。
"""

import numpy as np
import pandas as pd
import pytest

from indicators import TechnicalIndicators
from config import IndicatorConfig


def _make_sample_df(n: int = 100) -> pd.DataFrame:
    """构造一份模拟行情数据，包含上涨趋势"""
    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    # 模拟有上涨趋势的价格序列
    base_price = 100.0
    returns = np.random.normal(0.002, 0.02, n)
    close = base_price * np.cumprod(1 + returns)
    high = close * (1 + np.abs(np.random.normal(0, 0.01, n)))
    low = close * (1 - np.abs(np.random.normal(0, 0.01, n)))
    open_ = close * (1 + np.random.normal(0, 0.005, n))
    volume = np.random.randint(100000, 1000000, n).astype(float)

    return pd.DataFrame({
        "date": dates,
        "open": open_,
        "close": close,
        "high": high,
        "low": low,
        "volume": volume,
    })


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return _make_sample_df()


@pytest.fixture
def indicators() -> TechnicalIndicators:
    return TechnicalIndicators()


class TestMA:
    def test_ma_computed(self, sample_df, indicators):
        df = indicators.compute_all(sample_df)
        assert "ma_5" in df.columns
        assert "ma_10" in df.columns
        assert "ma_20" in df.columns
        assert "ma_60" in df.columns

    def test_ma_values_not_all_nan(self, sample_df, indicators):
        df = indicators.compute_all(sample_df)
        assert df["ma_5"].dropna().shape[0] > 0
        assert df["ma_60"].dropna().shape[0] > 0

    def test_ma5_equals_rolling_mean(self, sample_df, indicators):
        df = indicators.compute_all(sample_df)
        expected = sample_df["close"].rolling(5).mean()
        pd.testing.assert_series_equal(df["ma_5"], expected, check_names=False)


class TestMACD:
    def test_macd_columns(self, sample_df, indicators):
        df = indicators.compute_all(sample_df)
        assert "macd" in df.columns
        assert "macd_signal" in df.columns
        assert "macd_hist" in df.columns

    def test_macd_hist_is_double_diff(self, sample_df, indicators):
        df = indicators.compute_all(sample_df)
        # macd_hist = (macd - macd_signal) * 2
        expected = (df["macd"] - df["macd_signal"]) * 2
        pd.testing.assert_series_equal(
            df["macd_hist"], expected, check_names=False
        )


class TestRSI:
    def test_rsi_range(self, sample_df, indicators):
        df = indicators.compute_all(sample_df)
        rsi = df["rsi"].dropna()
        assert (rsi >= 0).all()
        assert (rsi <= 100).all()


class TestKDJ:
    def test_kdj_columns(self, sample_df, indicators):
        df = indicators.compute_all(sample_df)
        assert "kdj_k" in df.columns
        assert "kdj_d" in df.columns
        assert "kdj_j" in df.columns

    def test_kdj_k_range(self, sample_df, indicators):
        df = indicators.compute_all(sample_df)
        k = df["kdj_k"].dropna()
        # K 值通常在 0-100 范围内（J 值可能超出）
        assert (k >= -10).all()
        assert (k <= 110).all()


class TestBollinger:
    def test_bollinger_columns(self, sample_df, indicators):
        df = indicators.compute_all(sample_df)
        assert "boll_upper" in df.columns
        assert "boll_mid" in df.columns
        assert "boll_lower" in df.columns

    def test_upper_gt_lower(self, sample_df, indicators):
        df = indicators.compute_all(sample_df)
        valid = df.dropna(subset=["boll_upper", "boll_lower"])
        assert (valid["boll_upper"] >= valid["boll_lower"]).all()


class TestATR:
    def test_atr_positive(self, sample_df, indicators):
        df = indicators.compute_all(sample_df)
        atr = df["atr"].dropna()
        assert (atr > 0).all()


class TestOBV:
    def test_obv_exists(self, sample_df, indicators):
        df = indicators.compute_all(sample_df)
        assert "obv" in df.columns
        assert df["obv"].dropna().shape[0] > 0


class TestWR:
    def test_wr_range(self, sample_df, indicators):
        df = indicators.compute_all(sample_df)
        wr = df["wr"].dropna()
        assert (wr >= -100).all()
        assert (wr <= 0).all()


class TestADX:
    def test_adx_exists(self, sample_df, indicators):
        df = indicators.compute_all(sample_df)
        assert "adx" in df.columns
        assert df["adx"].dropna().shape[0] > 0


class TestGetLatestValues:
    def test_returns_dict(self, sample_df, indicators):
        df = indicators.compute_all(sample_df)
        values = indicators.get_latest_values(df)
        assert isinstance(values, dict)
        assert "close" in values
        assert "ma_5" in values
        assert "rsi" in values
