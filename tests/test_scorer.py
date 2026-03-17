"""
评分模块单元测试
使用构造的样本数据验证评分逻辑。
"""

import numpy as np
import pandas as pd
import pytest

from indicators import TechnicalIndicators
from scorer import Scorer, ScoringResult, score_resonance
from config import SystemConfig


def _make_bullish_df(n: int = 100) -> pd.DataFrame:
    """构造一份强势上涨的行情数据"""
    np.random.seed(10)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    base = 100.0
    returns = np.random.normal(0.005, 0.015, n)  # 正偏收益
    close = base * np.cumprod(1 + returns)
    high = close * (1 + np.abs(np.random.normal(0, 0.008, n)))
    low = close * (1 - np.abs(np.random.normal(0, 0.005, n)))
    open_ = close * (1 + np.random.normal(0, 0.003, n))
    # 放量上涨
    volume = np.random.randint(500000, 2000000, n).astype(float)
    volume[-10:] *= 2  # 最近 10 天放量

    return pd.DataFrame({
        "date": dates,
        "open": open_,
        "close": close,
        "high": high,
        "low": low,
        "volume": volume,
    })


def _make_bearish_df(n: int = 100) -> pd.DataFrame:
    """构造一份弱势下跌的行情数据"""
    np.random.seed(20)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    base = 100.0
    returns = np.random.normal(-0.005, 0.015, n)  # 负偏收益
    close = base * np.cumprod(1 + returns)
    high = close * (1 + np.abs(np.random.normal(0, 0.008, n)))
    low = close * (1 - np.abs(np.random.normal(0, 0.01, n)))
    open_ = close * (1 + np.random.normal(0, 0.003, n))
    volume = np.random.randint(500000, 2000000, n).astype(float)

    return pd.DataFrame({
        "date": dates,
        "open": open_,
        "close": close,
        "high": high,
        "low": low,
        "volume": volume,
    })


@pytest.fixture
def indicators():
    return TechnicalIndicators()


@pytest.fixture
def scorer():
    return Scorer()


class TestScorerBasic:
    def test_score_returns_result(self, indicators, scorer):
        df = indicators.compute_all(_make_bullish_df())
        result = scorer.score(df)
        assert isinstance(result, ScoringResult)
        assert 0 <= result.total_score <= 100

    def test_bullish_scores_higher(self, indicators, scorer):
        bull_df = indicators.compute_all(_make_bullish_df())
        bear_df = indicators.compute_all(_make_bearish_df())
        bull_score = scorer.score(bull_df).total_score
        bear_score = scorer.score(bear_df).total_score
        assert bull_score > bear_score

    def test_all_dimensions_present(self, indicators, scorer):
        df = indicators.compute_all(_make_bullish_df())
        result = scorer.score(df)
        assert "trend" in result.dimensions
        assert "momentum" in result.dimensions
        assert "volume_price" in result.dimensions
        assert "volatility" in result.dimensions
        assert "resonance" in result.dimensions

    def test_dimension_scores_in_range(self, indicators, scorer):
        df = indicators.compute_all(_make_bullish_df())
        result = scorer.score(df)
        for dim in result.dimensions.values():
            assert 0 <= dim.score <= 100, f"{dim.name} score out of range: {dim.score}"


class TestResonance:
    def test_both_bullish(self):
        score, reasons, risks = score_resonance(75, 75, 70, 65)
        assert score >= 80
        assert any("共振向上" in r for r in reasons)

    def test_both_bearish(self):
        score, reasons, risks = score_resonance(30, 30, 25, 30)
        assert score <= 20
        assert len(risks) > 0

    def test_daily_bull_hourly_bear(self):
        score, reasons, risks = score_resonance(70, 35, 65, 35)
        assert 40 <= score <= 70
        assert any("回踩" in r or "回调" in r for r in reasons)

    def test_daily_bear_hourly_bull(self):
        score, reasons, risks = score_resonance(30, 65, 30, 65)
        assert score <= 50
        assert len(risks) > 0


class TestDecisionMapping:
    def test_buy_threshold(self, indicators, scorer):
        """确认评分体系能区分不同市场状态"""
        df = indicators.compute_all(_make_bullish_df())
        result = scorer.score(df)
        # 强势行情得分应该 > 40 (至少不是卖出)
        assert result.total_score >= 40

    def test_reasons_not_empty(self, indicators, scorer):
        df = indicators.compute_all(_make_bullish_df())
        result = scorer.score(df)
        assert len(result.all_reasons) > 0
