"""
股票技术分析系统 - 综合分析模块
整合数据获取、指标计算、评分、多周期共振，输出最终分析结果。
"""

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from config import SystemConfig, DEFAULT_CONFIG
from data_fetcher import DataFetcher, fetch_all_intervals
from indicators import TechnicalIndicators
from scorer import Scorer, ScoringResult, ScoreDetail, score_resonance
from utils import Market, Interval, normalize_symbol

logger = logging.getLogger(__name__)


class AnalysisResult:
    """分析结果数据类"""

    def __init__(
        self,
        symbol: str,
        name: str,
        market: str,
        intervals: List[str],
        analysis_time: str,
        indicator_values: Dict[str, Dict[str, Any]],
        scoring: ScoringResult,
        decision: str,
        suitable_to_buy: str,
        reasons: List[str],
        risks: List[str],
    ):
        self.symbol = symbol
        self.name = name
        self.market = market
        self.intervals = intervals
        self.analysis_time = analysis_time
        self.indicator_values = indicator_values
        self.scoring = scoring
        self.decision = decision
        self.suitable_to_buy = suitable_to_buy
        self.reasons = reasons
        self.risks = risks

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典，方便 JSON 序列化"""
        dim_details = {}
        for key, detail in self.scoring.dimensions.items():
            dim_details[key] = {
                "name": detail.name,
                "score": detail.score,
                "weight": detail.weight,
                "weighted_score": detail.weighted_score,
                "sub_scores": detail.sub_scores,
            }

        return {
            "symbol": self.symbol,
            "name": self.name,
            "market": "A股" if self.market == Market.A_SHARE else "港股",
            "analysis_time": self.analysis_time,
            "intervals": self.intervals,
            "indicator_values": self.indicator_values,
            "dimensions": dim_details,
            "total_score": self.scoring.total_score,
            "decision": self.decision,
            "suitable_to_buy": self.suitable_to_buy,
            "reasons": self.reasons,
            "risks": self.risks,
        }


class StockAnalyzer:
    """股票分析器"""

    def __init__(self, config: Optional[SystemConfig] = None):
        self.config = config or DEFAULT_CONFIG
        self.fetcher = DataFetcher(self.config.data)
        self.indicators = TechnicalIndicators(self.config.indicators)
        self.scorer = Scorer(self.config)

    def analyze(
        self,
        symbol: str,
        market: str = "A",
        intervals: Optional[List[str]] = None,
        stock_name: Optional[str] = None,
    ) -> AnalysisResult:
        """
        分析指定股票。

        Parameters
        ----------
        symbol : str   股票代码
        market : str   "A" 或 "HK"
        intervals : list  周期列表，如 ["1d", "1h"]
        stock_name : str  股票名称（可选，传入则跳过查询）

        Returns
        -------
        AnalysisResult
        """
        if intervals is None:
            intervals = [Interval.DAILY]

        market = Market.validate(market)
        norm_symbol = normalize_symbol(symbol, market)

        # 1. 获取股票名称（优先使用传入的名称）
        if not stock_name:
            stock_name = self.fetcher.fetch_stock_name(symbol, market)

        # 2. 获取各周期数据
        data_dict = fetch_all_intervals(
            symbol, market, intervals, self.config.data
        )

        if not data_dict:
            raise RuntimeError(f"无法获取股票 {norm_symbol} 的任何行情数据")

        # 3. 对每个周期计算技术指标
        indicator_data: Dict[str, pd.DataFrame] = {}
        indicator_values: Dict[str, Dict[str, Any]] = {}

        for interval, df in data_dict.items():
            df_with_indicators = self.indicators.compute_all(df)
            indicator_data[interval] = df_with_indicators
            indicator_values[interval] = self.indicators.get_latest_values(
                df_with_indicators
            )

        # 4. 评分
        # 以日线为主要评分依据
        primary_interval = Interval.DAILY if Interval.DAILY in indicator_data else list(indicator_data.keys())[0]
        primary_df = indicator_data[primary_interval]
        scoring_result = self.scorer.score(primary_df)

        # 5. 多周期共振
        if Interval.DAILY in indicator_data and Interval.HOURLY in indicator_data:
            daily_scoring = self.scorer.score(indicator_data[Interval.DAILY])
            hourly_scoring = self.scorer.score(indicator_data[Interval.HOURLY])

            resonance_score, res_reasons, res_risks = score_resonance(
                daily_score=daily_scoring.total_score,
                hourly_score=hourly_scoring.total_score,
                daily_trend_score=daily_scoring.dimensions["trend"].score,
                hourly_trend_score=hourly_scoring.dimensions["trend"].score,
            )

            # 更新共振维度
            res_weight = self.config.scoring.dimensions.resonance
            scoring_result.dimensions["resonance"] = ScoreDetail(
                name="多周期共振",
                score=resonance_score,
                weight=res_weight,
                weighted_score=round(resonance_score * res_weight, 2),
                sub_scores={
                    "日线总分": daily_scoring.total_score,
                    "小时线总分": hourly_scoring.total_score,
                },
                reasons=res_reasons,
                risks=res_risks,
            )

            # 重新计算总分
            scoring_result.total_score = round(
                sum(d.weighted_score for d in scoring_result.dimensions.values()), 2
            )
            scoring_result.all_reasons.extend(res_reasons)
            scoring_result.all_risks.extend(res_risks)
        else:
            logger.info("仅有单周期数据，跳过多周期共振分析")

        # 6. 决策
        decision = self._make_decision(scoring_result.total_score)
        suitable = self._suitable_to_buy(scoring_result)

        # 7. 整理原因和风险 (去重, 取 top N)
        top_reasons = _dedupe_list(scoring_result.all_reasons)[
            : self.config.report.top_n_reasons
        ]
        top_risks = _dedupe_list(scoring_result.all_risks)[
            : self.config.report.top_n_risks
        ]

        return AnalysisResult(
            symbol=norm_symbol,
            name=stock_name,
            market=market,
            intervals=intervals,
            analysis_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            indicator_values=indicator_values,
            scoring=scoring_result,
            decision=decision,
            suitable_to_buy=suitable,
            reasons=top_reasons,
            risks=top_risks,
        )

    def _make_decision(self, total_score: float) -> str:
        thresholds = self.config.decision
        if total_score >= thresholds.buy:
            return "买入"
        elif total_score >= thresholds.hold:
            return "观望"
        else:
            return "卖出"

    def _suitable_to_buy(self, scoring: ScoringResult) -> str:
        score = scoring.total_score
        if score >= 70:
            return "是"
        elif score >= 55:
            return "谨慎观察"
        else:
            return "否"


def analyze_stock(
    symbol: Optional[str] = None,
    market: str = "A",
    intervals: Optional[List[str]] = None,
    config: Optional[SystemConfig] = None,
    name: Optional[str] = None,
) -> AnalysisResult:
    """
    便捷函数: 分析股票并返回结果。

    支持两种方式:
        # 按代码
        result = analyze_stock(symbol="600519", market="A")

        # 按名称（自动搜索，取第一个匹配）
        result = analyze_stock(name="茅台")
        result = analyze_stock(name="腾讯", market="HK")
    """
    if name and not symbol:
        fetcher = DataFetcher(config.data if config else None)
        mkt = market if market else None
        results = fetcher.search_by_name(name, mkt)
        if not results:
            raise ValueError(f"未找到包含「{name}」的股票")
        symbol, _, market = results[0]
        logger.info(f"按名称「{name}」匹配到: {symbol} ({market})")

    if not symbol:
        raise ValueError("请指定 symbol 或 name 参数")

    analyzer = StockAnalyzer(config)
    return analyzer.analyze(symbol, market, intervals, stock_name=name)


def analyze_batch(
    stocks: List[Dict[str, str]],
    intervals: Optional[List[str]] = None,
    config: Optional[SystemConfig] = None,
) -> List[AnalysisResult]:
    """
    批量分析多只股票。

    Parameters
    ----------
    stocks : list of dict
        每个 dict 可包含:
        - {"symbol": "600519", "market": "A"}  按代码
        - {"name": "茅台"}                     按名称
        - {"name": "腾讯", "market": "HK"}     按名称限定市场
    intervals : list  周期列表
    config : SystemConfig

    Returns
    -------
    list of AnalysisResult  (失败的股票会跳过并打印警告)
    """
    results: List[AnalysisResult] = []
    total = len(stocks)

    for i, stock in enumerate(stocks, 1):
        sym = stock.get("symbol")
        note = stock.get("note", "")
        name = stock.get("name") or note
        market = stock.get("market", "A")
        label = note or sym or name

        logger.info(f"[{i}/{total}] 正在分析: {label}")
        print(f"\n[{i}/{total}] 正在分析: {label} ...")

        try:
            result = analyze_stock(
                symbol=sym,
                market=market,
                intervals=intervals,
                config=config,
                name=note if sym else (name or None),
            )
            results.append(result)
            print(f"  -> {result.name} ({result.symbol}): "
                  f"{result.scoring.total_score:.1f}分 [{result.decision}]")
        except Exception as e:
            logger.warning(f"分析 {label} 失败: {e}")
            print(f"  -> 分析失败: {e}")

    return results


def load_watchlist(path: str) -> Tuple[List[Dict[str, str]], Optional[List[str]]]:
    """
    从 JSON 文件加载自选股列表。

    文件格式:
    {
      "stocks": [
        {"symbol": "600519", "market": "A", "note": "贵州茅台"},
        {"name": "腾讯", "market": "HK"}
      ],
      "intervals": ["1d", "1h"]
    }

    Returns
    -------
    (stocks_list, intervals_or_none)
    """
    import json
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    stocks = data.get("stocks", [])
    if not stocks:
        raise ValueError(f"自选股列表为空: {path}")

    intervals = data.get("intervals")
    return stocks, intervals


def _dedupe_list(items: List[str]) -> List[str]:
    """列表去重且保持顺序"""
    seen = set()
    result = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result
