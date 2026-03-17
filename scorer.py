"""
股票技术分析系统 - 评分模块
每个指标都有量化的评分规则，避免主观判断。
所有子分数归一化到 0-100，再按权重加总。
"""

from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config import SystemConfig, DEFAULT_CONFIG
from utils import clamp


@dataclass
class ScoreDetail:
    """单个维度的评分详情"""
    name: str
    score: float
    weight: float
    weighted_score: float
    sub_scores: Dict[str, float] = field(default_factory=dict)
    reasons: List[str] = field(default_factory=list)
    risks: List[str] = field(default_factory=list)


@dataclass
class ScoringResult:
    """评分总结果"""
    total_score: float
    dimensions: Dict[str, ScoreDetail] = field(default_factory=dict)
    all_reasons: List[str] = field(default_factory=list)
    all_risks: List[str] = field(default_factory=list)


class Scorer:
    """多指标加权评分器"""

    def __init__(self, config: Optional[SystemConfig] = None):
        self.config = config or DEFAULT_CONFIG

    def score(self, df: pd.DataFrame) -> ScoringResult:
        """
        对包含技术指标的 DataFrame 进行综合评分。

        Parameters
        ----------
        df : pd.DataFrame  已计算完技术指标的行情数据

        Returns
        -------
        ScoringResult
        """
        weights = self.config.scoring.dimensions

        trend = self._score_trend(df)
        momentum = self._score_momentum(df)
        vol_price = self._score_volume_price(df)
        volatility = self._score_volatility(df)

        # 多周期共振在 analyzer 中计算，此处先占位为 50
        resonance = ScoreDetail(
            name="多周期共振",
            score=50.0,
            weight=weights.resonance,
            weighted_score=50.0 * weights.resonance,
        )

        dims = {
            "trend": trend,
            "momentum": momentum,
            "volume_price": vol_price,
            "volatility": volatility,
            "resonance": resonance,
        }

        total = sum(d.weighted_score for d in dims.values())
        all_reasons = []
        all_risks = []
        for d in dims.values():
            all_reasons.extend(d.reasons)
            all_risks.extend(d.risks)

        return ScoringResult(
            total_score=round(total, 2),
            dimensions=dims,
            all_reasons=all_reasons,
            all_risks=all_risks,
        )

    # ===========================================================
    # 一、趋势维度 (35%)
    # ===========================================================

    def _score_trend(self, df: pd.DataFrame) -> ScoreDetail:
        cfg = self.config.scoring
        w = cfg.trend
        dim_weight = cfg.dimensions.trend

        ma_score, ma_reasons, ma_risks = self._score_ma_alignment(df)
        macd_score, macd_reasons, macd_risks = self._score_macd(df)
        ema_score, ema_reasons, ema_risks = self._score_ema(df)

        combined = (
            ma_score * w.ma_alignment
            + macd_score * w.macd
            + ema_score * w.ema_trend
        )

        return ScoreDetail(
            name="趋势",
            score=round(combined, 2),
            weight=dim_weight,
            weighted_score=round(combined * dim_weight, 2),
            sub_scores={"MA排列": ma_score, "MACD": macd_score, "EMA趋势": ema_score},
            reasons=ma_reasons + macd_reasons + ema_reasons,
            risks=ma_risks + macd_risks + ema_risks,
        )

    def _score_ma_alignment(self, df: pd.DataFrame) -> Tuple[float, List[str], List[str]]:
        """
        MA 多头/空头排列评分

        规则:
        - MA5 > MA10: +25
        - MA10 > MA20: +25
        - MA20 > MA60: +25
        - 收盘价 > MA5: +15
        - 收盘价 > MA20: +10 (额外奖励)
        - 反之各项为 0

        最终裁剪到 0-100
        """
        reasons: List[str] = []
        risks: List[str] = []

        last = df.iloc[-1]
        score = 0.0

        ma_cols = {p: f"ma_{p}" for p in self.config.indicators.ma.periods}
        vals = {}
        for p, col in ma_cols.items():
            if col in last.index and not pd.isna(last[col]):
                vals[p] = float(last[col])

        close = float(last["close"])

        # 排列检查
        periods = sorted(vals.keys())
        bullish_pairs = 0
        total_pairs = 0
        for i in range(len(periods) - 1):
            total_pairs += 1
            if vals[periods[i]] > vals[periods[i + 1]]:
                bullish_pairs += 1

        if total_pairs > 0:
            score += (bullish_pairs / total_pairs) * 75

        if bullish_pairs == total_pairs and total_pairs > 0:
            reasons.append("均线多头排列，短中长期趋势向上")
        elif bullish_pairs == 0 and total_pairs > 0:
            reasons.append("均线空头排列，趋势向下")
            risks.append("均线空头排列")
        elif total_pairs > 0:
            reasons.append(f"均线部分多头排列 ({bullish_pairs}/{total_pairs})")

        # 价格与均线关系
        if 5 in vals and close > vals[5]:
            score += 15
        if 20 in vals and close > vals[20]:
            score += 10
        elif 20 in vals and close < vals[20]:
            risks.append("股价低于20日均线")

        return clamp(score), reasons, risks

    def _score_macd(self, df: pd.DataFrame) -> Tuple[float, List[str], List[str]]:
        """
        MACD 评分

        规则:
        - DIF > 0: base = 55; DIF < 0: base = 45
        - DIF > DEA (金叉状态): +15
        - DIF < DEA (死叉状态): -15
        - 柱体连续2日增长: +10
        - 柱体连续2日缩短: -10
        - 金叉发生在最近3根K线: +10 (新金叉)
        - 死叉发生在最近3根K线: -10 (新死叉)
        """
        reasons: List[str] = []
        risks: List[str] = []

        if len(df) < 3:
            return 50.0, reasons, risks

        last = df.iloc[-1]
        prev = df.iloc[-2]
        prev2 = df.iloc[-3]

        dif = _val(last, "macd")
        dea = _val(last, "macd_signal")
        hist = _val(last, "macd_hist")
        prev_dif = _val(prev, "macd")
        prev_dea = _val(prev, "macd_signal")
        prev_hist = _val(prev, "macd_hist")
        prev2_hist = _val(prev2, "macd_hist")

        if dif is None or dea is None:
            return 50.0, reasons, risks

        # 基础分
        score = 55.0 if dif > 0 else 45.0

        # 金叉 / 死叉状态
        if dif > dea:
            score += 15
            reasons.append("MACD 处于金叉状态")
        else:
            score -= 15
            reasons.append("MACD 处于死叉状态")
            risks.append("MACD 死叉")

        # 柱体趋势
        if hist is not None and prev_hist is not None and prev2_hist is not None:
            if hist > prev_hist > prev2_hist:
                score += 10
                reasons.append("MACD 柱体连续增长，动能增强")
            elif hist < prev_hist < prev2_hist:
                score -= 10
                risks.append("MACD 柱体连续缩短")

        # 新金叉/新死叉（最近3根K线内发生穿越）
        if prev_dif is not None and prev_dea is not None:
            if dif > dea and prev_dif <= prev_dea:
                score += 10
                reasons.append("MACD 刚形成金叉")
            elif dif < dea and prev_dif >= prev_dea:
                score -= 10
                reasons.append("MACD 刚形成死叉")
                risks.append("MACD 新死叉")

        return clamp(score), reasons, risks

    def _score_ema(self, df: pd.DataFrame) -> Tuple[float, List[str], List[str]]:
        """
        EMA 趋势评分

        规则:
        - 价格 > EMA12 > EMA26: 85
        - 价格 > EMA12, EMA12 < EMA26: 60
        - 价格 < EMA12 < EMA26: 15
        - EMA12 > EMA26 但价格 < EMA12: 40
        - EMA12 斜率为正 (近3日上升): +10
        - EMA12 斜率为负 (近3日下降): -10
        """
        reasons: List[str] = []
        risks: List[str] = []

        fast_key = f"ema_{self.config.indicators.ema.fast}"
        slow_key = f"ema_{self.config.indicators.ema.slow}"

        if len(df) < 3:
            return 50.0, reasons, risks

        last = df.iloc[-1]
        close = float(last["close"])
        ema_fast = _val(last, fast_key)
        ema_slow = _val(last, slow_key)

        if ema_fast is None or ema_slow is None:
            return 50.0, reasons, risks

        if close > ema_fast > ema_slow:
            score = 85.0
            reasons.append("价格在EMA短期和长期均线之上，趋势偏多")
        elif close > ema_fast and ema_fast < ema_slow:
            score = 60.0
            reasons.append("价格突破短期EMA，但长期EMA尚未跟上")
        elif ema_fast > ema_slow and close < ema_fast:
            score = 40.0
            reasons.append("EMA多头排列但股价回落至短期EMA下方")
        elif close < ema_fast < ema_slow:
            score = 15.0
            reasons.append("价格在EMA均线下方，趋势偏空")
            risks.append("EMA空头排列")
        else:
            score = 50.0

        # EMA 斜率
        ema_fast_vals = [_val(df.iloc[i], fast_key) for i in range(-3, 0)]
        if all(v is not None for v in ema_fast_vals):
            if ema_fast_vals[-1] > ema_fast_vals[0]:
                score += 10
            elif ema_fast_vals[-1] < ema_fast_vals[0]:
                score -= 10

        return clamp(score), reasons, risks

    # ===========================================================
    # 二、动量维度 (20%)
    # ===========================================================

    def _score_momentum(self, df: pd.DataFrame) -> ScoreDetail:
        cfg = self.config.scoring
        w = cfg.momentum
        dim_weight = cfg.dimensions.momentum

        kdj_score, kdj_reasons, kdj_risks = self._score_kdj(df)
        rsi_score, rsi_reasons, rsi_risks = self._score_rsi(df)
        wr_score, wr_reasons, wr_risks = self._score_wr(df)

        combined = (
            kdj_score * w.kdj
            + rsi_score * w.rsi
            + wr_score * w.wr
        )

        return ScoreDetail(
            name="动量",
            score=round(combined, 2),
            weight=dim_weight,
            weighted_score=round(combined * dim_weight, 2),
            sub_scores={"KDJ": kdj_score, "RSI": rsi_score, "WR": wr_score},
            reasons=kdj_reasons + rsi_reasons + wr_reasons,
            risks=kdj_risks + rsi_risks + wr_risks,
        )

    def _score_kdj(self, df: pd.DataFrame) -> Tuple[float, List[str], List[str]]:
        """
        KDJ 评分

        规则:
        - K < 20 (超卖区) 且 J 拐头向上: 80
        - K < 20 且 J 未拐头: 65
        - K 20-80 (正常区): 50
        - K > 80 (超买区): 25
        - K 金叉 D (K 上穿 D): +15
        - K 死叉 D: -15
        """
        reasons: List[str] = []
        risks: List[str] = []
        cfg = self.config.indicators.kdj

        if len(df) < 2:
            return 50.0, reasons, risks

        last = df.iloc[-1]
        prev = df.iloc[-2]

        k = _val(last, "kdj_k")
        d = _val(last, "kdj_d")
        j = _val(last, "kdj_j")
        prev_k = _val(prev, "kdj_k")
        prev_d = _val(prev, "kdj_d")
        prev_j = _val(prev, "kdj_j")

        if k is None or d is None:
            return 50.0, reasons, risks

        # 区间判断
        if k < cfg.oversold:
            if j is not None and prev_j is not None and j > prev_j:
                score = 80.0
                reasons.append(f"KDJ 超卖区(K={k:.1f})，J值拐头向上，反弹信号")
            else:
                score = 65.0
                reasons.append(f"KDJ 进入超卖区(K={k:.1f})，等待反弹确认")
        elif k > cfg.overbought:
            score = 25.0
            reasons.append(f"KDJ 超买区(K={k:.1f})，注意回调风险")
            risks.append("KDJ超买")
        else:
            score = 50.0

        # 金叉 / 死叉
        if prev_k is not None and prev_d is not None:
            if k > d and prev_k <= prev_d:
                score += 15
                reasons.append("KDJ 金叉")
            elif k < d and prev_k >= prev_d:
                score -= 15
                reasons.append("KDJ 死叉")
                risks.append("KDJ死叉")

        return clamp(score), reasons, risks

    def _score_rsi(self, df: pd.DataFrame) -> Tuple[float, List[str], List[str]]:
        """
        RSI 评分

        规则:
        - RSI < 30: 80 (超卖, 潜在机会)
        - RSI 30-40: 65
        - RSI 40-60: 50 (中性)
        - RSI 60-70: 40
        - RSI > 70: 20 (超买)
        - RSI > 80: 10 (极端超买)
        - RSI 从超卖区回升 (前一日<30, 今日>=30): +10
        """
        reasons: List[str] = []
        risks: List[str] = []
        cfg = self.config.indicators.rsi

        if len(df) < 2:
            return 50.0, reasons, risks

        last = df.iloc[-1]
        prev = df.iloc[-2]
        rsi = _val(last, "rsi")
        prev_rsi = _val(prev, "rsi")

        if rsi is None:
            return 50.0, reasons, risks

        if rsi > 80:
            score = 10.0
            reasons.append(f"RSI 极端超买({rsi:.1f})，短线严重过热")
            risks.append("RSI极端超买")
        elif rsi > cfg.overbought:
            score = 20.0
            reasons.append(f"RSI 超买({rsi:.1f})，注意回调")
            risks.append("RSI超买")
        elif rsi > 60:
            score = 40.0
        elif rsi > 40:
            score = 50.0
            reasons.append(f"RSI 中性区间({rsi:.1f})")
        elif rsi > cfg.oversold:
            score = 65.0
            reasons.append(f"RSI 偏低({rsi:.1f})，接近超卖区")
        else:
            score = 80.0
            reasons.append(f"RSI 超卖({rsi:.1f})，可能存在反弹机会")

        # RSI 从超卖回升
        if prev_rsi is not None and prev_rsi < cfg.oversold and rsi >= cfg.oversold:
            score += 10
            reasons.append("RSI 从超卖区回升")

        return clamp(score), reasons, risks

    def _score_wr(self, df: pd.DataFrame) -> Tuple[float, List[str], List[str]]:
        """
        WR 威廉指标评分

        规则:
        - WR < -80 (超卖): 75
        - WR -80 ~ -50: 55
        - WR -50 ~ -20: 45
        - WR > -20 (超买): 20
        """
        reasons: List[str] = []
        risks: List[str] = []
        cfg = self.config.indicators.wr

        last = df.iloc[-1]
        wr = _val(last, "wr")

        if wr is None:
            return 50.0, reasons, risks

        if wr < cfg.oversold:
            score = 75.0
            reasons.append(f"WR 超卖({wr:.1f})，可能反弹")
        elif wr < -50:
            score = 55.0
        elif wr < cfg.overbought:
            score = 45.0
        else:
            score = 20.0
            risks.append("WR超买")

        return clamp(score), reasons, risks

    # ===========================================================
    # 三、量价维度 (25%)
    # ===========================================================

    def _score_volume_price(self, df: pd.DataFrame) -> ScoreDetail:
        cfg = self.config.scoring
        w = cfg.volume_price
        dim_weight = cfg.dimensions.volume_price

        vr_score, vr_reasons, vr_risks = self._score_volume_ratio(df)
        obv_score, obv_reasons, obv_risks = self._score_obv(df)
        vp_score, vp_reasons, vp_risks = self._score_volume_price_pattern(df)

        combined = (
            vr_score * w.volume_ratio
            + obv_score * w.obv
            + vp_score * w.volume_price_pattern
        )

        return ScoreDetail(
            name="量价",
            score=round(combined, 2),
            weight=dim_weight,
            weighted_score=round(combined * dim_weight, 2),
            sub_scores={"量比": vr_score, "OBV": obv_score, "量价形态": vp_score},
            reasons=vr_reasons + obv_reasons + vp_reasons,
            risks=vr_risks + obv_risks + vp_risks,
        )

    def _score_volume_ratio(self, df: pd.DataFrame) -> Tuple[float, List[str], List[str]]:
        """
        量比评分

        规则:
        - 上涨 + 量比 > 1.5: 80 (健康放量上涨)
        - 上涨 + 量比 1.0-1.5: 65
        - 上涨 + 量比 < 0.7: 45 (缩量上涨, 持续性存疑)
        - 下跌 + 量比 > 1.5: 20 (放量下跌, 危险)
        - 下跌 + 量比 < 0.7: 60 (缩量下跌, 抛压减弱)
        - 下跌 + 量比 0.7-1.5: 40
        - 平盘: 50
        """
        reasons: List[str] = []
        risks: List[str] = []
        vp_cfg = self.config.volume_price_pattern
        vol_cfg = self.config.indicators.volume

        if len(df) < 2:
            return 50.0, reasons, risks

        last = df.iloc[-1]
        prev = df.iloc[-2]
        vr = _val(last, "volume_ratio")

        if vr is None:
            return 50.0, reasons, risks

        price_change_pct = (float(last["close"]) - float(prev["close"])) / float(prev["close"]) * 100

        if price_change_pct > vp_cfg.price_up_threshold:
            # 上涨
            if vr > vol_cfg.high_volume_ratio:
                score = 80.0
                reasons.append(f"放量上涨(量比{vr:.2f})，资金积极进场")
            elif vr > 1.0:
                score = 65.0
            elif vr < vol_cfg.low_volume_ratio:
                score = 45.0
                reasons.append(f"缩量上涨(量比{vr:.2f})，上涨持续性存疑")
            else:
                score = 55.0
        elif price_change_pct < vp_cfg.price_down_threshold:
            # 下跌
            if vr > vol_cfg.high_volume_ratio:
                score = 20.0
                reasons.append(f"放量下跌(量比{vr:.2f})，资金出逃")
                risks.append("放量下跌")
            elif vr < vol_cfg.low_volume_ratio:
                score = 60.0
                reasons.append(f"缩量回调(量比{vr:.2f})，抛压减弱")
            else:
                score = 40.0
        else:
            score = 50.0

        return clamp(score), reasons, risks

    def _score_obv(self, df: pd.DataFrame) -> Tuple[float, List[str], List[str]]:
        """
        OBV 评分

        规则:
        - OBV > OBV_MA20: 基础 60
        - OBV < OBV_MA20: 基础 40
        - OBV 近 5 日连续上升: +15
        - OBV 近 5 日连续下降: -15
        - OBV 与价格背离(价格新高但OBV未新高): 风险信号
        """
        reasons: List[str] = []
        risks: List[str] = []

        if len(df) < 5:
            return 50.0, reasons, risks

        last = df.iloc[-1]
        obv = _val(last, "obv")
        obv_ma = _val(last, "obv_ma")

        if obv is None:
            return 50.0, reasons, risks

        # OBV vs MA
        if obv_ma is not None:
            score = 60.0 if obv > obv_ma else 40.0
            if obv > obv_ma:
                reasons.append("OBV 高于均线，资金持续流入")
            else:
                reasons.append("OBV 低于均线，资金流出")
        else:
            score = 50.0

        # OBV 趋势
        recent_obv = [_val(df.iloc[i], "obv") for i in range(-5, 0)]
        if all(v is not None for v in recent_obv):
            if all(recent_obv[i] < recent_obv[i + 1] for i in range(len(recent_obv) - 1)):
                score += 15
                reasons.append("OBV 连续上升，持续吸筹")
            elif all(recent_obv[i] > recent_obv[i + 1] for i in range(len(recent_obv) - 1)):
                score -= 15
                risks.append("OBV连续下降")

        return clamp(score), reasons, risks

    def _score_volume_price_pattern(self, df: pd.DataFrame) -> Tuple[float, List[str], List[str]]:
        """
        量价形态综合评分

        分析最近 N 根K线的量价配合:
        - 统计放量上涨、缩量回调、放量下跌的次数
        - 放量上涨次数多: 加分
        - 放量下跌次数多: 减分
        - 缩量回调: 加分 (健康调整)
        """
        reasons: List[str] = []
        risks: List[str] = []
        cfg = self.config.volume_price_pattern

        n = min(cfg.lookback_bars, len(df) - 1)
        if n < 2:
            return 50.0, reasons, risks

        vol_up = 0      # 放量上涨
        vol_down = 0    # 放量下跌
        shrink_down = 0  # 缩量回调
        shrink_up = 0    # 缩量上涨
        stagnate = 0     # 放量滞涨

        for i in range(-n, 0):
            row = df.iloc[i]
            prev_row = df.iloc[i - 1]
            pct = (float(row["close"]) - float(prev_row["close"])) / float(prev_row["close"]) * 100
            vr = _val(row, "volume_ratio")
            if vr is None:
                continue

            if pct > cfg.price_up_threshold:
                if vr > cfg.volume_expand_ratio:
                    vol_up += 1
                elif vr < cfg.volume_shrink_ratio:
                    shrink_up += 1
            elif pct < cfg.price_down_threshold:
                if vr > cfg.volume_expand_ratio:
                    vol_down += 1
                elif vr < cfg.volume_shrink_ratio:
                    shrink_down += 1
            else:
                if vr > cfg.volume_expand_ratio:
                    stagnate += 1

        # 评分: base 50，根据各模式调整
        score = 50.0
        score += vol_up * 8        # 每次放量上涨 +8
        score += shrink_down * 5   # 每次缩量回调 +5
        score -= vol_down * 10     # 每次放量下跌 -10
        score -= stagnate * 6      # 每次放量滞涨 -6
        score -= shrink_up * 3     # 缩量上涨轻微扣分

        if vol_up > 0:
            reasons.append(f"近{n}日出现{vol_up}次放量上涨")
        if shrink_down > 0:
            reasons.append(f"近{n}日出现{shrink_down}次缩量回调(健康调整)")
        if vol_down > 0:
            reasons.append(f"近{n}日出现{vol_down}次放量下跌")
            risks.append("近期有放量下跌")
        if stagnate > 0:
            risks.append(f"近期出现{stagnate}次放量滞涨")

        return clamp(score), reasons, risks

    # ===========================================================
    # 四、波动/风险维度 (10%)
    # ===========================================================

    def _score_volatility(self, df: pd.DataFrame) -> ScoreDetail:
        cfg = self.config.scoring
        w = cfg.volatility
        dim_weight = cfg.dimensions.volatility

        atr_score, atr_reasons, atr_risks = self._score_atr(df)
        boll_score, boll_reasons, boll_risks = self._score_bollinger(df)

        combined = atr_score * w.atr + boll_score * w.bollinger_position

        return ScoreDetail(
            name="波动风险",
            score=round(combined, 2),
            weight=dim_weight,
            weighted_score=round(combined * dim_weight, 2),
            sub_scores={"ATR": atr_score, "布林带": boll_score},
            reasons=atr_reasons + boll_reasons,
            risks=atr_risks + boll_risks,
        )

    def _score_atr(self, df: pd.DataFrame) -> Tuple[float, List[str], List[str]]:
        """
        ATR 波动率评分

        规则:
        - ATR% < 2%: 70 (低波动, 风险可控)
        - ATR% 2%-4%: 50 (正常波动)
        - ATR% 4%-6%: 30 (高波动)
        - ATR% > 6%: 10 (极高波动)
        """
        reasons: List[str] = []
        risks: List[str] = []
        cfg = self.config.indicators.atr

        last = df.iloc[-1]
        atr_pct = _val(last, "atr_pct")

        if atr_pct is None:
            return 50.0, reasons, risks

        if atr_pct < cfg.low_volatility_pct:
            score = 70.0
            reasons.append(f"波动率较低(ATR%={atr_pct:.2f}%)，风险可控")
        elif atr_pct < cfg.high_volatility_pct:
            score = 50.0
        elif atr_pct < cfg.very_high_pct:
            score = 30.0
            risks.append(f"波动率偏高(ATR%={atr_pct:.2f}%)")
        else:
            score = 10.0
            risks.append(f"波动率极高(ATR%={atr_pct:.2f}%)")

        return clamp(score), reasons, risks

    def _score_bollinger(self, df: pd.DataFrame) -> Tuple[float, List[str], List[str]]:
        """
        布林带位置评分

        规则:
        - %B = (价格 - 下轨) / (上轨 - 下轨)
        - %B < 0 (破下轨): 75 (极度超卖, 可能反弹)
        - %B 0-0.2 (接近下轨): 70
        - %B 0.2-0.5 (中下区): 55
        - %B 0.5-0.8 (中上区): 45
        - %B 0.8-1.0 (接近上轨): 30
        - %B > 1.0 (破上轨): 15 (极度超买)
        """
        reasons: List[str] = []
        risks: List[str] = []

        last = df.iloc[-1]
        close = float(last["close"])
        upper = _val(last, "boll_upper")
        lower = _val(last, "boll_lower")

        if upper is None or lower is None:
            return 50.0, reasons, risks

        band_width = upper - lower
        if band_width <= 0:
            return 50.0, reasons, risks

        pct_b = (close - lower) / band_width

        if pct_b < 0:
            score = 75.0
            reasons.append("股价突破布林带下轨，可能超卖反弹")
        elif pct_b < 0.2:
            score = 70.0
            reasons.append("股价接近布林带下轨，偏低位")
        elif pct_b < 0.5:
            score = 55.0
        elif pct_b < 0.8:
            score = 45.0
        elif pct_b < 1.0:
            score = 30.0
            risks.append("股价接近布林带上轨，注意回调")
        else:
            score = 15.0
            risks.append("股价突破布林带上轨，短线过热")

        return clamp(score), reasons, risks


# ===========================================================
# 五、多周期共振评分（独立函数，在 analyzer 中调用）
# ===========================================================

def score_resonance(
    daily_score: float,
    hourly_score: float,
    daily_trend_score: float,
    hourly_trend_score: float,
) -> Tuple[float, List[str], List[str]]:
    """
    多周期共振评分

    规则:
    - 日线趋势分 > 60 且 小时线趋势分 > 60: 90 (双周期共振向上)
    - 日线 > 60 且 小时线 40-60: 65 (日线偏多, 小时线中性)
    - 日线 > 60 且 小时线 < 40: 55 (日线偏多, 小时线回调,
      可能是入场机会——但需结合动量判断)
    - 日线 40-60 且 小时线 > 60: 55
    - 日线 40-60 且 小时线 40-60: 50
    - 日线 < 40 且 小时线 > 60: 35 (弱反弹)
    - 日线 < 40 且 小时线 < 40: 10 (双周期共振向下)
    - 日线 < 40 且 小时线 40-60: 25
    """
    reasons: List[str] = []
    risks: List[str] = []

    d_bull = daily_trend_score > 60
    d_bear = daily_trend_score < 40
    h_bull = hourly_trend_score > 60
    h_bear = hourly_trend_score < 40

    if d_bull and h_bull:
        score = 90.0
        reasons.append("日线和小时线趋势共振向上")
    elif d_bull and not h_bear:
        score = 65.0
        reasons.append("日线趋势偏多，小时线中性")
    elif d_bull and h_bear:
        score = 55.0
        reasons.append("日线偏多但小时线回调，可能是短线回踩机会")
    elif not d_bear and not d_bull and h_bull:
        score = 55.0
        reasons.append("小时线偏多，日线中性")
    elif not d_bear and not d_bull:
        score = 50.0
        reasons.append("日线和小时线均处于中性区间")
    elif d_bear and h_bull:
        score = 35.0
        reasons.append("日线偏空，小时线反弹可能乏力")
        risks.append("日线偏空下的反弹")
    elif d_bear and not h_bull and not h_bear:
        score = 25.0
        reasons.append("日线偏空，小时线中性")
        risks.append("日线趋势向下")
    else:
        score = 10.0
        reasons.append("日线和小时线趋势共振向下")
        risks.append("双周期共振向下")

    return clamp(score), reasons, risks


def _val(row: pd.Series, key: str) -> Optional[float]:
    """安全获取 Series 中的 float 值"""
    if key not in row.index:
        return None
    v = row[key]
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None
