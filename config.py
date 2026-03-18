"""
股票技术分析系统 - 配置文件
集中管理所有参数、权重、阈值，方便后续调优。
"""

from dataclasses import dataclass, field
from typing import Dict, List


# ============================================================
# 一、技术指标参数
# ============================================================

@dataclass
class MAConfig:
    """均线参数"""
    periods: List[int] = field(default_factory=lambda: [5, 10, 20, 60])


@dataclass
class EMAConfig:
    """指数均线参数"""
    fast: int = 12
    slow: int = 26


@dataclass
class MACDConfig:
    """MACD 参数"""
    fast: int = 12
    slow: int = 26
    signal: int = 9


@dataclass
class RSIConfig:
    """RSI 参数"""
    period: int = 14
    overbought: float = 70.0
    oversold: float = 30.0


@dataclass
class KDJConfig:
    """KDJ 参数"""
    k_period: int = 9
    d_period: int = 3
    j_period: int = 3
    overbought: float = 80.0
    oversold: float = 20.0


@dataclass
class BollingerConfig:
    """布林带参数"""
    period: int = 20
    std_dev: float = 2.0


@dataclass
class ATRConfig:
    """ATR 参数"""
    period: int = 14
    high_volatility_pct: float = 4.0   # ATR/价格 > 4% 视为高波动
    very_high_pct: float = 6.0         # > 6% 视为极高波动
    low_volatility_pct: float = 2.0    # < 2% 视为低波动


@dataclass
class VolumeConfig:
    """成交量参数"""
    ma_periods: List[int] = field(default_factory=lambda: [5, 10])
    high_volume_ratio: float = 1.5     # 放量阈值
    low_volume_ratio: float = 0.7      # 缩量阈值


@dataclass
class OBVConfig:
    """OBV 参数"""
    ma_period: int = 20


@dataclass
class WRConfig:
    """威廉指标参数"""
    period: int = 14
    overbought: float = -20.0
    oversold: float = -80.0


@dataclass
class ADXConfig:
    """ADX 参数"""
    period: int = 14
    strong_trend: float = 25.0
    weak_trend: float = 20.0


@dataclass
class IndicatorConfig:
    """所有技术指标参数的聚合"""
    ma: MAConfig = field(default_factory=MAConfig)
    ema: EMAConfig = field(default_factory=EMAConfig)
    macd: MACDConfig = field(default_factory=MACDConfig)
    rsi: RSIConfig = field(default_factory=RSIConfig)
    kdj: KDJConfig = field(default_factory=KDJConfig)
    bollinger: BollingerConfig = field(default_factory=BollingerConfig)
    atr: ATRConfig = field(default_factory=ATRConfig)
    volume: VolumeConfig = field(default_factory=VolumeConfig)
    obv: OBVConfig = field(default_factory=OBVConfig)
    wr: WRConfig = field(default_factory=WRConfig)
    adx: ADXConfig = field(default_factory=ADXConfig)


# ============================================================
# 二、评分权重配置
# ============================================================

@dataclass
class DimensionWeights:
    """一级维度权重 (总和 = 1.0)"""
    trend: float = 0.35
    momentum: float = 0.20
    volume_price: float = 0.25
    volatility: float = 0.10
    resonance: float = 0.10


@dataclass
class TrendSubWeights:
    """趋势维度子权重"""
    ma_alignment: float = 0.40
    macd: float = 0.35
    ema_trend: float = 0.25


@dataclass
class MomentumSubWeights:
    """动量维度子权重"""
    kdj: float = 0.40
    rsi: float = 0.40
    wr: float = 0.20


@dataclass
class VolumePriceSubWeights:
    """量价维度子权重"""
    volume_ratio: float = 0.30
    obv: float = 0.30
    volume_price_pattern: float = 0.40


@dataclass
class VolatilitySubWeights:
    """波动维度子权重"""
    atr: float = 0.40
    bollinger_position: float = 0.60


@dataclass
class ScoringWeights:
    """评分权重总配置"""
    dimensions: DimensionWeights = field(default_factory=DimensionWeights)
    trend: TrendSubWeights = field(default_factory=TrendSubWeights)
    momentum: MomentumSubWeights = field(default_factory=MomentumSubWeights)
    volume_price: VolumePriceSubWeights = field(default_factory=VolumePriceSubWeights)
    volatility: VolatilitySubWeights = field(default_factory=VolatilitySubWeights)


# ============================================================
# 三、决策阈值
# ============================================================

@dataclass
class DecisionThresholds:
    """最终决策的分数阈值"""
    buy: float = 70.0       # >= 70 买入
    hold: float = 40.0      # 40-69 观望
    # < 40 卖出


# ============================================================
# 四、数据获取配置
# ============================================================

@dataclass
class DataConfig:
    """数据获取相关配置"""
    # 日线默认获取天数
    daily_lookback_days: int = 250
    # 小时线默认回溯天数
    hourly_lookback_days: int = 60
    # 复权方式: None 不复权, "qfq" 前复权, "hfq" 后复权
    adjust: str = "qfq"


# ============================================================
# 五、量价形态分析参数
# ============================================================

@dataclass
class VolumePricePatternConfig:
    """量价形态判断阈值"""
    price_up_threshold: float = 0.5      # 涨幅 > 0.5% 算上涨
    price_down_threshold: float = -0.5   # 跌幅 < -0.5% 算下跌
    volume_expand_ratio: float = 1.3     # 量比 > 1.3 算放量
    volume_shrink_ratio: float = 0.7     # 量比 < 0.7 算缩量
    lookback_bars: int = 5               # 回看最近 N 根K线分析量价形态


# ============================================================
# 六、输出显示相关的原因数量
# ============================================================

@dataclass
class ReportConfig:
    """报告输出配置"""
    top_n_reasons: int = 5
    top_n_risks: int = 3


# ============================================================
# 总配置
# ============================================================

@dataclass
class SystemConfig:
    """系统总配置"""
    indicators: IndicatorConfig = field(default_factory=IndicatorConfig)
    scoring: ScoringWeights = field(default_factory=ScoringWeights)
    decision: DecisionThresholds = field(default_factory=DecisionThresholds)
    data: DataConfig = field(default_factory=DataConfig)
    volume_price_pattern: VolumePricePatternConfig = field(default_factory=VolumePricePatternConfig)
    report: ReportConfig = field(default_factory=ReportConfig)


# 默认全局配置实例
DEFAULT_CONFIG = SystemConfig()
