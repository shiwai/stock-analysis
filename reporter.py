"""
股票技术分析系统 - 结果输出模块
支持控制台友好文本和 JSON 两种输出格式。
"""

import json
import sys
from typing import Any, Dict, List

from analyzer import AnalysisResult


def format_console_report(result: AnalysisResult) -> str:
    """
    生成控制台友好的文本报告。
    """
    market_name = "A股" if result.market == "A" else "港股"
    intervals_str = " + ".join(result.intervals)

    lines = [
        "",
        "=" * 60,
        f"  股票技术分析报告",
        "=" * 60,
        f"  股票代码: {result.symbol}",
        f"  股票名称: {result.name}",
        f"  市    场: {market_name}",
        f"  分析时间: {result.analysis_time}",
        f"  分析周期: {intervals_str}",
        "-" * 60,
    ]

    # 技术指标最新值
    lines.append("  【技术指标最新值】")
    for interval, values in result.indicator_values.items():
        lines.append(f"  --- {interval} ---")
        # 价格信息
        if "close" in values:
            lines.append(f"    收盘价: {values['close']}")
        # MA
        ma_parts = []
        for key in ["ma_5", "ma_10", "ma_20", "ma_60"]:
            if key in values and values[key] is not None:
                ma_parts.append(f"{key.upper()}={values[key]:.2f}")
        if ma_parts:
            lines.append(f"    均  线: {', '.join(ma_parts)}")
        # EMA
        ema_parts = []
        for key in ["ema_12", "ema_26"]:
            if key in values and values[key] is not None:
                ema_parts.append(f"{key.upper()}={values[key]:.2f}")
        if ema_parts:
            lines.append(f"    EMA   : {', '.join(ema_parts)}")
        # MACD
        macd_parts = []
        for key, label in [("macd", "DIF"), ("macd_signal", "DEA"), ("macd_hist", "柱体")]:
            if key in values and values[key] is not None:
                macd_parts.append(f"{label}={values[key]:.4f}")
        if macd_parts:
            lines.append(f"    MACD  : {', '.join(macd_parts)}")
        # RSI
        if "rsi" in values and values["rsi"] is not None:
            lines.append(f"    RSI   : {values['rsi']:.2f}")
        # KDJ
        kdj_parts = []
        for key, label in [("kdj_k", "K"), ("kdj_d", "D"), ("kdj_j", "J")]:
            if key in values and values[key] is not None:
                kdj_parts.append(f"{label}={values[key]:.2f}")
        if kdj_parts:
            lines.append(f"    KDJ   : {', '.join(kdj_parts)}")
        # 布林带
        boll_parts = []
        for key, label in [("boll_upper", "上轨"), ("boll_mid", "中轨"), ("boll_lower", "下轨")]:
            if key in values and values[key] is not None:
                boll_parts.append(f"{label}={values[key]:.2f}")
        if boll_parts:
            lines.append(f"    布林带: {', '.join(boll_parts)}")
        # ATR
        if "atr" in values and values["atr"] is not None:
            atr_pct = values.get("atr_pct")
            atr_str = f"{values['atr']:.2f}"
            if atr_pct is not None:
                atr_str += f" ({atr_pct:.2f}%)"
            lines.append(f"    ATR   : {atr_str}")
        # 量比
        if "volume_ratio" in values and values["volume_ratio"] is not None:
            lines.append(f"    量  比: {values['volume_ratio']:.2f}")
        # WR
        if "wr" in values and values["wr"] is not None:
            lines.append(f"    WR    : {values['wr']:.2f}")
        # ADX
        if "adx" in values and values["adx"] is not None:
            lines.append(f"    ADX   : {values['adx']:.2f}")

    # 评分详情
    lines.append("-" * 60)
    lines.append("  【各维度评分】")
    lines.append(f"  {'维度':<10} {'得分':>8} {'权重':>8} {'加权分':>8}")
    lines.append(f"  {'-' * 40}")

    for key, detail in result.scoring.dimensions.items():
        lines.append(
            f"  {detail.name:<10} {detail.score:>8.2f} {detail.weight:>8.0%} {detail.weighted_score:>8.2f}"
        )
        if detail.sub_scores:
            for sub_name, sub_score in detail.sub_scores.items():
                if isinstance(sub_score, float):
                    lines.append(f"    ├─ {sub_name}: {sub_score:.2f}")
                else:
                    lines.append(f"    ├─ {sub_name}: {sub_score}")

    lines.append(f"  {'-' * 40}")
    lines.append(f"  {'总分':<10} {result.scoring.total_score:>8.2f}")

    # 结论
    lines.append("-" * 60)
    lines.append("  【分析结论】")
    lines.append(f"  最终判断: {result.decision}")
    lines.append(f"  是否适合入手: {result.suitable_to_buy}")

    # 原因
    if result.reasons:
        lines.append("")
        lines.append("  【主要原因】")
        for i, reason in enumerate(result.reasons, 1):
            lines.append(f"  {i}. {reason}")

    # 风险
    if result.risks:
        lines.append("")
        lines.append("  【风险提示】")
        for i, risk in enumerate(result.risks, 1):
            lines.append(f"  [!] {risk}")

    lines.append("")
    lines.append("=" * 60)
    lines.append("  免责声明: 本分析仅供参考，不构成投资建议。")
    lines.append("  投资有风险，入市需谨慎。")
    lines.append("=" * 60)
    lines.append("")

    return "\n".join(lines)


def format_json_report(result: AnalysisResult, indent: int = 2) -> str:
    """生成 JSON 格式的报告"""
    data = result.to_dict()
    # 处理 datetime 序列化
    return json.dumps(data, ensure_ascii=False, indent=indent, default=str)


def format_batch_summary(results: List[AnalysisResult]) -> str:
    """
    生成批量分析的汇总排名表。
    按总分从高到低排序。
    """
    if not results:
        return "  无分析结果。"

    sorted_results = sorted(results, key=lambda r: r.scoring.total_score, reverse=True)

    lines = [
        "",
        "=" * 80,
        "  自选股批量分析汇总",
        "=" * 80,
        f"  分析时间: {sorted_results[0].analysis_time}",
        f"  共分析 {len(sorted_results)} 只股票",
        "-" * 80,
        f"  {'排名':<4} {'名称':<10} {'代码':<8} {'市场':<4} {'总分':>6} {'趋势':>6} {'动量':>6} {'量价':>6} {'判断':<6} {'适合入手':<8}",
        f"  {'-' * 72}",
    ]

    for i, r in enumerate(sorted_results, 1):
        mkt = "A股" if r.market == "A" else "港股"
        trend = r.scoring.dimensions.get("trend")
        momentum = r.scoring.dimensions.get("momentum")
        vol_price = r.scoring.dimensions.get("volume_price")
        trend_s = f"{trend.score:.0f}" if trend else "-"
        mom_s = f"{momentum.score:.0f}" if momentum else "-"
        vp_s = f"{vol_price.score:.0f}" if vol_price else "-"

        lines.append(
            f"  {i:<4} {r.name:<10} {r.symbol:<8} {mkt:<4} "
            f"{r.scoring.total_score:>6.1f} {trend_s:>6} {mom_s:>6} {vp_s:>6} "
            f"{r.decision:<6} {r.suitable_to_buy:<8}"
        )

    lines.append(f"  {'-' * 72}")

    # 按判断分组统计
    buy_count = sum(1 for r in sorted_results if r.decision == "买入")
    hold_count = sum(1 for r in sorted_results if r.decision == "观望")
    sell_count = sum(1 for r in sorted_results if r.decision == "卖出")
    lines.append(f"  统计: 买入 {buy_count} | 观望 {hold_count} | 卖出 {sell_count}")

    # 推荐关注
    top_picks = [r for r in sorted_results if r.suitable_to_buy == "是"]
    if top_picks:
        names = ", ".join(f"{r.name}({r.scoring.total_score:.0f}分)" for r in top_picks)
        lines.append(f"  推荐关注: {names}")

    lines.append("")
    lines.append("=" * 80)
    lines.append("  免责声明: 本分析仅供参考，不构成投资建议。")
    lines.append("=" * 80)
    lines.append("")

    return "\n".join(lines)


def print_report(result: AnalysisResult, format: str = "console") -> None:
    """打印分析报告（自动处理 Windows 终端编码）"""
    text = format_json_report(result) if format == "json" else format_console_report(result)
    _safe_print(text)


def print_batch_report(
    results: List[AnalysisResult],
    format: str = "console",
    detail: bool = False,
) -> None:
    """
    打印批量分析报告。

    Parameters
    ----------
    results : list  分析结果列表
    format : str    "console" 或 "json"
    detail : bool   是否同时输出每只股票的详细报告
    """
    if format == "json":
        data = [r.to_dict() for r in results]
        _safe_print(json.dumps(data, ensure_ascii=False, indent=2, default=str))
        return

    # 先输出汇总表
    _safe_print(format_batch_summary(results))

    # 可选: 输出每只股票的详细报告
    if detail:
        for r in sorted(results, key=lambda x: x.scoring.total_score, reverse=True):
            _safe_print(format_console_report(r))


def _safe_print(text: str) -> None:
    """安全打印，处理 Windows 终端编码问题"""
    try:
        print(text)
    except UnicodeEncodeError:
        sys.stdout.buffer.write(text.encode("utf-8", errors="replace"))
        sys.stdout.buffer.write(b"\n")
