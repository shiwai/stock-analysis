"""
股票技术分析系统 - 命令行入口

用法:
    # 按名称分析
    python main.py --name 茅台
    python main.py --name 腾讯 --market HK

    # 按代码分析
    python main.py --symbol 600519 --market A --intervals 1d 1h

    # 批量分析自选股
    python main.py --watchlist watchlist.json
    python main.py --watchlist watchlist.json --detail

    # 多只股票
    python main.py --symbol 600519 000858 002594 --market A
    python main.py --name 茅台 比亚迪 宁德时代
"""

import argparse
import logging
import sys
from typing import List, Tuple

from analyzer import analyze_stock, analyze_batch, load_watchlist
from data_fetcher import DataFetcher
from reporter import print_report, print_batch_report


def _resolve_single_name(
    name: str,
    market: str | None,
    fetcher: DataFetcher,
    interactive: bool = True,
) -> Tuple[str, str]:
    """
    按名称解析出 (symbol, market)。
    interactive=True 时多结果让用户选择; False 时取第一个。
    """
    results = fetcher.search_by_name(name, market)

    if not results:
        raise ValueError(f"未找到包含「{name}」的股票")

    if len(results) == 1 or not interactive:
        code, stock_name, mkt = results[0]
        mkt_label = "A股" if mkt == "A" else "港股"
        print(f"  匹配: {stock_name} ({code}) [{mkt_label}]")
        return code, mkt

    # 多个匹配，让用户选择
    print(f"  「{name}」找到 {len(results)} 个匹配:")
    for i, (code, stock_name, mkt) in enumerate(results, 1):
        mkt_label = "A股" if mkt == "A" else "港股"
        print(f"    {i}. {stock_name} ({code}) [{mkt_label}]")

    while True:
        try:
            choice = input("  请输入序号 (回车选第1个): ").strip()
            idx = 0 if choice == "" else int(choice) - 1
            if 0 <= idx < len(results):
                code, stock_name, mkt = results[idx]
                return code, mkt
            print(f"  请输入 1-{len(results)} 之间的数字。")
        except ValueError:
            print("  请输入有效数字。")
        except (KeyboardInterrupt, EOFError):
            print("\n已取消。")
            sys.exit(1)


def _run_single(args) -> None:
    """单只股票分析"""
    fetcher = DataFetcher()
    market = args.market.upper() if args.market else None

    if args.name:
        name = args.name[0]
        print(f"正在搜索「{name}」...")
        symbol, resolved_market = _resolve_single_name(name, market, fetcher)
    else:
        symbol = args.symbol[0]
        if not market:
            print("错误: 使用 --symbol 时必须指定 --market (A 或 HK)。")
            sys.exit(1)
        resolved_market = market

    result = analyze_stock(
        symbol=symbol,
        market=resolved_market,
        intervals=args.intervals,
    )
    print_report(result, format=args.format)


def _run_batch_from_args(args) -> None:
    """从命令行参数批量分析多只股票"""
    fetcher = DataFetcher()
    market = args.market.upper() if args.market else None

    stocks: List[dict] = []

    if args.name:
        # 每个名称先搜索名字列表（不需要交互，首次获取后复用缓存数据）
        print(f"正在搜索 {len(args.name)} 只股票...")
        for name in args.name:
            try:
                sym, mkt = _resolve_single_name(name, market, fetcher, interactive=False)
                stocks.append({"symbol": sym, "market": mkt})
            except ValueError as e:
                print(f"  [!] {e}")
    else:
        if not market:
            print("错误: 使用 --symbol 时必须指定 --market (A 或 HK)。")
            sys.exit(1)
        for sym in args.symbol:
            stocks.append({"symbol": sym, "market": market})

    if not stocks:
        print("没有有效的股票可分析。")
        sys.exit(1)

    results = analyze_batch(stocks, intervals=args.intervals)
    print_batch_report(results, format=args.format, detail=args.detail)


def _run_watchlist(args) -> None:
    """从自选股配置文件批量分析"""
    stocks, wl_intervals = load_watchlist(args.watchlist)
    intervals = args.intervals if args.intervals != ["1d", "1h"] else (wl_intervals or ["1d", "1h"])

    print(f"从 {args.watchlist} 加载了 {len(stocks)} 只自选股")
    results = analyze_batch(stocks, intervals=intervals)
    print_batch_report(results, format=args.format, detail=args.detail)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="股票技术分析系统 - 基于多指标加权评分模型",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 单只分析
  python main.py --name 茅台
  python main.py --symbol 600519 --market A

  # 多只分析
  python main.py --name 茅台 比亚迪 宁德时代
  python main.py --symbol 600519 000858 --market A

  # 自选股列表
  python main.py --watchlist watchlist.json
  python main.py --watchlist watchlist.json --detail
        """,
    )
    parser.add_argument(
        "--symbol", "-s",
        nargs="+",
        help="股票代码，支持多个 (如 600519 000858 002594)",
    )
    parser.add_argument(
        "--name", "-n",
        nargs="+",
        help="股票名称，支持多个 (如 茅台 比亚迪 宁德时代)",
    )
    parser.add_argument(
        "--market", "-m",
        choices=["A", "HK", "a", "hk"],
        help="市场类型: A(A股) 或 HK(港股)",
    )
    parser.add_argument(
        "--watchlist", "-w",
        help="自选股配置文件路径 (JSON格式，参见 watchlist.json)",
    )
    parser.add_argument(
        "--intervals", "-i",
        nargs="+",
        default=["1d", "1h"],
        choices=["1d", "1h"],
        help="分析周期，可多选 (默认: 1d 1h)",
    )
    parser.add_argument(
        "--format", "-f",
        default="console",
        choices=["console", "json"],
        help="输出格式 (默认: console)",
    )
    parser.add_argument(
        "--detail", "-d",
        action="store_true",
        help="批量分析时同时输出每只股票的详细报告",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="显示详细日志",
    )

    args = parser.parse_args()

    if not args.symbol and not args.name and not args.watchlist:
        parser.error("请至少指定 --symbol、--name 或 --watchlist 其中之一。")

    # 配置日志
    log_level = logging.DEBUG if args.verbose else logging.WARNING
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    try:
        if args.watchlist:
            _run_watchlist(args)
        elif (args.symbol and len(args.symbol) > 1) or (args.name and len(args.name) > 1):
            _run_batch_from_args(args)
        else:
            _run_single(args)
    except KeyboardInterrupt:
        print("\n分析已取消。")
        sys.exit(1)
    except Exception as e:
        logging.error(f"分析失败: {e}")
        print(f"\n错误: {e}")
        print("请检查股票代码是否正确，网络是否通畅。")
        sys.exit(1)


if __name__ == "__main__":
    main()
