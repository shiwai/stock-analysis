# 股票技术分析系统

基于多指标加权评分模型的中国A股/港股技术分析系统。输入股票代码，自动拉取最新行情，计算技术指标，输出买入/观望/卖出建议及详细理由。

## 功能特点

- **双市场支持**: A股 + 港股
- **数据源**: yfinance (Yahoo Finance)，全球 CDN，无严重限流
- **多周期分析**: 日线 + 小时线，支持多周期共振判断
- **15+ 技术指标**: MA/EMA/MACD/RSI/KDJ/布林带/ATR/OBV/WR/ADX 等
- **五维评分体系**: 趋势(35%) + 动量(20%) + 量价(25%) + 波动(10%) + 共振(10%)
- **量化评分**: 所有规则可计算、可复现，总分 0-100 映射为买入/观望/卖出
- **结构化输出**: 控制台友好文本 + JSON 两种格式
- **工程化架构**: 模块化设计，参数配置化，易于扩展

## 安装

### 1. 克隆项目

```bash
git clone <repo-url>
cd stock-analysis
```

### 2. 创建虚拟环境（推荐）

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 命令行调用

```bash
# 按名称搜索分析（推荐，不用记代码）
python main.py --name 茅台
python main.py --name 腾讯 --market HK
python main.py --name 比亚迪 --intervals 1d

# 按代码分析
python main.py --symbol 600519 --market A --intervals 1d 1h

# 分析腾讯（港股，仅日线）
python main.py --symbol 00700 --market HK --intervals 1d

# JSON 格式输出
python main.py --symbol 000858 --market A --format json

# 显示详细日志
python main.py --symbol 600519 --market A -v
```

> 使用 `--name` 时，如果有多个匹配结果会列出让你选择；`--market` 可省略，默认搜索 A 股和港股。

### Python 函数调用

```python
from analyzer import analyze_stock
from reporter import print_report

# 按名称分析（自动匹配第一个结果）
result = analyze_stock(name="茅台")

# 按代码分析
result = analyze_stock(symbol="600519", market="A", intervals=["1d", "1h"])

# 控制台输出
print_report(result)

# 获取结构化数据
data = result.to_dict()
print(data["total_score"])     # 总分
print(data["decision"])        # 买入/观望/卖出
print(data["suitable_to_buy"]) # 是/否/谨慎观察
```

## 评分体系

### 维度权重

| 维度 | 权重 | 说明 |
|------|------|------|
| 趋势 | 35% | MA排列、MACD金叉死叉、EMA方向 |
| 动量 | 20% | KDJ超买超卖、RSI区间、WR |
| 量价 | 25% | 量比、OBV、量价形态（放量上涨/缩量回调等） |
| 波动 | 10% | ATR波动率、布林带位置 |
| 共振 | 10% | 日线与小时线趋势一致性 |

### 决策映射

| 总分 | 判断 | 适合入手 |
|------|------|----------|
| >= 70 | 买入 | 是 |
| 55-69 | 观望 | 谨慎观察 |
| 40-54 | 观望 | 否 |
| < 40 | 卖出 | 否 |

## 项目结构

```
stock-analysis/
├── main.py           # 命令行入口
├── config.py         # 参数配置、权重、阈值
├── data_fetcher.py   # yfinance 数据获取
├── indicators.py     # 技术指标计算
├── scorer.py         # 指标评分逻辑
├── analyzer.py       # 综合分析逻辑
├── reporter.py       # 结果输出
├── utils.py          # 工具函数
├── requirements.txt
├── README.md
└── tests/
    ├── test_indicators.py
    └── test_scorer.py
```

## 运行测试

```bash
pytest tests/ -v
```

## 注意事项

1. **网络要求**: 需要能访问 Yahoo Finance（yfinance 底层数据源）
2. **小时线数据限制**: yfinance 小时线最多回溯 730 天（约 2 年）
3. **频率限制**: 短时间大量请求可能被 Yahoo 临时限流，通常等几分钟即恢复
4. **股票名称**: yfinance 返回英文名称，如需中文名可在 `watchlist.json` 的 `note` 字段维护
5. **免责声明**: 本系统仅供学习和参考，不构成投资建议

## 配置调优

所有参数集中在 `config.py` 中，可根据需要调整：

- **指标参数**: MA周期、RSI超买超卖阈值、布林带标准差倍数等
- **评分权重**: 各维度及子指标权重
- **决策阈值**: 买入/观望/卖出的分数线
- **数据参数**: 回溯天数

## 后续扩展方向

1. **更多周期**: 周线、30分钟线
2. **基本面因子**: PE/PB/ROE 等估值指标
3. **板块分析**: 行业强弱对比
4. **回测模块**: 基于历史数据验证策略有效性
5. **实时监控**: 定时扫描自选股并推送信号
6. **机器学习**: 用历史数据训练权重，替代人工设定
