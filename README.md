# 🚀 A股量化交易系统

一个基于 Python 的 A股量化交易学习和开发框架，支持数据获取、策略开发、回测分析和可视化监控。

## ✨ 功能特性

- 📊 **数据获取**：支持 Akshare、Tushare 等多种数据源
- 📈 **策略开发**：提供策略基类，支持自定义策略开发
- 🔬 **回测系统**：完整的回测引擎，支持收益和风险指标计算
- 📉 **技术指标**：内置8种常用交易策略
- 🖥️ **可视化面板**：Streamlit 交互式监控界面
- 🤖 **机器学习**：支持基于 ML 的智能策略

## 📁 项目结构

```
learn-trading/
├── config/                     # 配置文件
│   ├── config.yaml            # 系统配置
│   └── secrets.yaml.example   # 密钥配置模板
├── dashboard/                  # Streamlit 前端
│   └── app.py                 # 主应用入口
├── data/                       # 数据存储目录
├── src/                        # 源代码
│   ├── data/                  # 数据获取模块
│   │   ├── data_source.py     # 数据源基类
│   │   └── akshare_source.py  # Akshare 数据源
│   ├── strategies/            # 交易策略
│   │   ├── base_strategy.py       # 策略基类
│   │   ├── double_ma_strategy.py  # 双均线策略
│   │   ├── macd_strategy.py       # MACD 策略
│   │   ├── rsi_strategy.py        # RSI 策略
│   │   ├── bollinger_strategy.py  # 布林带策略
│   │   ├── kdj_strategy.py        # KDJ 策略
│   │   ├── volume_price_strategy.py  # 量价策略
│   │   ├── multi_factor_strategy.py  # 多因子策略
│   │   └── ml_strategy.py         # 机器学习策略
│   └── backtest/              # 回测系统
│       ├── backtest_engine.py # 回测引擎
│       └── backtest_result.py # 回测结果
├── examples/                  # 示例代码
│   └── simple_backtest.py     # 简单回测示例
├── notebooks/                 # Jupyter 笔记本
├── logs/                      # 日志目录
├── requirements.txt           # 依赖列表
└── README.md                  # 项目说明
```

## 🛠️ 快速开始

### 1. 环境准备

```bash
# 克隆项目
cd learn-trading

# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置设置

```bash
# 复制配置模板
cp config/secrets.yaml.example config/secrets.yaml

# 编辑配置文件，填入你的 API Token（如需要）
# config/secrets.yaml
```

### 3. 启动可视化面板

```bash
# 启动 Streamlit 面板
streamlit run dashboard/app.py
```

访问 http://localhost:8501 即可使用。

### 4. 运行示例代码

```bash
# 运行简单回测示例
python examples/simple_backtest.py
```

## 🖥️ 可视化面板功能

| 页面 | 功能 |
|------|------|
| 🏠 **首页概览** | 资产总览、市场指数、策略状态、交易记录 |
| 📈 **行情数据** | 股票搜索、K线图表、技术指标、历史数据 |
| 🔬 **策略回测** | 策略选择、参数配置、回测执行、结果展示 |
| 📊 **收益分析** | 收益曲线、收益分布、风险指标 |
| ⚙️ **系统设置** | 基本设置、交易参数、通知配置 |

## 📚 内置策略说明

### 1. 双均线策略 (DoubleMAStrategy)

**基本原理**：利用两条不同周期的移动平均线（快线和慢线）的交叉来判断市场趋势方向。

**指标计算**：
- 快线(MA5): 5日收盘价的简单移动平均
- 慢线(MA20): 20日收盘价的简单移动平均

**交易信号**：
- 🟢 买入：快线从下向上穿越慢线（金叉）
- 🔴 卖出：快线从上向下跌破慢线（死叉）

**适用场景**：趋势明显的市场，中长线投资

**参数**：
| 参数 | 默认值 | 说明 |
|------|--------|------|
| fast_period | 5 | 快线周期 |
| slow_period | 20 | 慢线周期 |

---

### 2. MACD策略 (MACDStrategy)

**基本原理**：MACD是一种动量指标，通过计算两条指数移动平均线的差值来判断趋势强度和方向，被誉为"指标之王"。

**指标计算**：
- DIF(快线): EMA12 - EMA26
- DEA(慢线): DIF的9日EMA
- MACD柱: (DIF - DEA) × 2

**交易信号**：
- 🟢 买入：DIF从下向上穿越DEA，且MACD柱由负转正
- 🔴 卖出：DIF从上向下跌破DEA，且MACD柱由正转负

**适用场景**：中长线趋势交易，判断趋势转折点

**参数**：
| 参数 | 默认值 | 说明 |
|------|--------|------|
| fast_period | 12 | 快线周期 |
| slow_period | 26 | 慢线周期 |
| signal_period | 9 | 信号线周期 |

---

### 3. RSI策略 (RSIStrategy)

**基本原理**：RSI相对强弱指标衡量一定时期内上涨幅度与下跌幅度的比值，反映市场买卖力量的强弱。

**指标计算**：
- RSI = 100 - 100/(1 + RS)
- RS = N日内上涨幅度平均 / N日内下跌幅度平均

**交易信号**：
- 🟢 买入：RSI从超卖区( < 30)回升突破30
- 🔴 卖出：RSI从超买区( > 70)回落跌破70

**适用场景**：震荡市场，判断短期超买超卖

**参数**：
| 参数 | 默认值 | 说明 |
|------|--------|------|
| period | 14 | RSI周期 |
| oversold | 30 | 超卖阈值 |
| overbought | 70 | 超买阈值 |

---

### 4. 布林带策略 (BollingerStrategy)

**基本原理**：布林带由三条轨道线组成，利用统计学原理，假设价格在大多数时间会在一定范围内波动。

**指标计算**：
- 中轨: N日移动平均线(MA)
- 上轨: 中轨 + K × N日标准差
- 下轨: 中轨 - K × N日标准差

**交易信号**：
- 🟢 买入：价格从下轨下方回升突破下轨
- 🔴 卖出：价格从上轨上方回落跌破上轨

**适用场景**：震荡盘整市场，捕捉短期超买超卖

**参数**：
| 参数 | 默认值 | 说明 |
|------|--------|------|
| period | 20 | 计算周期 |
| std_dev | 2.0 | 标准差倍数 |

---

### 5. KDJ策略 (KDJStrategy)

**基本原理**：KDJ指标是一种摆动指标，通过比较收盘价与一段时间内的价格区间位置，判断超买超卖状态。

**指标计算**：
- RSV = (收盘价 - N日最低价) / (N日最高价 - N日最低价) × 100
- K值 = RSV的移动平均
- D值 = K值的移动平均
- J值 = 3K - 2D

**交易信号**：
- 🟢 买入：K线从下向上穿越D线（金叉），且在超卖区
- 🔴 卖出：K线从上向下跌破D线（死叉），且在超买区

**适用场景**：短线交易，震荡市场

**参数**：
| 参数 | 默认值 | 说明 |
|------|--------|------|
| n | 9 | N周期 |
| oversold | 20 | 超卖阈值 |
| overbought | 80 | 超买阈值 |

---

### 6. 量价策略 (VolumePriceStrategy)

**基本原理**：成交量是价格的先行指标，通过分析成交量与价格的配合关系判断趋势可靠性。

**量价关系**：
| 价 | 量 | 含义 | 信号 |
|---|---|---|---|
| ↗ | ↗ | 放量上涨 | 健康上涨，看多 |
| ↗ | ↘ | 缩量上涨 | 上涨乏力，谨慎 |
| ↘ | ↗ | 放量下跌 | 恐慌抛售，观望 |
| ↘ | ↘ | 缩量下跌 | 卖盘枯竭，可能反弹 |

**交易信号**：
- 🟢 买入：放量上涨 + 价格突破
- 🔴 卖出：天量滞涨 / 放量下跌

**适用场景**：趋势确认，判断突破有效性

**参数**：
| 参数 | 默认值 | 说明 |
|------|--------|------|
| volume_ma_period | 20 | 成交量均线周期 |
| volume_surge_threshold | 1.5 | 放量阈值(倍) |

---

### 7. 多因子策略 (MultiFactorStrategy)

**基本原理**：将多个技术指标综合起来，通过加权打分得出综合得分，避免单一指标的局限性。

**因子构成**：
| 因子 | 权重 | 说明 |
|---|---|---|
| MA趋势 | 25% | 短期MA与长期MA的位置关系 |
| MACD | 25% | 动量方向和强度 |
| RSI | 25% | 超买超卖状态 |
| 成交量 | 25% | 量价配合程度 |

**综合得分**：
- 得分 > 70: 强烈看多
- 得分 < 30: 强烈看空

**交易信号**：
- 🟢 买入：综合得分从下向上突破70
- 🔴 卖出：综合得分从上向下跌破30

**适用场景**：综合判断市场状态，过滤假信号

**参数**：
| 参数 | 默认值 | 说明 |
|------|--------|------|
| buy_threshold | 70 | 买入阈值 |
| sell_threshold | 30 | 卖出阈值 |

---

### 8. 机器学习策略 (MLStrategy)

**基本原理**：使用随机森林算法，基于历史数据中的多个技术指标特征，训练模型预测未来股价涨跌方向。

**特征工程**（12个特征）：
- 价格特征: 1日/5日/10日/20日收益率
- 波动特征: 10日/20日波动率
- 趋势特征: MA差值、MACD柱
- 动量特征: RSI
- 成交量特征: 量比
- 位置特征: 价格相对位置

**交易信号**：
- 🟢 买入：上涨概率 > 60%
- 🔴 卖出：上涨概率 < 40%

**适用场景**：有足够历史数据（建议>250日）

**参数**：
| 参数 | 默认值 | 说明 |
|------|--------|------|
| train_window | 200 | 训练窗口 |
| predict_window | 5 | 预测周期 |
| buy_threshold | 0.6 | 买入概率阈值 |

**注意**：需要安装 scikit-learn

---

## 📊 回测指标说明

| 指标 | 说明 |
|------|------|
| 总收益率 | 回测期间的总收益比例 |
| 年化收益率 | 折算的年化收益 |
| 最大回撤 | 从最高点到最低点的最大跌幅 |
| 夏普比率 | 风险调整后的收益指标 |
| 胜率 | 盈利交易次数占比 |
| 盈亏比 | 平均盈利与平均亏损的比值 |

## 💻 代码使用示例

### 数据获取

```python
from src.data.akshare_source import AkshareSource

# 创建数据源
data_source = AkshareSource()

# 获取股票日K线数据
data = data_source.get_stock_daily(
    symbol="000001",      # 股票代码
    start_date="20230101",
    end_date="20231231"
)
```

### 策略开发

```python
from src.strategies.base_strategy import BaseStrategy, Signal

class MyStrategy(BaseStrategy):
    """自定义策略"""
    
    def _init_params(self):
        self.period = self.params.get('period', 20)
    
    def calculate_indicators(self, data):
        df = data.copy()
        df['MA'] = df['close'].rolling(self.period).mean()
        return df
    
    def generate_signal(self, data):
        if len(data) < self.period:
            return Signal.HOLD
        
        current = data.iloc[-1]
        prev = data.iloc[-2]
        
        # 价格上穿均线买入
        if prev['close'] < prev['MA'] and current['close'] > current['MA']:
            return Signal.BUY
        
        # 价格下穿均线卖出
        if prev['close'] > prev['MA'] and current['close'] < current['MA']:
            return Signal.SELL
        
        return Signal.HOLD
```

### 回测运行

```python
from src.backtest.backtest_engine import BacktestEngine
from src.strategies.double_ma_strategy import DoubleMAStrategy

# 创建策略
strategy = DoubleMAStrategy(
    name="双均线策略",
    params={'fast_period': 5, 'slow_period': 20}
)

# 创建回测引擎
engine = BacktestEngine(
    strategy=strategy,
    initial_capital=1000000,   # 初始资金
    commission_rate=0.0003,    # 佣金万三
    slippage_rate=0.0001       # 滑点万一
)

# 执行回测
result = engine.run(data, symbol="000001")

# 输出结果
print(result.get_summary())
```

## ⚠️ 风险提示

1. **本系统仅供学习研究使用**
2. 历史回测不代表未来收益
3. 实盘交易前请充分测试和验证
4. 机器学习模型可能过拟合历史数据
5. 投资有风险，入市需谨慎

## ✅ 开发进度

- [x] 数据获取模块（Akshare）
- [x] 策略基类框架
- [x] 双均线策略
- [x] MACD策略
- [x] RSI策略
- [x] 布林带策略
- [x] KDJ策略
- [x] 量价策略
- [x] 多因子策略
- [x] 机器学习策略
- [x] 回测引擎
- [x] Streamlit 可视化面板
- [ ] 风控模块
- [ ] 券商实盘接口
- [ ] 多股票组合回测
- [ ] 策略优化器

## 📖 学习资源

- [Akshare 文档](https://akshare.akfamily.xyz/)
- [Streamlit 文档](https://docs.streamlit.io/)
- [量化投资入门](https://www.joinquant.com/)
- [Backtrader 文档](https://www.backtrader.com/)
- [scikit-learn 文档](https://scikit-learn.org/)

## 📜 License

MIT License

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！
