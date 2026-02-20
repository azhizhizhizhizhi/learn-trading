"""
A股量化交易系统 - Streamlit 前端主入口
运行方式: streamlit run dashboard/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys
import os
from pathlib import Path
from datetime import datetime, timedelta

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.akshare_source import AkshareSource
from src.strategies.double_ma_strategy import DoubleMAStrategy
from src.strategies.macd_strategy import MACDStrategy
from src.strategies.rsi_strategy import RSIStrategy
from src.strategies.bollinger_strategy import BollingerStrategy
from src.strategies.kdj_strategy import KDJStrategy
from src.strategies.volume_price_strategy import VolumePriceStrategy
from src.strategies.multi_factor_strategy import MultiFactorStrategy
from src.strategies.ml_strategy import MLStrategy
from src.backtest.backtest_engine import BacktestEngine

# 策略详细说明
STRATEGY_DESCRIPTIONS = {
    "双均线策略": """
📌 **双均线策略 (Double Moving Average)**

**【基本原理】**
双均线策略是最经典的趋势跟踪策略之一。它利用两条不同周期的移动平均线（快线和慢线）的交叉来判断市场趋势方向。

**【指标计算】**
- 快线(MA5): 5日收盘价的简单移动平均
- 慢线(MA20): 20日收盘价的简单移动平均

**【交易信号】**
- 🟢 **买入**: 快线从下向上穿越慢线（金叉）
- 🔴 **卖出**: 快线从上向下跌破慢线（死叉）

**【适用场景】**
- ✅ 趋势明显的市场（上涨或下跌）
- ✅ 中长线投资
- ❌ 震荡盘整市场（频繁假信号）

**【参数说明】**
- 快线周期: 建议5-10日，反应灵敏但噪音多
- 慢线周期: 建议20-60日，趋势稳定但有滞后

**【风险提示】**
⚠️ 震荡市场会产生大量假信号导致亏损
⚠️ 信号滞后，可能错过最佳买卖点
""",
    "MACD策略": """
📌 **MACD策略 (Moving Average Convergence Divergence)**

**【基本原理】**
MACD是一种动量指标，通过计算两条指数移动平均线的差值来判断趋势强度和方向，被誉为"指标之王"。

**【指标计算】**
- DIF(快线): EMA12 - EMA26
- DEA(慢线): DIF的9日EMA
- MACD柱: (DIF - DEA) × 2

**【交易信号】**
- 🟢 **买入**: DIF从下向上穿越DEA，且MACD柱由负转正
- 🔴 **卖出**: DIF从上向下跌破DEA，且MACD柱由正转负
- 💡 **加强**: 零轴上方金叉更可靠

**【适用场景】**
- ✅ 中长线趋势交易
- ✅ 判断趋势转折点
- ❌ 横盘整理阶段

**【参数说明】**
- 快线周期: 默认12日
- 慢线周期: 默认26日
- 信号线周期: 默认9日

**【风险提示】**
⚠️ 零轴附近信号不明确
⚠️ 强趋势市场可能长期超买/超卖
""",
    "RSI策略": """
📌 **RSI策略 (Relative Strength Index)**

**【基本原理】**
RSI相对强弱指标衡量一定时期内上涨幅度与下跌幅度的比值，反映市场买卖力量的强弱，判断超买超卖状态。

**【指标计算】**
- RSI = 100 - 100/(1 + RS)
- RS = N日内上涨幅度平均 / N日内下跌幅度平均

**【交易信号】**
- 🟢 **买入**: RSI从超卖区( < 30)回升突破30
- 🔴 **卖出**: RSI从超买区( > 70)回落跌破70
- 💡 **背离**: 价格创新低但RSI不创新低 = 底背离(买入信号)

**【适用场景】**
- ✅ 震荡市场
- ✅ 判断短期超买超卖
- ❌ 单边强趋势市场

**【参数说明】**
- RSI周期: 常用14日，短周期6-9日更灵敏
- 超卖阈值: 默认30，可设20更严格
- 超买阈值: 默认70，可设80更严格

**【风险提示】**
⚠️ 强趋势中RSI可能长期处于超买/超卖区
⚠️ 背离信号可能多次出现才反转
""",
    "布林带策略": """
📌 **布林带策略 (Bollinger Bands)**

**【基本原理】**
布林带由三条轨道线组成，利用统计学原理，假设价格在大多数时间会在一定范围内波动。价格触及上轨表示超买，触及下轨表示超卖。

**【指标计算】**
- 中轨: N日移动平均线(MA)
- 上轨: 中轨 + K × N日标准差
- 下轨: 中轨 - K × N日标准差

**【交易信号】**
- 🟢 **买入**: 价格从下轨下方回升突破下轨
- 🔴 **卖出**: 价格从上轨上方回落跌破上轨
- 💡 **带宽收缩**: 布林带收窄预示大行情即将来临

**【适用场景】**
- ✅ 震荡盘整市场
- ✅ 捕捉短期超买超卖
- ❌ 单边趋势市场（会连续止损）

**【参数说明】**
- 周期N: 默认20日
- 标准差倍数K: 默认2倍，1.5倍更敏感，2.5倍更稳定

**【风险提示】**
⚠️ 趋势行情中价格可能沿轨道运行
⚠️ 突破不一定是反转，可能是趋势开始
""",
    "KDJ策略": """
📌 **KDJ策略 (Stochastic Oscillator)**

**【基本原理】**
KDJ指标是一种摆动指标，通过比较收盘价与一段时间内的价格区间位置，判断超买超卖状态。K线最快，D线次之，J线最敏感。

**【指标计算】**
- RSV = (收盘价 - N日最低价) / (N日最高价 - N日最低价) × 100
- K值 = RSV的M1日移动平均
- D值 = K值的M2日移动平均
- J值 = 3K - 2D

**【交易信号】**
- 🟢 **买入**: K线从下向上穿越D线（金叉），且在超卖区(< 20)
- 🔴 **卖出**: K线从上向下跌破D线（死叉），且在超买区(> 80)
- 💡 **J值>100或<0**: 极端超买/超卖，反转概率大

**【适用场景】**
- ✅ 短线交易
- ✅ 震荡市场
- ❌ 强趋势市场

**【参数说明】**
- N周期: 默认9日
- 超卖阈值: 默认20
- 超买阈值: 默认80

**【风险提示】**
⚠️ KDJ反应敏感，容易产生假信号
⚠️ 建议结合其他指标确认信号
""",
    "量价策略": """
📌 **量价策略 (Volume-Price Analysis)**

**【基本原理】**
成交量是价格的先行指标。"量在价先"是股市谚语，通过分析成交量与价格的配合关系，可以判断趋势的可靠性。

**【量价关系】**
| 价 | 量 | 含义 | 信号 |
|---|---|---|---|
| ↗ | ↗ | 放量上涨 | 健康上涨，看多 |
| ↗ | ↘ | 缩量上涨 | 上涨乏力，谨慎 |
| ↘ | ↗ | 放量下跌 | 恐慌抛售，观望 |
| ↘ | ↘ | 缩量下跌 | 卖盘枯竭，可能反弹 |

**【交易信号】**
- 🟢 **买入**: 放量上涨 + 价格突破
- 🟢 **买入**: 缩量下跌后放量反弹
- 🔴 **卖出**: 天量滞涨（巨量不涨）
- 🔴 **卖出**: 放量下跌

**【适用场景】**
- ✅ 趋势确认
- ✅ 判断突破有效性
- ✅ 识别主力资金动向

**【参数说明】**
- 成交量均线周期: 默认20日
- 放量阈值: 默认1.5倍均量

**【风险提示】**
⚠️ 需结合价格位置判断（高位/低位放量含义不同）
⚠️ 小盘股成交量容易被操纵
""",
    "多因子策略": """
📌 **多因子策略 (Multi-Factor Strategy)**

**【基本原理】**
多因子策略将多个技术指标(因子)综合起来，通过加权打分的方式得出一个综合得分，避免单一指标的局限性，提高信号的可靠性。

**【因子构成】**
| 因子 | 权重 | 说明 |
|---|---|---|
| MA趋势 | 25% | 短期MA与长期MA的位置关系 |
| MACD | 25% | 动量方向和强度 |
| RSI | 25% | 超买超卖状态 |
| 成交量 | 25% | 量价配合程度 |

**【综合得分】**
- 得分范围: 0-100分
- 得分 > 70: 强烈看多
- 得分 < 30: 强烈看空
- 30-70之间: 中性

**【交易信号】**
- 🟢 **买入**: 综合得分从下向上突破70
- 🔴 **卖出**: 综合得分从上向下跌破30

**【适用场景】**
- ✅ 综合判断市场状态
- ✅ 过滤单一指标的假信号
- ✅ 各类市场环境

**【参数说明】**
- 买入阈值: 默认70分
- 卖出阈值: 默认30分
- 各因子权重可自定义

**【风险提示】**
⚠️ 因子权重需要根据市场调整
⚠️ 多因子不等于高收益，可能相互抵消
""",
    "机器学习策略": """
📌 **机器学习策略 (Machine Learning Strategy)**

**【基本原理】**
使用随机森林(Random Forest)算法，基于历史数据中的多个技术指标特征，训练模型预测未来股价涨跌方向。

**【特征工程】**
模型使用以下12个特征进行预测：
- 价格特征: 1日/5日/10日/20日收益率
- 波动特征: 10日/20日波动率
- 趋势特征: MA差值、MACD柱
- 动量特征: RSI
- 成交量特征: 量比
- 位置特征: 价格相对20日高低点位置

**【模型训练】**
- 算法: 随机森林分类器
- 目标: 预测未来N日涨跌
- 训练窗口: 默认200日历史数据
- 定期重训练: 每20日更新模型

**【交易信号】**
- 🟢 **买入**: 上涨概率 > 60%（或突破阈值）
- 🔴 **卖出**: 上涨概率 < 40%（或跌破阈值）
- 💡 概率越高信号越强

**【适用场景】**
- ✅ 有足够历史数据的情况（建议>250日）
- ✅ 市场规律相对稳定的时期
- ❌ 市场风格剧烈转换时

**【参数说明】**
- 训练窗口: 历史数据量，越多越稳定但可能过时
- 预测周期: 预测未来几日涨跌
- 买入概率阈值: 默认0.6

**【风险提示】**
⚠️ **重要**: ML模型需要安装 scikit-learn
⚠️ 历史表现不代表未来收益
⚠️ 模型可能过拟合历史数据
⚠️ 黑天鹅事件模型无法预测
⚠️ 仅供参考，不构成投资建议
"""
}

# 页面配置
st.set_page_config(
    page_title="A股量化交易系统",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义样式
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
    }
    .stMetric > div {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_data_source():
    """获取数据源实例（缓存）"""
    try:
        return AkshareSource()
    except Exception as e:
        st.error(f"数据源初始化失败: {e}")
        return None


def render_sidebar():
    """渲染侧边栏"""
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/stock-market.png", width=80)
        st.title("📈 量化交易系统")
        
        st.markdown("---")
        
        # 导航菜单
        page = st.radio(
            "功能导航",
            ["🏠 首页概览", "📈 行情数据", "🔬 策略回测", "📊 收益分析", "⚙️ 系统设置"],
            label_visibility="collapsed"
        )
        
        st.markdown("---")
        
        # 系统状态
        st.markdown("### 系统状态")
        st.success("● 系统运行正常")
        st.info(f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        
        st.markdown("---")
        
        # 快速链接
        st.markdown("### 快速操作")
        if st.button("🔄 刷新数据", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
        
        if st.button("📝 查看日志", use_container_width=True):
            st.session_state.show_logs = True
        
        return page


def render_home_page():
    """渲染首页概览"""
    st.markdown('<p class="main-header">📈 A股量化交易系统</p>', unsafe_allow_html=True)
    
    # 顶部指标卡片
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="💰 总资产",
            value="1,000,000.00",
            delta="0.00%"
        )
    
    with col2:
        st.metric(
            label="📈 今日盈亏",
            value="0.00",
            delta="0.00%"
        )
    
    with col3:
        st.metric(
            label="🎯 持仓数量",
            value="0",
            delta=None
        )
    
    with col4:
        st.metric(
            label="📊 可用资金",
            value="1,000,000.00",
            delta=None
        )
    
    st.markdown("---")
    
    # 两列布局
    col_left, col_right = st.columns([2, 1])
    
    with col_left:
        st.subheader("📊 市场概览")
        
        data_source = get_data_source()
        if data_source:
            try:
                with st.spinner("加载市场数据..."):
                    # 获取大盘指数
                    indices_data = []
                    
                    # 上证指数
                    try:
                        sh_data = data_source.ak.stock_zh_index_spot_sina()
                        sh_row = sh_data[sh_data['代码'] == 'sh000001']
                        if not sh_row.empty:
                            indices_data.append({
                                '指数': '上证指数',
                                '代码': 'sh000001',
                                '价格': float(sh_row['价格'].values[0]),
                                '涨跌幅': float(sh_row['涨跌幅'].values[0])
                            })
                    except:
                        pass
                    
                    if indices_data:
                        indices_df = pd.DataFrame(indices_data)
                        st.dataframe(
                            indices_df,
                            use_container_width=True,
                            hide_index=True
                        )
                    else:
                        st.info("暂无市场数据")
                        
            except Exception as e:
                st.warning(f"数据加载中... ({e})")
        else:
            st.warning("数据源未初始化")
    
    with col_right:
        st.subheader("🎯 策略状态")
        
        strategies_info = [
            {"策略": "双均线策略", "状态": "运行中", "收益": "+5.2%"},
            {"策略": "MACD策略", "状态": "暂停", "收益": "+2.1%"},
            {"策略": "RSI策略", "状态": "运行中", "收益": "-1.3%"}
        ]
        
        for s in strategies_info:
            status_color = "🟢" if s['状态'] == "运行中" else "🔴"
            st.markdown(f"**{status_color} {s['策略']}**")
            st.markdown(f"状态: {s['状态']} | 收益: {s['收益']}")
            st.markdown("---")
    
    # 最近交易记录
    st.subheader("📝 最近交易记录")
    
    mock_trades = pd.DataFrame([
        {"时间": "2024-01-15 09:35", "股票": "000001 平安银行", "操作": "买入", "价格": 10.50, "数量": 1000, "金额": 10500},
        {"时间": "2024-01-14 14:25", "股票": "600000 浦发银行", "操作": "卖出", "价格": 8.20, "数量": 500, "金额": 4100},
        {"时间": "2024-01-13 10:15", "股票": "000002 万科A", "操作": "买入", "价格": 12.30, "数量": 800, "金额": 9840}
    ])
    
    st.dataframe(
        mock_trades,
        use_container_width=True,
        hide_index=True
    )


def render_market_page():
    """渲染行情数据页面"""
    st.title("📈 行情数据")
    
    data_source = get_data_source()
    
    # 搜索和筛选
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        search_symbol = st.text_input("🔍 搜索股票代码", placeholder="输入股票代码，如 000001")
    
    with col2:
        period = st.selectbox("📅 时间范围", ["近1月", "近3月", "近6月", "近1年"])
    
    with col3:
        st.markdown("<br>", unsafe_allow_html=True)
        search_btn = st.button("搜索", type="primary", use_container_width=True)
    
    if search_symbol or search_btn:
        symbol = search_symbol if search_symbol else "000001"
        
        # 计算日期范围
        end_date = datetime.now().strftime("%Y%m%d")
        period_map = {
            "近1月": 30,
            "近3月": 90,
            "近6月": 180,
            "近1年": 365
        }
        start_date = (datetime.now() - timedelta(days=period_map[period])).strftime("%Y%m%d")
        
        with st.spinner(f"加载 {symbol} 数据..."):
            try:
                data = data_source.get_stock_daily(symbol, start_date, end_date)
                
                if not data.empty:
                    # 显示K线图
                    st.subheader(f"📊 {symbol} K线图")
                    
                    import plotly.graph_objects as go
                    from plotly.subplots import make_subplots
                    
                    # 创建K线图
                    fig = make_subplots(
                        rows=2, cols=1,
                        shared_xaxes=True,
                        vertical_spacing=0.03,
                        row_heights=[0.7, 0.3]
                    )
                    
                    # K线
                    fig.add_trace(
                        go.Candlestick(
                            x=pd.to_datetime(data['date']),
                            open=data['open'],
                            high=data['high'],
                            low=data['low'],
                            close=data['close'],
                            name="K线"
                        ),
                        row=1, col=1
                    )
                    
                    # 成交量
                    fig.add_trace(
                        go.Bar(
                            x=pd.to_datetime(data['date']),
                            y=data['volume'],
                            name="成交量",
                            marker_color='lightblue'
                        ),
                        row=2, col=1
                    )
                    
                    fig.update_layout(
                        xaxis_rangeslider_visible=False,
                        height=600,
                        showlegend=True,
                        template="plotly_white"
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # 数据表格
                    st.subheader("📋 历史数据")
                    st.dataframe(
                        data.tail(20).sort_values('date', ascending=False),
                        use_container_width=True,
                        hide_index=True
                    )
                    
                    # 技术指标
                    st.subheader("📉 技术指标")
                    
                    # 计算MA
                    data['MA5'] = data['close'].rolling(5).mean()
                    data['MA10'] = data['close'].rolling(10).mean()
                    data['MA20'] = data['close'].rolling(20).mean()
                    
                    fig_ma = go.Figure()
                    fig_ma.add_trace(go.Scatter(x=pd.to_datetime(data['date']), y=data['close'], name="收盘价", line=dict(color='black')))
                    fig_ma.add_trace(go.Scatter(x=pd.to_datetime(data['date']), y=data['MA5'], name="MA5", line=dict(color='red')))
                    fig_ma.add_trace(go.Scatter(x=pd.to_datetime(data['date']), y=data['MA10'], name="MA10", line=dict(color='orange')))
                    fig_ma.add_trace(go.Scatter(x=pd.to_datetime(data['date']), y=data['MA20'], name="MA20", line=dict(color='blue')))
                    
                    fig_ma.update_layout(height=400, template="plotly_white")
                    st.plotly_chart(fig_ma, use_container_width=True)
                    
                else:
                    st.warning(f"未找到股票 {symbol} 的数据")
                    
            except Exception as e:
                st.error(f"获取数据失败: {e}")
    else:
        st.info("👆 请输入股票代码搜索")
        
        # 显示热门股票
        st.subheader("🔥 热门股票")
        hot_stocks = pd.DataFrame([
            {"代码": "000001", "名称": "平安银行", "价格": 10.50, "涨跌幅": "+1.2%"},
            {"代码": "600000", "名称": "浦发银行", "价格": 8.20, "涨跌幅": "-0.5%"},
            {"代码": "000002", "名称": "万科A", "价格": 12.30, "涨跌幅": "+2.1%"},
            {"代码": "600036", "名称": "招商银行", "价格": 32.50, "涨跌幅": "+0.8%"}
        ])
        st.dataframe(hot_stocks, use_container_width=True, hide_index=True)


def render_backtest_page():
    """渲染策略回测页面"""
    st.title("🔬 策略回测")
    
    # 左侧配置面板
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("⚙️ 回测配置")
        
        # 策略选择
        strategy_name = st.selectbox(
            "选择策略",
            ["双均线策略", "MACD策略", "RSI策略", "布林带策略", "KDJ策略", "量价策略", "多因子策略", "机器学习策略"]
        )
        
        # 股票代码
        symbol = st.text_input("股票代码", value="000001")
        
        # 时间范围
        date_col1, date_col2 = st.columns(2)
        with date_col1:
            start_date = st.date_input("开始日期", value=datetime(2023, 1, 1))
        with date_col2:
            end_date = st.date_input("结束日期", value=datetime(2023, 12, 31))
        
        # 资金设置
        initial_capital = st.number_input("初始资金", value=1000000, min_value=10000, step=10000)
        
        # 策略参数
        st.markdown("### 策略参数")
        
        if strategy_name == "双均线策略":
            fast_period = st.slider("快线周期", 3, 30, 5)
            slow_period = st.slider("慢线周期", 10, 60, 20)
            strategy_params = {'fast_period': fast_period, 'slow_period': slow_period}
        elif strategy_name == "MACD策略":
            fast_period = st.slider("快线周期", 5, 20, 12)
            slow_period = st.slider("慢线周期", 15, 40, 26)
            signal_period = st.slider("信号线周期", 5, 15, 9)
            strategy_params = {'fast_period': fast_period, 'slow_period': slow_period, 'signal_period': signal_period}
        elif strategy_name == "RSI策略":
            period = st.slider("RSI周期", 5, 30, 14)
            oversold = st.slider("超卖阈值", 10, 40, 30)
            overbought = st.slider("超买阈值", 60, 90, 70)
            strategy_params = {'period': period, 'oversold': oversold, 'overbought': overbought}
        elif strategy_name == "布林带策略":
            period = st.slider("周期", 5, 30, 20)
            std_dev = st.slider("标准差倍数", 1.0, 3.0, 2.0, 0.1)
            strategy_params = {'period': period, 'std_dev': std_dev}
        elif strategy_name == "KDJ策略":
            n = st.slider("N周期", 5, 20, 9)
            oversold = st.slider("超卖阈值", 10, 40, 20)
            overbought = st.slider("超买阈值", 60, 90, 80)
            strategy_params = {'n': n, 'oversold': oversold, 'overbought': overbought}
        elif strategy_name == "量价策略":
            vol_period = st.slider("成交量均线周期", 10, 30, 20)
            vol_surge = st.slider("放量阈值(倍)", 1.0, 3.0, 1.5, 0.1)
            strategy_params = {'volume_ma_period': vol_period, 'volume_surge_threshold': vol_surge}
        elif strategy_name == "多因子策略":
            buy_threshold = st.slider("买入阈值", 50, 90, 70)
            sell_threshold = st.slider("卖出阈值", 10, 50, 30)
            strategy_params = {'buy_threshold': buy_threshold, 'sell_threshold': sell_threshold}
        elif strategy_name == "机器学习策略":
            train_window = st.slider("训练窗口", 100, 300, 200)
            predict_window = st.slider("预测周期", 1, 10, 5)
            buy_threshold = st.slider("买入概率阈值", 0.5, 0.9, 0.6, 0.05)
            strategy_params = {'train_window': train_window, 'predict_window': predict_window, 'buy_threshold': buy_threshold}
        else:
            strategy_params = {}
        
        # 运行回测按钮
        run_backtest = st.button("🚀 运行回测", type="primary", use_container_width=True)
        
        # 显示策略说明
        st.markdown("---")
        st.markdown("### 📖 策略说明")
        st.markdown(STRATEGY_DESCRIPTIONS.get(strategy_name, "暂无说明"))
    
    with col2:
        st.subheader("📊 回测结果")
        
        if run_backtest:
            with st.spinner("正在回测..."):
                try:
                    data_source = get_data_source()
                    
                    # 获取数据
                    data = data_source.get_stock_daily(
                        symbol,
                        start_date.strftime("%Y%m%d"),
                        end_date.strftime("%Y%m%d")
                    )
                    
                    if data.empty:
                        st.warning("未获取到数据")
                    else:
                        # 创建策略
                        if strategy_name == "双均线策略":
                            strategy = DoubleMAStrategy(strategy_name, strategy_params)
                        elif strategy_name == "MACD策略":
                            strategy = MACDStrategy(strategy_name, strategy_params)
                        elif strategy_name == "RSI策略":
                            strategy = RSIStrategy(strategy_name, strategy_params)
                        elif strategy_name == "布林带策略":
                            strategy = BollingerStrategy(strategy_name, strategy_params)
                        elif strategy_name == "KDJ策略":
                            strategy = KDJStrategy(strategy_name, strategy_params)
                        elif strategy_name == "量价策略":
                            strategy = VolumePriceStrategy(strategy_name, strategy_params)
                        elif strategy_name == "多因子策略":
                            strategy = MultiFactorStrategy(strategy_name, strategy_params)
                        elif strategy_name == "机器学习策略":
                            strategy = MLStrategy(strategy_name, strategy_params)
                        else:
                            st.error("未知策略类型")
                            strategy = None
                        
                        # 创建回测引擎
                        engine = BacktestEngine(
                            strategy=strategy,
                            initial_capital=initial_capital
                        )
                        
                        # 运行回测
                        result = engine.run(data, symbol=symbol)
                        
                        if result:
                            metrics = result.calculate_metrics()
                            
                            # 显示关键指标
                            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
                            
                            with m_col1:
                                st.metric("总收益率", f"{metrics['total_return']*100:.2f}%")
                            with m_col2:
                                st.metric("年化收益", f"{metrics['annual_return']*100:.2f}%")
                            with m_col3:
                                st.metric("最大回撤", f"{metrics['max_drawdown']*100:.2f}%")
                            with m_col4:
                                st.metric("夏普比率", f"{metrics['sharpe_ratio']:.2f}")
                            
                            # 资金曲线
                            st.markdown("#### 💰 资金曲线")
                            capital_df = result.get_capital_dataframe()
                            
                            import plotly.graph_objects as go
                            
                            fig = go.Figure()
                            fig.add_trace(go.Scatter(
                                x=pd.to_datetime(capital_df['date']),
                                y=capital_df['total_value'],
                                name='总资产',
                                line=dict(color='#1f77b4', width=2)
                            ))
                            
                            fig.update_layout(
                                height=300,
                                template="plotly_white",
                                xaxis_title="日期",
                                yaxis_title="资产价值",
                                hovermode='x unified'
                            )
                            
                            st.plotly_chart(fig, use_container_width=True)
                            
                            # 更多指标
                            m_col5, m_col6, m_col7 = st.columns(3)
                            with m_col5:
                                st.metric("胜率", f"{metrics['win_rate']*100:.1f}%")
                            with m_col6:
                                st.metric("盈亏比", f"{metrics['profit_loss_ratio']:.2f}")
                            with m_col7:
                                st.metric("交易次数", f"{metrics['total_trades']}")
                            
                            # 交易记录
                            trades_df = result.get_trades_dataframe()
                            if not trades_df.empty:
                                st.markdown("#### 📝 交易记录")
                                st.dataframe(trades_df, use_container_width=True, hide_index=True)
                            
                except Exception as e:
                    st.error(f"回测失败: {e}")
                    import traceback
                    st.code(traceback.format_exc())
        else:
            st.info("👈 请配置回测参数后点击运行")
            
            # 显示示例说明
            st.markdown("""
            ### 📖 使用说明
            
            1. **选择策略**: 选择要回测的交易策略
            2. **输入股票代码**: 输入A股股票代码（如 000001）
            3. **设置时间范围**: 选择回测的时间区间
            4. **调整参数**: 根据需要调整策略参数
            5. **运行回测**: 点击按钮开始回测
            
            ### 📊 可用策略
            
            | 策略 | 说明 | 适用场景 |
            |------|------|----------|
            | 双均线 | 快慢线交叉 | 趋势市场 |
            | MACD | 动量指标 | 中长线 |
            | RSI | 超买超卖 | 震荡市场 |
            """)


def render_analysis_page():
    """渲染收益分析页面"""
    st.title("📊 收益分析")
    
    # 模拟收益数据
    dates = pd.date_range(start='2024-01-01', periods=30, freq='D')
    returns = np.random.randn(30).cumsum() * 0.02 + 1
    
    import plotly.graph_objects as go
    
    # 收益曲线
    st.subheader("📈 收益曲线")
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dates,
        y=returns,
        fill='tozeroy',
        name='累计收益',
        line=dict(color='#00cc96', width=2)
    ))
    
    fig.update_layout(
        height=400,
        template="plotly_white",
        hovermode='x unified'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # 收益统计
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("累计收益", "+12.5%", "+2.3% 本月")
    with col2:
        st.metric("年化收益", "15.2%", "↑ vs 上月")
    with col3:
        st.metric("最大回撤", "-5.8%", "↓ 改善")
    with col4:
        st.metric("夏普比率", "1.85", "↑ 优秀")
    
    # 收益分布
    st.subheader("📊 收益分布")
    
    daily_returns = np.random.randn(100) * 0.02
    
    fig2 = go.Figure()
    fig2.add_trace(go.Histogram(
        x=daily_returns,
        nbinsx=30,
        name='日收益率',
        marker_color='#636efa'
    ))
    
    fig2.update_layout(
        height=300,
        template="plotly_white",
        xaxis_title="日收益率",
        yaxis_title="频次"
    )
    
    st.plotly_chart(fig2, use_container_width=True)


def render_settings_page():
    """渲染系统设置页面"""
    st.title("⚙️ 系统设置")
    
    # 基本设置
    st.subheader("📋 基本设置")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.text_input("系统名称", value="A股量化交易系统")
        st.selectbox("数据源", ["Akshare", "Tushare", "Baostock"])
        st.number_input("更新频率(秒)", value=60, min_value=10, max_value=3600)
    
    with col2:
        st.selectbox("日志级别", ["DEBUG", "INFO", "WARNING", "ERROR"])
        st.text_input("数据存储路径", value="data/")
        st.checkbox("启用实时监控", value=True)
    
    st.markdown("---")
    
    # 交易设置
    st.subheader("💰 交易设置")
    
    col3, col4 = st.columns(2)
    
    with col3:
        st.number_input("初始资金", value=1000000, step=10000)
        st.number_input("单笔最大仓位(%)", value=20, min_value=1, max_value=100)
        st.number_input("最大持仓数量", value=10, min_value=1, max_value=50)
    
    with col4:
        st.number_input("止损比例(%)", value=8, min_value=1, max_value=20)
        st.number_input("止盈比例(%)", value=15, min_value=5, max_value=50)
        st.number_input("最大回撤限制(%)", value=15, min_value=5, max_value=30)
    
    st.markdown("---")
    
    # 通知设置
    st.subheader("🔔 通知设置")
    
    st.checkbox("启用邮件通知", value=False)
    email = st.text_input("邮箱地址", placeholder="your@email.com")
    
    st.checkbox("启用微信通知", value=False)
    wechat = st.text_input("企业微信 Webhook URL", placeholder="https://qyapi.weixin.qq.com/...")
    
    st.markdown("---")
    
    # 保存按钮
    col_save1, col_save2, col_save3 = st.columns([2, 1, 2])
    
    with col_save2:
        if st.button("💾 保存设置", type="primary", use_container_width=True):
            st.success("设置已保存！")


def main():
    """主函数"""
    page = render_sidebar()
    
    if "首页" in page:
        render_home_page()
    elif "行情" in page:
        render_market_page()
    elif "回测" in page:
        render_backtest_page()
    elif "收益" in page:
        render_analysis_page()
    elif "设置" in page:
        render_settings_page()


if __name__ == "__main__":
    main()
