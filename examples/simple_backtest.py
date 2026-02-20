"""
简单回测示例
演示如何使用量化交易系统进行策略回测
"""

import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from datetime import datetime

from src.data.akshare_source import AkshareSource
from src.strategies.double_ma_strategy import DoubleMAStrategy
from src.strategies.macd_strategy import MACDStrategy
from src.strategies.rsi_strategy import RSIStrategy
from src.backtest.backtest_engine import BacktestEngine


def create_mock_data(days: int = 200) -> pd.DataFrame:
    """
    创建模拟数据（用于测试）
    
    Args:
        days: 数据天数
    """
    np.random.seed(42)
    dates = pd.date_range(start='2023-01-01', periods=days, freq='B')  # 工作日
    
    # 创建趋势 + 波动的价格序列
    trend = np.linspace(10, 15, days)
    cycle = np.sin(np.arange(days) / 20) * 2  # 周期性波动
    noise = np.random.randn(days) * 0.3  # 随机噪声
    prices = trend + cycle + noise
    
    data = pd.DataFrame({
        'date': dates,
        'open': prices + np.random.rand(days) * 0.2,
        'high': prices + np.random.rand(days) * 0.5,
        'low': prices - np.random.rand(days) * 0.5,
        'close': prices,
        'volume': np.random.randint(1000000, 10000000, days)
    })
    
    return data


def run_backtest_with_mock_data():
    """使用模拟数据运行回测"""
    print("=" * 60)
    print("使用模拟数据进行策略回测")
    print("=" * 60)
    
    # 创建模拟数据
    data = create_mock_data(200)
    print(f"\n生成模拟数据: {len(data)} 条记录")
    print(f"日期范围: {data['date'].min()} ~ {data['date'].max()}")
    
    # 创建策略
    strategies = [
        DoubleMAStrategy("双均线策略", {'fast_period': 5, 'slow_period': 20}),
        MACDStrategy("MACD策略", {'fast_period': 12, 'slow_period': 26, 'signal_period': 9}),
        RSIStrategy("RSI策略", {'period': 14, 'oversold': 30, 'overbought': 70})
    ]
    
    # 对每个策略进行回测
    for strategy in strategies:
        print(f"\n{'='*60}")
        print(f"回测策略: {strategy.name}")
        print("=" * 60)
        
        # 创建回测引擎
        engine = BacktestEngine(
            strategy=strategy,
            initial_capital=1000000,
            commission_rate=0.0003,
            slippage_rate=0.0001,
            stamp_duty_rate=0.001
        )
        
        # 执行回测
        result = engine.run(data, symbol="MOCK")
        
        if result:
            print(result.get_summary())


def run_backtest_with_real_data():
    """使用真实数据进行回测"""
    print("=" * 60)
    print("使用真实A股数据进行策略回测")
    print("=" * 60)
    
    try:
        # 创建数据源
        data_source = AkshareSource()
        print("\nAkshare 数据源初始化成功")
        
        # 设置回测参数
        symbol = "000001"  # 平安银行
        start_date = "20230101"
        end_date = "20231231"
        
        print(f"\n获取股票 {symbol} 数据...")
        print(f"日期范围: {start_date} ~ {end_date}")
        
        # 获取数据
        data = data_source.get_stock_daily(symbol, start_date, end_date)
        
        if data.empty:
            print("未能获取数据，请检查网络连接或稍后重试")
            return
        
        print(f"获取到 {len(data)} 条数据记录")
        
        # 创建策略
        strategy = DoubleMAStrategy("双均线策略", {'fast_period': 5, 'slow_period': 20})
        
        # 创建回测引擎
        engine = BacktestEngine(
            strategy=strategy,
            initial_capital=1000000,
            commission_rate=0.0003,
            slippage_rate=0.0001,
            stamp_duty_rate=0.001
        )
        
        # 执行回测
        result = engine.run(data, symbol=symbol)
        
        if result:
            print(result.get_summary())
            
            # 显示交易记录
            trades_df = result.get_trades_dataframe()
            if not trades_df.empty:
                print("\n交易记录:")
                print(trades_df.to_string())
        
    except Exception as e:
        print(f"发生错误: {e}")
        import traceback
        traceback.print_exc()


def compare_strategies():
    """比较不同策略的表现"""
    print("=" * 60)
    print("策略对比分析")
    print("=" * 60)
    
    # 创建模拟数据
    data = create_mock_data(300)
    
    # 创建多个策略
    strategies = [
        DoubleMAStrategy("双均线(5,20)", {'fast_period': 5, 'slow_period': 20}),
        DoubleMAStrategy("双均线(10,30)", {'fast_period': 10, 'slow_period': 30}),
        MACDStrategy("MACD(12,26,9)", {'fast_period': 12, 'slow_period': 26, 'signal_period': 9}),
        RSIStrategy("RSI(14)", {'period': 14, 'oversold': 30, 'overbought': 70})
    ]
    
    results = []
    
    for strategy in strategies:
        engine = BacktestEngine(
            strategy=strategy,
            initial_capital=1000000,
            commission_rate=0.0003
        )
        
        result = engine.run(data, symbol="MOCK")
        if result:
            metrics = result.calculate_metrics()
            results.append({
                '策略': strategy.name,
                '总收益': f"{metrics['total_return']*100:.2f}%",
                '年化收益': f"{metrics['annual_return']*100:.2f}%",
                '最大回撤': f"{metrics['max_drawdown']*100:.2f}%",
                '夏普比率': f"{metrics['sharpe_ratio']:.2f}",
                '胜率': f"{metrics['win_rate']*100:.1f}%",
                '交易次数': metrics['total_trades']
            })
    
    # 显示对比结果
    if results:
        df = pd.DataFrame(results)
        print("\n策略对比结果:")
        print(df.to_string(index=False))


def main():
    """主函数"""
    print("\n" + "=" * 60)
    print("     A股量化交易系统 - 回测演示")
    print("=" * 60)
    
    print("\n请选择运行模式:")
    print("1. 使用模拟数据回测（推荐新手）")
    print("2. 使用真实数据回测（需要网络）")
    print("3. 策略对比分析")
    print("4. 全部运行")
    
    try:
        choice = input("\n请输入选项 (1-4): ").strip()
    except:
        choice = "1"
    
    if choice == "1":
        run_backtest_with_mock_data()
    elif choice == "2":
        run_backtest_with_real_data()
    elif choice == "3":
        compare_strategies()
    elif choice == "4":
        run_backtest_with_mock_data()
        print("\n" + "=" * 60)
        run_backtest_with_real_data()
        print("\n" + "=" * 60)
        compare_strategies()
    else:
        print("无效选项，运行模拟数据回测...")
        run_backtest_with_mock_data()


if __name__ == "__main__":
    main()
