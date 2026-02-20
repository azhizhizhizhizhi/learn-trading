"""
回测引擎
用于执行策略回测的核心模块
"""

from typing import Dict, List, Optional, Type
import pandas as pd
import numpy as np
from datetime import datetime
from loguru import logger

from ..strategies.base_strategy import BaseStrategy, Signal
from .backtest_result import BacktestResult


class BacktestEngine:
    """
    回测引擎
    
    核心功能：
    1. 加载历史数据
    2. 按时间顺序执行策略
    3. 模拟交易执行
    4. 计算收益和风险指标
    """
    
    def __init__(
        self,
        strategy: BaseStrategy,
        initial_capital: float = 1000000,
        commission_rate: float = 0.0003,
        slippage_rate: float = 0.0001,
        stamp_duty_rate: float = 0.001,
        min_commission: float = 5.0
    ):
        """
        初始化回测引擎
        
        Args:
            strategy: 策略实例
            initial_capital: 初始资金
            commission_rate: 佣金率（默认万三）
            slippage_rate: 滑点率（默认万一）
            stamp_duty_rate: 印花税率（默认千一，仅卖出）
            min_commission: 最低佣金（默认5元）
        """
        self.strategy = strategy
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.slippage_rate = slippage_rate
        self.stamp_duty_rate = stamp_duty_rate
        self.min_commission = min_commission
        
        # 内部状态
        self._cash = initial_capital
        self._position_shares = 0  # 持仓股数
        self._position_cost = 0    # 持仓成本
        
        # 回测结果
        self._result: Optional[BacktestResult] = None
        
        logger.info(f"回测引擎初始化完成，策略: {strategy.name}, 初始资金: {initial_capital:,.2f}")
    
    def run(
        self,
        data: pd.DataFrame,
        symbol: str,
        start_date: str = None,
        end_date: str = None
    ) -> BacktestResult:
        """
        执行回测
        
        Args:
            data: 包含行情数据的DataFrame
            symbol: 股票代码
            start_date: 回测开始日期（可选，默认使用数据起始日期）
            end_date: 回测结束日期（可选，默认使用数据结束日期）
        
        Returns:
            BacktestResult: 回测结果
        """
        logger.info(f"开始回测: {symbol}, 策略: {self.strategy.name}")
        
        # 重置状态
        self._reset()
        
        # 数据预处理
        data = self._prepare_data(data, start_date, end_date)
        
        if data.empty:
            logger.error("回测数据为空")
            return None
        
        # 确定回测日期范围
        actual_start = data['date'].iloc[0]
        actual_end = data['date'].iloc[-1]
        
        # 创建回测结果对象
        self._result = BacktestResult(
            strategy_name=self.strategy.name,
            symbol=symbol,
            start_date=actual_start,
            end_date=actual_end,
            initial_capital=self.initial_capital
        )
        
        # 计算技术指标
        data = self.strategy.calculate_indicators(data)
        
        # 逐日回测
        for i in range(len(data)):
            current_bar = data.iloc[i]
            current_date = current_bar['date']
            current_price = current_bar['close']
            
            # 获取历史数据（到当前日期为止）
            historical_data = data.iloc[:i+1]
            
            # 生成信号
            signal = self.strategy.generate_signal(historical_data)
            
            # 记录信号
            if signal != Signal.HOLD:
                self._result.add_signal(current_date, signal.name, current_price)
            
            # 执行交易
            self._execute_signal(signal, current_bar, current_date, symbol)
            
            # 记录每日资金状况
            self._record_daily_capital(current_date, current_price)
        
        # 计算统计指标
        self._result.calculate_metrics()
        
        logger.info(f"回测完成，总交易次数: {len(self._result.trades)}")
        
        return self._result
    
    def _reset(self):
        """重置回测状态"""
        self._cash = self.initial_capital
        self._position_shares = 0
        self._position_cost = 0
        self._result = None
        self.strategy.reset()
    
    def _prepare_data(
        self,
        data: pd.DataFrame,
        start_date: str = None,
        end_date: str = None
    ) -> pd.DataFrame:
        """
        数据预处理
        
        Args:
            data: 原始数据
            start_date: 开始日期
            end_date: 结束日期
        
        Returns:
            处理后的数据
        """
        df = data.copy()
        
        # 确保日期格式一致
        if 'date' not in df.columns:
            # 尝试找到日期列
            date_cols = [col for col in df.columns if 'date' in col.lower() or '日期' in col]
            if date_cols:
                df = df.rename(columns={date_cols[0]: 'date'})
        
        # 转换日期格式
        df['date'] = pd.to_datetime(df['date'])
        
        # 日期过滤
        if start_date:
            start_dt = pd.to_datetime(start_date)
            df = df[df['date'] >= start_dt]
        
        if end_date:
            end_dt = pd.to_datetime(end_date)
            df = df[df['date'] <= end_dt]
        
        # 按日期排序
        df = df.sort_values('date').reset_index(drop=True)
        
        # 确保必要的列存在
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        for col in required_cols:
            if col not in df.columns:
                # 尝试中文列名
                cn_mapping = {
                    'open': '开盘',
                    'high': '最高',
                    'low': '最低',
                    'close': '收盘',
                    'volume': '成交量'
                }
                if cn_mapping[col] in df.columns:
                    df = df.rename(columns={cn_mapping[col]: col})
                else:
                    logger.warning(f"缺少必要列: {col}")
        
        # 格式化日期为字符串
        df['date'] = df['date'].dt.strftime('%Y%m%d')
        
        return df
    
    def _execute_signal(
        self,
        signal: Signal,
        current_bar: pd.Series,
        current_date: str,
        symbol: str
    ):
        """
        执行交易信号
        
        Args:
            signal: 交易信号
            current_bar: 当前K线数据
            current_date: 当前日期
            symbol: 股票代码
        """
        if signal == Signal.HOLD:
            return
        
        current_price = current_bar['close']
        
        if signal == Signal.BUY:
            self._execute_buy(current_price, current_date, symbol)
        
        elif signal == Signal.SELL:
            self._execute_sell(current_price, current_date, symbol)
    
    def _execute_buy(self, price: float, date: str, symbol: str):
        """
        执行买入
        
        Args:
            price: 买入价格
            date: 交易日期
            symbol: 股票代码
        """
        # 已有持仓则不再买入
        if self._position_shares > 0:
            logger.debug(f"[{date}] 已有持仓，跳过买入")
            return
        
        # 计算可用资金（考虑现金限制）
        available_cash = self._cash * 0.95  # 保留5%现金
        
        # 计算滑点后的实际买入价
        actual_price = price * (1 + self.slippage_rate)
        
        # 计算可买入股数（A股以100股为单位）
        max_shares = int(available_cash / actual_price / 100) * 100
        
        if max_shares <= 0:
            logger.debug(f"[{date}] 资金不足，无法买入")
            return
        
        # 计算交易金额
        trade_amount = actual_price * max_shares
        
        # 计算佣金
        commission = max(trade_amount * self.commission_rate, self.min_commission)
        
        # 总成本
        total_cost = trade_amount + commission
        
        # 更新持仓和现金
        self._position_shares = max_shares
        self._position_cost = total_cost
        self._cash -= total_cost
        
        # 记录交易
        self._result.add_trade(
            date=date,
            action='BUY',
            symbol=symbol,
            price=actual_price,
            shares=max_shares,
            commission=commission,
            slippage=price * self.slippage_rate * max_shares
        )
        
        logger.info(f"[{date}] 买入: {symbol} {max_shares}股 @ {actual_price:.2f}, 佣金: {commission:.2f}")
    
    def _execute_sell(self, price: float, date: str, symbol: str):
        """
        执行卖出
        
        Args:
            price: 卖出价格
            date: 交易日期
            symbol: 股票代码
        """
        # 无持仓则无法卖出
        if self._position_shares <= 0:
            logger.debug(f"[{date}] 无持仓，跳过卖出")
            return
        
        # 计算滑点后的实际卖出价
        actual_price = price * (1 - self.slippage_rate)
        
        # 计算交易金额
        trade_amount = actual_price * self._position_shares
        
        # 计算佣金
        commission = max(trade_amount * self.commission_rate, self.min_commission)
        
        # 计算印花税（仅卖出收取）
        stamp_duty = trade_amount * self.stamp_duty_rate
        
        # 总成本
        total_cost = commission + stamp_duty
        
        # 更新现金
        self._cash += trade_amount - total_cost
        
        # 记录交易
        self._result.add_trade(
            date=date,
            action='SELL',
            symbol=symbol,
            price=actual_price,
            shares=self._position_shares,
            commission=commission,
            slippage=price * self.slippage_rate * self._position_shares
        )
        
        logger.info(f"[{date}] 卖出: {symbol} {self._position_shares}股 @ {actual_price:.2f}, 佣金: {commission:.2f}, 印花税: {stamp_duty:.2f}")
        
        # 清空持仓
        self._position_shares = 0
        self._position_cost = 0
    
    def _record_daily_capital(self, date: str, current_price: float):
        """
        记录每日资金状况
        
        Args:
            date: 日期
            current_price: 当前价格
        """
        # 计算持仓市值
        position_value = self._position_shares * current_price
        
        # 计算总资产
        total_value = self._cash + position_value
        
        # 记录
        self._result.add_daily_record(
            date=date,
            cash=self._cash,
            position_value=position_value,
            total_value=total_value,
            position_shares=self._position_shares,
            position_cost=self._position_cost,
            current_price=current_price
        )
    
    def get_current_state(self) -> Dict:
        """获取当前回测状态"""
        return {
            'cash': self._cash,
            'position_shares': self._position_shares,
            'position_cost': self._position_cost,
            'total_value': self._cash + self._position_shares * self._result.daily_capital[-1]['current_price'] if self._result and self._result.daily_capital else self._cash
        }


# 使用示例
if __name__ == "__main__":
    from ..strategies.double_ma_strategy import DoubleMAStrategy
    
    # 创建策略
    strategy = DoubleMAStrategy(
        name="双均线策略",
        params={
            'fast_period': 5,
            'slow_period': 20
        }
    )
    
    # 创建回测引擎
    engine = BacktestEngine(
        strategy=strategy,
        initial_capital=1000000,
        commission_rate=0.0003,
        slippage_rate=0.0001
    )
    
    # 模拟数据
    np.random.seed(42)
    dates = pd.date_range(start='2023-01-01', periods=100, freq='D')
    prices = 10 + np.cumsum(np.random.randn(100) * 0.5)
    
    data = pd.DataFrame({
        'date': dates,
        'open': prices,
        'high': prices + np.random.rand(100),
        'low': prices - np.random.rand(100),
        'close': prices,
        'volume': np.random.randint(1000000, 5000000, 100)
    })
    
    # 执行回测
    result = engine.run(data, symbol="000001")
    
    if result:
        print(result.get_summary())
