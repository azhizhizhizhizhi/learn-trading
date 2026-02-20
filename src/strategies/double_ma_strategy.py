"""
双均线策略
当短期均线上穿长期均线时买入（金叉）
当短期均线下穿长期均线时卖出（死叉）
"""

from typing import Dict, List
import pandas as pd
import numpy as np
from loguru import logger

from .base_strategy import BaseStrategy, Signal


class DoubleMAStrategy(BaseStrategy):
    """
    双均线交叉策略
    
    买入信号：短期均线上穿长期均线（金叉）
    卖出信号：短期均线下穿长期均线（死叉）
    
    这是一个经典的趋势跟踪策略，适合趋势明显的市场环境。
    """
    
    def _init_params(self):
        """初始化策略参数"""
        # 默认参数
        self.fast_period = self.params.get('fast_period', 5)    # 快线周期
        self.slow_period = self.params.get('slow_period', 20)   # 慢线周期
        self.position_size = self.params.get('position_size', 0.1)  # 仓位比例
        
        # 验证参数
        if self.fast_period >= self.slow_period:
            raise ValueError("快线周期必须小于慢线周期")
    
    def get_required_indicators(self) -> List[str]:
        """返回需要的指标列表"""
        return [f'MA{self.fast_period}', f'MA{self.slow_period}']
    
    def calculate_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        计算移动平均线指标
        
        Args:
            data: 包含 close 列的行情数据
        
        Returns:
            添加了MA指标的数据
        """
        df = data.copy()
        
        # 计算快线（短期均线）
        df[f'MA{self.fast_period}'] = df['close'].rolling(
            window=self.fast_period, 
            min_periods=self.fast_period
        ).mean()
        
        # 计算慢线（长期均线）
        df[f'MA{self.slow_period}'] = df['close'].rolling(
            window=self.slow_period, 
            min_periods=self.slow_period
        ).mean()
        
        # 计算MA差值
        df['MA_diff'] = df[f'MA{self.fast_period}'] - df[f'MA{self.slow_period}']
        
        # 计算MA差值的变化（用于判断交叉）
        df['MA_diff_prev'] = df['MA_diff'].shift(1)
        
        return df
    
    def generate_signal(self, data: pd.DataFrame) -> Signal:
        """
        生成交易信号
        
        逻辑：
        1. 金叉：快线上穿慢线（MA_diff > 0 且 MA_diff_prev <= 0）
        2. 死叉：快线下穿慢线（MA_diff < 0 且 MA_diff_prev >= 0）
        3. 其他情况：持有/观望
        """
        if len(data) < self.slow_period + 1:
            return Signal.HOLD
        
        # 获取最新两行数据
        current = data.iloc[-1]
        previous = data.iloc[-2]
        
        # 获取MA值
        fast_ma = current.get(f'MA{self.fast_period}')
        slow_ma = current.get(f'MA{self.slow_period}')
        prev_fast_ma = previous.get(f'MA{self.fast_period}')
        prev_slow_ma = previous.get(f'MA{self.slow_period}')
        
        # 检查数据有效性
        if pd.isna(fast_ma) or pd.isna(slow_ma) or pd.isna(prev_fast_ma) or pd.isna(prev_slow_ma):
            return Signal.HOLD
        
        # 金叉判断
        if prev_fast_ma <= prev_slow_ma and fast_ma > slow_ma:
            logger.debug(f"[{self.name}] 金叉信号: 快线{fast_ma:.2f} > 慢线{slow_ma:.2f}")
            return Signal.BUY
        
        # 死叉判断
        if prev_fast_ma >= prev_slow_ma and fast_ma < slow_ma:
            logger.debug(f"[{self.name}] 死叉信号: 快线{fast_ma:.2f} < 慢线{slow_ma:.2f}")
            return Signal.SELL
        
        return Signal.HOLD
    
    def get_strategy_description(self) -> str:
        """获取策略描述"""
        return f"""
        双均线交叉策略
        - 快线周期: {self.fast_period}日
        - 慢线周期: {self.slow_period}日
        - 买入条件: 快线上穿慢线（金叉）
        - 卖出条件: 快线下穿慢线（死叉）
        - 默认仓位: {self.position_size * 100}%
        """


# 使用示例
if __name__ == "__main__":
    import pandas as pd
    import numpy as np
    from datetime import datetime, timedelta
    
    # 创建模拟数据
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
    
    # 创建策略实例
    strategy = DoubleMAStrategy(
        name="双均线策略",
        params={
            'fast_period': 5,
            'slow_period': 20,
            'position_size': 0.1
        }
    )
    
    print(strategy.get_strategy_description())
    
    # 计算指标
    data = strategy.calculate_indicators(data)
    
    # 测试信号生成
    signals = []
    for i in range(len(data)):
        signal = strategy.generate_signal(data.iloc[:i+1])
        signals.append(signal.name)
    
    # 统计信号
    data['signal'] = signals
    print("\n信号统计:")
    print(data['signal'].value_counts())
    
    # 显示有信号的日期
    print("\n交易信号:")
    print(data[data['signal'] != 'HOLD'][['date', 'close', 'signal']])
