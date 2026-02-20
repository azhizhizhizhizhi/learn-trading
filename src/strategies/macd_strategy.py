"""
MACD策略
基于MACD指标的交叉策略

MACD = 快线EMA - 慢线EMA
Signal = MACD的N日EMA
Histogram = MACD - Signal

买入信号：MACD上穿Signal线
卖出信号：MACD下穿Signal线
"""

from typing import Dict, List
import pandas as pd
import numpy as np
from loguru import logger

from .base_strategy import BaseStrategy, Signal


class MACDStrategy(BaseStrategy):
    """
    MACD交叉策略
    
    MACD是一种趋势跟踪动量指标，由三部分组成：
    - MACD线：快线EMA - 慢线EMA
    - Signal线：MACD线的信号线（EMA）
    - Histogram：MACD与Signal的差值
    
    交易信号：
    - 买入：MACD上穿Signal线（金叉）
    - 卖出：MACD下穿Signal线（死叉）
    """
    
    def _init_params(self):
        """初始化策略参数"""
        # MACD默认参数：12, 26, 9
        self.fast_period = self.params.get('fast_period', 12)   # 快线EMA周期
        self.slow_period = self.params.get('slow_period', 26)   # 慢线EMA周期
        self.signal_period = self.params.get('signal_period', 9)  # 信号线周期
        self.position_size = self.params.get('position_size', 0.1)
        
        # 验证参数
        if self.fast_period >= self.slow_period:
            raise ValueError("快线周期必须小于慢线周期")
    
    def get_required_indicators(self) -> List[str]:
        """返回需要的指标列表"""
        return ['MACD', 'MACD_Signal', 'MACD_Hist']
    
    def calculate_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        计算MACD指标
        
        Args:
            data: 包含 close 列的行情数据
        
        Returns:
            添加了MACD指标的数据
        """
        df = data.copy()
        
        # 计算快线EMA
        ema_fast = df['close'].ewm(
            span=self.fast_period, 
            adjust=False
        ).mean()
        
        # 计算慢线EMA
        ema_slow = df['close'].ewm(
            span=self.slow_period, 
            adjust=False
        ).mean()
        
        # 计算MACD线
        df['MACD'] = ema_fast - ema_slow
        
        # 计算Signal线（MACD的EMA）
        df['MACD_Signal'] = df['MACD'].ewm(
            span=self.signal_period, 
            adjust=False
        ).mean()
        
        # 计算Histogram柱状图
        df['MACD_Hist'] = df['MACD'] - df['MACD_Signal']
        
        # 保存前一天的MACD值用于判断交叉
        df['MACD_Prev'] = df['MACD'].shift(1)
        df['MACD_Signal_Prev'] = df['MACD_Signal'].shift(1)
        
        return df
    
    def generate_signal(self, data: pd.DataFrame) -> Signal:
        """
        生成交易信号
        
        逻辑：
        1. 金叉：MACD上穿Signal线
        2. 死叉：MACD下穿Signal线
        3. 其他情况：持有/观望
        """
        min_periods = self.slow_period + self.signal_period + 1
        if len(data) < min_periods:
            return Signal.HOLD
        
        # 获取最新两行数据
        current = data.iloc[-1]
        previous = data.iloc[-2]
        
        macd = current.get('MACD')
        signal = current.get('MACD_Signal')
        prev_macd = previous.get('MACD')
        prev_signal = previous.get('MACD_Signal')
        
        # 检查数据有效性
        if pd.isna(macd) or pd.isna(signal) or pd.isna(prev_macd) or pd.isna(prev_signal):
            return Signal.HOLD
        
        # 金叉判断：MACD从下向上穿越Signal线
        if prev_macd <= prev_signal and macd > signal:
            logger.debug(f"[{self.name}] 金叉信号: MACD={macd:.4f} > Signal={signal:.4f}")
            return Signal.BUY
        
        # 死叉判断：MACD从上向下穿越Signal线
        if prev_macd >= prev_signal and macd < signal:
            logger.debug(f"[{self.name}] 死叉信号: MACD={macd:.4f} < Signal={signal:.4f}")
            return Signal.SELL
        
        return Signal.HOLD
    
    def get_trend_strength(self, data: pd.DataFrame) -> float:
        """
        获取趋势强度
        
        基于MACD柱状图的变化率来衡量趋势强度
        
        Returns:
            float: 趋势强度，范围 -1 到 1
        """
        current = data.iloc[-1]
        macd_hist = current.get('MACD_Hist', 0)
        
        if pd.isna(macd_hist):
            return 0
        
        # 简单的趋势强度计算
        # 可以根据实际需求调整
        strength = np.tanh(macd_hist * 10)  # 使用tanh归一化
        
        return strength
    
    def is_bullish_divergence(self, data: pd.DataFrame, lookback: int = 20) -> bool:
        """
        检测底背离
        
        底背离：价格创新低，但MACD没有创新低
        这是一个潜在的买入信号
        """
        if len(data) < lookback:
            return False
        
        recent_data = data.tail(lookback)
        
        # 找到价格的最低点
        price_min_idx = recent_data['close'].idxmin()
        price_min = recent_data.loc[price_min_idx, 'close']
        current_price = recent_data.iloc[-1]['close']
        
        # 找到MACD的最低点
        macd_min_idx = recent_data['MACD'].idxmin()
        macd_min = recent_data.loc[macd_min_idx, 'MACD']
        current_macd = recent_data.iloc[-1]['MACD']
        
        # 底背离：价格创新低但MACD没有创新低
        if current_price < price_min and current_macd > macd_min:
            return True
        
        return False
    
    def is_bearish_divergence(self, data: pd.DataFrame, lookback: int = 20) -> bool:
        """
        检测顶背离
        
        顶背离：价格创新高，但MACD没有创新高
        这是一个潜在的卖出信号
        """
        if len(data) < lookback:
            return False
        
        recent_data = data.tail(lookback)
        
        # 找到价格的最高点
        price_max_idx = recent_data['close'].idxmax()
        price_max = recent_data.loc[price_max_idx, 'close']
        current_price = recent_data.iloc[-1]['close']
        
        # 找到MACD的最高点
        macd_max_idx = recent_data['MACD'].idxmax()
        macd_max = recent_data.loc[macd_max_idx, 'MACD']
        current_macd = recent_data.iloc[-1]['MACD']
        
        # 顶背离：价格创新高但MACD没有创新高
        if current_price > price_max and current_macd < macd_max:
            return True
        
        return False
    
    def get_strategy_description(self) -> str:
        """获取策略描述"""
        return f"""
        MACD交叉策略
        - 快线EMA周期: {self.fast_period}
        - 慢线EMA周期: {self.slow_period}
        - 信号线周期: {self.signal_period}
        - 买入条件: MACD上穿Signal线（金叉）
        - 卖出条件: MACD下穿Signal线（死叉）
        - 默认仓位: {self.position_size * 100}%
        """


# 使用示例
if __name__ == "__main__":
    import pandas as pd
    import numpy as np
    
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
    strategy = MACDStrategy(
        name="MACD策略",
        params={
            'fast_period': 12,
            'slow_period': 26,
            'signal_period': 9,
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
    print(data[data['signal'] != 'HOLD'][['date', 'close', 'MACD', 'MACD_Signal', 'signal']].head(10))
