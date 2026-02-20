"""
RSI策略
基于相对强弱指数(RSI)的交易策略

RSI = 100 - 100 / (1 + RS)
其中 RS = 平均上涨幅度 / 平均下跌幅度

买入信号：RSI从超卖区域上穿（如RSI < 30后回升）
卖出信号：RSI从超买区域下穿（如RSI > 70后回落）
"""

from typing import Dict, List
import pandas as pd
import numpy as np
from loguru import logger

from .base_strategy import BaseStrategy, Signal


class RSIStrategy(BaseStrategy):
    """
    RSI（相对强弱指数）策略
    
    RSI是一个动量震荡指标，衡量价格变动的速度和变化：
    - RSI > 70：超买区域，可能回调
    - RSI < 30：超卖区域，可能反弹
    
    交易信号：
    - 买入：RSI从超卖区域向上穿越30线
    - 卖出：RSI从超买区域向下穿越70线
    """
    
    def _init_params(self):
        """初始化策略参数"""
        self.period = self.params.get('period', 14)       # RSI周期
        self.oversold = self.params.get('oversold', 30)   # 超卖阈值
        self.overbought = self.params.get('overbought', 70)  # 超买阈值
        self.position_size = self.params.get('position_size', 0.1)
        
        # 验证参数
        if self.oversold >= self.overbought:
            raise ValueError("超卖阈值必须小于超买阈值")
        if self.oversold < 0 or self.overbought > 100:
            raise ValueError("阈值必须在0-100范围内")
    
    def get_required_indicators(self) -> List[str]:
        """返回需要的指标列表"""
        return ['RSI']
    
    def calculate_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        计算RSI指标
        
        Args:
            data: 包含 close 列的行情数据
        
        Returns:
            添加了RSI指标的数据
        """
        df = data.copy()
        
        # 计算价格变化
        delta = df['close'].diff()
        
        # 分离上涨和下跌
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        
        # 计算平均上涨和平均下跌（使用EMA）
        avg_gain = gain.ewm(com=self.period - 1, adjust=False).mean()
        avg_loss = loss.ewm(com=self.period - 1, adjust=False).mean()
        
        # 计算RS
        rs = avg_gain / avg_loss
        
        # 计算RSI
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # 保存前一天的RSI值用于判断穿越
        df['RSI_Prev'] = df['RSI'].shift(1)
        
        # 计算RSI的变化趋势
        df['RSI_Change'] = df['RSI'].diff()
        
        return df
    
    def generate_signal(self, data: pd.DataFrame) -> Signal:
        """
        生成交易信号
        
        逻辑：
        1. 买入：RSI从下向上穿越超卖线（如30）
        2. 卖出：RSI从上向下穿越超买线（如70）
        3. 其他情况：持有/观望
        """
        if len(data) < self.period + 2:
            return Signal.HOLD
        
        # 获取最新两行数据
        current = data.iloc[-1]
        previous = data.iloc[-2]
        
        rsi = current.get('RSI')
        prev_rsi = previous.get('RSI')
        
        # 检查数据有效性
        if pd.isna(rsi) or pd.isna(prev_rsi):
            return Signal.HOLD
        
        # 买入信号：RSI从超卖区域向上穿越
        if prev_rsi <= self.oversold and rsi > self.oversold:
            logger.debug(f"[{self.name}] 买入信号: RSI从{prev_rsi:.2f}上升到{rsi:.2f}，突破超卖线")
            return Signal.BUY
        
        # 卖出信号：RSI从超买区域向下穿越
        if prev_rsi >= self.overbought and rsi < self.overbought:
            logger.debug(f"[{self.name}] 卖出信号: RSI从{prev_rsi:.2f}下降到{rsi:.2f}，跌破超买线")
            return Signal.SELL
        
        return Signal.HOLD
    
    def get_rsi_level(self, rsi_value: float) -> str:
        """
        获取RSI水平描述
        
        Args:
            rsi_value: RSI值
        
        Returns:
            str: RSI水平描述
        """
        if rsi_value >= 80:
            return "严重超买"
        elif rsi_value >= 70:
            return "超买"
        elif rsi_value >= 50:
            return "偏强"
        elif rsi_value >= 30:
            return "偏弱"
        elif rsi_value >= 20:
            return "超卖"
        else:
            return "严重超卖"
    
    def detect_divergence(self, data: pd.DataFrame, lookback: int = 20) -> str:
        """
        检测RSI背离
        
        Args:
            data: 行情数据
            lookback: 回看周期
        
        Returns:
            str: 'bullish' 底背离, 'bearish' 顶背离, 'none' 无背离
        """
        if len(data) < lookback:
            return 'none'
        
        recent_data = data.tail(lookback).copy()
        
        # 找到价格的最低点和最高点
        price_min_idx = recent_data['close'].idxmin()
        price_max_idx = recent_data['close'].idxmax()
        
        # 找到RSI的最低点和最高点
        rsi_min_idx = recent_data['RSI'].idxmin()
        rsi_max_idx = recent_data['RSI'].idxmax()
        
        current_price = recent_data.iloc[-1]['close']
        current_rsi = recent_data.iloc[-1]['RSI']
        
        # 底背离：价格创新低，但RSI没有创新低
        if price_min_idx == recent_data.index[-1]:  # 当前是价格最低点
            rsi_at_price_min = recent_data.loc[price_min_idx, 'RSI']
            previous_rsi_low = recent_data.loc[:price_min_idx, 'RSI'].min()
            
            if rsi_at_price_min > previous_rsi_low:
                return 'bullish'
        
        # 顶背离：价格创新高，但RSI没有创新高
        if price_max_idx == recent_data.index[-1]:  # 当前是价格最高点
            rsi_at_price_max = recent_data.loc[price_max_idx, 'RSI']
            previous_rsi_high = recent_data.loc[:price_max_idx, 'RSI'].max()
            
            if rsi_at_price_max < previous_rsi_high:
                return 'bearish'
        
        return 'none'
    
    def get_strategy_description(self) -> str:
        """获取策略描述"""
        return f"""
        RSI（相对强弱指数）策略
        - RSI周期: {self.period}日
        - 超卖阈值: {self.oversold}（RSI低于此值为超卖）
        - 超买阈值: {self.overbought}（RSI高于此值为超买）
        - 买入条件: RSI从超卖区域向上穿越{self.oversold}线
        - 卖出条件: RSI从超买区域向下穿越{self.overbought}线
        - 默认仓位: {self.position_size * 100}%
        """


# 使用示例
if __name__ == "__main__":
    import pandas as pd
    import numpy as np
    
    # 创建模拟数据
    np.random.seed(42)
    dates = pd.date_range(start='2023-01-01', periods=100, freq='D')
    # 创建有一定波动性的价格序列
    trend = np.linspace(10, 15, 100)
    noise = np.sin(np.arange(100) / 10) * 2 + np.random.randn(100) * 0.5
    prices = trend + noise
    
    data = pd.DataFrame({
        'date': dates,
        'open': prices,
        'high': prices + np.random.rand(100),
        'low': prices - np.random.rand(100),
        'close': prices,
        'volume': np.random.randint(1000000, 5000000, 100)
    })
    
    # 创建策略实例
    strategy = RSIStrategy(
        name="RSI策略",
        params={
            'period': 14,
            'oversold': 30,
            'overbought': 70,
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
    signal_data = data[data['signal'] != 'HOLD'][['date', 'close', 'RSI', 'signal']]
    print(signal_data.head(10))
    
    # 显示RSI水平分布
    print("\nRSI水平分布:")
    latest_rsi = data.iloc[-1]['RSI']
    print(f"最新RSI: {latest_rsi:.2f} - {strategy.get_rsi_level(latest_rsi)}")
