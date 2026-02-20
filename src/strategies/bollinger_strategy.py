"""
布林带策略
基于布林带指标的交易策略

布林带 = 中轨(MA) ± N * 标准差

买入信号：价格跌破下轨后回升
卖出信号：价格突破上轨后回落
"""

from typing import Dict, List
import pandas as pd
import numpy as np
from loguru import logger

from .base_strategy import BaseStrategy, Signal


class BollingerStrategy(BaseStrategy):
    """
    布林带策略
    
    布林带由三条轨道线组成：
    - 中轨：N日移动平均线
    - 上轨：中轨 + K倍标准差
    - 下轨：中轨 - K倍标准差
    
    交易信号：
    - 买入：价格从下轨下方回升突破下轨
    - 卖出：价格从上轨上方回落跌破上轨
    """
    
    def _init_params(self):
        """初始化策略参数"""
        self.period = self.params.get('period', 20)       # 布林带周期
        self.std_dev = self.params.get('std_dev', 2.0)    # 标准差倍数
        self.position_size = self.params.get('position_size', 0.1)
        
        # 验证参数
        if self.period < 2:
            raise ValueError("周期必须大于等于2")
        if self.std_dev <= 0:
            raise ValueError("标准差倍数必须大于0")
    
    def get_required_indicators(self) -> List[str]:
        """返回需要的指标列表"""
        return ['BOLL_MID', 'BOLL_UPPER', 'BOLL_LOWER']
    
    def calculate_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        计算布林带指标
        
        Args:
            data: 包含 close 列的行情数据
        
        Returns:
            添加了布林带指标的数据
        """
        df = data.copy()
        
        # 计算中轨（移动平均）
        df['BOLL_MID'] = df['close'].rolling(window=self.period).mean()
        
        # 计算标准差
        df['BOLL_STD'] = df['close'].rolling(window=self.period).std()
        
        # 计算上轨
        df['BOLL_UPPER'] = df['BOLL_MID'] + self.std_dev * df['BOLL_STD']
        
        # 计算下轨
        df['BOLL_LOWER'] = df['BOLL_MID'] - self.std_dev * df['BOLL_STD']
        
        # 计算布林带宽度（波动率指标）
        df['BOLL_WIDTH'] = (df['BOLL_UPPER'] - df['BOLL_LOWER']) / df['BOLL_MID']
        
        # 计算价格在布林带中的位置（%B指标）
        df['BOLL_PCT_B'] = (df['close'] - df['BOLL_LOWER']) / (df['BOLL_UPPER'] - df['BOLL_LOWER'])
        
        # 保存前一天的值用于判断突破
        df['BOLL_UPPER_PREV'] = df['BOLL_UPPER'].shift(1)
        df['BOLL_LOWER_PREV'] = df['BOLL_LOWER'].shift(1)
        df['CLOSE_PREV'] = df['close'].shift(1)
        
        return df
    
    def generate_signal(self, data: pd.DataFrame) -> Signal:
        """
        生成交易信号
        
        逻辑：
        1. 买入：前一日收盘价低于下轨，当日收盘价高于下轨（从下轨反弹）
        2. 卖出：前一日收盘价高于上轨，当日收盘价低于上轨（从上轨回落）
        3. 其他情况：持有/观望
        """
        if len(data) < self.period + 2:
            return Signal.HOLD
        
        # 获取最新两行数据
        current = data.iloc[-1]
        previous = data.iloc[-2]
        
        close = current.get('close')
        upper = current.get('BOLL_UPPER')
        lower = current.get('BOLL_LOWER')
        prev_close = previous.get('close')
        prev_upper = previous.get('BOLL_UPPER')
        prev_lower = previous.get('BOLL_LOWER')
        
        # 检查数据有效性
        if pd.isna(close) or pd.isna(upper) or pd.isna(lower):
            return Signal.HOLD
        if pd.isna(prev_close) or pd.isna(prev_upper) or pd.isna(prev_lower):
            return Signal.HOLD
        
        # 买入信号：价格从下轨下方回升突破下轨
        if prev_close <= prev_lower and close > lower:
            logger.debug(f"[{self.name}] 买入信号: 价格从{prev_close:.2f}回升到{close:.2f}，突破下轨{lower:.2f}")
            return Signal.BUY
        
        # 卖出信号：价格从上轨上方回落跌破上轨
        if prev_close >= prev_upper and close < upper:
            logger.debug(f"[{self.name}] 卖出信号: 价格从{prev_close:.2f}回落到{close:.2f}，跌破上轨{upper:.2f}")
            return Signal.SELL
        
        return Signal.HOLD
    
    def get_band_position(self, data: pd.DataFrame) -> float:
        """
        获取价格在布林带中的位置
        
        Returns:
            float: %B值，0表示在下轨，1表示在上轨，<0表示低于下轨，>1表示高于上轨
        """
        current = data.iloc[-1]
        pct_b = current.get('BOLL_PCT_B', 0.5)
        
        if pd.isna(pct_b):
            return 0.5
        
        return pct_b
    
    def is_squeeze(self, data: pd.DataFrame, threshold: float = 0.1) -> bool:
        """
        检测布林带收窄（波动率压缩）
        
        当布林带宽度低于阈值时，可能预示大行情即将到来
        
        Args:
            data: 行情数据
            threshold: 宽度阈值
        
        Returns:
            bool: 是否处于收窄状态
        """
        current = data.iloc[-1]
        width = current.get('BOLL_WIDTH', 0.2)
        
        if pd.isna(width):
            return False
        
        return width < threshold
    
    def get_strategy_description(self) -> str:
        """获取策略描述"""
        return f"""
        布林带策略
        - 周期: {self.period}日
        - 标准差倍数: {self.std_dev}
        - 买入条件: 价格从下轨下方回升突破下轨
        - 卖出条件: 价格从上轨上方回落跌破上轨
        - 默认仓位: {self.position_size * 100}%
        """


# 使用示例
if __name__ == "__main__":
    import pandas as pd
    import numpy as np
    
    # 创建模拟数据
    np.random.seed(42)
    dates = pd.date_range(start='2023-01-01', periods=100, freq='D')
    trend = np.linspace(10, 15, 100)
    noise = np.random.randn(100) * 0.5
    prices = trend + noise
    
    data = pd.DataFrame({
        'date': dates,
        'open': prices + np.random.rand(100) * 0.2,
        'high': prices + np.random.rand(100) * 0.5,
        'low': prices - np.random.rand(100) * 0.5,
        'close': prices,
        'volume': np.random.randint(1000000, 5000000, 100)
    })
    
    # 创建策略实例
    strategy = BollingerStrategy(
        name="布林带策略",
        params={
            'period': 20,
            'std_dev': 2.0,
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
    signal_data = data[data['signal'] != 'HOLD'][['date', 'close', 'BOLL_UPPER', 'BOLL_LOWER', 'signal']]
    print(signal_data.head(10))
