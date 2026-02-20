"""
KDJ策略
基于KDJ随机指标的交易策略

KDJ指标计算：
RSV = (收盘价 - N日最低价) / (N日最高价 - N日最低价) * 100
K = K前值 * 2/3 + RSV * 1/3
D = D前值 * 2/3 + K * 1/3
J = 3 * K - 2 * D

买入信号：K线上穿D线（金叉）且在超卖区域
卖出信号：K线下穿D线（死叉）且在超买区域
"""

from typing import Dict, List
import pandas as pd
import numpy as np
from loguru import logger

from .base_strategy import BaseStrategy, Signal


class KDJStrategy(BaseStrategy):
    """
    KDJ随机指标策略
    
    KDJ是一种摆动指标，用于判断超买超卖：
    - K、D值 > 80：超买区域
    - K、D值 < 20：超卖区域
    
    交易信号：
    - 买入：K线上穿D线（金叉），尤其在超卖区域更有效
    - 卖出：K线下穿D线（死叉），尤其在超买区域更有效
    """
    
    def _init_params(self):
        """初始化策略参数"""
        self.n = self.params.get('n', 9)           # RSV计算周期
        self.m1 = self.params.get('m1', 3)         # K值平滑周期
        self.m2 = self.params.get('m2', 3)         # D值平滑周期
        self.oversold = self.params.get('oversold', 20)    # 超卖阈值
        self.overbought = self.params.get('overbought', 80) # 超买阈值
        self.position_size = self.params.get('position_size', 0.1)
        
        # 验证参数
        if self.oversold >= self.overbought:
            raise ValueError("超卖阈值必须小于超买阈值")
    
    def get_required_indicators(self) -> List[str]:
        """返回需要的指标列表"""
        return ['K', 'D', 'J']
    
    def calculate_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        计算KDJ指标
        
        Args:
            data: 包含 high, low, close 列的行情数据
        
        Returns:
            添加了KDJ指标的数据
        """
        df = data.copy()
        
        # 计算N日最低价和最高价
        low_n = df['low'].rolling(window=self.n).min()
        high_n = df['high'].rolling(window=self.n).max()
        
        # 计算RSV（未成熟随机值）
        rsv = (df['close'] - low_n) / (high_n - low_n) * 100
        rsv = rsv.fillna(50)  # 处理除零情况
        
        # 计算K值（使用EMA平滑）
        df['K'] = rsv.ewm(alpha=1/self.m1, adjust=False).mean()
        
        # 计算D值（K值的平滑）
        df['D'] = df['K'].ewm(alpha=1/self.m2, adjust=False).mean()
        
        # 计算J值
        df['J'] = 3 * df['K'] - 2 * df['D']
        
        # 保存前一天的K、D值用于判断交叉
        df['K_PREV'] = df['K'].shift(1)
        df['D_PREV'] = df['D'].shift(1)
        
        return df
    
    def generate_signal(self, data: pd.DataFrame) -> Signal:
        """
        生成交易信号
        
        逻辑：
        1. 金叉买入：K线上穿D线
           - 强买入：金叉发生在超卖区域（K < 20）
        2. 死叉卖出：K线下穿D线
           - 强卖出：死叉发生在超买区域（K > 80）
        3. 其他情况：持有/观望
        """
        if len(data) < self.n + 5:
            return Signal.HOLD
        
        # 获取最新两行数据
        current = data.iloc[-1]
        previous = data.iloc[-2]
        
        k = current.get('K')
        d = current.get('D')
        prev_k = previous.get('K')
        prev_d = previous.get('D')
        
        # 检查数据有效性
        if pd.isna(k) or pd.isna(d) or pd.isna(prev_k) or pd.isna(prev_d):
            return Signal.HOLD
        
        # 金叉判断：K从下向上穿越D
        if prev_k <= prev_d and k > d:
            # 检查是否在超卖区域（更强的信号）
            if k < self.oversold + 20:  # 宽松条件
                logger.debug(f"[{self.name}] 强金叉买入: K={k:.2f} 上穿 D={d:.2f}，接近超卖区")
            else:
                logger.debug(f"[{self.name}] 金叉买入: K={k:.2f} 上穿 D={d:.2f}")
            return Signal.BUY
        
        # 死叉判断：K从上向下穿越D
        if prev_k >= prev_d and k < d:
            # 检查是否在超买区域（更强的信号）
            if k > self.overbought - 20:  # 宽松条件
                logger.debug(f"[{self.name}] 强死叉卖出: K={k:.2f} 下穿 D={d:.2f}，接近超买区")
            else:
                logger.debug(f"[{self.name}] 死叉卖出: K={k:.2f} 下穿 D={d:.2f}")
            return Signal.SELL
        
        return Signal.HOLD
    
    def get_kdj_status(self, data: pd.DataFrame) -> str:
        """
        获取KDJ状态描述
        
        Returns:
            str: 状态描述
        """
        current = data.iloc[-1]
        k = current.get('K', 50)
        d = current.get('D', 50)
        j = current.get('J', 50)
        
        if pd.isna(k):
            return "数据不足"
        
        if k > 80 and d > 80:
            return "严重超买"
        elif k > 70:
            return "超买"
        elif k < 20 and d < 20:
            return "严重超卖"
        elif k < 30:
            return "超卖"
        else:
            return "中性"
    
    def detect_divergence(self, data: pd.DataFrame, lookback: int = 20) -> str:
        """
        检测KDJ背离
        
        Args:
            data: 行情数据
            lookback: 回看周期
        
        Returns:
            str: 'bullish' 底背离, 'bearish' 顶背离, 'none' 无背离
        """
        if len(data) < lookback:
            return 'none'
        
        recent_data = data.tail(lookback).copy()
        
        # 找到价格和K值的最低点
        price_min_idx = recent_data['close'].idxmin()
        k_min_idx = recent_data['K'].idxmin()
        
        # 找到价格和K值的最高点
        price_max_idx = recent_data['close'].idxmax()
        k_max_idx = recent_data['K'].idxmax()
        
        # 底背离：价格创新低但K没有创新低
        if price_min_idx == recent_data.index[-1] and k_min_idx != price_min_idx:
            return 'bullish'
        
        # 顶背离：价格创新高但K没有创新高
        if price_max_idx == recent_data.index[-1] and k_max_idx != price_max_idx:
            return 'bearish'
        
        return 'none'
    
    def get_strategy_description(self) -> str:
        """获取策略描述"""
        return f"""
        KDJ随机指标策略
        - N周期: {self.n}
        - K平滑周期: {self.m1}
        - D平滑周期: {self.m2}
        - 超卖阈值: {self.oversold}
        - 超买阈值: {self.overbought}
        - 买入条件: K线上穿D线（金叉）
        - 卖出条件: K线下穿D线（死叉）
        - 默认仓位: {self.position_size * 100}%
        """


# 使用示例
if __name__ == "__main__":
    import pandas as pd
    import numpy as np
    
    # 创建模拟数据
    np.random.seed(42)
    dates = pd.date_range(start='2023-01-01', periods=100, freq='D')
    
    # 创建有波动的价格
    trend = np.linspace(10, 15, 100)
    cycle = np.sin(np.arange(100) / 15) * 2
    noise = np.random.randn(100) * 0.3
    prices = trend + cycle + noise
    
    data = pd.DataFrame({
        'date': dates,
        'open': prices + np.random.rand(100) * 0.2,
        'high': prices + np.random.rand(100) * 0.5,
        'low': prices - np.random.rand(100) * 0.5,
        'close': prices,
        'volume': np.random.randint(1000000, 5000000, 100)
    })
    
    # 创建策略实例
    strategy = KDJStrategy(
        name="KDJ策略",
        params={
            'n': 9,
            'm1': 3,
            'm2': 3,
            'oversold': 20,
            'overbought': 80,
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
    signal_data = data[data['signal'] != 'HOLD'][['date', 'close', 'K', 'D', 'J', 'signal']]
    print(signal_data.head(10))
    
    # 显示当前状态
    print(f"\n当前KDJ状态: {strategy.get_kdj_status(data)}")
