"""
量价策略
基于成交量和价格配合的交易策略

核心原理：
1. 价升量增 - 健康上涨，可买入
2. 价升量缩 - 上涨乏力，谨慎
3. 价跌量增 - 恐慌抛售，观望
4. 价跌量缩 - 卖盘枯竭，可考虑买入

买入信号：放量上涨（价升量增）
卖出信号：缩量下跌后的反弹失败 或 天量见天价
"""

from typing import Dict, List
import pandas as pd
import numpy as np
from loguru import logger

from .base_strategy import BaseStrategy, Signal


class VolumePriceStrategy(BaseStrategy):
    """
    量价配合策略
    
    成交量是价格的先行指标，量价关系可以判断趋势的可靠性：
    - 放量上涨：买盘强劲，趋势健康
    - 缩量上涨：买盘不足，可能反转
    - 放量下跌：卖盘涌出，可能继续下跌
    - 缩量下跌：卖盘枯竭，可能反弹
    
    交易信号：
    - 买入：放量上涨 + 价格突破
    - 卖出：天量滞涨 或 缩量创新高后回落
    """
    
    def _init_params(self):
        """初始化策略参数"""
        self.volume_ma_period = self.params.get('volume_ma_period', 20)  # 成交量均线周期
        self.price_change_threshold = self.params.get('price_change_threshold', 0.02)  # 价格变化阈值
        self.volume_surge_threshold = self.params.get('volume_surge_threshold', 1.5)  # 放量阈值（倍数）
        self.volume_shrink_threshold = self.params.get('volume_shrink_threshold', 0.5)  # 缩量阈值
        self.position_size = self.params.get('position_size', 0.1)
    
    def get_required_indicators(self) -> List[str]:
        """返回需要的指标列表"""
        return ['VOL_MA', 'VOL_RATIO', 'PRICE_CHANGE', 'VOL_PRICE_SIGNAL']
    
    def calculate_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        计算量价指标
        
        Args:
            data: 包含 close, volume 列的行情数据
        
        Returns:
            添加了量价指标的数据
        """
        df = data.copy()
        
        # 成交量移动平均
        df['VOL_MA'] = df['volume'].rolling(window=self.volume_ma_period).mean()
        
        # 量比（当前成交量 / 均量）
        df['VOL_RATIO'] = df['volume'] / df['VOL_MA']
        
        # 价格变化率
        df['PRICE_CHANGE'] = df['close'].pct_change()
        
        # 价格变化（绝对值）
        df['PRICE_CHANGE_ABS'] = df['close'].diff()
        
        # 判断量价关系
        # 1 = 放量上涨, -1 = 放量下跌, 2 = 缩量上涨, -2 = 缩量下跌
        df['VP_PATTERN'] = 0
        
        # 放量上涨
        condition_up_surge = (df['PRICE_CHANGE'] > self.price_change_threshold) & \
                             (df['VOL_RATIO'] > self.volume_surge_threshold)
        df.loc[condition_up_surge, 'VP_PATTERN'] = 1
        
        # 放量下跌
        condition_down_surge = (df['PRICE_CHANGE'] < -self.price_change_threshold) & \
                               (df['VOL_RATIO'] > self.volume_surge_threshold)
        df.loc[condition_down_surge, 'VP_PATTERN'] = -1
        
        # 缩量上涨
        condition_up_shrink = (df['PRICE_CHANGE'] > self.price_change_threshold) & \
                              (df['VOL_RATIO'] < self.volume_shrink_threshold)
        df.loc[condition_up_shrink, 'VP_PATTERN'] = 2
        
        # 缩量下跌
        condition_down_shrink = (df['PRICE_CHANGE'] < -self.price_change_threshold) & \
                                (df['VOL_RATIO'] < self.volume_shrink_threshold)
        df.loc[condition_down_shrink, 'VP_PATTERN'] = -2
        
        # OBV指标（能量潮）
        df['OBV'] = (np.sign(df['close'].diff()) * df['volume']).cumsum()
        df['OBV_MA'] = df['OBV'].rolling(window=self.volume_ma_period).mean()
        
        # 保存前一天的值
        df['VP_PATTERN_PREV'] = df['VP_PATTERN'].shift(1)
        df['VOL_RATIO_PREV'] = df['VOL_RATIO'].shift(1)
        
        return df
    
    def generate_signal(self, data: pd.DataFrame) -> Signal:
        """
        生成交易信号
        
        逻辑：
        1. 买入信号：
           - 放量上涨（量价配合）
           - 缩量下跌后放量反弹
        2. 卖出信号：
           - 天量滞涨（巨量但价格不涨）
           - 缩量创新高后回落
        """
        if len(data) < self.volume_ma_period + 5:
            return Signal.HOLD
        
        # 获取最新数据
        current = data.iloc[-1]
        previous = data.iloc[-2]
        
        vp_pattern = current.get('VP_PATTERN')
        vol_ratio = current.get('VOL_RATIO')
        price_change = current.get('PRICE_CHANGE')
        obv = current.get('OBV')
        obv_ma = current.get('OBV_MA')
        prev_pattern = previous.get('VP_PATTERN')
        
        # 检查数据有效性
        if pd.isna(vp_pattern) or pd.isna(vol_ratio) or pd.isna(price_change):
            return Signal.HOLD
        
        # 买入信号1：放量上涨（量价配合）
        if vp_pattern == 1:
            logger.debug(f"[{self.name}] 买入信号: 放量上涨，量比={vol_ratio:.2f}, 涨幅={price_change*100:.2f}%")
            return Signal.BUY
        
        # 买入信号2：缩量下跌后出现放量反弹
        if prev_pattern == -2 and vp_pattern == 1:
            logger.debug(f"[{self.name}] 买入信号: 缩量下跌后放量反弹")
            return Signal.BUY
        
        # 买入信号3：OBV上穿其均线
        if not pd.isna(obv) and not pd.isna(obv_ma):
            prev_obv = previous.get('OBV')
            prev_obv_ma = previous.get('OBV_MA')
            if not pd.isna(prev_obv) and not pd.isna(prev_obv_ma):
                if prev_obv <= prev_obv_ma and obv > obv_ma:
                    logger.debug(f"[{self.name}] 买入信号: OBV上穿均线")
                    return Signal.BUY
        
        # 卖出信号1：天量滞涨（成交量巨大但价格不涨）
        if vol_ratio > 2.0 and abs(price_change) < 0.005:
            logger.debug(f"[{self.name}] 卖出信号: 天量滞涨，量比={vol_ratio:.2f}")
            return Signal.SELL
        
        # 卖出信号2：放量下跌
        if vp_pattern == -1:
            logger.debug(f"[{self.name}] 卖出信号: 放量下跌")
            return Signal.SELL
        
        # 卖出信号3：OBV下穿其均线
        if not pd.isna(obv) and not pd.isna(obv_ma):
            prev_obv = previous.get('OBV')
            prev_obv_ma = previous.get('OBV_MA')
            if not pd.isna(prev_obv) and not pd.isna(prev_obv_ma):
                if prev_obv >= prev_obv_ma and obv < obv_ma:
                    logger.debug(f"[{self.name}] 卖出信号: OBV下穿均线")
                    return Signal.SELL
        
        return Signal.HOLD
    
    def get_volume_status(self, data: pd.DataFrame) -> str:
        """
        获取成交量状态描述
        
        Returns:
            str: 状态描述
        """
        current = data.iloc[-1]
        vol_ratio = current.get('VOL_RATIO', 1)
        vp_pattern = current.get('VP_PATTERN', 0)
        
        if pd.isna(vol_ratio):
            return "数据不足"
        
        pattern_names = {
            1: "放量上涨",
            -1: "放量下跌",
            2: "缩量上涨",
            -2: "缩量下跌",
            0: "量价平稳"
        }
        
        return f"{pattern_names.get(vp_pattern, '未知')} (量比: {vol_ratio:.2f})"
    
    def get_strategy_description(self) -> str:
        """获取策略描述"""
        return f"""
        量价配合策略
        - 成交量均线周期: {self.volume_ma_period}日
        - 价格变化阈值: {self.price_change_threshold*100}%
        - 放量阈值: {self.volume_surge_threshold}倍均量
        - 缩量阈值: {self.volume_shrink_threshold}倍均量
        - 买入条件: 放量上涨 / 缩量下跌后放量反弹
        - 卖出条件: 天量滞涨 / 放量下跌
        - 默认仓位: {self.position_size * 100}%
        """


# 使用示例
if __name__ == "__main__":
    import pandas as pd
    import numpy as np
    
    # 创建模拟数据
    np.random.seed(42)
    dates = pd.date_range(start='2023-01-01', periods=100, freq='D')
    
    # 创建价格和成交量数据
    trend = np.linspace(10, 15, 100)
    noise = np.random.randn(100) * 0.3
    prices = trend + noise
    
    # 成交量随价格波动
    base_volume = 5000000
    volumes = base_volume + np.random.randint(-2000000, 3000000, 100)
    volumes = np.where(prices > np.roll(prices, 1), volumes * 1.3, volumes * 0.8)  # 价涨量增
    
    data = pd.DataFrame({
        'date': dates,
        'open': prices + np.random.rand(100) * 0.2,
        'high': prices + np.random.rand(100) * 0.5,
        'low': prices - np.random.rand(100) * 0.5,
        'close': prices,
        'volume': volumes
    })
    
    # 创建策略实例
    strategy = VolumePriceStrategy(
        name="量价策略",
        params={
            'volume_ma_period': 20,
            'price_change_threshold': 0.02,
            'volume_surge_threshold': 1.5,
            'volume_shrink_threshold': 0.5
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
    signal_data = data[data['signal'] != 'HOLD'][['date', 'close', 'volume', 'VOL_RATIO', 'signal']]
    print(signal_data.head(10))
    
    # 显示当前状态
    print(f"\n当前量价状态: {strategy.get_volume_status(data)}")
