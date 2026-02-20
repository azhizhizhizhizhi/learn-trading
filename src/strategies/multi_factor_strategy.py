"""
多因子策略
基于多个技术指标综合打分的交易策略

因子包括：
1. 趋势因子：MA趋势、MACD
2. 动量因子：RSI、KDJ
3. 波动因子：布林带位置
4. 成交量因子：量价关系

综合得分 > 买入阈值 → 买入
综合得分 < 卖出阈值 → 卖出
"""

from typing import Dict, List
import pandas as pd
import numpy as np
from loguru import logger

from .base_strategy import BaseStrategy, Signal


class MultiFactorStrategy(BaseStrategy):
    """
    多因子综合策略
    
    将多个技术指标转换为0-100的得分，加权平均后得到综合得分：
    - 得分 > 70: 强烈看多，买入信号
    - 得分 < 30: 强烈看空，卖出信号
    - 30 <= 得分 <= 70: 中性，持有
    
    因子权重可自定义配置
    """
    
    def _init_params(self):
        """初始化策略参数"""
        # 因子权重（总和应为1）
        self.weight_ma = self.params.get('weight_ma', 0.25)       # MA趋势权重
        self.weight_macd = self.params.get('weight_macd', 0.25)   # MACD权重
        self.weight_rsi = self.params.get('weight_rsi', 0.25)     # RSI权重
        self.weight_volume = self.params.get('weight_volume', 0.25)  # 成交量权重
        
        # 买卖阈值
        self.buy_threshold = self.params.get('buy_threshold', 70)
        self.sell_threshold = self.params.get('sell_threshold', 30)
        
        # 各因子参数
        self.ma_short = self.params.get('ma_short', 5)
        self.ma_long = self.params.get('ma_long', 20)
        self.rsi_period = self.params.get('rsi_period', 14)
        self.macd_fast = self.params.get('macd_fast', 12)
        self.macd_slow = self.params.get('macd_slow', 26)
        self.macd_signal = self.params.get('macd_signal', 9)
        self.vol_period = self.params.get('vol_period', 20)
        
        self.position_size = self.params.get('position_size', 0.1)
        
        # 验证权重
        total_weight = self.weight_ma + self.weight_macd + self.weight_rsi + self.weight_volume
        if abs(total_weight - 1.0) > 0.01:
            logger.warning(f"因子权重总和={total_weight:.2f}，建议调整为1.0")
    
    def get_required_indicators(self) -> List[str]:
        """返回需要的指标列表"""
        return ['MA_SCORE', 'MACD_SCORE', 'RSI_SCORE', 'VOL_SCORE', 'TOTAL_SCORE']
    
    def calculate_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        计算各因子指标和综合得分
        
        Args:
            data: 包含 open, high, low, close, volume 列的行情数据
        
        Returns:
            添加了因子得分的数据
        """
        df = data.copy()
        
        # ========== 1. MA趋势因子 ==========
        df['MA_SHORT'] = df['close'].rolling(window=self.ma_short).mean()
        df['MA_LONG'] = df['close'].rolling(window=self.ma_long).mean()
        
        # MA趋势得分：价格相对于MA的位置和MA交叉
        # 价格在MA之上且短期MA在长期MA之上 = 看多
        df['MA_DIFF'] = (df['MA_SHORT'] - df['MA_LONG']) / df['MA_LONG'] * 100
        
        # 将MA差值映射到0-100分
        df['MA_SCORE'] = 50 + df['MA_DIFF'] * 5  # 放大因子
        df['MA_SCORE'] = df['MA_SCORE'].clip(0, 100)
        
        # ========== 2. MACD因子 ==========
        ema_fast = df['close'].ewm(span=self.macd_fast, adjust=False).mean()
        ema_slow = df['close'].ewm(span=self.macd_slow, adjust=False).mean()
        df['MACD'] = ema_fast - ema_slow
        df['MACD_SIGNAL'] = df['MACD'].ewm(span=self.macd_signal, adjust=False).mean()
        df['MACD_HIST'] = df['MACD'] - df['MACD_SIGNAL']
        
        # MACD得分：基于柱状图
        macd_hist_range = df['MACD_HIST'].abs().rolling(window=20).max()
        df['MACD_SCORE'] = 50 + (df['MACD_HIST'] / macd_hist_range) * 40
        df['MACD_SCORE'] = df['MACD_SCORE'].fillna(50).clip(0, 100)
        
        # ========== 3. RSI因子 ==========
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        avg_gain = gain.ewm(com=self.rsi_period - 1, adjust=False).mean()
        avg_loss = loss.ewm(com=self.rsi_period - 1, adjust=False).mean()
        rs = avg_gain / avg_loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # RSI得分：直接使用RSI值
        df['RSI_SCORE'] = df['RSI'].fillna(50)
        
        # ========== 4. 成交量因子 ==========
        df['VOL_MA'] = df['volume'].rolling(window=self.vol_period).mean()
        df['VOL_RATIO'] = df['volume'] / df['VOL_MA']
        df['PRICE_CHANGE'] = df['close'].pct_change()
        
        # 量价配合得分
        # 放量上涨得分高，缩量下跌得分低
        df['VOL_SCORE'] = 50
        condition_up = df['PRICE_CHANGE'] > 0
        condition_vol_up = df['VOL_RATIO'] > 1.2
        
        # 放量上涨
        df.loc[condition_up & condition_vol_up, 'VOL_SCORE'] = 70
        # 缩量上涨
        df.loc[condition_up & (df['VOL_RATIO'] < 0.8), 'VOL_SCORE'] = 60
        # 放量下跌
        df.loc[~condition_up & condition_vol_up, 'VOL_SCORE'] = 30
        # 缩量下跌
        df.loc[~condition_up & (df['VOL_RATIO'] < 0.8), 'VOL_SCORE'] = 40
        
        # ========== 综合得分 ==========
        df['TOTAL_SCORE'] = (
            df['MA_SCORE'] * self.weight_ma +
            df['MACD_SCORE'] * self.weight_macd +
            df['RSI_SCORE'] * self.weight_rsi +
            df['VOL_SCORE'] * self.weight_volume
        )
        
        # 保存前一天的得分
        df['TOTAL_SCORE_PREV'] = df['TOTAL_SCORE'].shift(1)
        
        return df
    
    def generate_signal(self, data: pd.DataFrame) -> Signal:
        """
        生成交易信号
        
        逻辑：
        1. 综合得分突破买入阈值 → 买入
        2. 综合得分跌破卖出阈值 → 卖出
        3. 其他情况 → 持有
        """
        min_periods = max(self.ma_long, self.macd_slow + self.macd_signal, self.rsi_period, self.vol_period) + 5
        
        if len(data) < min_periods:
            return Signal.HOLD
        
        # 获取最新两行数据
        current = data.iloc[-1]
        previous = data.iloc[-2]
        
        total_score = current.get('TOTAL_SCORE')
        prev_score = previous.get('TOTAL_SCORE')
        
        # 检查数据有效性
        if pd.isna(total_score) or pd.isna(prev_score):
            return Signal.HOLD
        
        # 买入信号：得分从下向上突破买入阈值
        if prev_score < self.buy_threshold and total_score >= self.buy_threshold:
            logger.debug(f"[{self.name}] 买入信号: 综合得分从{prev_score:.1f}上升到{total_score:.1f}，突破{self.buy_threshold}")
            return Signal.BUY
        
        # 卖出信号：得分从上向下跌破卖出阈值
        if prev_score > self.sell_threshold and total_score <= self.sell_threshold:
            logger.debug(f"[{self.name}] 卖出信号: 综合得分从{prev_score:.1f}下降到{total_score:.1f}，跌破{self.sell_threshold}")
            return Signal.SELL
        
        return Signal.HOLD
    
    def get_factor_scores(self, data: pd.DataFrame) -> Dict[str, float]:
        """
        获取各因子得分
        
        Returns:
            Dict: 各因子得分和综合得分
        """
        current = data.iloc[-1]
        
        return {
            'MA得分': current.get('MA_SCORE', 50),
            'MACD得分': current.get('MACD_SCORE', 50),
            'RSI得分': current.get('RSI_SCORE', 50),
            '成交量得分': current.get('VOL_SCORE', 50),
            '综合得分': current.get('TOTAL_SCORE', 50)
        }
    
    def get_market_view(self, data: pd.DataFrame) -> str:
        """
        获取市场观点
        
        Returns:
            str: 市场观点描述
        """
        current = data.iloc[-1]
        total_score = current.get('TOTAL_SCORE', 50)
        
        if pd.isna(total_score):
            return "数据不足"
        
        if total_score >= 80:
            return "强烈看多"
        elif total_score >= 70:
            return "看多"
        elif total_score >= 55:
            return "偏多"
        elif total_score >= 45:
            return "中性"
        elif total_score >= 30:
            return "偏空"
        elif total_score >= 20:
            return "看空"
        else:
            return "强烈看空"
    
    def get_strategy_description(self) -> str:
        """获取策略描述"""
        return f"""
        多因子综合策略
        - MA权重: {self.weight_ma*100}%
        - MACD权重: {self.weight_macd*100}%
        - RSI权重: {self.weight_rsi*100}%
        - 成交量权重: {self.weight_volume*100}%
        - 买入阈值: {self.buy_threshold}分
        - 卖出阈值: {self.sell_threshold}分
        - 买入条件: 综合得分突破{self.buy_threshold}
        - 卖出条件: 综合得分跌破{self.sell_threshold}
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
    cycle = np.sin(np.arange(100) / 20) * 2
    noise = np.random.randn(100) * 0.3
    prices = trend + cycle + noise
    
    data = pd.DataFrame({
        'date': dates,
        'open': prices + np.random.rand(100) * 0.2,
        'high': prices + np.random.rand(100) * 0.5,
        'low': prices - np.random.rand(100) * 0.5,
        'close': prices,
        'volume': np.random.randint(1000000, 5000000, 100) * (1 + 0.3 * (prices > np.roll(prices, 1)))
    })
    
    # 创建策略实例
    strategy = MultiFactorStrategy(
        name="多因子策略",
        params={
            'weight_ma': 0.25,
            'weight_macd': 0.25,
            'weight_rsi': 0.25,
            'weight_volume': 0.25,
            'buy_threshold': 70,
            'sell_threshold': 30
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
    
    # 显示当前因子得分
    print("\n当前因子得分:")
    scores = strategy.get_factor_scores(data)
    for factor, score in scores.items():
        print(f"  {factor}: {score:.1f}")
    
    print(f"\n市场观点: {strategy.get_market_view(data)}")
