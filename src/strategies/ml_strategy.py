"""
机器学习策略
基于机器学习模型预测股价涨跌的交易策略

使用特征：
1. 技术指标：MA、MACD、RSI、KDJ等
2. 价格变化率：不同周期的收益率
3. 成交量指标：量比、OBV等

模型：随机森林分类器
预测目标：未来N日涨跌
"""

from typing import Dict, List, Optional
import pandas as pd
import numpy as np
from loguru import logger

from .base_strategy import BaseStrategy, Signal

# 尝试导入sklearn，如果不可用则给出警告
try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logger.warning("sklearn未安装，ML策略将使用简化模式")


class MLStrategy(BaseStrategy):
    """
    机器学习策略
    
    使用随机森林模型预测股票涨跌：
    1. 提取技术指标作为特征
    2. 训练模型预测未来N日涨跌
    3. 根据预测概率生成交易信号
    
    注意：
    - 需要足够的历史数据进行训练
    - 模型会定期重新训练
    - 预测结果仅供参考
    """
    
    def _init_params(self):
        """初始化策略参数"""
        # 训练参数
        self.train_window = self.params.get('train_window', 200)   # 训练窗口
        self.predict_window = self.params.get('predict_window', 5)  # 预测未来N日
        self.retrain_interval = self.params.get('retrain_interval', 20)  # 重训练间隔
        
        # 模型参数
        self.n_estimators = self.params.get('n_estimators', 100)
        self.max_depth = self.params.get('max_depth', 5)
        
        # 信号阈值
        self.buy_threshold = self.params.get('buy_threshold', 0.6)   # 买入概率阈值
        self.sell_threshold = self.params.get('sell_threshold', 0.4)  # 卖出概率阈值
        
        self.position_size = self.params.get('position_size', 0.1)
        
        # 模型状态
        self._model = None
        self._scaler = None
        self._last_train_idx = -1
        self._feature_names = []
        
        if not SKLEARN_AVAILABLE:
            logger.warning("sklearn未安装，将使用基于规则的简化模式")
    
    def get_required_indicators(self) -> List[str]:
        """返回需要的指标列表"""
        return ['ML_PROBABILITY', 'ML_PREDICTION']
    
    def _create_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        创建特征
        
        Args:
            data: 原始数据
        
        Returns:
            添加了特征的数据
        """
        df = data.copy()
        
        # ========== 价格特征 ==========
        # 收益率
        df['RET_1'] = df['close'].pct_change(1)
        df['RET_5'] = df['close'].pct_change(5)
        df['RET_10'] = df['close'].pct_change(10)
        df['RET_20'] = df['close'].pct_change(20)
        
        # 波动率
        df['VOLATILITY_10'] = df['RET_1'].rolling(window=10).std()
        df['VOLATILITY_20'] = df['RET_1'].rolling(window=20).std()
        
        # ========== 技术指标特征 ==========
        # MA
        df['MA_5'] = df['close'].rolling(window=5).mean()
        df['MA_10'] = df['close'].rolling(window=10).mean()
        df['MA_20'] = df['close'].rolling(window=20).mean()
        df['MA_5_10_DIFF'] = (df['MA_5'] - df['MA_10']) / df['close']
        df['MA_10_20_DIFF'] = (df['MA_10'] - df['MA_20']) / df['close']
        
        # RSI
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        avg_gain = gain.ewm(com=13, adjust=False).mean()
        avg_loss = loss.ewm(com=13, adjust=False).mean()
        rs = avg_gain / avg_loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # MACD
        ema_12 = df['close'].ewm(span=12, adjust=False).mean()
        ema_26 = df['close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = ema_12 - ema_26
        df['MACD_SIGNAL'] = df['MACD'].ewm(span=9, adjust=False).mean()
        df['MACD_HIST'] = df['MACD'] - df['MACD_SIGNAL']
        
        # ========== 成交量特征 ==========
        df['VOL_MA_5'] = df['volume'].rolling(window=5).mean()
        df['VOL_MA_20'] = df['volume'].rolling(window=20).mean()
        df['VOL_RATIO'] = df['volume'] / df['VOL_MA_20']
        
        # OBV
        df['OBV'] = (np.sign(df['close'].diff()) * df['volume']).cumsum()
        df['OBV_MA'] = df['OBV'].rolling(window=20).mean()
        
        # ========== 相对位置特征 ==========
        # 价格相对于N日高低点的位置
        df['HIGH_20'] = df['high'].rolling(window=20).max()
        df['LOW_20'] = df['low'].rolling(window=20).min()
        df['PRICE_POSITION'] = (df['close'] - df['LOW_20']) / (df['HIGH_20'] - df['LOW_20'])
        
        return df
    
    def _get_feature_columns(self) -> List[str]:
        """获取特征列名"""
        return [
            'RET_1', 'RET_5', 'RET_10', 'RET_20',
            'VOLATILITY_10', 'VOLATILITY_20',
            'MA_5_10_DIFF', 'MA_10_20_DIFF',
            'RSI', 'MACD_HIST',
            'VOL_RATIO', 'PRICE_POSITION'
        ]
    
    def calculate_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        计算指标和预测
        
        Args:
            data: 包含 open, high, low, close, volume 列的行情数据
        
        Returns:
            添加了预测结果的数据
        """
        df = self._create_features(data)
        
        feature_cols = self._get_feature_columns()
        self._feature_names = feature_cols
        
        # 初始化预测列
        df['ML_PROBABILITY'] = 0.5
        df['ML_PREDICTION'] = 0
        
        if not SKLEARN_AVAILABLE:
            # 简化模式：使用RSI作为代理
            df['ML_PROBABILITY'] = df['RSI'] / 100
            df['ML_PREDICTION'] = (df['RSI'] > 50).astype(int)
            return df
        
        # 检查是否有足够的数据
        if len(df) < self.train_window + self.predict_window:
            return df
        
        # 创建标签：未来N日涨跌
        df['TARGET'] = (df['close'].shift(-self.predict_window) > df['close']).astype(int)
        
        # 准备训练数据
        train_data = df.iloc[:-self.predict_window].copy()
        
        # 检查是否需要重新训练
        current_idx = len(df)
        if self._model is None or (current_idx - self._last_train_idx) >= self.retrain_interval:
            self._train_model(train_data, feature_cols)
            self._last_train_idx = current_idx
        
        # 预测
        if self._model is not None:
            latest_features = df[feature_cols].iloc[[-1]].fillna(0)
            if self._scaler is not None:
                latest_features = self._scaler.transform(latest_features)
            
            probability = self._model.predict_proba(latest_features)[0]
            df.iloc[-1, df.columns.get_loc('ML_PROBABILITY')] = probability[1]  # 上涨概率
            df.iloc[-1, df.columns.get_loc('ML_PREDICTION')] = int(probability[1] > 0.5)
        
        return df
    
    def _train_model(self, data: pd.DataFrame, feature_cols: List[str]):
        """
        训练模型
        
        Args:
            data: 训练数据
            feature_cols: 特征列名
        """
        # 移除NaN
        train_df = data.dropna(subset=feature_cols + ['TARGET'])
        
        if len(train_df) < 50:
            logger.warning("训练数据不足，跳过训练")
            return
        
        X = train_df[feature_cols].values
        y = train_df['TARGET'].values
        
        # 标准化
        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(X)
        
        # 训练模型
        self._model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=42,
            min_samples_split=10,
            min_samples_leaf=5
        )
        self._model.fit(X_scaled, y)
        
        # 输出特征重要性
        if hasattr(self._model, 'feature_importances_'):
            importance = dict(zip(feature_cols, self._model.feature_importances_))
            sorted_importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)
            logger.debug(f"特征重要性: {sorted_importance[:5]}")
    
    def generate_signal(self, data: pd.DataFrame) -> Signal:
        """
        生成交易信号
        
        逻辑：
        1. 上涨概率 > buy_threshold → 买入
        2. 上涨概率 < sell_threshold → 卖出
        3. 其他情况 → 持有
        """
        min_periods = max(self.train_window, 50) + self.predict_window
        
        if len(data) < min_periods:
            return Signal.HOLD
        
        # 获取最新预测
        current = data.iloc[-1]
        probability = current.get('ML_PROBABILITY', 0.5)
        prev_probability = data.iloc[-2].get('ML_PROBABILITY', 0.5) if len(data) > 1 else 0.5
        
        if pd.isna(probability):
            return Signal.HOLD
        
        # 买入信号：概率从低到高突破阈值
        if prev_probability < self.buy_threshold and probability >= self.buy_threshold:
            logger.debug(f"[{self.name}] 买入信号: 上涨概率从{prev_probability:.2f}升至{probability:.2f}")
            return Signal.BUY
        
        # 直接概率很高也买入
        if probability >= 0.75 and prev_probability < 0.75:
            logger.debug(f"[{self.name}] 强买入信号: 上涨概率={probability:.2f}")
            return Signal.BUY
        
        # 卖出信号：概率从高到低跌破阈值
        if prev_probability > self.sell_threshold and probability <= self.sell_threshold:
            logger.debug(f"[{self.name}] 卖出信号: 上涨概率从{prev_probability:.2f}降至{probability:.2f}")
            return Signal.SELL
        
        # 直接概率很低也卖出
        if probability <= 0.25 and prev_probability > 0.25:
            logger.debug(f"[{self.name}] 强卖出信号: 上涨概率={probability:.2f}")
            return Signal.SELL
        
        return Signal.HOLD
    
    def get_prediction(self, data: pd.DataFrame) -> Dict:
        """
        获取预测结果
        
        Returns:
            Dict: 预测结果
        """
        current = data.iloc[-1]
        
        return {
            '上涨概率': current.get('ML_PROBABILITY', 0.5),
            '预测方向': '上涨' if current.get('ML_PREDICTION', 0) == 1 else '下跌',
            '模型状态': '已训练' if self._model is not None else '未训练'
        }
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        获取特征重要性
        
        Returns:
            Dict: 特征重要性
        """
        if self._model is None or not hasattr(self._model, 'feature_importances_'):
            return {}
        
        return dict(zip(self._feature_names, self._model.feature_importances_))
    
    def get_strategy_description(self) -> str:
        """获取策略描述"""
        return f"""
        机器学习策略（随机森林）
        - 训练窗口: {self.train_window}日
        - 预测周期: {self.predict_window}日
        - 买入阈值: 上涨概率>{self.buy_threshold*100}%
        - 卖出阈值: 上涨概率<{self.sell_threshold*100}%
        - 模型参数: {self.n_estimators}棵树，最大深度{self.max_depth}
        - 默认仓位: {self.position_size * 100}%
        
        注意：ML策略需要足够数据进行训练，
        预测结果仅供参考，不构成投资建议。
        """


# 使用示例
if __name__ == "__main__":
    import pandas as pd
    import numpy as np
    
    # 创建模拟数据
    np.random.seed(42)
    dates = pd.date_range(start='2022-01-01', periods=300, freq='D')
    
    # 创建有趋势和波动的价格
    trend = np.linspace(10, 20, 300)
    cycle = np.sin(np.arange(300) / 30) * 3
    noise = np.random.randn(300) * 0.5
    prices = trend + cycle + noise
    
    data = pd.DataFrame({
        'date': dates,
        'open': prices + np.random.rand(300) * 0.3,
        'high': prices + np.random.rand(300) * 0.8,
        'low': prices - np.random.rand(300) * 0.8,
        'close': prices,
        'volume': np.random.randint(1000000, 5000000, 300) * (1 + 0.5 * np.abs(np.diff(prices, prepend=prices[0])))
    })
    
    # 创建策略实例
    strategy = MLStrategy(
        name="ML策略",
        params={
            'train_window': 200,
            'predict_window': 5,
            'buy_threshold': 0.6,
            'sell_threshold': 0.4
        }
    )
    
    print(strategy.get_strategy_description())
    
    # 计算指标
    data = strategy.calculate_indicators(data)
    
    # 显示预测结果
    prediction = strategy.get_prediction(data)
    print("\n预测结果:")
    for key, value in prediction.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.2f}")
        else:
            print(f"  {key}: {value}")
    
    # 显示特征重要性
    if SKLEARN_AVAILABLE:
        importance = strategy.get_feature_importance()
        if importance:
            print("\n特征重要性:")
            sorted_imp = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:5]
            for feature, imp in sorted_imp:
                print(f"  {feature}: {imp:.4f}")
