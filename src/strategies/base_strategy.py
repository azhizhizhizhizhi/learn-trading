"""
策略基类
定义统一的策略接口和通用方法
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple
from enum import Enum
import pandas as pd
import numpy as np
from loguru import logger


class Signal(Enum):
    """交易信号枚举"""
    BUY = 1       # 买入信号
    SELL = -1     # 卖出信号
    HOLD = 0      # 持有/观望
    UNKNOWN = 99  # 未知


class Position:
    """持仓信息类"""
    
    def __init__(
        self,
        symbol: str,
        shares: int,
        cost_price: float,
        current_price: float = None
    ):
        self.symbol = symbol
        self.shares = shares
        self.cost_price = cost_price
        self.current_price = current_price or cost_price
    
    @property
    def market_value(self) -> float:
        """市值"""
        return self.shares * self.current_price
    
    @property
    def profit(self) -> float:
        """盈亏金额"""
        return (self.current_price - self.cost_price) * self.shares
    
    @property
    def profit_pct(self) -> float:
        """盈亏比例"""
        if self.cost_price == 0:
            return 0
        return (self.current_price - self.cost_price) / self.cost_price
    
    def update_price(self, price: float):
        """更新当前价格"""
        self.current_price = price
    
    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            'symbol': self.symbol,
            'shares': self.shares,
            'cost_price': self.cost_price,
            'current_price': self.current_price,
            'market_value': self.market_value,
            'profit': self.profit,
            'profit_pct': self.profit_pct
        }


class BaseStrategy(ABC):
    """
    策略抽象基类
    所有交易策略都需要继承此类并实现相关方法
    """
    
    def __init__(self, name: str, params: Dict = None):
        """
        初始化策略
        
        Args:
            name: 策略名称
            params: 策略参数
        """
        self.name = name
        self.params = params or {}
        self.positions: Dict[str, Position] = {}  # 当前持仓
        self.signals_history: List[Dict] = []      # 信号历史
        self.trades_history: List[Dict] = []       # 交易历史
        
        # 初始化策略参数
        self._init_params()
        
        logger.info(f"策略 [{self.name}] 初始化完成，参数: {self.params}")
    
    def _init_params(self):
        """初始化策略参数（子类可重写）"""
        pass
    
    @abstractmethod
    def generate_signal(self, data: pd.DataFrame) -> Signal:
        """
        生成交易信号（必须实现）
        
        Args:
            data: 包含行情数据的DataFrame，至少包含:
                  - date: 日期
                  - open: 开盘价
                  - high: 最高价
                  - low: 最低价
                  - close: 收盘价
                  - volume: 成交量
        
        Returns:
            Signal: 交易信号
        """
        pass
    
    @abstractmethod
    def get_required_indicators(self) -> List[str]:
        """
        获取策略需要的技术指标列表（必须实现）
        
        Returns:
            List[str]: 指标名称列表
        """
        pass
    
    def calculate_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        计算技术指标（子类可重写以添加自定义指标）
        
        Args:
            data: 原始行情数据
        
        Returns:
            DataFrame: 添加了技术指标的数据
        """
        return data
    
    def on_bar(self, data: pd.DataFrame) -> Signal:
        """
        处理每根K线数据（回测时调用）
        
        Args:
            data: 历史数据，最后一行是最新的K线
        
        Returns:
            Signal: 交易信号
        """
        # 确保数据不为空
        if data is None or len(data) == 0:
            return Signal.HOLD
        
        # 计算技术指标
        data = self.calculate_indicators(data.copy())
        
        # 生成信号
        signal = self.generate_signal(data)
        
        # 记录信号
        latest = data.iloc[-1]
        self.signals_history.append({
            'date': latest.get('date', ''),
            'symbol': latest.get('symbol', ''),
            'signal': signal.name,
            'price': latest.get('close', 0)
        })
        
        return signal
    
    def on_tick(self, tick_data: Dict) -> Signal:
        """
        处理实时tick数据（实盘时调用）
        
        Args:
            tick_data: 实时行情数据
        
        Returns:
            Signal: 交易信号
        """
        # 默认实现，子类可重写
        return Signal.HOLD
    
    def update_position(
        self, 
        symbol: str, 
        shares: int, 
        price: float
    ):
        """
        更新持仓信息
        
        Args:
            symbol: 股票代码
            shares: 持仓数量（正数买入，负数卖出）
            price: 成交价格
        """
        if symbol not in self.positions:
            if shares > 0:
                self.positions[symbol] = Position(symbol, shares, price)
                logger.info(f"[{self.name}] 开仓: {symbol} {shares}股 @ {price}")
        else:
            pos = self.positions[symbol]
            new_shares = pos.shares + shares
            
            if new_shares <= 0:
                # 平仓
                logger.info(f"[{self.name}] 平仓: {symbol} {pos.shares}股 @ {price}")
                del self.positions[symbol]
            else:
                # 加仓或减仓
                if shares > 0:
                    # 加仓，更新成本价
                    total_cost = pos.cost_price * pos.shares + price * shares
                    pos.cost_price = total_cost / new_shares
                    pos.shares = new_shares
                    logger.info(f"[{self.name}] 加仓: {symbol} +{shares}股 @ {price}")
                else:
                    pos.shares = new_shares
                    logger.info(f"[{self.name}] 减仓: {symbol} {shares}股 @ {price}")
    
    def get_position(self, symbol: str) -> Optional[Position]:
        """获取指定股票的持仓"""
        return self.positions.get(symbol)
    
    def get_all_positions(self) -> Dict[str, Position]:
        """获取所有持仓"""
        return self.positions
    
    def calculate_position_size(
        self, 
        capital: float, 
        price: float,
        risk_pct: float = 0.1
    ) -> int:
        """
        计算建仓数量
        
        Args:
            capital: 可用资金
            price: 当前价格
            risk_pct: 单笔风险比例
        
        Returns:
            int: 建议买入数量（股）
        """
        # 基于风险的仓位计算
        max_position_value = capital * risk_pct
        shares = int(max_position_value / price)
        
        # A股最小买入单位为100股
        shares = (shares // 100) * 100
        
        return max(shares, 0)
    
    def should_stop_loss(
        self, 
        position: Position, 
        current_price: float,
        stop_loss_pct: float = 0.08
    ) -> bool:
        """
        判断是否应该止损
        
        Args:
            position: 持仓信息
            current_price: 当前价格
            stop_loss_pct: 止损比例
        
        Returns:
            bool: 是否应该止损
        """
        if position.cost_price == 0:
            return False
        
        loss_pct = (current_price - position.cost_price) / position.cost_price
        return loss_pct <= -stop_loss_pct
    
    def should_take_profit(
        self, 
        position: Position, 
        current_price: float,
        take_profit_pct: float = 0.15
    ) -> bool:
        """
        判断是否应该止盈
        
        Args:
            position: 持仓信息
            current_price: 当前价格
            take_profit_pct: 止盈比例
        
        Returns:
            bool: 是否应该止盈
        """
        if position.cost_price == 0:
            return False
        
        profit_pct = (current_price - position.cost_price) / position.cost_price
        return profit_pct >= take_profit_pct
    
    def get_strategy_info(self) -> Dict:
        """获取策略信息"""
        return {
            'name': self.name,
            'params': self.params,
            'positions': {k: v.to_dict() for k, v in self.positions.items()},
            'signals_count': len(self.signals_history),
            'trades_count': len(self.trades_history)
        }
    
    def reset(self):
        """重置策略状态"""
        self.positions.clear()
        self.signals_history.clear()
        self.trades_history.clear()
        logger.info(f"策略 [{self.name}] 已重置")
    
    def __str__(self) -> str:
        return f"Strategy(name={self.name}, params={self.params})"
    
    def __repr__(self) -> str:
        return self.__str__()
