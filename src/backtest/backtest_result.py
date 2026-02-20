"""
回测结果类
用于存储和分析回测结果
"""

from typing import Dict, List, Optional
import pandas as pd
import numpy as np
from datetime import datetime
from loguru import logger


class BacktestResult:
    """
    回测结果类
    
    存储回测的各项指标和交易记录，提供结果分析功能
    """
    
    def __init__(
        self,
        strategy_name: str,
        symbol: str,
        start_date: str,
        end_date: str,
        initial_capital: float
    ):
        """
        初始化回测结果
        
        Args:
            strategy_name: 策略名称
            symbol: 股票代码
            start_date: 开始日期
            end_date: 结束日期
            initial_capital: 初始资金
        """
        self.strategy_name = strategy_name
        self.symbol = symbol
        self.start_date = start_date
        self.end_date = end_date
        self.initial_capital = initial_capital
        
        # 交易记录
        self.trades: List[Dict] = []
        
        # 每日持仓和资金记录
        self.daily_positions: List[Dict] = []
        self.daily_capital: List[Dict] = []
        
        # 信号记录
        self.signals: List[Dict] = []
        
        # 统计指标（回测完成后计算）
        self._metrics: Dict = {}
    
    def add_trade(
        self,
        date: str,
        action: str,
        symbol: str,
        price: float,
        shares: int,
        commission: float = 0,
        slippage: float = 0
    ):
        """
        添加交易记录
        
        Args:
            date: 交易日期
            action: 交易动作 'BUY' 或 'SELL'
            symbol: 股票代码
            price: 成交价格
            shares: 成交数量
            commission: 佣金
            slippage: 滑点成本
        """
        trade = {
            'date': date,
            'action': action,
            'symbol': symbol,
            'price': price,
            'shares': shares,
            'amount': price * shares,
            'commission': commission,
            'slippage': slippage,
            'total_cost': price * shares + commission + slippage
        }
        self.trades.append(trade)
    
    def add_daily_record(
        self,
        date: str,
        cash: float,
        position_value: float,
        total_value: float,
        position_shares: int = 0,
        position_cost: float = 0,
        current_price: float = 0
    ):
        """
        添加每日资金记录
        
        Args:
            date: 日期
            cash: 现金
            position_value: 持仓市值
            total_value: 总资产
            position_shares: 持仓数量
            position_cost: 持仓成本
            current_price: 当前价格
        """
        record = {
            'date': date,
            'cash': cash,
            'position_value': position_value,
            'total_value': total_value,
            'position_shares': position_shares,
            'position_cost': position_cost,
            'current_price': current_price
        }
        self.daily_capital.append(record)
    
    def add_signal(self, date: str, signal: str, price: float):
        """添加信号记录"""
        self.signals.append({
            'date': date,
            'signal': signal,
            'price': price
        })
    
    def calculate_metrics(self) -> Dict:
        """
        计算回测统计指标
        
        Returns:
            Dict: 包含各项统计指标的字典
        """
        if not self.daily_capital:
            return {}
        
        # 转换为DataFrame
        df = pd.DataFrame(self.daily_capital)
        df['date'] = pd.to_datetime(df['date'])
        df = df.sort_values('date')
        
        # 计算日收益率
        df['daily_return'] = df['total_value'].pct_change()
        
        # 1. 总收益率
        final_value = df['total_value'].iloc[-1]
        total_return = (final_value - self.initial_capital) / self.initial_capital
        
        # 2. 年化收益率
        days = (df['date'].iloc[-1] - df['date'].iloc[0]).days
        if days > 0:
            annual_return = (1 + total_return) ** (365 / days) - 1
        else:
            annual_return = 0
        
        # 3. 最大回撤
        df['cummax'] = df['total_value'].cummax()
        df['drawdown'] = (df['total_value'] - df['cummax']) / df['cummax']
        max_drawdown = df['drawdown'].min()
        
        # 找到最大回撤的日期
        max_dd_idx = df['drawdown'].idxmin()
        max_dd_date = df.loc[max_dd_idx, 'date']
        
        # 4. 夏普比率（假设无风险利率为3%）
        risk_free_rate = 0.03 / 252  # 日无风险利率
        excess_returns = df['daily_return'] - risk_free_rate
        
        if df['daily_return'].std() != 0:
            sharpe_ratio = np.sqrt(252) * excess_returns.mean() / df['daily_return'].std()
        else:
            sharpe_ratio = 0
        
        # 5. 胜率和盈亏比
        trades_df = pd.DataFrame(self.trades)
        if not trades_df.empty and len(trades_df) >= 2:
            # 配对买卖交易
            buy_trades = trades_df[trades_df['action'] == 'BUY'].copy()
            sell_trades = trades_df[trades_df['action'] == 'SELL'].copy()
            
            if len(buy_trades) > 0 and len(sell_trades) > 0:
                # 简化处理：计算每笔卖出相对于对应买入的盈亏
                profits = []
                for i, sell in sell_trades.iterrows():
                    if i < len(buy_trades):
                        buy = buy_trades.iloc[i]
                        profit = (sell['price'] - buy['price']) * sell['shares']
                        profits.append(profit)
                
                if profits:
                    win_trades = [p for p in profits if p > 0]
                    lose_trades = [p for p in profits if p < 0]
                    
                    win_rate = len(win_trades) / len(profits) if profits else 0
                    avg_win = np.mean(win_trades) if win_trades else 0
                    avg_lose = np.mean(lose_trades) if lose_trades else 0
                    
                    profit_loss_ratio = abs(avg_win / avg_lose) if avg_lose != 0 else 0
                else:
                    win_rate = 0
                    profit_loss_ratio = 0
            else:
                win_rate = 0
                profit_loss_ratio = 0
        else:
            win_rate = 0
            profit_loss_ratio = 0
        
        # 6. 交易次数统计
        total_trades = len(self.trades)
        buy_count = len([t for t in self.trades if t['action'] == 'BUY'])
        sell_count = len([t for t in self.trades if t['action'] == 'SELL'])
        
        # 7. 总交易成本
        total_commission = sum(t['commission'] for t in self.trades)
        total_slippage = sum(t['slippage'] for t in self.trades)
        
        # 8. 波动率
        volatility = df['daily_return'].std() * np.sqrt(252)
        
        # 9. Calmar比率
        calmar_ratio = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0
        
        # 10. Sortino比率
        negative_returns = df['daily_return'][df['daily_return'] < 0]
        downside_std = negative_returns.std() * np.sqrt(252) if len(negative_returns) > 0 else 0
        sortino_ratio = (annual_return - 0.03) / downside_std if downside_std != 0 else 0
        
        self._metrics = {
            # 收益指标
            'total_return': total_return,
            'annual_return': annual_return,
            'final_value': final_value,
            
            # 风险指标
            'max_drawdown': max_drawdown,
            'max_drawdown_date': max_dd_date,
            'volatility': volatility,
            
            # 风险调整收益
            'sharpe_ratio': sharpe_ratio,
            'calmar_ratio': calmar_ratio,
            'sortino_ratio': sortino_ratio,
            
            # 交易统计
            'win_rate': win_rate,
            'profit_loss_ratio': profit_loss_ratio,
            'total_trades': total_trades,
            'buy_count': buy_count,
            'sell_count': sell_count,
            
            # 成本统计
            'total_commission': total_commission,
            'total_slippage': total_slippage,
            
            # 回测信息
            'backtest_days': days,
            'start_date': self.start_date,
            'end_date': self.end_date
        }
        
        return self._metrics
    
    def get_summary(self) -> str:
        """
        获取回测结果摘要
        
        Returns:
            str: 格式化的回测结果摘要
        """
        if not self._metrics:
            self.calculate_metrics()
        
        m = self._metrics
        
        summary = f"""
╔══════════════════════════════════════════════════════════════╗
║                    回测结果报告                              ║
╠══════════════════════════════════════════════════════════════╣
║ 策略: {self.strategy_name:<20} 股票: {self.symbol:<10}       ║
║ 回测区间: {self.start_date} ~ {self.end_date}               ║
╠══════════════════════════════════════════════════════════════╣
║ 【资金概况】                                                 ║
║   初始资金: {self.initial_capital:>15,.2f} 元               ║
║   最终资金: {m['final_value']:>15,.2f} 元                   ║
║   总收益:   {m['total_return']*100:>14.2f}%                  ║
║   年化收益: {m['annual_return']*100:>14.2f}%                 ║
╠══════════════════════════════════════════════════════════════╣
║ 【风险指标】                                                 ║
║   最大回撤: {m['max_drawdown']*100:>14.2f}%                  ║
║   年化波动: {m['volatility']*100:>14.2f}%                    ║
║   夏普比率: {m['sharpe_ratio']:>14.2f}                       ║
║   卡玛比率: {m['calmar_ratio']:>14.2f}                       ║
║   索提诺比: {m['sortino_ratio']:>14.2f}                      ║
╠══════════════════════════════════════════════════════════════╣
║ 【交易统计】                                                 ║
║   总交易次数: {m['total_trades']:>12} 次                     ║
║   买入次数:   {m['buy_count']:>12} 次                        ║
║   卖出次数:   {m['sell_count']:>12} 次                       ║
║   胜率:       {m['win_rate']*100:>12.2f}%                    ║
║   盈亏比:     {m['profit_loss_ratio']:>12.2f}                ║
║   总佣金:     {m['total_commission']:>12.2f} 元              ║
║   总滑点:     {m['total_slippage']:>12.2f} 元                ║
╚══════════════════════════════════════════════════════════════╝
"""
        return summary
    
    def get_trades_dataframe(self) -> pd.DataFrame:
        """获取交易记录DataFrame"""
        return pd.DataFrame(self.trades)
    
    def get_capital_dataframe(self) -> pd.DataFrame:
        """获取资金曲线DataFrame"""
        return pd.DataFrame(self.daily_capital)
    
    def to_dict(self) -> Dict:
        """将结果转换为字典"""
        return {
            'strategy_name': self.strategy_name,
            'symbol': self.symbol,
            'start_date': self.start_date,
            'end_date': self.end_date,
            'initial_capital': self.initial_capital,
            'metrics': self._metrics,
            'trades_count': len(self.trades)
        }
