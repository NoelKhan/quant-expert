"""
Backtesting Engine
==================

Event-driven backtesting engine with realistic execution simulation.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Type
from datetime import datetime
from tqdm import tqdm
import yfinance as yf

from algo_engine.core.strategy import Strategy
from algo_engine.core.order import Order, OrderSide, OrderStatus, Trade
from algo_engine.core.portfolio import Portfolio
from algo_engine.analytics.performance import PerformanceAnalyzer


@dataclass
class ExecutionModel:
    """
    Models execution costs and slippage.
    
    Parameters
    ----------
    commission_rate : float
        Commission as fraction of trade value (e.g., 0.001 for 0.1%)
    commission_min : float
        Minimum commission per trade
    slippage_rate : float
        Slippage as fraction of price (e.g., 0.0005 for 5 bps)
    market_impact : float
        Market impact as fraction of volume
    """
    
    commission_rate: float = 0.001  # 0.1%
    commission_min: float = 1.0     # $1 minimum
    slippage_rate: float = 0.0005   # 5 bps
    market_impact: float = 0.0      # Disabled by default
    
    def calculate_commission(self, value: float) -> float:
        """Calculate commission for a trade."""
        return max(self.commission_min, value * self.commission_rate)
    
    def calculate_slippage(self, price: float, side: OrderSide) -> float:
        """Calculate slippage-adjusted execution price."""
        if side == OrderSide.BUY:
            return price * (1 + self.slippage_rate)
        else:
            return price * (1 - self.slippage_rate)


@dataclass
class BacktestResult:
    """Container for backtest results."""
    
    equity_curve: pd.Series
    trades: List[Trade]
    portfolio: Portfolio
    strategy: Strategy
    
    # Computed metrics
    _analyzer: PerformanceAnalyzer = field(init=False, repr=False)
    
    def __post_init__(self):
        returns = self.equity_curve.pct_change().dropna()
        self._analyzer = PerformanceAnalyzer(returns)
    
    @property
    def total_return(self) -> float:
        return self._analyzer.total_return
    
    @property
    def annual_return(self) -> float:
        return self._analyzer.annual_return
    
    @property
    def annual_volatility(self) -> float:
        return self._analyzer.annual_volatility
    
    @property
    def sharpe_ratio(self) -> float:
        return self._analyzer.sharpe_ratio
    
    @property
    def max_drawdown(self) -> float:
        return self._analyzer.max_drawdown
    
    @property
    def win_rate(self) -> float:
        if not self.trades:
            return 0.0
        # Simplified - would need to pair trades
        return 0.0
    
    def summary(self) -> str:
        """Generate summary report."""
        return f"""
╔═══════════════════════════════════════════════════════════╗
║                  BACKTEST RESULTS                         ║
╚═══════════════════════════════════════════════════════════╝

Performance Metrics:
  Total Return:     {self.total_return:>10.2%}
  Annual Return:    {self.annual_return:>10.2%}
  Annual Volatility:{self.annual_volatility:>10.2%}
  Sharpe Ratio:     {self.sharpe_ratio:>10.2f}
  Max Drawdown:     {self.max_drawdown:>10.2%}

Trading Statistics:
  Total Trades:     {len(self.trades):>10}
  Final Equity:     ${self.equity_curve.iloc[-1]:>10,.2f}
"""
    
    def plot(self):
        """Plot equity curve."""
        import matplotlib.pyplot as plt
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), 
                                        gridspec_kw={'height_ratios': [3, 1]})
        
        # Equity curve
        ax1.plot(self.equity_curve, label='Portfolio Value')
        ax1.set_title('Equity Curve')
        ax1.set_ylabel('Portfolio Value ($)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Drawdown
        drawdown = self._analyzer.drawdown_series
        ax2.fill_between(drawdown.index, drawdown.values, 0, alpha=0.5, color='red')
        ax2.set_title('Drawdown')
        ax2.set_ylabel('Drawdown (%)')
        ax2.set_xlabel('Date')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig


@dataclass
class Backtest:
    """
    Backtesting engine.
    
    Parameters
    ----------
    strategy : Strategy
        Trading strategy to backtest
    data : str or pd.DataFrame
        Ticker symbol or DataFrame with OHLCV data
    start : str, optional
        Start date
    end : str, optional
        End date
    initial_capital : float
        Starting capital
    execution_model : ExecutionModel, optional
        Execution cost model
    
    Examples
    --------
    >>> backtest = Backtest(
    ...     strategy=MovingAverageCrossover(),
    ...     data='SPY',
    ...     start='2020-01-01',
    ...     end='2024-01-01',
    ...     initial_capital=100000
    ... )
    >>> results = backtest.run()
    >>> print(results.summary())
    """
    
    strategy: Strategy
    data: str | pd.DataFrame
    start: Optional[str] = None
    end: Optional[str] = None
    initial_capital: float = 100000
    execution_model: ExecutionModel = field(default_factory=ExecutionModel)
    
    # Internal state
    _data: pd.DataFrame = field(init=False, repr=False)
    _portfolio: Portfolio = field(init=False, repr=False)
    _symbol: str = field(init=False, repr=False)
    
    def __post_init__(self):
        self._load_data()
        self._portfolio = Portfolio(self.initial_capital)
    
    def _load_data(self):
        """Load or prepare price data."""
        if isinstance(self.data, str):
            # Download from Yahoo Finance
            self._symbol = self.data
            ticker = yf.Ticker(self.data)
            
            if self.start and self.end:
                df = ticker.history(start=self.start, end=self.end)
            else:
                df = ticker.history(period='5y')
            
            self._data = df.rename(columns={
                'Open': 'open',
                'High': 'high', 
                'Low': 'low',
                'Close': 'close',
                'Volume': 'volume'
            })[['open', 'high', 'low', 'close', 'volume']]
        else:
            self._data = self.data.copy()
            self._symbol = 'ASSET'
            
            # Standardize column names
            self._data.columns = [c.lower() for c in self._data.columns]
    
    def run(self, progress: bool = True) -> BacktestResult:
        """
        Run the backtest.
        
        Parameters
        ----------
        progress : bool
            Show progress bar
        
        Returns
        -------
        BacktestResult
            Backtest results
        """
        # Initialize strategy
        self.strategy.set_context(self._portfolio, self._data, self._symbol)
        self.strategy.on_start()
        
        # Track equity
        equity_curve = []
        trades = []
        
        # Main loop
        iterator = tqdm(range(len(self._data)), desc="Backtesting") if progress else range(len(self._data))
        
        for i in iterator:
            bar = self._data.iloc[i]
            
            # Update strategy
            self.strategy.update_bar(i, bar)
            
            # Execute pending orders from previous bar
            self._execute_orders(bar, trades)
            
            # Call strategy
            self.strategy.on_bar(bar)
            
            # Record equity
            equity = self._calculate_equity(bar['close'])
            equity_curve.append({
                'date': self._data.index[i],
                'equity': equity
            })
        
        # End of backtest
        self.strategy.on_end()
        
        # Build equity series
        equity_df = pd.DataFrame(equity_curve)
        equity_series = pd.Series(
            equity_df['equity'].values,
            index=pd.to_datetime(equity_df['date'])
        )
        
        return BacktestResult(
            equity_curve=equity_series,
            trades=trades,
            portfolio=self._portfolio,
            strategy=self.strategy
        )
    
    def _execute_orders(self, bar: pd.Series, trades: List[Trade]):
        """Execute pending orders."""
        orders = self.strategy._orders.copy()
        self.strategy._orders = []
        
        for order in orders:
            # Determine execution price
            if order.order_type.value == 'market':
                exec_price = bar['open']  # Execute at open of next bar
            else:
                # Limit order - check if price is reached
                if order.is_buy and bar['low'] <= order.price:
                    exec_price = order.price
                elif order.is_sell and bar['high'] >= order.price:
                    exec_price = order.price
                else:
                    # Order not filled, keep pending
                    self.strategy._orders.append(order)
                    continue
            
            # Apply slippage
            exec_price = self.execution_model.calculate_slippage(exec_price, order.side)
            
            # Calculate commission
            value = order.quantity * exec_price
            commission = self.execution_model.calculate_commission(value)
            
            # Check if we have enough capital
            if order.is_buy:
                total_cost = value + commission
                if total_cost > self._portfolio.cash:
                    order.reject("Insufficient funds")
                    continue
            
            # Execute the order
            order.fill(exec_price, order.quantity, bar.name)
            order.commission = commission
            
            # Update portfolio
            if order.is_buy:
                self._portfolio.cash -= (value + commission)
                self._update_position(order.symbol, order.quantity, exec_price)
            else:
                self._portfolio.cash += (value - commission)
                self._update_position(order.symbol, -order.quantity, exec_price)
            
            # Record trade
            trade = Trade(
                order_id=order.order_id,
                symbol=order.symbol,
                side=order.side,
                quantity=order.quantity,
                price=exec_price,
                timestamp=bar.name,
                commission=commission
            )
            trades.append(trade)
            
            # Notify strategy
            self.strategy.on_order_filled(order)
    
    def _update_position(self, symbol: str, quantity: int, price: float):
        """Update position in strategy."""
        from algo_engine.core.strategy import Position
        
        if symbol in self.strategy._positions:
            pos = self.strategy._positions[symbol]
            
            if (pos.quantity > 0 and quantity > 0) or (pos.quantity < 0 and quantity < 0):
                # Adding to position - calculate new average price
                total_value = pos.quantity * pos.avg_price + quantity * price
                new_quantity = pos.quantity + quantity
                pos.avg_price = total_value / new_quantity if new_quantity != 0 else 0
                pos.quantity = new_quantity
            else:
                # Reducing position
                pos.quantity += quantity
                if pos.quantity == 0:
                    del self.strategy._positions[symbol]
        else:
            self.strategy._positions[symbol] = Position(
                symbol=symbol,
                quantity=quantity,
                avg_price=price,
                current_price=price
            )
    
    def _calculate_equity(self, current_price: float) -> float:
        """Calculate total portfolio equity."""
        position_value = 0
        for pos in self.strategy._positions.values():
            position_value += pos.quantity * current_price
        
        return self._portfolio.cash + position_value
