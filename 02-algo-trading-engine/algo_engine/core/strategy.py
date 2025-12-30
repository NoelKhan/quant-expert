"""
Strategy Base Class
===================

Abstract base class for trading strategies with lifecycle methods.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from datetime import datetime
import pandas as pd
import numpy as np

from algo_engine.core.order import Order, OrderType, OrderSide


@dataclass
class Position:
    """Represents a position in an asset."""
    symbol: str
    quantity: int
    avg_price: float
    current_price: float = 0.0
    
    @property
    def market_value(self) -> float:
        return self.quantity * self.current_price
    
    @property
    def unrealized_pnl(self) -> float:
        return self.quantity * (self.current_price - self.avg_price)
    
    @property
    def unrealized_pnl_pct(self) -> float:
        if self.avg_price == 0:
            return 0.0
        return (self.current_price - self.avg_price) / self.avg_price


class Strategy(ABC):
    """
    Abstract base class for trading strategies.
    
    Implement `on_bar` to define your trading logic.
    
    Lifecycle methods:
    - on_start(): Called when backtest starts
    - on_bar(bar): Called for each price bar
    - on_order_filled(order): Called when order is filled
    - on_end(): Called when backtest ends
    
    Trading methods:
    - buy(quantity, price): Submit buy order
    - sell(quantity, price): Submit sell order
    - close(): Close all positions
    
    Properties:
    - position: Current position
    - cash: Available cash
    - equity: Total portfolio value
    - data: Historical price data
    """
    
    def __init__(self):
        self._portfolio = None
        self._data: Optional[pd.DataFrame] = None
        self._current_bar: Optional[pd.Series] = None
        self._current_index: int = 0
        self._orders: List[Order] = []
        self._positions: Dict[str, Position] = {}
        self._symbol: str = ""
    
    def set_context(
        self, 
        portfolio, 
        data: pd.DataFrame, 
        symbol: str
    ):
        """Set strategy context (called by backtest engine)."""
        self._portfolio = portfolio
        self._data = data
        self._symbol = symbol
    
    def update_bar(self, index: int, bar: pd.Series):
        """Update current bar (called by backtest engine)."""
        self._current_index = index
        self._current_bar = bar
        
        # Update position prices
        if self._symbol in self._positions:
            self._positions[self._symbol].current_price = bar['close']
    
    # ==================== Lifecycle Methods ====================
    
    def on_start(self):
        """Called when backtest starts. Override for initialization."""
        pass
    
    @abstractmethod
    def on_bar(self, bar: pd.Series):
        """
        Called for each price bar. Implement your trading logic here.
        
        Parameters
        ----------
        bar : pd.Series
            OHLCV data with keys: open, high, low, close, volume
        """
        pass
    
    def on_order_filled(self, order: Order):
        """Called when an order is filled."""
        pass
    
    def on_end(self):
        """Called when backtest ends. Override for cleanup."""
        pass
    
    # ==================== Trading Methods ====================
    
    def buy(
        self, 
        quantity: Optional[int] = None, 
        price: Optional[float] = None,
        stop_loss: Optional[float] = None,
        take_profit: Optional[float] = None
    ) -> Order:
        """
        Submit a buy order.
        
        Parameters
        ----------
        quantity : int, optional
            Number of shares. If None, uses all available cash.
        price : float, optional
            Limit price. If None, uses market order.
        stop_loss : float, optional
            Stop loss price
        take_profit : float, optional
            Take profit price
        
        Returns
        -------
        Order
            The submitted order
        """
        current_price = self._current_bar['close']
        
        if quantity is None:
            # Buy as much as possible
            available_cash = self._portfolio.cash * 0.99  # Keep 1% buffer
            quantity = int(available_cash / current_price)
        
        if quantity <= 0:
            return None
        
        order_type = OrderType.LIMIT if price else OrderType.MARKET
        order_price = price or current_price
        
        order = Order(
            symbol=self._symbol,
            side=OrderSide.BUY,
            quantity=quantity,
            order_type=order_type,
            price=order_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            timestamp=self._current_bar.name
        )
        
        self._orders.append(order)
        return order
    
    def sell(
        self, 
        quantity: Optional[int] = None, 
        price: Optional[float] = None
    ) -> Order:
        """
        Submit a sell order.
        
        Parameters
        ----------
        quantity : int, optional
            Number of shares. If None, sells entire position.
        price : float, optional
            Limit price. If None, uses market order.
        
        Returns
        -------
        Order
            The submitted order
        """
        position = self._positions.get(self._symbol)
        
        if position is None or position.quantity <= 0:
            return None
        
        if quantity is None:
            quantity = position.quantity
        
        quantity = min(quantity, position.quantity)
        current_price = self._current_bar['close']
        
        order_type = OrderType.LIMIT if price else OrderType.MARKET
        order_price = price or current_price
        
        order = Order(
            symbol=self._symbol,
            side=OrderSide.SELL,
            quantity=quantity,
            order_type=order_type,
            price=order_price,
            timestamp=self._current_bar.name
        )
        
        self._orders.append(order)
        return order
    
    def close(self):
        """Close all positions."""
        position = self._positions.get(self._symbol)
        if position and position.quantity > 0:
            self.sell()
        elif position and position.quantity < 0:
            self.buy(abs(position.quantity))
    
    # ==================== Properties ====================
    
    @property
    def position(self) -> Optional[Position]:
        """Current position in the traded symbol."""
        return self._positions.get(self._symbol)
    
    @property
    def position_size(self) -> int:
        """Current position size (positive=long, negative=short)."""
        pos = self._positions.get(self._symbol)
        return pos.quantity if pos else 0
    
    @property
    def is_long(self) -> bool:
        """True if currently long."""
        return self.position_size > 0
    
    @property
    def is_short(self) -> bool:
        """True if currently short."""
        return self.position_size < 0
    
    @property
    def is_flat(self) -> bool:
        """True if no position."""
        return self.position_size == 0
    
    @property
    def cash(self) -> float:
        """Available cash."""
        return self._portfolio.cash if self._portfolio else 0
    
    @property
    def equity(self) -> float:
        """Total portfolio value."""
        return self._portfolio.equity if self._portfolio else 0
    
    @property
    def data(self) -> pd.DataFrame:
        """Historical price data up to current bar."""
        return self._data.iloc[:self._current_index + 1]
    
    @property
    def current_price(self) -> float:
        """Current close price."""
        return self._current_bar['close']


# ==================== Example Strategies ====================

class MovingAverageCrossover(Strategy):
    """
    Simple moving average crossover strategy.
    
    Buy when short MA crosses above long MA.
    Sell when short MA crosses below long MA.
    """
    
    def __init__(self, short_window: int = 20, long_window: int = 50):
        super().__init__()
        self.short_window = short_window
        self.long_window = long_window
    
    def on_bar(self, bar: pd.Series):
        if len(self.data) < self.long_window:
            return
        
        short_ma = self.data['close'].rolling(self.short_window).mean()
        long_ma = self.data['close'].rolling(self.long_window).mean()
        
        # Golden cross - buy signal
        if short_ma.iloc[-1] > long_ma.iloc[-1] and short_ma.iloc[-2] <= long_ma.iloc[-2]:
            if self.is_flat:
                self.buy()
        
        # Death cross - sell signal  
        elif short_ma.iloc[-1] < long_ma.iloc[-1] and short_ma.iloc[-2] >= long_ma.iloc[-2]:
            if self.is_long:
                self.sell()


class MeanReversion(Strategy):
    """
    Mean reversion strategy using Bollinger Bands.
    
    Buy when price touches lower band.
    Sell when price touches upper band.
    """
    
    def __init__(self, window: int = 20, num_std: float = 2.0):
        super().__init__()
        self.window = window
        self.num_std = num_std
    
    def on_bar(self, bar: pd.Series):
        if len(self.data) < self.window:
            return
        
        close = self.data['close']
        ma = close.rolling(self.window).mean()
        std = close.rolling(self.window).std()
        
        upper_band = ma + self.num_std * std
        lower_band = ma - self.num_std * std
        
        current_close = bar['close']
        
        # Buy when price touches lower band
        if current_close <= lower_band.iloc[-1] and self.is_flat:
            self.buy()
        
        # Sell when price touches upper band or mean
        elif current_close >= upper_band.iloc[-1] and self.is_long:
            self.sell()
        elif current_close >= ma.iloc[-1] and self.is_long:
            self.sell()


class Momentum(Strategy):
    """
    Momentum strategy based on recent returns.
    
    Buy when momentum is positive.
    Sell when momentum turns negative.
    """
    
    def __init__(self, lookback: int = 20, threshold: float = 0.0):
        super().__init__()
        self.lookback = lookback
        self.threshold = threshold
    
    def on_bar(self, bar: pd.Series):
        if len(self.data) < self.lookback + 1:
            return
        
        # Calculate momentum as return over lookback period
        returns = self.data['close'].pct_change(self.lookback)
        momentum = returns.iloc[-1]
        
        if momentum > self.threshold and self.is_flat:
            self.buy()
        elif momentum < -self.threshold and self.is_long:
            self.sell()


class RSIStrategy(Strategy):
    """
    RSI-based mean reversion strategy.
    
    Buy when RSI < 30 (oversold).
    Sell when RSI > 70 (overbought).
    """
    
    def __init__(self, period: int = 14, oversold: float = 30, overbought: float = 70):
        super().__init__()
        self.period = period
        self.oversold = oversold
        self.overbought = overbought
    
    def _calculate_rsi(self, prices: pd.Series) -> float:
        """Calculate RSI."""
        delta = prices.diff()
        gain = delta.where(delta > 0, 0).rolling(self.period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(self.period).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi.iloc[-1]
    
    def on_bar(self, bar: pd.Series):
        if len(self.data) < self.period + 1:
            return
        
        rsi = self._calculate_rsi(self.data['close'])
        
        if rsi < self.oversold and self.is_flat:
            self.buy()
        elif rsi > self.overbought and self.is_long:
            self.sell()
