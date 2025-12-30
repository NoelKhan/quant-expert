"""
Order Types and Order Management
================================
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


class OrderType(Enum):
    """Order types."""
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"


class OrderSide(Enum):
    """Order side (buy/sell)."""
    BUY = "buy"
    SELL = "sell"


class OrderStatus(Enum):
    """Order status."""
    PENDING = "pending"
    SUBMITTED = "submitted"
    FILLED = "filled"
    PARTIALLY_FILLED = "partially_filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


@dataclass
class Order:
    """
    Represents a trading order.
    
    Parameters
    ----------
    symbol : str
        Trading symbol
    side : OrderSide
        Buy or sell
    quantity : int
        Number of shares
    order_type : OrderType
        Market, limit, stop, etc.
    price : float, optional
        Limit/stop price
    stop_loss : float, optional
        Stop loss price
    take_profit : float, optional
        Take profit price
    """
    
    symbol: str
    side: OrderSide
    quantity: int
    order_type: OrderType = OrderType.MARKET
    price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    timestamp: Optional[datetime] = None
    
    # Execution details
    status: OrderStatus = OrderStatus.PENDING
    filled_quantity: int = 0
    filled_price: float = 0.0
    fill_timestamp: Optional[datetime] = None
    commission: float = 0.0
    slippage: float = 0.0
    
    # Unique identifier
    order_id: str = field(default_factory=lambda: f"ORD-{datetime.now().strftime('%Y%m%d%H%M%S%f')}")
    
    @property
    def is_buy(self) -> bool:
        return self.side == OrderSide.BUY
    
    @property
    def is_sell(self) -> bool:
        return self.side == OrderSide.SELL
    
    @property
    def is_filled(self) -> bool:
        return self.status == OrderStatus.FILLED
    
    @property
    def is_pending(self) -> bool:
        return self.status in [OrderStatus.PENDING, OrderStatus.SUBMITTED]
    
    @property
    def unfilled_quantity(self) -> int:
        return self.quantity - self.filled_quantity
    
    @property
    def total_value(self) -> float:
        """Total value of the order."""
        return self.filled_quantity * self.filled_price
    
    @property
    def total_cost(self) -> float:
        """Total cost including commission."""
        return self.total_value + self.commission
    
    def fill(self, price: float, quantity: Optional[int] = None, timestamp: Optional[datetime] = None):
        """Mark order as filled."""
        self.filled_price = price
        self.filled_quantity = quantity or self.quantity
        self.fill_timestamp = timestamp
        
        if self.filled_quantity >= self.quantity:
            self.status = OrderStatus.FILLED
        else:
            self.status = OrderStatus.PARTIALLY_FILLED
    
    def cancel(self):
        """Cancel the order."""
        self.status = OrderStatus.CANCELLED
    
    def reject(self, reason: str = ""):
        """Reject the order."""
        self.status = OrderStatus.REJECTED
    
    def __repr__(self) -> str:
        return (f"Order({self.side.value} {self.quantity} {self.symbol} "
                f"@ {self.price or 'MARKET'}, status={self.status.value})")


@dataclass
class Trade:
    """
    Represents an executed trade.
    """
    
    order_id: str
    symbol: str
    side: OrderSide
    quantity: int
    price: float
    timestamp: datetime
    commission: float = 0.0
    slippage: float = 0.0
    
    @property
    def value(self) -> float:
        return self.quantity * self.price
    
    @property
    def cost(self) -> float:
        return self.value + self.commission
    
    def __repr__(self) -> str:
        return (f"Trade({self.side.value} {self.quantity} {self.symbol} "
                f"@ {self.price:.2f}, cost={self.cost:.2f})")
