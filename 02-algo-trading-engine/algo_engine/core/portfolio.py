"""
Portfolio Management
====================
"""

from dataclasses import dataclass, field
from typing import Dict, List
from datetime import datetime


@dataclass
class Portfolio:
    """
    Portfolio management class.
    
    Tracks cash, positions, and portfolio value over time.
    """
    
    initial_capital: float
    cash: float = field(init=False)
    positions: Dict = field(default_factory=dict, init=False)
    history: List = field(default_factory=list, init=False)
    
    def __post_init__(self):
        self.cash = self.initial_capital
    
    @property
    def equity(self) -> float:
        """Total portfolio value (cash + positions)."""
        position_value = sum(
            pos.get('quantity', 0) * pos.get('current_price', 0) 
            for pos in self.positions.values()
        )
        return self.cash + position_value
    
    @property
    def returns(self) -> float:
        """Total return since inception."""
        return (self.equity - self.initial_capital) / self.initial_capital
    
    def record_snapshot(self, timestamp: datetime):
        """Record current portfolio state."""
        self.history.append({
            'timestamp': timestamp,
            'cash': self.cash,
            'equity': self.equity,
            'positions': self.positions.copy()
        })
