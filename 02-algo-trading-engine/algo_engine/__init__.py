"""
Algorithmic Trading Engine
==========================

A complete backtesting and strategy development framework.
"""

from algo_engine.core.backtest import Backtest
from algo_engine.core.strategy import Strategy
from algo_engine.core.portfolio import Portfolio
from algo_engine.core.order import Order, OrderType, OrderSide
from algo_engine.analytics.performance import PerformanceAnalyzer

__version__ = "1.0.0"

__all__ = [
    "Backtest",
    "Strategy",
    "Portfolio",
    "Order",
    "OrderType",
    "OrderSide",
    "PerformanceAnalyzer",
]
