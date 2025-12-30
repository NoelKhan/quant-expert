"""
Quant Core - Quantitative Finance Library
==========================================

A comprehensive Python library for quantitative finance covering:
- Option pricing (Black-Scholes, Monte Carlo, Binomial Trees)
- Portfolio optimization (Markowitz, Black-Litterman, Risk Parity)
- Fixed income (Bond pricing, yield curves)
- Risk metrics (VaR, CVaR, Greeks)
- Time series analysis

Example:
    >>> from quant_core import BlackScholes
    >>> bs = BlackScholes(S=100, K=105, T=0.5, r=0.05, sigma=0.2)
    >>> print(f"Call: ${bs.call_price():.2f}")
    Call: $5.57
"""

from quant_core.pricing.black_scholes import BlackScholes
from quant_core.pricing.monte_carlo import MonteCarloPricer
from quant_core.pricing.binomial import BinomialTree
from quant_core.portfolio.optimizer import PortfolioOptimizer
from quant_core.portfolio.markowitz import MarkowitzOptimizer
from quant_core.risk.var import ValueAtRisk
from quant_core.risk.metrics import RiskMetrics
from quant_core.timeseries.analysis import TimeSeriesAnalyzer
from quant_core.fixed_income.bonds import Bond
from quant_core.fixed_income.yield_curve import YieldCurve

__version__ = "1.0.0"
__author__ = "Quant Expert"

__all__ = [
    # Pricing
    "BlackScholes",
    "MonteCarloPricer",
    "BinomialTree",
    # Portfolio
    "PortfolioOptimizer",
    "MarkowitzOptimizer",
    # Risk
    "ValueAtRisk",
    "RiskMetrics",
    # Time Series
    "TimeSeriesAnalyzer",
    # Fixed Income
    "Bond",
    "YieldCurve",
]
