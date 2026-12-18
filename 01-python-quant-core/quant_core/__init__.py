"""
Quant Core - Quantitative Finance Library
==========================================

A comprehensive Python library for quantitative finance covering:
- Option pricing (Black-Scholes, Monte Carlo, Binomial Trees)
- Portfolio optimization (Markowitz, Black-Litterman, Risk Parity)
- Greeks and implied volatility

Example:
    >>> from quant_core import BlackScholes
    >>> bs = BlackScholes(S=100, K=105, T=0.5, r=0.05, sigma=0.2)
    >>> print(f"Call: ${bs.call_price():.2f}")
    Call: $4.58
"""

from quant_core.pricing.black_scholes import BlackScholes
from quant_core.pricing.monte_carlo import MonteCarloPricer
from quant_core.pricing.binomial import BinomialTree
from quant_core.portfolio.optimizer import PortfolioOptimizer
from quant_core.portfolio.markowitz import MarkowitzOptimizer
from quant_core.portfolio.black_litterman import BlackLittermanOptimizer
from quant_core.portfolio.risk_parity import RiskParityOptimizer

__version__ = "1.0.0"

__all__ = [
    "BlackScholes",
    "MonteCarloPricer",
    "BinomialTree",
    "PortfolioOptimizer",
    "MarkowitzOptimizer",
    "BlackLittermanOptimizer",
    "RiskParityOptimizer",
]
