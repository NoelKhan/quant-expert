"""
Portfolio Optimizer Base Class
==============================

Abstract base class and utilities for portfolio optimization.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional, List, Dict


@dataclass
class PortfolioOptimizer:
    """
    High-level portfolio optimizer with data fetching capabilities.

    Parameters
    ----------
    tickers : List[str]
        List of stock tickers
    period : str
        Data period (e.g., '5y', '10y')
    risk_free_rate : float
        Annual risk-free rate

    Examples
    --------
    >>> optimizer = PortfolioOptimizer(['AAPL', 'GOOGL', 'MSFT', 'AMZN'])
    >>> result = optimizer.optimize('max_sharpe')
    >>> print(result)
    """

    tickers: List[str]
    period: str = "5y"
    risk_free_rate: float = 0.02

    _prices: Optional[pd.DataFrame] = None
    _returns: Optional[pd.DataFrame] = None

    @classmethod
    def from_prices(cls, prices: pd.DataFrame, risk_free_rate: float = 0.02) -> "PortfolioOptimizer":
        """Build an optimizer from a price table (columns = tickers), offline."""
        opt = cls(list(prices.columns), risk_free_rate=risk_free_rate)
        opt._prices = prices
        opt._returns = prices.pct_change().dropna()
        return opt

    def fetch_data(self) -> pd.DataFrame:
        """Fetch historical price data from Yahoo Finance."""
        if self._prices is None:
            # Optional dependency, imported lazily so the library works
            # offline. Pass prices via from_prices() to avoid the network.
            import yfinance as yf

            data = yf.download(self.tickers, period=self.period, progress=False)
            self._prices = data["Adj Close"] if "Adj Close" in data.columns else data["Close"]
            self._returns = self._prices.pct_change().dropna()
        return self._prices

    @property
    def returns(self) -> pd.DataFrame:
        """Get returns, fetching data if needed."""
        if self._returns is None:
            self.fetch_data()
        return self._returns

    @property
    def prices(self) -> pd.DataFrame:
        """Get prices, fetching data if needed."""
        if self._prices is None:
            self.fetch_data()
        return self._prices

    def optimize(self, objective: str = "max_sharpe", allow_short: bool = False, **kwargs) -> Dict:
        """
        Optimize portfolio based on objective.

        Parameters
        ----------
        objective : str
            'max_sharpe', 'min_variance', 'target_return', 'target_volatility'
        allow_short : bool
            Allow short selling
        **kwargs
            Additional arguments (e.g., target for target_return)

        Returns
        -------
        Dict
            Optimization results
        """
        from quant_core.portfolio.markowitz import MarkowitzOptimizer

        optimizer = MarkowitzOptimizer(self.returns, asset_names=self.tickers, risk_free_rate=self.risk_free_rate)

        if objective == "max_sharpe":
            result = optimizer.max_sharpe(allow_short)
        elif objective == "min_variance":
            result = optimizer.min_variance(allow_short)
        elif objective == "target_return":
            result = optimizer.target_return(kwargs.get("target", 0.1), allow_short)
        elif objective == "target_volatility":
            result = optimizer.target_volatility(kwargs.get("target", 0.15), allow_short)
        else:
            raise ValueError(f"Unknown objective: {objective}")

        return {
            "weights": result.to_dict(),
            "expected_return": result.expected_return,
            "volatility": result.volatility,
            "sharpe_ratio": result.sharpe_ratio,
        }

    def efficient_frontier(self, n_points: int = 50) -> pd.DataFrame:
        """
        Calculate the efficient frontier.

        Returns
        -------
        pd.DataFrame
            DataFrame with returns, volatilities, and weights
        """
        from quant_core.portfolio.markowitz import MarkowitzOptimizer

        optimizer = MarkowitzOptimizer(self.returns, asset_names=self.tickers, risk_free_rate=self.risk_free_rate)

        frontier = optimizer.efficient_frontier(n_points)

        data = []
        for port in frontier:
            row = {
                "return": port.expected_return,
                "volatility": port.volatility,
                "sharpe": port.sharpe_ratio,
            }
            row.update(port.to_dict())
            data.append(row)

        return pd.DataFrame(data)

    def correlation_matrix(self) -> pd.DataFrame:
        """Calculate correlation matrix of returns."""
        return self.returns.corr()

    def summary_statistics(self) -> pd.DataFrame:
        """Calculate summary statistics for each asset."""
        stats = pd.DataFrame(
            {
                "Annual Return": self.returns.mean() * 252,
                "Annual Volatility": self.returns.std() * np.sqrt(252),
                "Sharpe Ratio": (self.returns.mean() * 252 - self.risk_free_rate) / (self.returns.std() * np.sqrt(252)),
                "Max Drawdown": self._calculate_max_drawdown(),
                "Skewness": self.returns.skew(),
                "Kurtosis": self.returns.kurtosis(),
            }
        )
        return stats

    def _calculate_max_drawdown(self) -> pd.Series:
        """Calculate maximum drawdown for each asset."""
        cumulative = (1 + self.returns).cumprod()
        rolling_max = cumulative.cummax()
        drawdown = (cumulative - rolling_max) / rolling_max
        return drawdown.min()
