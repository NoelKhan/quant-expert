"""
Markowitz Mean-Variance Optimization
====================================

Implementation of Harry Markowitz's Modern Portfolio Theory (1952).

The optimization problem:
    min  w'Σw                    (minimize variance)
    s.t. w'μ = μ_target          (target return constraint)
         w'1 = 1                  (fully invested)
         w ≥ 0                    (optional: no short selling)

The Efficient Frontier is the set of portfolios that offer:
- Maximum expected return for a given level of risk
- Minimum risk for a given level of expected return

Key Concepts:
- Covariance matrix estimation
- Portfolio diversification
- Risk-return tradeoff
- Sharpe ratio optimization
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize, LinearConstraint, Bounds
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict, Union
import yfinance as yf
from enum import Enum


class OptimizationObjective(Enum):
    """Portfolio optimization objectives."""
    MIN_VARIANCE = "min_variance"
    MAX_SHARPE = "max_sharpe"
    MAX_RETURN = "max_return"
    RISK_PARITY = "risk_parity"
    TARGET_RETURN = "target_return"
    TARGET_VOLATILITY = "target_volatility"


@dataclass
class PortfolioResult:
    """Container for portfolio optimization results."""
    weights: np.ndarray
    expected_return: float
    volatility: float
    sharpe_ratio: float
    asset_names: List[str]
    
    def to_dict(self) -> Dict[str, float]:
        """Convert weights to dictionary."""
        return {name: w for name, w in zip(self.asset_names, self.weights)}
    
    def __repr__(self) -> str:
        return (f"Portfolio(return={self.expected_return:.2%}, "
                f"vol={self.volatility:.2%}, sharpe={self.sharpe_ratio:.2f})")


@dataclass
class MarkowitzOptimizer:
    """
    Mean-Variance Portfolio Optimizer.
    
    Parameters
    ----------
    returns : pd.DataFrame or np.ndarray
        Historical returns (T x N) where T is time periods, N is assets
    asset_names : List[str], optional
        Names of assets
    risk_free_rate : float
        Annual risk-free rate (default: 0.02)
    
    Examples
    --------
    >>> import yfinance as yf
    >>> tickers = ['AAPL', 'GOOGL', 'MSFT', 'AMZN']
    >>> data = yf.download(tickers, period='5y')['Adj Close']
    >>> returns = data.pct_change().dropna()
    >>> 
    >>> optimizer = MarkowitzOptimizer(returns)
    >>> result = optimizer.max_sharpe()
    >>> print(result)
    Portfolio(return=25.32%, vol=18.45%, sharpe=1.26)
    """
    
    returns: Union[pd.DataFrame, np.ndarray]
    asset_names: Optional[List[str]] = None
    risk_free_rate: float = 0.02
    
    # Computed attributes
    mean_returns: np.ndarray = field(init=False)
    cov_matrix: np.ndarray = field(init=False)
    n_assets: int = field(init=False)
    
    def __post_init__(self):
        """Calculate expected returns and covariance matrix."""
        if isinstance(self.returns, pd.DataFrame):
            self.asset_names = self.asset_names or list(self.returns.columns)
            returns_arr = self.returns.values
        else:
            returns_arr = self.returns
            self.asset_names = self.asset_names or [f"Asset_{i}" for i in range(returns_arr.shape[1])]
        
        self.n_assets = returns_arr.shape[1]
        
        # Annualized expected returns (assuming daily data)
        self.mean_returns = np.mean(returns_arr, axis=0) * 252
        
        # Annualized covariance matrix
        self.cov_matrix = np.cov(returns_arr.T) * 252
    
    def _portfolio_return(self, weights: np.ndarray) -> float:
        """Calculate portfolio expected return."""
        return np.dot(weights, self.mean_returns)
    
    def _portfolio_volatility(self, weights: np.ndarray) -> float:
        """Calculate portfolio volatility (standard deviation)."""
        return np.sqrt(np.dot(weights.T, np.dot(self.cov_matrix, weights)))
    
    def _portfolio_sharpe(self, weights: np.ndarray) -> float:
        """Calculate portfolio Sharpe ratio."""
        ret = self._portfolio_return(weights)
        vol = self._portfolio_volatility(weights)
        return (ret - self.risk_free_rate) / vol if vol > 0 else 0
    
    def _neg_sharpe(self, weights: np.ndarray) -> float:
        """Negative Sharpe ratio for minimization."""
        return -self._portfolio_sharpe(weights)
    
    def _create_result(self, weights: np.ndarray) -> PortfolioResult:
        """Create PortfolioResult from weights."""
        return PortfolioResult(
            weights=weights,
            expected_return=self._portfolio_return(weights),
            volatility=self._portfolio_volatility(weights),
            sharpe_ratio=self._portfolio_sharpe(weights),
            asset_names=self.asset_names
        )
    
    def min_variance(self, allow_short: bool = False) -> PortfolioResult:
        """
        Find the minimum variance portfolio.
        
        Parameters
        ----------
        allow_short : bool
            Allow short selling (negative weights)
        
        Returns
        -------
        PortfolioResult
            Optimal portfolio
        """
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}  # Weights sum to 1
        ]
        
        if allow_short:
            bounds = Bounds(-1, 1)
        else:
            bounds = Bounds(0, 1)
        
        # Initial guess: equal weights
        w0 = np.ones(self.n_assets) / self.n_assets
        
        result = minimize(
            self._portfolio_volatility,
            w0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        
        return self._create_result(result.x)
    
    def max_sharpe(self, allow_short: bool = False) -> PortfolioResult:
        """
        Find the maximum Sharpe ratio portfolio (tangency portfolio).
        
        Parameters
        ----------
        allow_short : bool
            Allow short selling
        
        Returns
        -------
        PortfolioResult
            Optimal portfolio
        """
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
        ]
        
        if allow_short:
            bounds = Bounds(-1, 1)
        else:
            bounds = Bounds(0, 1)
        
        w0 = np.ones(self.n_assets) / self.n_assets
        
        result = minimize(
            self._neg_sharpe,
            w0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        
        return self._create_result(result.x)
    
    def target_return(
        self, 
        target: float, 
        allow_short: bool = False
    ) -> PortfolioResult:
        """
        Find minimum variance portfolio for a target return.
        
        Parameters
        ----------
        target : float
            Target annual return (e.g., 0.15 for 15%)
        allow_short : bool
            Allow short selling
        
        Returns
        -------
        PortfolioResult
            Optimal portfolio
        """
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
            {'type': 'eq', 'fun': lambda w: self._portfolio_return(w) - target}
        ]
        
        if allow_short:
            bounds = Bounds(-1, 1)
        else:
            bounds = Bounds(0, 1)
        
        w0 = np.ones(self.n_assets) / self.n_assets
        
        result = minimize(
            self._portfolio_volatility,
            w0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        
        return self._create_result(result.x)
    
    def target_volatility(
        self, 
        target: float, 
        allow_short: bool = False
    ) -> PortfolioResult:
        """
        Find maximum return portfolio for a target volatility.
        
        Parameters
        ----------
        target : float
            Target annual volatility (e.g., 0.15 for 15%)
        allow_short : bool
            Allow short selling
        
        Returns
        -------
        PortfolioResult
            Optimal portfolio
        """
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
            {'type': 'eq', 'fun': lambda w: self._portfolio_volatility(w) - target}
        ]
        
        if allow_short:
            bounds = Bounds(-1, 1)
        else:
            bounds = Bounds(0, 1)
        
        w0 = np.ones(self.n_assets) / self.n_assets
        
        # Maximize return = minimize negative return
        result = minimize(
            lambda w: -self._portfolio_return(w),
            w0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        
        return self._create_result(result.x)
    
    def efficient_frontier(
        self, 
        n_points: int = 100, 
        allow_short: bool = False
    ) -> List[PortfolioResult]:
        """
        Calculate the efficient frontier.
        
        Parameters
        ----------
        n_points : int
            Number of points on the frontier
        allow_short : bool
            Allow short selling
        
        Returns
        -------
        List[PortfolioResult]
            List of optimal portfolios on the efficient frontier
        """
        # Find range of feasible returns
        min_var_port = self.min_variance(allow_short)
        max_ret_port = self._max_return_portfolio(allow_short)
        
        min_ret = min_var_port.expected_return
        max_ret = max_ret_port.expected_return
        
        # Generate target returns
        target_returns = np.linspace(min_ret, max_ret, n_points)
        
        frontier = []
        for target in target_returns:
            try:
                port = self.target_return(target, allow_short)
                frontier.append(port)
            except:
                continue
        
        return frontier
    
    def _max_return_portfolio(self, allow_short: bool = False) -> PortfolioResult:
        """Find the maximum return portfolio."""
        if allow_short:
            # With short selling, just go long the highest return asset
            idx = np.argmax(self.mean_returns)
            weights = np.zeros(self.n_assets)
            weights[idx] = 1.0
        else:
            idx = np.argmax(self.mean_returns)
            weights = np.zeros(self.n_assets)
            weights[idx] = 1.0
        
        return self._create_result(weights)
    
    def monte_carlo_simulation(
        self, 
        n_portfolios: int = 10000
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate random portfolios for visualization.
        
        Returns
        -------
        Tuple[np.ndarray, np.ndarray, np.ndarray]
            (returns, volatilities, sharpe_ratios)
        """
        returns = np.zeros(n_portfolios)
        volatilities = np.zeros(n_portfolios)
        sharpes = np.zeros(n_portfolios)
        weights_all = np.zeros((n_portfolios, self.n_assets))
        
        for i in range(n_portfolios):
            # Random weights
            w = np.random.random(self.n_assets)
            w = w / w.sum()
            
            returns[i] = self._portfolio_return(w)
            volatilities[i] = self._portfolio_volatility(w)
            sharpes[i] = self._portfolio_sharpe(w)
            weights_all[i] = w
        
        return returns, volatilities, sharpes


@dataclass 
class CovarianceEstimator:
    """
    Various covariance matrix estimation methods.
    
    Methods include:
    - Sample covariance
    - Ledoit-Wolf shrinkage
    - Exponentially weighted
    - Minimum covariance determinant
    """
    
    returns: np.ndarray
    
    def sample_covariance(self) -> np.ndarray:
        """Standard sample covariance matrix."""
        return np.cov(self.returns.T)
    
    def ledoit_wolf(self) -> np.ndarray:
        """
        Ledoit-Wolf shrinkage estimator.
        
        Shrinks sample covariance toward a structured target (identity).
        """
        n_samples, n_features = self.returns.shape
        
        # Sample covariance
        sample_cov = np.cov(self.returns.T, ddof=1)
        
        # Target: scaled identity matrix
        mu = np.trace(sample_cov) / n_features
        target = mu * np.eye(n_features)
        
        # Compute optimal shrinkage intensity
        X = self.returns - self.returns.mean(axis=0)
        X2 = X ** 2
        
        # Numerator
        delta = sample_cov - target
        delta_sum = np.sum(delta ** 2)
        
        # Denominator  
        sum_sq = np.sum(X2.T @ X2) / n_samples
        trace_sq = np.trace(sample_cov) ** 2
        
        # Shrinkage intensity
        shrinkage = min(1, max(0, (sum_sq - trace_sq / n_features) / 
                               ((n_samples + 1) * delta_sum)))
        
        return shrinkage * target + (1 - shrinkage) * sample_cov
    
    def exponentially_weighted(self, span: int = 60) -> np.ndarray:
        """
        Exponentially weighted covariance matrix.
        
        More recent observations have higher weight.
        
        Parameters
        ----------
        span : int
            Decay span for exponential weights
        """
        alpha = 2 / (span + 1)
        n_samples, n_features = self.returns.shape
        
        # Calculate exponential weights
        weights = np.array([(1 - alpha) ** i for i in range(n_samples - 1, -1, -1)])
        weights = weights / weights.sum()
        
        # Weighted mean
        weighted_mean = np.average(self.returns, axis=0, weights=weights)
        
        # Weighted covariance
        deviations = self.returns - weighted_mean
        cov = np.zeros((n_features, n_features))
        
        for i in range(n_samples):
            cov += weights[i] * np.outer(deviations[i], deviations[i])
        
        return cov
