"""
Performance Analytics
=====================

Comprehensive performance metrics for trading strategies.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional


@dataclass
class PerformanceAnalyzer:
    """
    Calculate performance metrics from a return series.
    
    Parameters
    ----------
    returns : pd.Series
        Daily returns series
    risk_free_rate : float
        Annual risk-free rate (default: 0.02)
    periods_per_year : int
        Trading days per year (default: 252)
    
    Examples
    --------
    >>> returns = portfolio_values.pct_change().dropna()
    >>> analyzer = PerformanceAnalyzer(returns)
    >>> print(f"Sharpe: {analyzer.sharpe_ratio:.2f}")
    >>> print(f"Max DD: {analyzer.max_drawdown:.2%}")
    """
    
    returns: pd.Series
    risk_free_rate: float = 0.02
    periods_per_year: int = 252
    
    # ==================== Return Metrics ====================
    
    @property
    def total_return(self) -> float:
        """Total cumulative return."""
        return (1 + self.returns).prod() - 1
    
    @property
    def annual_return(self) -> float:
        """Annualized return (CAGR)."""
        n_periods = len(self.returns)
        if n_periods < self.periods_per_year:
            # Less than a year - annualize
            return (1 + self.total_return) ** (self.periods_per_year / n_periods) - 1
        else:
            years = n_periods / self.periods_per_year
            return (1 + self.total_return) ** (1 / years) - 1
    
    @property 
    def daily_return(self) -> float:
        """Average daily return."""
        return self.returns.mean()
    
    # ==================== Risk Metrics ====================
    
    @property
    def annual_volatility(self) -> float:
        """Annualized volatility."""
        return self.returns.std() * np.sqrt(self.periods_per_year)
    
    @property
    def daily_volatility(self) -> float:
        """Daily volatility."""
        return self.returns.std()
    
    @property
    def downside_volatility(self) -> float:
        """Downside volatility (semi-deviation)."""
        negative_returns = self.returns[self.returns < 0]
        return negative_returns.std() * np.sqrt(self.periods_per_year)
    
    @property
    def skewness(self) -> float:
        """Return distribution skewness."""
        return self.returns.skew()
    
    @property
    def kurtosis(self) -> float:
        """Return distribution kurtosis (excess)."""
        return self.returns.kurtosis()
    
    # ==================== Drawdown Metrics ====================
    
    @property
    def cumulative_returns(self) -> pd.Series:
        """Cumulative return series."""
        return (1 + self.returns).cumprod()
    
    @property
    def drawdown_series(self) -> pd.Series:
        """Drawdown series."""
        cumulative = self.cumulative_returns
        running_max = cumulative.cummax()
        return (cumulative - running_max) / running_max
    
    @property
    def max_drawdown(self) -> float:
        """Maximum drawdown."""
        return self.drawdown_series.min()
    
    @property
    def max_drawdown_duration(self) -> int:
        """Maximum drawdown duration in days."""
        cumulative = self.cumulative_returns
        running_max = cumulative.cummax()
        
        # Find drawdown periods
        underwater = cumulative < running_max
        
        # Calculate duration of each drawdown
        groups = (~underwater).cumsum()
        durations = underwater.groupby(groups).sum()
        
        return int(durations.max()) if len(durations) > 0 else 0
    
    @property
    def avg_drawdown(self) -> float:
        """Average drawdown."""
        dd = self.drawdown_series
        return dd[dd < 0].mean()
    
    # ==================== Risk-Adjusted Returns ====================
    
    @property
    def sharpe_ratio(self) -> float:
        """
        Sharpe Ratio.
        
        (Rp - Rf) / σp
        """
        excess_return = self.annual_return - self.risk_free_rate
        if self.annual_volatility == 0:
            return 0.0
        return excess_return / self.annual_volatility
    
    @property
    def sortino_ratio(self) -> float:
        """
        Sortino Ratio.
        
        Uses downside volatility instead of total volatility.
        """
        excess_return = self.annual_return - self.risk_free_rate
        if self.downside_volatility == 0:
            return 0.0
        return excess_return / self.downside_volatility
    
    @property
    def calmar_ratio(self) -> float:
        """
        Calmar Ratio.
        
        Annual return / |Max Drawdown|
        """
        if self.max_drawdown == 0:
            return 0.0
        return self.annual_return / abs(self.max_drawdown)
    
    @property
    def omega_ratio(self, threshold: float = 0.0) -> float:
        """
        Omega Ratio.
        
        Sum of returns above threshold / Sum of returns below threshold
        """
        returns_above = self.returns[self.returns > threshold].sum()
        returns_below = abs(self.returns[self.returns < threshold].sum())
        
        if returns_below == 0:
            return float('inf')
        return returns_above / returns_below
    
    @property
    def information_ratio(self, benchmark_returns: Optional[pd.Series] = None) -> float:
        """
        Information Ratio.
        
        Active return / Tracking error
        """
        if benchmark_returns is None:
            return 0.0
        
        active_return = self.returns - benchmark_returns
        tracking_error = active_return.std() * np.sqrt(self.periods_per_year)
        
        if tracking_error == 0:
            return 0.0
        return active_return.mean() * self.periods_per_year / tracking_error
    
    # ==================== Value at Risk ====================
    
    def var(self, confidence: float = 0.95, method: str = 'historical') -> float:
        """
        Value at Risk.
        
        Parameters
        ----------
        confidence : float
            Confidence level (e.g., 0.95 for 95% VaR)
        method : str
            'historical', 'parametric', or 'cornish_fisher'
        """
        if method == 'historical':
            return -np.percentile(self.returns, (1 - confidence) * 100)
        
        elif method == 'parametric':
            from scipy.stats import norm
            z = norm.ppf(1 - confidence)
            return -(self.returns.mean() + z * self.returns.std())
        
        elif method == 'cornish_fisher':
            from scipy.stats import norm
            z = norm.ppf(1 - confidence)
            s = self.skewness
            k = self.kurtosis
            
            # Cornish-Fisher expansion
            z_cf = z + (z**2 - 1) * s / 6 + \
                   (z**3 - 3*z) * k / 24 - \
                   (2*z**3 - 5*z) * s**2 / 36
            
            return -(self.returns.mean() + z_cf * self.returns.std())
    
    def cvar(self, confidence: float = 0.95) -> float:
        """
        Conditional Value at Risk (Expected Shortfall).
        
        Average loss beyond VaR.
        """
        var_value = self.var(confidence, 'historical')
        tail_losses = self.returns[self.returns < -var_value]
        
        if len(tail_losses) == 0:
            return var_value
        return -tail_losses.mean()
    
    # ==================== Win/Loss Statistics ====================
    
    @property
    def win_rate(self) -> float:
        """Percentage of positive return days."""
        return (self.returns > 0).mean()
    
    @property
    def profit_factor(self) -> float:
        """Sum of wins / Sum of losses."""
        gains = self.returns[self.returns > 0].sum()
        losses = abs(self.returns[self.returns < 0].sum())
        
        if losses == 0:
            return float('inf')
        return gains / losses
    
    @property
    def avg_win(self) -> float:
        """Average winning return."""
        wins = self.returns[self.returns > 0]
        return wins.mean() if len(wins) > 0 else 0.0
    
    @property
    def avg_loss(self) -> float:
        """Average losing return."""
        losses = self.returns[self.returns < 0]
        return losses.mean() if len(losses) > 0 else 0.0
    
    @property
    def win_loss_ratio(self) -> float:
        """Average win / Average loss (absolute)."""
        if self.avg_loss == 0:
            return float('inf')
        return abs(self.avg_win / self.avg_loss)
    
    @property
    def expectancy(self) -> float:
        """Expected return per trade."""
        return self.win_rate * self.avg_win + (1 - self.win_rate) * self.avg_loss
    
    # ==================== Summary ====================
    
    def summary(self) -> pd.Series:
        """Generate summary statistics."""
        return pd.Series({
            'Total Return': self.total_return,
            'Annual Return': self.annual_return,
            'Annual Volatility': self.annual_volatility,
            'Sharpe Ratio': self.sharpe_ratio,
            'Sortino Ratio': self.sortino_ratio,
            'Calmar Ratio': self.calmar_ratio,
            'Max Drawdown': self.max_drawdown,
            'Win Rate': self.win_rate,
            'Profit Factor': self.profit_factor,
            'VaR (95%)': self.var(0.95),
            'CVaR (95%)': self.cvar(0.95),
            'Skewness': self.skewness,
            'Kurtosis': self.kurtosis,
        })
    
    def __repr__(self) -> str:
        return f"PerformanceAnalyzer(sharpe={self.sharpe_ratio:.2f}, " \
               f"return={self.annual_return:.2%}, maxdd={self.max_drawdown:.2%})"
