"""
Cointegration Analysis and Pairs Trading

Implements statistical arbitrage strategies based on cointegration.
"""

import numpy as np
from scipy import stats
from typing import Optional, Tuple, List
import warnings


def cointegration_test(y: np.ndarray, x: np.ndarray, 
                       trend: str = 'c') -> Tuple[float, float, dict]:
    """
    Engle-Granger two-step cointegration test.
    
    Tests whether y and x are cointegrated:
    1. Regress y on x to get residuals
    2. Test residuals for stationarity (ADF test)
    
    Parameters
    ----------
    y : np.ndarray
        Dependent variable (first series)
    x : np.ndarray
        Independent variable (second series)
    trend : str
        'c' for constant only, 'ct' for constant and trend
    
    Returns
    -------
    adf_stat : float
        ADF test statistic
    p_value : float
        p-value (approximate)
    results : dict
        Contains 'hedge_ratio', 'residuals', 'critical_values'
    
    Notes
    -----
    Critical values for cointegration test are different from standard ADF.
    At 5% level, critical value is approximately -3.37 (2 variables, constant)
    """
    from .tests import adf_test
    
    y = np.asarray(y).flatten()
    x = np.asarray(x).flatten()
    
    if len(y) != len(x):
        raise ValueError("y and x must have same length")
    
    n = len(y)
    
    # Step 1: OLS regression
    if trend == 'c':
        X = np.column_stack([np.ones(n), x])
    else:  # 'ct'
        X = np.column_stack([np.ones(n), np.arange(n), x])
    
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    hedge_ratio = beta[-1]
    residuals = y - X @ beta
    
    # Step 2: ADF test on residuals
    adf_stat, p_value = adf_test(residuals, trend='n')  # No trend in residual test
    
    # Critical values for cointegration (Engle-Granger, 2 variables)
    # These are more stringent than standard ADF
    critical_values = {
        '1%': -3.96,
        '5%': -3.37,
        '10%': -3.07
    }
    
    results = {
        'hedge_ratio': hedge_ratio,
        'residuals': residuals,
        'critical_values': critical_values,
        'intercept': beta[0],
        'is_cointegrated': adf_stat < critical_values['5%']
    }
    
    return adf_stat, p_value, results


def johansen_test(data: np.ndarray, k: int = 1) -> dict:
    """
    Johansen cointegration test for multiple time series.
    
    Tests for the number of cointegrating relationships among
    multiple I(1) time series.
    
    Parameters
    ----------
    data : np.ndarray
        Matrix of time series (n_obs, n_vars)
    k : int
        Number of lags in VAR model
    
    Returns
    -------
    dict
        'trace_stats': Trace statistics
        'eigenvalues': Eigenvalues
        'eigenvectors': Cointegrating vectors
        'rank': Number of cointegrating relationships
    """
    data = np.asarray(data)
    n, p = data.shape
    
    # First difference
    diff_data = np.diff(data, axis=0)
    
    # Lagged levels
    levels_lag = data[:-1, :]
    
    # Build lagged differences
    T = n - k - 1
    Y = diff_data[k:, :]
    
    # Regressors: lagged differences
    X = np.zeros((T, k * p))
    for i in range(k):
        X[:, i*p:(i+1)*p] = diff_data[k-i-1:n-i-2, :]
    
    # Add constant
    X = np.column_stack([np.ones(T), X])
    
    # Residuals from regressing Y on X
    beta_y = np.linalg.lstsq(X, Y, rcond=None)[0]
    R0 = Y - X @ beta_y
    
    # Residuals from regressing lagged levels on X
    Z = levels_lag[k:, :]
    beta_z = np.linalg.lstsq(X, Z, rcond=None)[0]
    R1 = Z - X @ beta_z
    
    # Compute product moment matrices
    S00 = R0.T @ R0 / T
    S11 = R1.T @ R1 / T
    S01 = R0.T @ R1 / T
    S10 = S01.T
    
    # Solve generalized eigenvalue problem
    try:
        S11_inv = np.linalg.inv(S11)
        S00_inv = np.linalg.inv(S00)
        
        matrix = S11_inv @ S10 @ S00_inv @ S01
        eigenvalues, eigenvectors = np.linalg.eig(matrix)
        
        # Sort by eigenvalue (descending)
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = np.real(eigenvalues[idx])
        eigenvectors = np.real(eigenvectors[:, idx])
        
        # Trace statistics
        trace_stats = np.zeros(p)
        for r in range(p):
            trace_stats[r] = -T * np.sum(np.log(1 - eigenvalues[r:]))
        
        # Critical values (approximate, for 2 variables)
        cv_trace_5pct = [15.41, 3.76] if p == 2 else [None] * p
        
        # Determine rank
        rank = 0
        for r in range(p):
            if trace_stats[r] > (cv_trace_5pct[r] if cv_trace_5pct[r] else 15):
                rank = p - r
                break
        
    except np.linalg.LinAlgError:
        eigenvalues = np.zeros(p)
        eigenvectors = np.eye(p)
        trace_stats = np.zeros(p)
        rank = 0
    
    return {
        'trace_stats': trace_stats,
        'eigenvalues': eigenvalues,
        'eigenvectors': eigenvectors,
        'rank': rank,
        'critical_values_5pct': cv_trace_5pct
    }


class PairsTrader:
    """
    Statistical Arbitrage Pairs Trading Strategy
    
    Uses cointegration for pairs selection and z-score for entry/exit.
    
    Parameters
    ----------
    y : np.ndarray
        First asset prices
    x : np.ndarray
        Second asset prices
    
    Attributes
    ----------
    hedge_ratio : float
        Optimal hedge ratio from cointegration regression
    spread : np.ndarray
        Spread series (y - hedge_ratio * x)
    is_cointegrated : bool
        Whether the pair passes cointegration test
    
    Examples
    --------
    >>> trader = PairsTrader(stock_a_prices, stock_b_prices)
    >>> if trader.is_cointegrated:
    ...     signals = trader.generate_signals(z_entry=2.0, z_exit=0.5)
    ...     pnl = trader.backtest(signals)
    """
    
    def __init__(self, y: np.ndarray, x: np.ndarray, 
                 lookback: Optional[int] = None):
        """
        Initialize pairs trader.
        
        Parameters
        ----------
        y : np.ndarray
            First asset prices
        x : np.ndarray
            Second asset prices
        lookback : int, optional
            Rolling window for dynamic hedge ratio
        """
        self.y = np.asarray(y).flatten()
        self.x = np.asarray(x).flatten()
        self.lookback = lookback
        
        if len(self.y) != len(self.x):
            raise ValueError("Price series must have same length")
        
        # Run cointegration test
        self._adf_stat, self._p_value, self._results = cointegration_test(
            self.y, self.x
        )
        
        self.hedge_ratio = self._results['hedge_ratio']
        self._residuals = self._results['residuals']
        self.is_cointegrated = self._results['is_cointegrated']
        
    def get_spread(self, normalize: bool = True) -> np.ndarray:
        """
        Get the spread series.
        
        Parameters
        ----------
        normalize : bool
            If True, return z-scores of spread
            
        Returns
        -------
        np.ndarray
            Spread or z-score series
        """
        spread = self.y - self.hedge_ratio * self.x
        
        if normalize:
            mean = np.mean(spread)
            std = np.std(spread)
            return (spread - mean) / std if std > 0 else spread - mean
        
        return spread
    
    def generate_signals(self, z_entry: float = 2.0, z_exit: float = 0.5,
                        z_stop: Optional[float] = None) -> np.ndarray:
        """
        Generate trading signals based on z-score thresholds.
        
        Parameters
        ----------
        z_entry : float
            Z-score threshold to enter position
        z_exit : float
            Z-score threshold to exit position
        z_stop : float, optional
            Stop-loss z-score threshold
            
        Returns
        -------
        np.ndarray
            Signal array: 1 (long spread), -1 (short spread), 0 (neutral)
        """
        z_score = self.get_spread(normalize=True)
        n = len(z_score)
        
        signals = np.zeros(n)
        position = 0
        
        for i in range(n):
            z = z_score[i]
            
            # Check stop-loss
            if z_stop is not None:
                if position == 1 and z < -z_stop:
                    position = 0
                elif position == -1 and z > z_stop:
                    position = 0
            
            # Entry signals
            if position == 0:
                if z < -z_entry:  # Spread below mean
                    position = 1  # Long spread (long y, short x)
                elif z > z_entry:  # Spread above mean
                    position = -1  # Short spread (short y, long x)
            
            # Exit signals
            elif position == 1:
                if z >= -z_exit:  # Spread reverted
                    position = 0
            
            elif position == -1:
                if z <= z_exit:  # Spread reverted
                    position = 0
            
            signals[i] = position
        
        return signals
    
    def backtest(self, signals: np.ndarray, 
                transaction_cost: float = 0.001) -> dict:
        """
        Backtest the pairs trading strategy.
        
        Parameters
        ----------
        signals : np.ndarray
            Trading signals from generate_signals
        transaction_cost : float
            One-way transaction cost as fraction
            
        Returns
        -------
        dict
            'returns': Daily returns
            'cumulative_returns': Cumulative returns
            'sharpe': Annualized Sharpe ratio
            'max_drawdown': Maximum drawdown
            'num_trades': Number of round-trip trades
        """
        # Spread returns
        spread_returns = np.diff(self.get_spread(normalize=False))
        spread_returns = spread_returns / np.abs(self.get_spread(normalize=False)[:-1])
        
        # Strategy returns
        strategy_returns = signals[:-1] * spread_returns
        
        # Transaction costs
        signal_changes = np.diff(signals)
        trades = np.abs(signal_changes)
        costs = trades * transaction_cost * 2  # Entry and exit
        
        net_returns = strategy_returns - costs[:-1]
        
        # Performance metrics
        cumulative = np.cumprod(1 + net_returns)
        
        # Sharpe ratio (annualized)
        sharpe = np.mean(net_returns) / np.std(net_returns) * np.sqrt(252) if np.std(net_returns) > 0 else 0
        
        # Maximum drawdown
        peak = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - peak) / peak
        max_drawdown = np.min(drawdown)
        
        # Number of trades
        num_trades = np.sum(np.abs(signal_changes) > 0) // 2
        
        return {
            'returns': net_returns,
            'cumulative_returns': cumulative,
            'sharpe': sharpe,
            'max_drawdown': max_drawdown,
            'num_trades': num_trades,
            'total_return': cumulative[-1] - 1
        }
    
    def half_life(self) -> float:
        """
        Estimate mean-reversion half-life of the spread.
        
        Uses AR(1) coefficient to estimate:
        half_life = -log(2) / log(φ)
        
        Returns
        -------
        float
            Half-life in periods
        """
        spread = self.get_spread(normalize=False)
        
        # AR(1) regression: spread_t = α + φ * spread_{t-1} + ε
        y = spread[1:]
        x = spread[:-1]
        
        X = np.column_stack([np.ones(len(x)), x])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        phi = beta[1]
        
        if 0 < phi < 1:
            return -np.log(2) / np.log(phi)
        else:
            return np.inf
    
    def summary(self) -> str:
        """Print pair analysis summary."""
        lines = [
            "Pairs Trading Analysis",
            "=" * 50,
            f"Cointegrated: {'Yes' if self.is_cointegrated else 'No'}",
            f"ADF Statistic: {self._adf_stat:.4f}",
            f"Critical Value (5%): {self._results['critical_values']['5%']:.4f}",
            f"Hedge Ratio: {self.hedge_ratio:.4f}",
            f"Half-Life: {self.half_life():.1f} periods",
            "-" * 50,
            "Interpretation:",
        ]
        
        if self.is_cointegrated:
            lines.extend([
                f"  Long 1 unit of Y, Short {abs(self.hedge_ratio):.4f} units of X",
                f"  Spread = Y - {self.hedge_ratio:.4f} * X",
                f"  Expected mean reversion in ~{self.half_life():.0f} periods"
            ])
        else:
            lines.append("  Pair is NOT cointegrated - trading not recommended")
        
        return "\n".join(lines)


def find_cointegrated_pairs(prices: np.ndarray, 
                            symbols: List[str],
                            significance: float = 0.05) -> List[dict]:
    """
    Find all cointegrated pairs from a universe of assets.
    
    Parameters
    ----------
    prices : np.ndarray
        Price matrix (n_obs, n_assets)
    symbols : List[str]
        Asset symbols
    significance : float
        Significance level for cointegration test
        
    Returns
    -------
    List[dict]
        List of cointegrated pairs with statistics
    """
    n_assets = prices.shape[1]
    pairs = []
    
    for i in range(n_assets):
        for j in range(i + 1, n_assets):
            try:
                adf_stat, p_value, results = cointegration_test(
                    prices[:, i], prices[:, j]
                )
                
                if results['is_cointegrated']:
                    trader = PairsTrader(prices[:, i], prices[:, j])
                    pairs.append({
                        'symbol_y': symbols[i],
                        'symbol_x': symbols[j],
                        'adf_stat': adf_stat,
                        'hedge_ratio': results['hedge_ratio'],
                        'half_life': trader.half_life()
                    })
            except Exception as e:
                continue
    
    # Sort by ADF statistic (most negative = most cointegrated)
    pairs.sort(key=lambda x: x['adf_stat'])
    
    return pairs
