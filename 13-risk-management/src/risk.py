"""
Comprehensive Risk Management Framework

Market, credit, and operational risk tools.
"""

import numpy as np
from scipy import stats
from scipy.optimize import minimize
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class RiskMetrics:
    """Container for risk metrics."""
    var_95: float
    var_99: float
    es_95: float
    es_99: float
    max_drawdown: float
    volatility: float


# ============================================================
# MARKET RISK
# ============================================================

def historical_var(
    returns: np.ndarray,
    confidence: float = 0.95,
    horizon: int = 1
) -> float:
    """
    Historical simulation VaR.
    
    Parameters
    ----------
    returns : array
        Return series
    confidence : float
        Confidence level
    horizon : int
        Holding period (days)
        
    Returns
    -------
    float
        VaR estimate
    """
    if horizon > 1:
        # Scale by square root of time
        returns = returns * np.sqrt(horizon)
    
    percentile = (1 - confidence) * 100
    return -np.percentile(returns, percentile)


def parametric_var(
    mean: float,
    std: float,
    confidence: float = 0.95,
    horizon: int = 1
) -> float:
    """
    Parametric (normal) VaR.
    
    Parameters
    ----------
    mean : float
        Mean return
    std : float
        Standard deviation
    confidence : float
        Confidence level
    horizon : int
        Holding period
        
    Returns
    -------
    float
        VaR estimate
    """
    z = stats.norm.ppf(1 - confidence)
    
    # Scale to horizon
    mean_h = mean * horizon
    std_h = std * np.sqrt(horizon)
    
    return -(mean_h + z * std_h)


def monte_carlo_var(
    mean: float,
    std: float,
    confidence: float = 0.95,
    horizon: int = 1,
    n_sims: int = 10000,
    distribution: str = 'normal'
) -> float:
    """
    Monte Carlo VaR.
    
    Parameters
    ----------
    mean : float
        Mean return
    std : float
        Standard deviation
    confidence : float
        Confidence level
    horizon : int
        Holding period
    n_sims : int
        Number of simulations
    distribution : str
        'normal' or 't'
        
    Returns
    -------
    float
        VaR estimate
    """
    if distribution == 'normal':
        sims = np.random.normal(mean * horizon, std * np.sqrt(horizon), n_sims)
    elif distribution == 't':
        # Student-t with 5 degrees of freedom (fat tails)
        sims = mean * horizon + std * np.sqrt(horizon) * stats.t.rvs(5, size=n_sims)
    else:
        raise ValueError(f"Unknown distribution: {distribution}")
    
    return -np.percentile(sims, (1 - confidence) * 100)


def expected_shortfall(
    returns: np.ndarray,
    confidence: float = 0.95
) -> float:
    """
    Expected Shortfall (Conditional VaR).
    
    Average loss beyond VaR.
    
    Parameters
    ----------
    returns : array
        Return series
    confidence : float
        Confidence level
        
    Returns
    -------
    float
        ES estimate
    """
    var = historical_var(returns, confidence)
    losses = -returns
    
    # Average of losses exceeding VaR
    return losses[losses >= var].mean()


def stress_test(
    portfolio_weights: np.ndarray,
    asset_prices: np.ndarray,
    scenarios: Dict[str, np.ndarray]
) -> Dict[str, float]:
    """
    Portfolio stress testing.
    
    Parameters
    ----------
    portfolio_weights : array
        Portfolio weights
    asset_prices : array
        Current asset prices
    scenarios : dict
        Stress scenarios (asset return shocks)
        
    Returns
    -------
    dict
        P&L under each scenario
    """
    portfolio_value = np.sum(portfolio_weights * asset_prices)
    results = {}
    
    for scenario_name, shocks in scenarios.items():
        stressed_prices = asset_prices * (1 + shocks)
        stressed_value = np.sum(portfolio_weights * stressed_prices)
        pnl = stressed_value - portfolio_value
        results[scenario_name] = {
            'pnl': pnl,
            'pnl_pct': pnl / portfolio_value * 100,
            'stressed_value': stressed_value
        }
    
    return results


def marginal_var(
    weights: np.ndarray,
    cov_matrix: np.ndarray,
    confidence: float = 0.95,
    portfolio_value: float = 1.0
) -> np.ndarray:
    """
    Marginal VaR for each position.
    
    Parameters
    ----------
    weights : array
        Portfolio weights
    cov_matrix : array
        Covariance matrix
    confidence : float
        Confidence level
    portfolio_value : float
        Total portfolio value
        
    Returns
    -------
    array
        Marginal VaR for each asset
    """
    z = stats.norm.ppf(confidence)
    
    # Portfolio volatility
    port_var = weights @ cov_matrix @ weights
    port_std = np.sqrt(port_var)
    
    # Marginal contribution
    marginal = z * (cov_matrix @ weights) / port_std
    
    return marginal * portfolio_value


def component_var(
    weights: np.ndarray,
    cov_matrix: np.ndarray,
    confidence: float = 0.95,
    portfolio_value: float = 1.0
) -> np.ndarray:
    """
    Component VaR (contribution of each position to total VaR).
    
    Component VaR sums to total VaR.
    """
    mvar = marginal_var(weights, cov_matrix, confidence, portfolio_value)
    return weights * mvar


def incremental_var(
    current_weights: np.ndarray,
    new_weights: np.ndarray,
    cov_matrix: np.ndarray,
    confidence: float = 0.95,
    portfolio_value: float = 1.0
) -> float:
    """
    Incremental VaR from changing positions.
    """
    z = stats.norm.ppf(confidence)
    
    current_var = z * np.sqrt(current_weights @ cov_matrix @ current_weights)
    new_var = z * np.sqrt(new_weights @ cov_matrix @ new_weights)
    
    return (new_var - current_var) * portfolio_value


# ============================================================
# CREDIT RISK
# ============================================================

def merton_pd(
    asset_value: float,
    debt: float,
    asset_vol: float,
    rf_rate: float,
    time_to_maturity: float
) -> float:
    """
    Merton model probability of default.
    
    Based on asset value falling below debt at maturity.
    
    Parameters
    ----------
    asset_value : float
        Current asset value
    debt : float
        Face value of debt
    asset_vol : float
        Asset volatility
    rf_rate : float
        Risk-free rate
    time_to_maturity : float
        Time to debt maturity
        
    Returns
    -------
    float
        Probability of default
    """
    d1 = (np.log(asset_value / debt) + 
          (rf_rate + 0.5 * asset_vol**2) * time_to_maturity) / \
         (asset_vol * np.sqrt(time_to_maturity))
    
    d2 = d1 - asset_vol * np.sqrt(time_to_maturity)
    
    # Physical probability of default
    pd = stats.norm.cdf(-d2)
    
    return pd


def distance_to_default(
    asset_value: float,
    debt: float,
    asset_vol: float
) -> float:
    """
    Distance to default (number of standard deviations).
    """
    return (asset_value - debt) / (asset_value * asset_vol)


def credit_var(
    exposures: np.ndarray,
    pds: np.ndarray,
    lgds: np.ndarray,
    correlation: float,
    confidence: float = 0.99,
    n_sims: int = 100000
) -> float:
    """
    Credit VaR using Monte Carlo simulation.
    
    Parameters
    ----------
    exposures : array
        Exposure at default for each obligor
    pds : array
        Probability of default
    lgds : array
        Loss given default
    correlation : float
        Asset correlation (single factor model)
    confidence : float
        Confidence level
    n_sims : int
        Number of simulations
        
    Returns
    -------
    float
        Credit VaR
    """
    n_obligors = len(exposures)
    
    # Generate correlated factors
    losses = np.zeros(n_sims)
    
    for sim in range(n_sims):
        # Systematic factor
        z = np.random.normal()
        
        # Idiosyncratic factors
        epsilon = np.random.normal(size=n_obligors)
        
        # Correlated asset values
        asset_values = np.sqrt(correlation) * z + np.sqrt(1 - correlation) * epsilon
        
        # Default thresholds
        default_thresholds = stats.norm.ppf(pds)
        
        # Defaults
        defaults = asset_values < default_thresholds
        
        # Losses
        losses[sim] = np.sum(exposures * lgds * defaults)
    
    # Expected loss
    el = np.mean(losses)
    
    # VaR
    var = np.percentile(losses, confidence * 100)
    
    # Unexpected loss (Credit VaR)
    return var - el


# ============================================================
# LIQUIDITY RISK
# ============================================================

def liquidity_adjusted_var(
    var: float,
    bid_ask_spread: float,
    position_size: float,
    daily_volume: float,
    volatility: float
) -> float:
    """
    Liquidity-adjusted VaR.
    
    Incorporates liquidation costs.
    
    Parameters
    ----------
    var : float
        Standard VaR
    bid_ask_spread : float
        Bid-ask spread as fraction
    position_size : float
        Position size to liquidate
    daily_volume : float
        Average daily volume
    volatility : float
        Daily volatility
        
    Returns
    -------
    float
        Liquidity-adjusted VaR
    """
    # Spread cost
    spread_cost = bid_ask_spread / 2 * position_size
    
    # Market impact (Almgren-Chriss inspired)
    participation = position_size / daily_volume
    impact_cost = volatility * np.sqrt(participation) * position_size
    
    # Total liquidity cost
    liquidity_cost = spread_cost + impact_cost
    
    return var + liquidity_cost


def calculate_all_risk_metrics(returns: np.ndarray) -> RiskMetrics:
    """
    Calculate comprehensive risk metrics.
    
    Parameters
    ----------
    returns : array
        Return series
        
    Returns
    -------
    RiskMetrics
        All risk metrics
    """
    # VaR
    var_95 = historical_var(returns, 0.95)
    var_99 = historical_var(returns, 0.99)
    
    # Expected Shortfall
    es_95 = expected_shortfall(returns, 0.95)
    es_99 = expected_shortfall(returns, 0.99)
    
    # Maximum drawdown
    cumulative = np.cumprod(1 + returns)
    running_max = np.maximum.accumulate(cumulative)
    drawdowns = (running_max - cumulative) / running_max
    max_dd = np.max(drawdowns)
    
    # Volatility (annualized)
    vol = np.std(returns) * np.sqrt(252)
    
    return RiskMetrics(
        var_95=var_95,
        var_99=var_99,
        es_95=es_95,
        es_99=es_99,
        max_drawdown=max_dd,
        volatility=vol
    )


if __name__ == "__main__":
    # Example usage
    np.random.seed(42)
    
    # Simulate returns
    returns = np.random.normal(0.0005, 0.02, 252)
    
    print("Risk Management Example")
    print("=" * 50)
    
    metrics = calculate_all_risk_metrics(returns)
    print(f"\n95% VaR: {metrics.var_95*100:.2f}%")
    print(f"99% VaR: {metrics.var_99*100:.2f}%")
    print(f"95% ES:  {metrics.es_95*100:.2f}%")
    print(f"99% ES:  {metrics.es_99*100:.2f}%")
    print(f"Max Drawdown: {metrics.max_drawdown*100:.2f}%")
    print(f"Annualized Vol: {metrics.volatility*100:.2f}%")
    
    # Stress test example
    weights = np.array([0.4, 0.3, 0.3])
    prices = np.array([100, 50, 200])
    
    scenarios = {
        '2008 Crisis': np.array([-0.30, -0.40, -0.25]),
        'Rate Shock': np.array([-0.10, -0.05, -0.15]),
        'Market Rally': np.array([0.20, 0.15, 0.25])
    }
    
    stress_results = stress_test(weights, prices, scenarios)
    
    print("\nStress Test Results:")
    for scenario, result in stress_results.items():
        print(f"  {scenario}: {result['pnl_pct']:.2f}%")
