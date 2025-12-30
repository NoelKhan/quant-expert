"""
Factor Models and Factor Construction

Multi-factor asset pricing models and factor-based analysis.
"""

import numpy as np
from scipy import stats
from scipy.linalg import eigh
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class FactorModelResult:
    """Results from factor model estimation."""
    alpha: float
    betas: Dict[str, float]
    r_squared: float
    adj_r_squared: float
    alpha_tstat: float
    alpha_pvalue: float
    residuals: np.ndarray
    factor_names: List[str]


def capm(
    asset_returns: np.ndarray,
    market_returns: np.ndarray,
    rf_rate: float = 0.0
) -> FactorModelResult:
    """
    Capital Asset Pricing Model.
    
    R_i - R_f = α + β(R_m - R_f) + ε
    
    Parameters
    ----------
    asset_returns : array
        Asset return series
    market_returns : array
        Market return series
    rf_rate : float
        Risk-free rate (period rate)
        
    Returns
    -------
    FactorModelResult
        Model results
    """
    # Excess returns
    y = asset_returns - rf_rate
    X = market_returns - rf_rate
    
    # Add constant for alpha
    X_with_const = np.column_stack([np.ones_like(X), X])
    
    # OLS estimation
    beta, residuals, rank, s = np.linalg.lstsq(X_with_const, y, rcond=None)
    
    alpha = beta[0]
    market_beta = beta[1]
    
    # Fitted values and residuals
    fitted = X_with_const @ beta
    resid = y - fitted
    
    # R-squared
    ss_res = np.sum(resid**2)
    ss_tot = np.sum((y - np.mean(y))**2)
    r_squared = 1 - ss_res / ss_tot
    
    n = len(y)
    k = 1  # number of factors
    adj_r_squared = 1 - (1 - r_squared) * (n - 1) / (n - k - 1)
    
    # Standard errors (heteroskedasticity-robust)
    sigma_sq = ss_res / (n - k - 1)
    var_beta = sigma_sq * np.linalg.inv(X_with_const.T @ X_with_const)
    se_alpha = np.sqrt(var_beta[0, 0])
    
    alpha_tstat = alpha / se_alpha
    alpha_pvalue = 2 * (1 - stats.t.cdf(abs(alpha_tstat), n - k - 1))
    
    return FactorModelResult(
        alpha=alpha,
        betas={'Market': market_beta},
        r_squared=r_squared,
        adj_r_squared=adj_r_squared,
        alpha_tstat=alpha_tstat,
        alpha_pvalue=alpha_pvalue,
        residuals=resid,
        factor_names=['Market']
    )


def fama_french_3factor(
    asset_returns: np.ndarray,
    market_returns: np.ndarray,
    smb_returns: np.ndarray,
    hml_returns: np.ndarray,
    rf_rate: float = 0.0
) -> FactorModelResult:
    """
    Fama-French 3-Factor Model.
    
    R_i - R_f = α + β_mkt(R_m - R_f) + β_smb*SMB + β_hml*HML + ε
    
    Parameters
    ----------
    asset_returns : array
        Asset return series
    market_returns : array
        Market excess returns
    smb_returns : array
        Small Minus Big (size factor)
    hml_returns : array
        High Minus Low (value factor)
    rf_rate : float
        Risk-free rate
        
    Returns
    -------
    FactorModelResult
        Model results
    """
    y = asset_returns - rf_rate
    
    X = np.column_stack([
        np.ones_like(market_returns),
        market_returns - rf_rate,
        smb_returns,
        hml_returns
    ])
    
    # OLS
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    
    fitted = X @ beta
    resid = y - fitted
    
    # Statistics
    ss_res = np.sum(resid**2)
    ss_tot = np.sum((y - np.mean(y))**2)
    r_squared = 1 - ss_res / ss_tot
    
    n, k = len(y), 3
    adj_r_squared = 1 - (1 - r_squared) * (n - 1) / (n - k - 1)
    
    sigma_sq = ss_res / (n - k - 1)
    var_beta = sigma_sq * np.linalg.inv(X.T @ X)
    se_alpha = np.sqrt(var_beta[0, 0])
    
    alpha_tstat = beta[0] / se_alpha
    alpha_pvalue = 2 * (1 - stats.t.cdf(abs(alpha_tstat), n - k - 1))
    
    return FactorModelResult(
        alpha=beta[0],
        betas={
            'Market': beta[1],
            'SMB': beta[2],
            'HML': beta[3]
        },
        r_squared=r_squared,
        adj_r_squared=adj_r_squared,
        alpha_tstat=alpha_tstat,
        alpha_pvalue=alpha_pvalue,
        residuals=resid,
        factor_names=['Market', 'SMB', 'HML']
    )


def carhart_4factor(
    asset_returns: np.ndarray,
    market_returns: np.ndarray,
    smb_returns: np.ndarray,
    hml_returns: np.ndarray,
    mom_returns: np.ndarray,
    rf_rate: float = 0.0
) -> FactorModelResult:
    """
    Carhart 4-Factor Model (FF3 + Momentum).
    """
    y = asset_returns - rf_rate
    
    X = np.column_stack([
        np.ones_like(market_returns),
        market_returns - rf_rate,
        smb_returns,
        hml_returns,
        mom_returns
    ])
    
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    
    fitted = X @ beta
    resid = y - fitted
    
    ss_res = np.sum(resid**2)
    ss_tot = np.sum((y - np.mean(y))**2)
    r_squared = 1 - ss_res / ss_tot
    
    n, k = len(y), 4
    adj_r_squared = 1 - (1 - r_squared) * (n - 1) / (n - k - 1)
    
    sigma_sq = ss_res / (n - k - 1)
    var_beta = sigma_sq * np.linalg.inv(X.T @ X)
    se_alpha = np.sqrt(var_beta[0, 0])
    
    alpha_tstat = beta[0] / se_alpha
    alpha_pvalue = 2 * (1 - stats.t.cdf(abs(alpha_tstat), n - k - 1))
    
    return FactorModelResult(
        alpha=beta[0],
        betas={
            'Market': beta[1],
            'SMB': beta[2],
            'HML': beta[3],
            'MOM': beta[4]
        },
        r_squared=r_squared,
        adj_r_squared=adj_r_squared,
        alpha_tstat=alpha_tstat,
        alpha_pvalue=alpha_pvalue,
        residuals=resid,
        factor_names=['Market', 'SMB', 'HML', 'MOM']
    )


def pca_factor_model(
    returns: np.ndarray,
    n_factors: int = 3
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Statistical factor model using PCA.
    
    Parameters
    ----------
    returns : array
        T x N matrix of asset returns
    n_factors : int
        Number of factors to extract
        
    Returns
    -------
    tuple
        (factors, loadings, explained_variance_ratio)
    """
    # Demean returns
    returns_centered = returns - returns.mean(axis=0)
    
    # Covariance matrix
    cov_matrix = np.cov(returns_centered.T)
    
    # Eigendecomposition
    eigenvalues, eigenvectors = eigh(cov_matrix)
    
    # Sort by eigenvalue (descending)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    # Select top factors
    loadings = eigenvectors[:, :n_factors]
    
    # Extract factors
    factors = returns_centered @ loadings
    
    # Explained variance
    explained_var = eigenvalues[:n_factors] / eigenvalues.sum()
    
    return factors, loadings, explained_var


def factor_attribution(
    portfolio_returns: np.ndarray,
    factor_returns: Dict[str, np.ndarray],
    factor_betas: Dict[str, float]
) -> Dict[str, float]:
    """
    Decompose portfolio returns by factor contribution.
    
    Parameters
    ----------
    portfolio_returns : array
        Portfolio return series
    factor_returns : dict
        Factor return series
    factor_betas : dict
        Portfolio factor exposures
        
    Returns
    -------
    dict
        Return attribution by factor
    """
    total_return = np.sum(portfolio_returns)
    
    attribution = {}
    explained = 0
    
    for factor_name, beta in factor_betas.items():
        if factor_name in factor_returns:
            contribution = beta * np.sum(factor_returns[factor_name])
            attribution[factor_name] = contribution
            explained += contribution
    
    attribution['Alpha'] = total_return - explained
    attribution['Total'] = total_return
    
    return attribution


def risk_attribution(
    weights: np.ndarray,
    cov_matrix: np.ndarray,
    factor_betas: np.ndarray,
    factor_cov: np.ndarray
) -> Dict[str, float]:
    """
    Decompose portfolio risk by factor contribution.
    
    Parameters
    ----------
    weights : array
        Portfolio weights
    cov_matrix : array
        Asset covariance matrix
    factor_betas : array
        N x K factor beta matrix
    factor_cov : array
        K x K factor covariance matrix
        
    Returns
    -------
    dict
        Risk attribution
    """
    # Total portfolio variance
    port_var = weights @ cov_matrix @ weights
    port_std = np.sqrt(port_var)
    
    # Factor risk
    port_factor_beta = weights @ factor_betas
    factor_var = port_factor_beta @ factor_cov @ port_factor_beta
    
    # Specific (idiosyncratic) risk
    specific_var = port_var - factor_var
    
    return {
        'total_risk': port_std,
        'factor_risk': np.sqrt(max(factor_var, 0)),
        'specific_risk': np.sqrt(max(specific_var, 0)),
        'factor_risk_pct': factor_var / port_var * 100,
        'specific_risk_pct': specific_var / port_var * 100
    }


def construct_momentum_factor(
    returns: np.ndarray,
    lookback: int = 252,
    skip: int = 21,
    n_quantiles: int = 5
) -> np.ndarray:
    """
    Construct momentum factor (long winners, short losers).
    
    Parameters
    ----------
    returns : array
        T x N asset returns
    lookback : int
        Momentum lookback period
    skip : int
        Skip recent period (avoid reversal)
    n_quantiles : int
        Number of quantiles for sorting
        
    Returns
    -------
    array
        Momentum factor returns
    """
    T, N = returns.shape
    factor_returns = np.full(T, np.nan)
    
    for t in range(lookback + skip, T):
        # Calculate past returns
        past_returns = returns[t - lookback - skip:t - skip].sum(axis=0)
        
        # Quantile sort
        quantiles = np.percentile(past_returns, 
                                  np.linspace(0, 100, n_quantiles + 1))
        
        # Long top quintile, short bottom quintile
        winners = past_returns >= quantiles[-2]
        losers = past_returns <= quantiles[1]
        
        if winners.sum() > 0 and losers.sum() > 0:
            factor_returns[t] = (returns[t, winners].mean() - 
                                returns[t, losers].mean())
    
    return factor_returns


def construct_value_factor(
    returns: np.ndarray,
    value_scores: np.ndarray,  # e.g., Book-to-Market ratios
    n_quantiles: int = 5
) -> np.ndarray:
    """
    Construct value factor (long high B/M, short low B/M).
    
    Parameters
    ----------
    returns : array
        T x N asset returns
    value_scores : array
        T x N value metric (higher = more value)
    n_quantiles : int
        Number of quantiles
        
    Returns
    -------
    array
        Value factor returns
    """
    T, N = returns.shape
    factor_returns = np.full(T, np.nan)
    
    for t in range(1, T):
        scores = value_scores[t - 1]  # Use lagged scores
        valid = ~np.isnan(scores)
        
        if valid.sum() < n_quantiles * 2:
            continue
        
        quantiles = np.percentile(scores[valid], 
                                  np.linspace(0, 100, n_quantiles + 1))
        
        high_value = scores >= quantiles[-2]
        low_value = scores <= quantiles[1]
        
        if high_value.sum() > 0 and low_value.sum() > 0:
            factor_returns[t] = (returns[t, high_value].mean() - 
                                returns[t, low_value].mean())
    
    return factor_returns


if __name__ == "__main__":
    # Example usage
    np.random.seed(42)
    
    # Simulate data
    n_periods = 120  # 10 years monthly
    
    # Market factor
    market = np.random.normal(0.008, 0.04, n_periods)
    smb = np.random.normal(0.002, 0.03, n_periods)
    hml = np.random.normal(0.003, 0.03, n_periods)
    
    # Asset with known factor exposures
    true_alpha = 0.002
    true_beta_mkt = 1.1
    true_beta_smb = 0.3
    true_beta_hml = -0.2
    
    asset = (true_alpha + 
             true_beta_mkt * market + 
             true_beta_smb * smb + 
             true_beta_hml * hml + 
             np.random.normal(0, 0.02, n_periods))
    
    # Fit models
    print("Factor Model Analysis")
    print("=" * 50)
    
    # CAPM
    capm_result = capm(asset, market)
    print(f"\nCAPM:")
    print(f"  Alpha: {capm_result.alpha*100:.3f}% (t={capm_result.alpha_tstat:.2f})")
    print(f"  Market Beta: {capm_result.betas['Market']:.3f}")
    print(f"  R-squared: {capm_result.r_squared:.3f}")
    
    # Fama-French 3-factor
    ff3_result = fama_french_3factor(asset, market, smb, hml)
    print(f"\nFama-French 3-Factor:")
    print(f"  Alpha: {ff3_result.alpha*100:.3f}% (t={ff3_result.alpha_tstat:.2f})")
    print(f"  Market Beta: {ff3_result.betas['Market']:.3f}")
    print(f"  SMB Beta: {ff3_result.betas['SMB']:.3f}")
    print(f"  HML Beta: {ff3_result.betas['HML']:.3f}")
    print(f"  R-squared: {ff3_result.r_squared:.3f}")
