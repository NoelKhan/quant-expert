"""
Statistical Tests for Time Series Analysis

Implements unit root tests and diagnostic tests.
"""

import numpy as np
from scipy import stats
from typing import Tuple, Optional


def adf_test(y: np.ndarray, trend: str = 'c', 
             max_lag: Optional[int] = None) -> Tuple[float, float]:
    """
    Augmented Dickey-Fuller test for unit root.
    
    H₀: Series has a unit root (non-stationary)
    H₁: Series is stationary
    
    Regression:
        Δyₜ = α + βt + γyₜ₋₁ + Σδᵢ Δyₜ₋ᵢ + εₜ
    
    Parameters
    ----------
    y : np.ndarray
        Time series
    trend : str
        'n': No constant or trend
        'c': Constant only
        'ct': Constant and trend
    max_lag : int, optional
        Maximum lag for augmented terms
        
    Returns
    -------
    adf_stat : float
        ADF test statistic
    p_value : float
        Approximate p-value
    
    Notes
    -----
    Reject null (stationary) if test statistic < critical value.
    Critical values (5%): -1.95 (n), -2.86 (c), -3.41 (ct)
    """
    y = np.asarray(y).flatten()
    n = len(y)
    
    if max_lag is None:
        max_lag = int(np.floor(12 * (n / 100) ** 0.25))
    
    # First difference
    dy = np.diff(y)
    y_lag = y[:-1]
    
    # Build regression matrix
    T = len(dy) - max_lag
    if T < 10:
        raise ValueError("Not enough observations for ADF test")
    
    # Dependent variable
    Y = dy[max_lag:]
    
    # Lagged level
    X_level = y_lag[max_lag:].reshape(-1, 1)
    
    # Lagged differences
    X_diff = np.zeros((T, max_lag))
    for i in range(max_lag):
        X_diff[:, i] = dy[max_lag - i - 1:n - i - 2]
    
    # Deterministic terms
    if trend == 'n':
        X = np.column_stack([X_level, X_diff])
    elif trend == 'c':
        X = np.column_stack([np.ones(T), X_level, X_diff])
    else:  # 'ct'
        t = np.arange(max_lag + 1, n)
        X = np.column_stack([np.ones(T), t, X_level, X_diff])
    
    # OLS estimation
    try:
        beta = np.linalg.lstsq(X, Y, rcond=None)[0]
    except np.linalg.LinAlgError:
        return np.nan, np.nan
    
    # Residuals and standard errors
    resid = Y - X @ beta
    sigma2 = np.sum(resid ** 2) / (T - X.shape[1])
    
    try:
        XtX_inv = np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        return np.nan, np.nan
    
    se = np.sqrt(np.diag(XtX_inv) * sigma2)
    
    # ADF statistic (t-stat on lagged level)
    if trend == 'n':
        gamma_idx = 0
    elif trend == 'c':
        gamma_idx = 1
    else:
        gamma_idx = 2
    
    gamma = beta[gamma_idx]
    se_gamma = se[gamma_idx]
    
    if se_gamma > 0:
        adf_stat = gamma / se_gamma
    else:
        adf_stat = np.nan
    
    # Approximate p-value using MacKinnon (1994) critical values
    p_value = _mackinnon_pvalue(adf_stat, trend, n)
    
    return adf_stat, p_value


def _mackinnon_pvalue(stat: float, trend: str, n: int) -> float:
    """
    Approximate p-value using MacKinnon (1994) response surface.
    """
    # Simplified approximation using critical values
    # More accurate: use MacKinnon regression coefficients
    
    if trend == 'n':
        cv = {'1%': -2.56, '5%': -1.95, '10%': -1.62}
    elif trend == 'c':
        cv = {'1%': -3.43, '5%': -2.86, '10%': -2.57}
    else:  # 'ct'
        cv = {'1%': -3.96, '5%': -3.41, '10%': -3.13}
    
    if stat < cv['1%']:
        return 0.001
    elif stat < cv['5%']:
        return 0.01 + 0.04 * (stat - cv['1%']) / (cv['5%'] - cv['1%'])
    elif stat < cv['10%']:
        return 0.05 + 0.05 * (stat - cv['5%']) / (cv['10%'] - cv['5%'])
    else:
        # Extrapolate
        return min(0.10 + 0.1 * (stat - cv['10%']), 1.0)


def kpss_test(y: np.ndarray, trend: str = 'c',
              lags: Optional[int] = None) -> Tuple[float, float]:
    """
    KPSS test for stationarity.
    
    H₀: Series is stationary (around mean or trend)
    H₁: Series has a unit root
    
    Note: Opposite null hypothesis to ADF test!
    
    Parameters
    ----------
    y : np.ndarray
        Time series
    trend : str
        'c': Level stationarity
        'ct': Trend stationarity
    lags : int, optional
        Number of lags for Newey-West variance
        
    Returns
    -------
    kpss_stat : float
        KPSS test statistic
    p_value : float
        Approximate p-value
    """
    y = np.asarray(y).flatten()
    n = len(y)
    
    if lags is None:
        lags = int(np.floor(4 * (n / 100) ** 0.25))
    
    # Detrend
    if trend == 'c':
        y_detrend = y - np.mean(y)
    else:  # 'ct'
        t = np.arange(n)
        X = np.column_stack([np.ones(n), t])
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        y_detrend = y - X @ beta
    
    # Cumulative sum of residuals
    S = np.cumsum(y_detrend)
    
    # Long-run variance (Newey-West)
    gamma0 = np.sum(y_detrend ** 2) / n
    
    gamma = np.zeros(lags)
    for j in range(1, lags + 1):
        gamma[j-1] = np.sum(y_detrend[j:] * y_detrend[:-j]) / n
    
    # Bartlett weights
    weights = 1 - np.arange(1, lags + 1) / (lags + 1)
    
    s2 = gamma0 + 2 * np.sum(weights * gamma)
    
    # KPSS statistic
    kpss_stat = np.sum(S ** 2) / (n ** 2 * s2)
    
    # Critical values
    if trend == 'c':
        cv = {'10%': 0.347, '5%': 0.463, '1%': 0.739}
    else:
        cv = {'10%': 0.119, '5%': 0.146, '1%': 0.216}
    
    # Approximate p-value
    if kpss_stat > cv['1%']:
        p_value = 0.001
    elif kpss_stat > cv['5%']:
        p_value = 0.01 + 0.04 * (cv['1%'] - kpss_stat) / (cv['1%'] - cv['5%'])
    elif kpss_stat > cv['10%']:
        p_value = 0.05 + 0.05 * (cv['5%'] - kpss_stat) / (cv['5%'] - cv['10%'])
    else:
        p_value = 0.1 + 0.1 * (cv['10%'] - kpss_stat) / cv['10%']
    
    return kpss_stat, min(max(p_value, 0), 1)


def ljung_box_test(residuals: np.ndarray, lags: int = 10,
                   df_adjust: int = 0) -> Tuple[float, float]:
    """
    Ljung-Box Q test for autocorrelation in residuals.
    
    H₀: No autocorrelation up to lag k
    H₁: Some autocorrelation exists
    
    Parameters
    ----------
    residuals : np.ndarray
        Model residuals
    lags : int
        Number of lags to test
    df_adjust : int
        Degrees of freedom adjustment (e.g., p+q for ARMA)
        
    Returns
    -------
    q_stat : float
        Ljung-Box Q statistic
    p_value : float
        p-value from chi-square distribution
    """
    residuals = np.asarray(residuals).flatten()
    n = len(residuals)
    
    # Autocorrelations
    acf = np.zeros(lags)
    for k in range(1, lags + 1):
        acf[k-1] = np.sum(residuals[k:] * residuals[:-k]) / np.sum(residuals ** 2)
    
    # Ljung-Box statistic
    q_stat = n * (n + 2) * np.sum(acf ** 2 / (n - np.arange(1, lags + 1)))
    
    # Degrees of freedom
    df = max(lags - df_adjust, 1)
    
    # p-value
    p_value = 1 - stats.chi2.cdf(q_stat, df)
    
    return q_stat, p_value


def jarque_bera_test(residuals: np.ndarray) -> Tuple[float, float]:
    """
    Jarque-Bera test for normality.
    
    H₀: Residuals are normally distributed
    H₁: Residuals are not normally distributed
    
    Test statistic based on skewness and kurtosis.
    
    Parameters
    ----------
    residuals : np.ndarray
        Model residuals
        
    Returns
    -------
    jb_stat : float
        Jarque-Bera statistic
    p_value : float
        p-value from chi-square(2) distribution
    """
    residuals = np.asarray(residuals).flatten()
    n = len(residuals)
    
    # Standardize
    mean = np.mean(residuals)
    std = np.std(residuals, ddof=1)
    z = (residuals - mean) / std
    
    # Skewness and kurtosis
    skew = np.mean(z ** 3)
    kurt = np.mean(z ** 4)
    
    # JB statistic
    jb_stat = n / 6 * (skew ** 2 + (kurt - 3) ** 2 / 4)
    
    # p-value
    p_value = 1 - stats.chi2.cdf(jb_stat, 2)
    
    return jb_stat, p_value


def arch_test(residuals: np.ndarray, lags: int = 5) -> Tuple[float, float]:
    """
    ARCH-LM test for conditional heteroskedasticity.
    
    H₀: No ARCH effects (homoskedastic)
    H₁: ARCH effects present (heteroskedastic)
    
    Parameters
    ----------
    residuals : np.ndarray
        Model residuals
    lags : int
        Number of lags to include
        
    Returns
    -------
    lm_stat : float
        LM test statistic
    p_value : float
        p-value from chi-square distribution
    """
    residuals = np.asarray(residuals).flatten()
    n = len(residuals)
    
    # Squared residuals
    e2 = residuals ** 2
    
    # Regress squared residuals on lagged squared residuals
    T = n - lags
    Y = e2[lags:]
    
    X = np.column_stack([np.ones(T)] + 
                        [e2[lags-i-1:n-i-1] for i in range(lags)])
    
    # OLS
    beta = np.linalg.lstsq(X, Y, rcond=None)[0]
    fitted = X @ beta
    
    # R-squared
    ss_res = np.sum((Y - fitted) ** 2)
    ss_tot = np.sum((Y - np.mean(Y)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    
    # LM statistic = T * R²
    lm_stat = T * r2
    
    # p-value
    p_value = 1 - stats.chi2.cdf(lm_stat, lags)
    
    return lm_stat, p_value


def durbin_watson_test(residuals: np.ndarray) -> float:
    """
    Durbin-Watson test for first-order autocorrelation.
    
    DW ≈ 2(1 - ρ) where ρ is first-order autocorrelation.
    - DW ≈ 2: No autocorrelation
    - DW < 2: Positive autocorrelation
    - DW > 2: Negative autocorrelation
    
    Parameters
    ----------
    residuals : np.ndarray
        Model residuals
        
    Returns
    -------
    dw_stat : float
        Durbin-Watson statistic (range 0 to 4)
    """
    residuals = np.asarray(residuals).flatten()
    
    diff_resid = np.diff(residuals)
    dw_stat = np.sum(diff_resid ** 2) / np.sum(residuals ** 2)
    
    return dw_stat


def acf(y: np.ndarray, max_lag: int = 20) -> np.ndarray:
    """
    Compute autocorrelation function.
    
    Parameters
    ----------
    y : np.ndarray
        Time series
    max_lag : int
        Maximum lag to compute
        
    Returns
    -------
    np.ndarray
        Autocorrelations for lags 0 to max_lag
    """
    y = np.asarray(y).flatten()
    n = len(y)
    y_centered = y - np.mean(y)
    
    acf_values = np.zeros(max_lag + 1)
    acf_values[0] = 1.0
    
    c0 = np.sum(y_centered ** 2) / n
    
    for k in range(1, max_lag + 1):
        ck = np.sum(y_centered[k:] * y_centered[:-k]) / n
        acf_values[k] = ck / c0 if c0 > 0 else 0
    
    return acf_values


def pacf(y: np.ndarray, max_lag: int = 20) -> np.ndarray:
    """
    Compute partial autocorrelation function using Durbin-Levinson.
    
    Parameters
    ----------
    y : np.ndarray
        Time series
    max_lag : int
        Maximum lag to compute
        
    Returns
    -------
    np.ndarray
        Partial autocorrelations for lags 0 to max_lag
    """
    y = np.asarray(y).flatten()
    
    # Get ACF
    rho = acf(y, max_lag)
    
    pacf_values = np.zeros(max_lag + 1)
    pacf_values[0] = 1.0
    
    # Durbin-Levinson algorithm
    phi = np.zeros((max_lag + 1, max_lag + 1))
    
    for k in range(1, max_lag + 1):
        if k == 1:
            phi[k, k] = rho[1]
        else:
            num = rho[k] - np.sum(phi[k-1, 1:k] * rho[k-1:0:-1])
            den = 1 - np.sum(phi[k-1, 1:k] * rho[1:k])
            phi[k, k] = num / den if abs(den) > 1e-10 else 0
            
            for j in range(1, k):
                phi[k, j] = phi[k-1, j] - phi[k, k] * phi[k-1, k-j]
        
        pacf_values[k] = phi[k, k]
    
    return pacf_values
