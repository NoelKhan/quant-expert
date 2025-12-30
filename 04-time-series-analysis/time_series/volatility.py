"""
Volatility Models for Financial Time Series

Implements GARCH family models for modeling time-varying volatility.
"""

import numpy as np
from scipy.optimize import minimize
from scipy import stats
from typing import Optional, Tuple
import warnings


class GARCHModel:
    """
    Generalized AutoRegressive Conditional Heteroskedasticity Model
    
    GARCH(p,q) model:
        rₜ = μ + εₜ
        εₜ = σₜ zₜ,  zₜ ~ N(0,1)
        σₜ² = ω + Σαᵢ εₜ₋ᵢ² + Σβⱼ σₜ₋ⱼ²
    
    Parameters
    ----------
    p : int
        GARCH order (number of lagged conditional variances)
    q : int
        ARCH order (number of lagged squared residuals)
    
    Attributes
    ----------
    omega : float
        Constant term in variance equation
    alpha : np.ndarray
        ARCH coefficients
    beta : np.ndarray
        GARCH coefficients
    mu : float
        Mean of returns
    
    Examples
    --------
    >>> garch = GARCHModel(p=1, q=1)
    >>> garch.fit(returns)
    >>> volatility = garch.conditional_volatility
    >>> forecast = garch.forecast_volatility(horizon=10)
    """
    
    def __init__(self, p: int = 1, q: int = 1):
        self.p = p  # GARCH order
        self.q = q  # ARCH order
        
        # Parameters
        self.mu: float = 0.0
        self.omega: float = 0.0
        self.alpha: Optional[np.ndarray] = None
        self.beta: Optional[np.ndarray] = None
        
        # Fitted values
        self._returns: Optional[np.ndarray] = None
        self._residuals: Optional[np.ndarray] = None
        self._conditional_variance: Optional[np.ndarray] = None
        
        # Log-likelihood
        self.loglik: Optional[float] = None
        self.aic: Optional[float] = None
        self.bic: Optional[float] = None
        
    def _negative_log_likelihood(self, params: np.ndarray, returns: np.ndarray) -> float:
        """
        Compute negative log-likelihood for GARCH(p,q).
        
        Parameters packed as: [mu, omega, alpha1, ..., alpha_q, beta1, ..., beta_p]
        """
        n = len(returns)
        p, q = self.p, self.q
        
        # Unpack parameters
        mu = params[0]
        omega = params[1]
        alpha = params[2:2+q]
        beta = params[2+q:2+q+p]
        
        # Parameter constraints
        if omega <= 0:
            return 1e10
        if np.any(alpha < 0) or np.any(beta < 0):
            return 1e10
        if np.sum(alpha) + np.sum(beta) >= 1:  # Stationarity
            return 1e10
        
        # Compute residuals
        resid = returns - mu
        
        # Initialize conditional variance
        sigma2 = np.zeros(n)
        sigma2[:max(p, q)] = np.var(resid)  # Backcast
        
        # Recursion
        for t in range(max(p, q), n):
            sigma2[t] = omega
            
            for i in range(q):
                sigma2[t] += alpha[i] * resid[t-i-1]**2
            
            for j in range(p):
                sigma2[t] += beta[j] * sigma2[t-j-1]
        
        # Log-likelihood (Gaussian)
        valid_idx = max(p, q)
        sigma2_valid = sigma2[valid_idx:]
        resid_valid = resid[valid_idx:]
        
        # Avoid log of zero
        sigma2_valid = np.maximum(sigma2_valid, 1e-12)
        
        nll = 0.5 * np.sum(np.log(2 * np.pi * sigma2_valid) + resid_valid**2 / sigma2_valid)
        
        return nll
    
    def fit(self, returns: np.ndarray) -> 'GARCHModel':
        """
        Fit GARCH(p,q) model to return series.
        
        Parameters
        ----------
        returns : np.ndarray
            Return series (not prices!)
            
        Returns
        -------
        self : GARCHModel
        """
        self._returns = np.asarray(returns).flatten()
        n = len(self._returns)
        p, q = self.p, self.q
        
        # Initial estimates
        mu_init = np.mean(self._returns)
        var_init = np.var(self._returns)
        
        # Initialize alpha and beta
        omega_init = var_init * 0.1
        alpha_init = np.ones(q) * 0.1 / q if q > 0 else np.array([])
        beta_init = np.ones(p) * 0.8 / p if p > 0 else np.array([])
        
        params_init = np.concatenate([
            [mu_init, omega_init],
            alpha_init,
            beta_init
        ])
        
        # Bounds: mu unbounded, omega > 0, alpha >= 0, beta >= 0
        bounds = [(None, None), (1e-10, None)]
        bounds += [(0, 1)] * q  # alpha
        bounds += [(0, 1)] * p  # beta
        
        # Optimize
        result = minimize(
            self._negative_log_likelihood,
            params_init,
            args=(self._returns,),
            method='L-BFGS-B',
            bounds=bounds,
            options={'maxiter': 1000}
        )
        
        # Extract parameters
        self.mu = result.x[0]
        self.omega = result.x[1]
        self.alpha = result.x[2:2+q] if q > 0 else np.array([])
        self.beta = result.x[2+q:2+q+p] if p > 0 else np.array([])
        
        # Compute final conditional variance
        self._compute_conditional_variance()
        
        # Information criteria
        k = 2 + p + q
        self.loglik = -result.fun
        n_eff = n - max(p, q)
        self.aic = 2 * result.fun + 2 * k
        self.bic = 2 * result.fun + k * np.log(n_eff)
        
        return self
    
    def _compute_conditional_variance(self):
        """Compute conditional variance series."""
        n = len(self._returns)
        p, q = self.p, self.q
        
        resid = self._returns - self.mu
        sigma2 = np.zeros(n)
        sigma2[:max(p, q)] = np.var(resid)
        
        for t in range(max(p, q), n):
            sigma2[t] = self.omega
            for i in range(q):
                sigma2[t] += self.alpha[i] * resid[t-i-1]**2
            for j in range(p):
                sigma2[t] += self.beta[j] * sigma2[t-j-1]
        
        self._residuals = resid
        self._conditional_variance = sigma2
    
    @property
    def conditional_volatility(self) -> np.ndarray:
        """Return conditional volatility (standard deviation)."""
        if self._conditional_variance is None:
            raise ValueError("Model not fitted")
        return np.sqrt(self._conditional_variance)
    
    def forecast_volatility(self, horizon: int = 1) -> np.ndarray:
        """
        Forecast volatility.
        
        Parameters
        ----------
        horizon : int
            Forecast horizon
            
        Returns
        -------
        np.ndarray
            Forecasted volatility (standard deviations)
        """
        if self._conditional_variance is None:
            raise ValueError("Model not fitted")
        
        p, q = self.p, self.q
        
        # Last values
        last_sigma2 = self._conditional_variance[-1]
        last_resid2 = self._residuals[-1]**2
        
        # Store recent values for GARCH recursion
        sigma2_history = list(self._conditional_variance[-(p):])
        resid2_history = list(self._residuals[-(q):]**2)
        
        forecasts = np.zeros(horizon)
        
        for h in range(horizon):
            sigma2_h = self.omega
            
            # ARCH terms
            for i in range(q):
                if h - i - 1 >= 0:
                    # Future residuals: E[ε²] = σ²
                    sigma2_h += self.alpha[i] * forecasts[h-i-1]**2
                else:
                    idx = len(resid2_history) + (h - i - 1)
                    if idx >= 0:
                        sigma2_h += self.alpha[i] * resid2_history[idx]
            
            # GARCH terms
            for j in range(p):
                if h - j - 1 >= 0:
                    sigma2_h += self.beta[j] * forecasts[h-j-1]**2
                else:
                    idx = len(sigma2_history) + (h - j - 1)
                    if idx >= 0:
                        sigma2_h += self.beta[j] * sigma2_history[idx]
            
            forecasts[h] = sigma2_h
        
        return np.sqrt(forecasts)
    
    @property
    def persistence(self) -> float:
        """
        Volatility persistence (sum of alpha and beta).
        
        Closer to 1 means slower mean reversion of volatility.
        """
        return np.sum(self.alpha) + np.sum(self.beta)
    
    @property
    def unconditional_volatility(self) -> float:
        """
        Unconditional (long-run) volatility.
        
        σ² = ω / (1 - Σα - Σβ)
        """
        persistence = self.persistence
        if persistence >= 1:
            return np.inf
        return np.sqrt(self.omega / (1 - persistence))
    
    @property
    def half_life(self) -> float:
        """
        Half-life of volatility shocks.
        
        Time for a volatility shock to decay to half its initial impact.
        """
        persistence = self.persistence
        if persistence >= 1:
            return np.inf
        return np.log(2) / (-np.log(persistence))
    
    def summary(self) -> str:
        """Print model summary."""
        lines = [
            f"GARCH({self.p},{self.q}) Model",
            "=" * 50,
            f"μ (mean): {self.mu:.6f}",
            f"ω: {self.omega:.6e}",
        ]
        
        for i, a in enumerate(self.alpha):
            lines.append(f"α{i+1}: {a:.6f}")
        
        for j, b in enumerate(self.beta):
            lines.append(f"β{j+1}: {b:.6f}")
        
        lines.extend([
            "-" * 50,
            f"Persistence (Σα + Σβ): {self.persistence:.6f}",
            f"Unconditional Vol: {self.unconditional_volatility:.4f} ({self.unconditional_volatility*100:.2f}%)",
            f"Half-life: {self.half_life:.1f} periods",
            "-" * 50,
            f"Log-likelihood: {self.loglik:.2f}",
            f"AIC: {self.aic:.2f}",
            f"BIC: {self.bic:.2f}",
        ])
        
        return "\n".join(lines)


class EGARCHModel:
    """
    Exponential GARCH Model
    
    Captures asymmetric volatility (leverage effect):
        log(σₜ²) = ω + Σαᵢ g(zₜ₋ᵢ) + Σβⱼ log(σₜ₋ⱼ²)
        
    where g(z) = θz + γ(|z| - E|z|)
    
    Advantages over standard GARCH:
    - Naturally ensures positive variance
    - Captures leverage effect (negative returns → higher volatility)
    """
    
    def __init__(self, p: int = 1, q: int = 1):
        self.p = p
        self.q = q
        
        self.mu: float = 0.0
        self.omega: float = 0.0
        self.alpha: Optional[np.ndarray] = None
        self.gamma: Optional[np.ndarray] = None  # Asymmetry
        self.beta: Optional[np.ndarray] = None
        
        self._returns: Optional[np.ndarray] = None
        self._conditional_variance: Optional[np.ndarray] = None
    
    def _negative_log_likelihood(self, params: np.ndarray, returns: np.ndarray) -> float:
        """Compute negative log-likelihood for EGARCH."""
        n = len(returns)
        p, q = self.p, self.q
        
        mu = params[0]
        omega = params[1]
        alpha = params[2:2+q]
        gamma = params[2+q:2+2*q]
        beta = params[2+2*q:2+2*q+p]
        
        resid = returns - mu
        
        # Log variance
        log_sigma2 = np.zeros(n)
        log_sigma2[:max(p, q)] = np.log(np.var(resid))
        
        E_abs_z = np.sqrt(2 / np.pi)  # E[|z|] for standard normal
        
        for t in range(max(p, q), n):
            sigma_prev = np.exp(0.5 * log_sigma2[t-1])
            z_prev = resid[t-1] / sigma_prev if sigma_prev > 0 else 0
            
            log_sigma2[t] = omega
            
            for i in range(q):
                idx = t - i - 1
                if idx >= 0 and log_sigma2[idx] > -20:
                    sigma_i = np.exp(0.5 * log_sigma2[idx])
                    z_i = resid[idx] / sigma_i if sigma_i > 0 else 0
                    log_sigma2[t] += alpha[i] * z_i + gamma[i] * (np.abs(z_i) - E_abs_z)
            
            for j in range(p):
                idx = t - j - 1
                if idx >= 0:
                    log_sigma2[t] += beta[j] * log_sigma2[idx]
        
        sigma2 = np.exp(log_sigma2)
        
        valid_idx = max(p, q)
        sigma2_valid = sigma2[valid_idx:]
        resid_valid = resid[valid_idx:]
        
        sigma2_valid = np.maximum(sigma2_valid, 1e-12)
        
        nll = 0.5 * np.sum(np.log(2 * np.pi * sigma2_valid) + resid_valid**2 / sigma2_valid)
        
        return nll if np.isfinite(nll) else 1e10
    
    def fit(self, returns: np.ndarray) -> 'EGARCHModel':
        """Fit EGARCH model."""
        self._returns = np.asarray(returns).flatten()
        n = len(self._returns)
        p, q = self.p, self.q
        
        mu_init = np.mean(self._returns)
        var_init = np.var(self._returns)
        
        omega_init = np.log(var_init) * (1 - 0.9)
        alpha_init = np.ones(q) * 0.1 / q
        gamma_init = np.ones(q) * (-0.05) / q  # Negative for leverage
        beta_init = np.ones(p) * 0.9 / p
        
        params_init = np.concatenate([
            [mu_init, omega_init],
            alpha_init,
            gamma_init,
            beta_init
        ])
        
        result = minimize(
            self._negative_log_likelihood,
            params_init,
            args=(self._returns,),
            method='BFGS',
            options={'maxiter': 1000}
        )
        
        self.mu = result.x[0]
        self.omega = result.x[1]
        self.alpha = result.x[2:2+q]
        self.gamma = result.x[2+q:2+2*q]
        self.beta = result.x[2+2*q:2+2*q+p]
        
        return self


class GJRGARCHModel:
    """
    GJR-GARCH (Glosten-Jagannathan-Runkle) Model
    
    Asymmetric GARCH with indicator function:
        σₜ² = ω + Σαᵢ εₜ₋ᵢ² + Σγᵢ εₜ₋ᵢ² I(εₜ₋ᵢ<0) + Σβⱼ σₜ₋ⱼ²
    
    The γ terms capture additional volatility from negative shocks.
    """
    
    def __init__(self, p: int = 1, q: int = 1):
        self.p = p
        self.q = q
        
        self.mu: float = 0.0
        self.omega: float = 0.0
        self.alpha: Optional[np.ndarray] = None
        self.gamma: Optional[np.ndarray] = None  # Asymmetry
        self.beta: Optional[np.ndarray] = None
        
        self._returns: Optional[np.ndarray] = None
        self._conditional_variance: Optional[np.ndarray] = None
    
    def _negative_log_likelihood(self, params: np.ndarray, returns: np.ndarray) -> float:
        """Compute negative log-likelihood for GJR-GARCH."""
        n = len(returns)
        p, q = self.p, self.q
        
        mu = params[0]
        omega = params[1]
        alpha = params[2:2+q]
        gamma = params[2+q:2+2*q]
        beta = params[2+2*q:2+2*q+p]
        
        # Constraints
        if omega <= 0 or np.any(alpha < 0) or np.any(gamma < 0) or np.any(beta < 0):
            return 1e10
        
        # Stationarity: Σα + 0.5Σγ + Σβ < 1
        if np.sum(alpha) + 0.5 * np.sum(gamma) + np.sum(beta) >= 1:
            return 1e10
        
        resid = returns - mu
        sigma2 = np.zeros(n)
        sigma2[:max(p, q)] = np.var(resid)
        
        for t in range(max(p, q), n):
            sigma2[t] = omega
            
            for i in range(q):
                e2 = resid[t-i-1]**2
                indicator = 1.0 if resid[t-i-1] < 0 else 0.0
                sigma2[t] += alpha[i] * e2 + gamma[i] * e2 * indicator
            
            for j in range(p):
                sigma2[t] += beta[j] * sigma2[t-j-1]
        
        valid_idx = max(p, q)
        sigma2_valid = np.maximum(sigma2[valid_idx:], 1e-12)
        resid_valid = resid[valid_idx:]
        
        nll = 0.5 * np.sum(np.log(2 * np.pi * sigma2_valid) + resid_valid**2 / sigma2_valid)
        
        return nll if np.isfinite(nll) else 1e10
    
    def fit(self, returns: np.ndarray) -> 'GJRGARCHModel':
        """Fit GJR-GARCH model."""
        self._returns = np.asarray(returns).flatten()
        p, q = self.p, self.q
        
        mu_init = np.mean(self._returns)
        var_init = np.var(self._returns)
        
        omega_init = var_init * 0.1
        alpha_init = np.ones(q) * 0.05 / q
        gamma_init = np.ones(q) * 0.1 / q
        beta_init = np.ones(p) * 0.8 / p
        
        params_init = np.concatenate([
            [mu_init, omega_init],
            alpha_init,
            gamma_init,
            beta_init
        ])
        
        bounds = [(None, None), (1e-10, None)]
        bounds += [(0, 0.5)] * q  # alpha
        bounds += [(0, 0.5)] * q  # gamma
        bounds += [(0, 1)] * p    # beta
        
        result = minimize(
            self._negative_log_likelihood,
            params_init,
            args=(self._returns,),
            method='L-BFGS-B',
            bounds=bounds,
            options={'maxiter': 1000}
        )
        
        self.mu = result.x[0]
        self.omega = result.x[1]
        self.alpha = result.x[2:2+q]
        self.gamma = result.x[2+q:2+2*q]
        self.beta = result.x[2+2*q:2+2*q+p]
        
        return self
    
    @property
    def news_impact_asymmetry(self) -> float:
        """
        Measure of asymmetry in news impact.
        
        Returns ratio of impact from negative vs positive shocks.
        (alpha + gamma) / alpha
        """
        return (self.alpha[0] + self.gamma[0]) / self.alpha[0] if self.alpha[0] > 0 else np.inf
