"""
ARIMA Models for Time Series Forecasting

Implements ARIMA(p,d,q) and SARIMA models from scratch
with statsmodels integration for comparison.
"""

import numpy as np
from numpy.linalg import inv
from scipy import stats
from scipy.optimize import minimize
from typing import Optional, Tuple, List
import warnings


class ARIMAModel:
    """
    AutoRegressive Integrated Moving Average Model
    
    ARIMA(p,d,q):
    - p: AR order (autoregressive lags)
    - d: Integration order (differencing)
    - q: MA order (moving average lags)
    
    The model:
        (1 - Σφᵢ Lⁱ)(1-L)ᵈ Xₜ = (1 + Σθⱼ Lʲ) εₜ
    
    Attributes
    ----------
    order : tuple
        (p, d, q) order of the model
    ar_params : np.ndarray
        AR coefficients [φ₁, φ₂, ..., φₚ]
    ma_params : np.ndarray
        MA coefficients [θ₁, θ₂, ..., θ_q]
    const : float
        Constant term (intercept)
    sigma2 : float
        Variance of error term
    
    Examples
    --------
    >>> model = ARIMAModel(order=(2, 1, 1))
    >>> model.fit(prices)
    >>> forecast = model.predict(steps=5)
    """
    
    def __init__(self, order: Tuple[int, int, int] = (1, 0, 0)):
        """
        Initialize ARIMA model.
        
        Parameters
        ----------
        order : tuple
            (p, d, q) - AR order, differencing, MA order
        """
        self.p, self.d, self.q = order
        self.order = order
        
        # Parameters to be estimated
        self.ar_params: Optional[np.ndarray] = None
        self.ma_params: Optional[np.ndarray] = None
        self.const: float = 0.0
        self.sigma2: float = 1.0
        
        # Fitted values
        self._residuals: Optional[np.ndarray] = None
        self._fitted_values: Optional[np.ndarray] = None
        self._y: Optional[np.ndarray] = None
        self._y_diff: Optional[np.ndarray] = None
        
        # Information criteria
        self.aic: Optional[float] = None
        self.bic: Optional[float] = None
        
    def _difference(self, y: np.ndarray, d: int) -> np.ndarray:
        """Apply differencing d times."""
        y_diff = y.copy()
        for _ in range(d):
            y_diff = np.diff(y_diff)
        return y_diff
    
    def _undifference(self, y_diff: np.ndarray, y_original: np.ndarray, d: int) -> np.ndarray:
        """Reverse differencing to get original scale."""
        if d == 0:
            return y_diff
            
        result = y_diff.copy()
        for i in range(d - 1, -1, -1):
            # Get the cumulative sum starting from the last observation
            last_val = y_original[-d + i] if i < d else y_original[-1]
            result = np.cumsum(np.concatenate([[last_val], result]))
        return result[1:]  # Remove the initial value
    
    def _compute_ar_matrix(self, y: np.ndarray) -> np.ndarray:
        """Create design matrix for AR terms."""
        n = len(y)
        if self.p == 0:
            return np.zeros((n, 0))
            
        X = np.zeros((n, self.p))
        for i in range(self.p, n):
            X[i, :] = y[i-self.p:i][::-1]
        return X
    
    def _negative_log_likelihood(self, params: np.ndarray, y: np.ndarray) -> float:
        """
        Compute negative log-likelihood for parameter estimation.
        
        Uses conditional sum of squares approach for MA estimation.
        """
        p, q = self.p, self.q
        n = len(y)
        
        # Extract parameters
        idx = 0
        const = params[idx]
        idx += 1
        
        ar_params = params[idx:idx + p] if p > 0 else np.array([])
        idx += p
        
        ma_params = params[idx:idx + q] if q > 0 else np.array([])
        idx += q
        
        sigma2 = params[-1]
        
        if sigma2 <= 0:
            return 1e10
        
        # Compute residuals using conditional method
        residuals = np.zeros(n)
        
        for t in range(max(p, q), n):
            # AR component
            ar_term = const
            for i in range(p):
                ar_term += ar_params[i] * y[t - i - 1]
            
            # MA component
            ma_term = 0.0
            for j in range(q):
                if t - j - 1 >= 0:
                    ma_term += ma_params[j] * residuals[t - j - 1]
            
            residuals[t] = y[t] - ar_term - ma_term
        
        # Negative log-likelihood (Gaussian)
        valid_residuals = residuals[max(p, q):]
        n_valid = len(valid_residuals)
        
        nll = 0.5 * n_valid * np.log(2 * np.pi * sigma2)
        nll += 0.5 * np.sum(valid_residuals ** 2) / sigma2
        
        return nll
    
    def fit(self, y: np.ndarray, method: str = 'mle') -> 'ARIMAModel':
        """
        Fit ARIMA model to data.
        
        Parameters
        ----------
        y : np.ndarray
            Time series data
        method : str
            'mle' for maximum likelihood, 'css' for conditional sum of squares
            
        Returns
        -------
        self : ARIMAModel
            Fitted model
        """
        self._y = np.asarray(y).flatten()
        
        # Apply differencing
        self._y_diff = self._difference(self._y, self.d)
        y_work = self._y_diff
        
        n = len(y_work)
        p, q = self.p, self.q
        
        # Initial parameter estimates
        # Use OLS for AR part as starting point
        if p > 0:
            X_ar = self._compute_ar_matrix(y_work)
            valid_idx = slice(p, n)
            try:
                ar_init = np.linalg.lstsq(X_ar[valid_idx], y_work[valid_idx], rcond=None)[0]
            except:
                ar_init = np.zeros(p)
        else:
            ar_init = np.array([])
        
        ma_init = np.zeros(q) if q > 0 else np.array([])
        const_init = np.mean(y_work)
        
        # Initial residual variance
        if p > 0:
            fitted = X_ar[p:] @ ar_init + const_init
            resid = y_work[p:] - fitted
            sigma2_init = np.var(resid)
        else:
            sigma2_init = np.var(y_work)
        
        # Pack initial parameters
        params_init = np.concatenate([[const_init], ar_init, ma_init, [sigma2_init]])
        
        # Optimize
        bounds = [(None, None)] * (1 + p + q) + [(1e-10, None)]  # sigma2 > 0
        
        result = minimize(
            self._negative_log_likelihood,
            params_init,
            args=(y_work,),
            method='L-BFGS-B',
            bounds=bounds,
            options={'maxiter': 1000}
        )
        
        # Extract fitted parameters
        params_opt = result.x
        idx = 0
        self.const = params_opt[idx]
        idx += 1
        
        self.ar_params = params_opt[idx:idx + p] if p > 0 else np.array([])
        idx += p
        
        self.ma_params = params_opt[idx:idx + q] if q > 0 else np.array([])
        idx += q
        
        self.sigma2 = params_opt[-1]
        
        # Compute fitted values and residuals
        self._compute_fitted_residuals(y_work)
        
        # Information criteria
        k = 1 + p + q + 1  # const + AR + MA + sigma2
        n_eff = n - max(p, q)
        self.aic = 2 * result.fun + 2 * k
        self.bic = 2 * result.fun + k * np.log(n_eff)
        
        return self
    
    def _compute_fitted_residuals(self, y: np.ndarray):
        """Compute fitted values and residuals after estimation."""
        n = len(y)
        p, q = self.p, self.q
        
        residuals = np.zeros(n)
        fitted = np.zeros(n)
        
        for t in range(max(p, q), n):
            ar_term = self.const
            for i in range(p):
                ar_term += self.ar_params[i] * y[t - i - 1]
            
            ma_term = 0.0
            for j in range(q):
                if t - j - 1 >= 0:
                    ma_term += self.ma_params[j] * residuals[t - j - 1]
            
            fitted[t] = ar_term + ma_term
            residuals[t] = y[t] - fitted[t]
        
        self._fitted_values = fitted
        self._residuals = residuals
    
    def predict(self, steps: int = 1, return_conf_int: bool = False,
                alpha: float = 0.05) -> np.ndarray:
        """
        Forecast future values.
        
        Parameters
        ----------
        steps : int
            Number of steps to forecast
        return_conf_int : bool
            If True, return confidence intervals
        alpha : float
            Significance level for confidence intervals
            
        Returns
        -------
        forecast : np.ndarray
            Point forecasts
        conf_int : np.ndarray (optional)
            Lower and upper confidence bounds
        """
        if self._y_diff is None:
            raise ValueError("Model must be fitted before prediction")
        
        y = self._y_diff
        n = len(y)
        p, q = self.p, self.q
        
        # Extend series for forecasting
        y_ext = np.concatenate([y, np.zeros(steps)])
        resid_ext = np.concatenate([self._residuals, np.zeros(steps)])
        
        forecasts = np.zeros(steps)
        
        for h in range(steps):
            t = n + h
            
            # AR component
            ar_term = self.const
            for i in range(p):
                ar_term += self.ar_params[i] * y_ext[t - i - 1]
            
            # MA component (only past residuals are known)
            ma_term = 0.0
            for j in range(q):
                if t - j - 1 < n:  # Only use known residuals
                    ma_term += self.ma_params[j] * resid_ext[t - j - 1]
            
            y_ext[t] = ar_term + ma_term
            forecasts[h] = y_ext[t]
        
        # Undifference if needed
        if self.d > 0:
            forecasts = self._undifference(forecasts, self._y, self.d)
        
        if return_conf_int:
            # Approximate forecast variance
            # For AR, variance grows; for MA, it's bounded
            z = stats.norm.ppf(1 - alpha / 2)
            
            # Simple approximation: assume constant variance
            se = np.sqrt(self.sigma2) * np.sqrt(1 + np.arange(1, steps + 1) * 0.1)
            
            lower = forecasts - z * se
            upper = forecasts + z * se
            
            return forecasts, np.column_stack([lower, upper])
        
        return forecasts
    
    def summary(self) -> str:
        """Print model summary."""
        lines = [
            f"ARIMA({self.p},{self.d},{self.q}) Model",
            "=" * 50,
            f"Constant: {self.const:.6f}",
        ]
        
        if self.p > 0:
            for i, phi in enumerate(self.ar_params):
                lines.append(f"AR({i+1}): {phi:.6f}")
        
        if self.q > 0:
            for j, theta in enumerate(self.ma_params):
                lines.append(f"MA({j+1}): {theta:.6f}")
        
        lines.extend([
            f"Sigma²: {self.sigma2:.6f}",
            "-" * 50,
            f"AIC: {self.aic:.2f}",
            f"BIC: {self.bic:.2f}",
        ])
        
        return "\n".join(lines)


class AutoARIMA:
    """
    Automatic ARIMA model selection.
    
    Searches over (p,d,q) combinations and selects the best model
    based on information criteria (AIC/BIC).
    
    Examples
    --------
    >>> auto = AutoARIMA(max_p=5, max_q=5, criterion='aic')
    >>> best_model = auto.fit(data)
    >>> print(f"Best order: {best_model.order}")
    """
    
    def __init__(self, max_p: int = 5, max_d: int = 2, max_q: int = 5,
                 criterion: str = 'aic', seasonal: bool = False):
        self.max_p = max_p
        self.max_d = max_d
        self.max_q = max_q
        self.criterion = criterion.lower()
        self.seasonal = seasonal
        
        self.best_model: Optional[ARIMAModel] = None
        self.best_order: Optional[Tuple[int, int, int]] = None
        self.best_criterion: float = np.inf
        self.results: List = []
    
    def _determine_d(self, y: np.ndarray) -> int:
        """Determine differencing order using unit root tests."""
        from .tests import adf_test
        
        for d in range(self.max_d + 1):
            y_diff = y.copy()
            for _ in range(d):
                y_diff = np.diff(y_diff)
            
            _, p_value = adf_test(y_diff)
            if p_value < 0.05:  # Stationary
                return d
        
        return self.max_d
    
    def fit(self, y: np.ndarray, verbose: bool = False) -> ARIMAModel:
        """
        Fit and select the best ARIMA model.
        
        Parameters
        ----------
        y : np.ndarray
            Time series data
        verbose : bool
            Print progress
            
        Returns
        -------
        ARIMAModel
            Best fitted model
        """
        # Determine d
        d = self._determine_d(y)
        
        if verbose:
            print(f"Determined differencing order: d = {d}")
        
        # Grid search over p and q
        for p in range(self.max_p + 1):
            for q in range(self.max_q + 1):
                if p == 0 and q == 0:
                    continue  # Skip trivial model
                
                try:
                    model = ARIMAModel(order=(p, d, q))
                    model.fit(y)
                    
                    criterion_val = model.aic if self.criterion == 'aic' else model.bic
                    
                    self.results.append({
                        'order': (p, d, q),
                        'aic': model.aic,
                        'bic': model.bic
                    })
                    
                    if criterion_val < self.best_criterion:
                        self.best_criterion = criterion_val
                        self.best_model = model
                        self.best_order = (p, d, q)
                    
                    if verbose:
                        print(f"ARIMA({p},{d},{q}): {self.criterion.upper()} = {criterion_val:.2f}")
                        
                except Exception as e:
                    if verbose:
                        print(f"ARIMA({p},{d},{q}): Failed - {e}")
        
        if verbose:
            print(f"\nBest model: ARIMA{self.best_order}")
        
        return self.best_model
