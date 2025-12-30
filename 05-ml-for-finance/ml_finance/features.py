"""
Feature Engineering for Financial Machine Learning

Technical indicators and feature transformations for ML models.
"""

import numpy as np
from typing import Optional, List, Dict, Union
import warnings


class TechnicalFeatures:
    """
    Technical indicator feature generator.
    
    Computes common technical indicators used in quantitative trading.
    All indicators are computed without lookahead bias.
    
    Examples
    --------
    >>> features = TechnicalFeatures(prices)
    >>> X = features.compute_all()
    >>> print(X.columns)
    """
    
    def __init__(self, prices: np.ndarray, volume: Optional[np.ndarray] = None):
        """
        Initialize with price data.
        
        Parameters
        ----------
        prices : np.ndarray
            Price series (close prices)
        volume : np.ndarray, optional
            Volume series
        """
        self.prices = np.asarray(prices).flatten()
        self.volume = np.asarray(volume).flatten() if volume is not None else None
        self.n = len(self.prices)
        
    def returns(self, periods: int = 1) -> np.ndarray:
        """
        Simple returns.
        
        r_t = (P_t - P_{t-1}) / P_{t-1}
        """
        ret = np.zeros(self.n)
        ret[periods:] = (self.prices[periods:] - self.prices[:-periods]) / self.prices[:-periods]
        return ret
    
    def log_returns(self, periods: int = 1) -> np.ndarray:
        """
        Log returns.
        
        r_t = log(P_t / P_{t-1})
        """
        ret = np.zeros(self.n)
        ret[periods:] = np.log(self.prices[periods:] / self.prices[:-periods])
        return ret
    
    def sma(self, window: int = 20) -> np.ndarray:
        """Simple Moving Average."""
        sma = np.zeros(self.n)
        for i in range(window - 1, self.n):
            sma[i] = np.mean(self.prices[i - window + 1:i + 1])
        return sma
    
    def ema(self, window: int = 20) -> np.ndarray:
        """Exponential Moving Average."""
        alpha = 2 / (window + 1)
        ema = np.zeros(self.n)
        ema[0] = self.prices[0]
        
        for i in range(1, self.n):
            ema[i] = alpha * self.prices[i] + (1 - alpha) * ema[i - 1]
        
        return ema
    
    def rsi(self, window: int = 14) -> np.ndarray:
        """
        Relative Strength Index.
        
        RSI = 100 - 100 / (1 + RS)
        RS = Average Gain / Average Loss
        """
        rsi = np.zeros(self.n)
        
        # Price changes
        delta = np.diff(self.prices, prepend=self.prices[0])
        
        gains = np.where(delta > 0, delta, 0)
        losses = np.where(delta < 0, -delta, 0)
        
        avg_gain = np.zeros(self.n)
        avg_loss = np.zeros(self.n)
        
        # Initial average
        avg_gain[window] = np.mean(gains[1:window + 1])
        avg_loss[window] = np.mean(losses[1:window + 1])
        
        # Smoothed averages
        for i in range(window + 1, self.n):
            avg_gain[i] = (avg_gain[i - 1] * (window - 1) + gains[i]) / window
            avg_loss[i] = (avg_loss[i - 1] * (window - 1) + losses[i]) / window
        
        # RSI
        rs = np.divide(avg_gain, avg_loss, where=avg_loss != 0, out=np.ones_like(avg_gain))
        rsi = 100 - 100 / (1 + rs)
        rsi[:window] = 50  # Default
        
        return rsi
    
    def macd(self, fast: int = 12, slow: int = 26, signal: int = 9) -> Dict[str, np.ndarray]:
        """
        Moving Average Convergence Divergence.
        
        MACD Line = EMA(fast) - EMA(slow)
        Signal Line = EMA(MACD Line, signal)
        Histogram = MACD Line - Signal Line
        """
        ema_fast = self.ema(fast)
        ema_slow = self.ema(slow)
        
        macd_line = ema_fast - ema_slow
        
        # Signal line (EMA of MACD)
        alpha = 2 / (signal + 1)
        signal_line = np.zeros(self.n)
        signal_line[0] = macd_line[0]
        
        for i in range(1, self.n):
            signal_line[i] = alpha * macd_line[i] + (1 - alpha) * signal_line[i - 1]
        
        histogram = macd_line - signal_line
        
        return {
            'macd': macd_line,
            'signal': signal_line,
            'histogram': histogram
        }
    
    def bollinger_bands(self, window: int = 20, num_std: float = 2.0) -> Dict[str, np.ndarray]:
        """
        Bollinger Bands.
        
        Middle = SMA(window)
        Upper = Middle + num_std * std
        Lower = Middle - num_std * std
        """
        middle = self.sma(window)
        
        std = np.zeros(self.n)
        for i in range(window - 1, self.n):
            std[i] = np.std(self.prices[i - window + 1:i + 1])
        
        upper = middle + num_std * std
        lower = middle - num_std * std
        
        # %B indicator
        pct_b = np.divide(self.prices - lower, upper - lower, 
                         where=(upper - lower) != 0, 
                         out=np.ones_like(self.prices) * 0.5)
        
        return {
            'middle': middle,
            'upper': upper,
            'lower': lower,
            'pct_b': pct_b,
            'bandwidth': (upper - lower) / middle
        }
    
    def atr(self, window: int = 14, high: Optional[np.ndarray] = None,
            low: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Average True Range.
        
        TR = max(high - low, |high - prev_close|, |low - prev_close|)
        ATR = SMA(TR, window)
        """
        if high is None:
            high = self.prices * 1.01  # Approximate
        if low is None:
            low = self.prices * 0.99
            
        high = np.asarray(high)
        low = np.asarray(low)
        
        tr = np.zeros(self.n)
        tr[0] = high[0] - low[0]
        
        for i in range(1, self.n):
            tr[i] = max(
                high[i] - low[i],
                abs(high[i] - self.prices[i - 1]),
                abs(low[i] - self.prices[i - 1])
            )
        
        atr = np.zeros(self.n)
        atr[window - 1] = np.mean(tr[:window])
        
        for i in range(window, self.n):
            atr[i] = (atr[i - 1] * (window - 1) + tr[i]) / window
        
        return atr
    
    def realized_volatility(self, window: int = 20) -> np.ndarray:
        """
        Realized volatility (rolling standard deviation of returns).
        
        σ = sqrt(252) * std(returns)  # Annualized
        """
        log_ret = self.log_returns()
        
        vol = np.zeros(self.n)
        for i in range(window - 1, self.n):
            vol[i] = np.std(log_ret[i - window + 1:i + 1]) * np.sqrt(252)
        
        return vol
    
    def momentum(self, window: int = 20) -> np.ndarray:
        """
        Price momentum (return over window).
        """
        mom = np.zeros(self.n)
        mom[window:] = (self.prices[window:] - self.prices[:-window]) / self.prices[:-window]
        return mom
    
    def rate_of_change(self, window: int = 10) -> np.ndarray:
        """
        Rate of Change (percentage change over window).
        """
        return self.momentum(window) * 100
    
    def obv(self) -> np.ndarray:
        """
        On-Balance Volume.
        
        OBV increases when close > prev_close, decreases otherwise.
        """
        if self.volume is None:
            raise ValueError("Volume data required for OBV")
        
        obv = np.zeros(self.n)
        
        for i in range(1, self.n):
            if self.prices[i] > self.prices[i - 1]:
                obv[i] = obv[i - 1] + self.volume[i]
            elif self.prices[i] < self.prices[i - 1]:
                obv[i] = obv[i - 1] - self.volume[i]
            else:
                obv[i] = obv[i - 1]
        
        return obv
    
    def compute_all(self, windows: List[int] = [5, 10, 20, 60]) -> Dict[str, np.ndarray]:
        """
        Compute all features for multiple windows.
        
        Returns dictionary of feature arrays.
        """
        features = {}
        
        # Returns
        for w in [1, 5, 20]:
            features[f'ret_{w}d'] = self.returns(w)
            features[f'log_ret_{w}d'] = self.log_returns(w)
        
        # Moving averages
        for w in windows:
            features[f'sma_{w}'] = self.sma(w)
            features[f'ema_{w}'] = self.ema(w)
            features[f'price_to_sma_{w}'] = self.prices / self.sma(w) - 1
        
        # Technical indicators
        features['rsi_14'] = self.rsi(14)
        features['rsi_7'] = self.rsi(7)
        
        macd = self.macd()
        features['macd'] = macd['macd']
        features['macd_signal'] = macd['signal']
        features['macd_hist'] = macd['histogram']
        
        bb = self.bollinger_bands(20)
        features['bb_pct_b'] = bb['pct_b']
        features['bb_bandwidth'] = bb['bandwidth']
        
        # Volatility
        for w in [10, 20, 60]:
            features[f'vol_{w}'] = self.realized_volatility(w)
        
        # Momentum
        for w in [5, 10, 20]:
            features[f'mom_{w}'] = self.momentum(w)
        
        return features


def create_features(prices: np.ndarray, 
                   volume: Optional[np.ndarray] = None,
                   target_horizon: int = 1,
                   include_target: bool = True) -> Dict[str, np.ndarray]:
    """
    Create feature matrix and target for ML models.
    
    Parameters
    ----------
    prices : np.ndarray
        Price series
    volume : np.ndarray, optional
        Volume series
    target_horizon : int
        Periods ahead for target return
    include_target : bool
        Whether to include target variable
        
    Returns
    -------
    dict
        'X': Feature matrix (n_samples, n_features)
        'y': Target variable (if include_target)
        'feature_names': List of feature names
    """
    tf = TechnicalFeatures(prices, volume)
    features = tf.compute_all()
    
    feature_names = list(features.keys())
    n = len(prices)
    n_features = len(feature_names)
    
    X = np.column_stack([features[name] for name in feature_names])
    
    result = {
        'X': X,
        'feature_names': feature_names
    }
    
    if include_target:
        # Forward return as target
        y = np.zeros(n)
        y[:-target_horizon] = (prices[target_horizon:] - prices[:-target_horizon]) / prices[:-target_horizon]
        result['y'] = y
    
    return result


def create_lagged_features(data: np.ndarray, lags: List[int]) -> np.ndarray:
    """
    Create lagged features from time series.
    
    Parameters
    ----------
    data : np.ndarray
        Input data (n_samples,) or (n_samples, n_features)
    lags : List[int]
        List of lags to include
        
    Returns
    -------
    np.ndarray
        Lagged feature matrix
    """
    data = np.atleast_2d(data)
    if data.shape[0] == 1:
        data = data.T
    
    n_samples, n_features = data.shape
    n_lags = len(lags)
    max_lag = max(lags)
    
    output = np.zeros((n_samples, n_features * n_lags))
    
    for i, lag in enumerate(lags):
        output[lag:, i * n_features:(i + 1) * n_features] = data[:-lag or None]
    
    return output


def normalize_features(X: np.ndarray, method: str = 'zscore',
                       window: Optional[int] = None) -> np.ndarray:
    """
    Normalize features.
    
    Parameters
    ----------
    X : np.ndarray
        Feature matrix
    method : str
        'zscore': (x - mean) / std
        'minmax': (x - min) / (max - min)
        'robust': (x - median) / IQR
    window : int, optional
        Use rolling window (prevents lookahead)
        
    Returns
    -------
    np.ndarray
        Normalized features
    """
    X = np.asarray(X)
    
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    
    n, p = X.shape
    X_norm = np.zeros_like(X)
    
    if window is None:
        # Use full sample (okay for cross-sectional)
        if method == 'zscore':
            mean = np.nanmean(X, axis=0)
            std = np.nanstd(X, axis=0)
            std[std == 0] = 1
            X_norm = (X - mean) / std
        elif method == 'minmax':
            xmin = np.nanmin(X, axis=0)
            xmax = np.nanmax(X, axis=0)
            range_ = xmax - xmin
            range_[range_ == 0] = 1
            X_norm = (X - xmin) / range_
        elif method == 'robust':
            median = np.nanmedian(X, axis=0)
            q75 = np.nanpercentile(X, 75, axis=0)
            q25 = np.nanpercentile(X, 25, axis=0)
            iqr = q75 - q25
            iqr[iqr == 0] = 1
            X_norm = (X - median) / iqr
    else:
        # Rolling window (prevents lookahead)
        for i in range(window, n):
            window_data = X[i - window:i]
            
            if method == 'zscore':
                mean = np.nanmean(window_data, axis=0)
                std = np.nanstd(window_data, axis=0)
                std[std == 0] = 1
                X_norm[i] = (X[i] - mean) / std
            elif method == 'minmax':
                xmin = np.nanmin(window_data, axis=0)
                xmax = np.nanmax(window_data, axis=0)
                range_ = xmax - xmin
                range_[range_ == 0] = 1
                X_norm[i] = (X[i] - xmin) / range_
    
    return X_norm
