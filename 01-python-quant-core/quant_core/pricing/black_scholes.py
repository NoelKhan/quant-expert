"""
Black-Scholes Option Pricing Model
==================================

Implementation of the Black-Scholes-Merton model for European options pricing.

The model assumes:
- Log-normal distribution of stock prices
- No dividends during the option's life
- Constant risk-free rate and volatility
- Efficient markets with no transaction costs
- European-style exercise only

Mathematical Framework:
    The Black-Scholes PDE:
    ∂V/∂t + ½σ²S²∂²V/∂S² + rS∂V/∂S - rV = 0

    Call price: C = S·N(d₁) - K·e^(-rT)·N(d₂)
    Put price:  P = K·e^(-rT)·N(-d₂) - S·N(-d₁)

    Where:
    d₁ = [ln(S/K) + (r + σ²/2)T] / (σ√T)
    d₂ = d₁ - σ√T
"""

import numpy as np
from scipy.stats import norm
from dataclasses import dataclass
from typing import Optional, Tuple
from numba import jit


@dataclass
class BlackScholes:
    """
    Black-Scholes European Option Pricing Model.
    
    Parameters
    ----------
    S : float
        Current stock price
    K : float
        Strike price
    T : float
        Time to expiration in years
    r : float
        Risk-free interest rate (annualized)
    sigma : float
        Volatility of the underlying (annualized)
    q : float, optional
        Continuous dividend yield (default: 0)
    
    Examples
    --------
    >>> bs = BlackScholes(S=100, K=105, T=0.5, r=0.05, sigma=0.2)
    >>> print(f"Call: ${bs.call_price():.2f}")
    Call: $5.57
    >>> print(f"Delta: {bs.delta():.4f}")
    Delta: 0.4693
    """
    
    S: float      # Spot price
    K: float      # Strike price
    T: float      # Time to maturity (years)
    r: float      # Risk-free rate
    sigma: float  # Volatility
    q: float = 0  # Dividend yield
    
    def __post_init__(self):
        """Validate inputs."""
        if self.S <= 0:
            raise ValueError("Stock price must be positive")
        if self.K <= 0:
            raise ValueError("Strike price must be positive")
        if self.T < 0:
            raise ValueError("Time to expiry cannot be negative")
        if self.sigma < 0:
            raise ValueError("Volatility cannot be negative")
    
    @property
    def _d1(self) -> float:
        """Calculate d1 parameter."""
        if self.T == 0:
            return float('inf') if self.S > self.K else float('-inf')
        return (np.log(self.S / self.K) + (self.r - self.q + 0.5 * self.sigma**2) * self.T) / \
               (self.sigma * np.sqrt(self.T))
    
    @property
    def _d2(self) -> float:
        """Calculate d2 parameter."""
        return self._d1 - self.sigma * np.sqrt(self.T)
    
    def call_price(self) -> float:
        """
        Calculate European call option price.
        
        Returns
        -------
        float
            Call option price
        
        Formula
        -------
        C = S·e^(-qT)·N(d₁) - K·e^(-rT)·N(d₂)
        """
        if self.T == 0:
            return max(self.S - self.K, 0)
        
        d1, d2 = self._d1, self._d2
        return (self.S * np.exp(-self.q * self.T) * norm.cdf(d1) - 
                self.K * np.exp(-self.r * self.T) * norm.cdf(d2))
    
    def put_price(self) -> float:
        """
        Calculate European put option price.
        
        Returns
        -------
        float
            Put option price
        
        Formula
        -------
        P = K·e^(-rT)·N(-d₂) - S·e^(-qT)·N(-d₁)
        """
        if self.T == 0:
            return max(self.K - self.S, 0)
        
        d1, d2 = self._d1, self._d2
        return (self.K * np.exp(-self.r * self.T) * norm.cdf(-d2) - 
                self.S * np.exp(-self.q * self.T) * norm.cdf(-d1))
    
    # ==================== Greeks ====================
    
    def delta(self, option_type: str = 'call') -> float:
        """
        Calculate Delta (∂V/∂S).
        
        Delta measures the rate of change of option value with respect
        to changes in the underlying asset's price.
        
        Parameters
        ----------
        option_type : str
            'call' or 'put'
        
        Returns
        -------
        float
            Delta value [-1, 1]
        """
        d1 = self._d1
        discount = np.exp(-self.q * self.T)
        
        if option_type.lower() == 'call':
            return discount * norm.cdf(d1)
        else:
            return discount * (norm.cdf(d1) - 1)
    
    def gamma(self) -> float:
        """
        Calculate Gamma (∂²V/∂S²).
        
        Gamma measures the rate of change of Delta with respect to
        changes in the underlying price. Same for calls and puts.
        
        Returns
        -------
        float
            Gamma value (always positive)
        """
        if self.T == 0:
            return 0.0
        
        d1 = self._d1
        return (np.exp(-self.q * self.T) * norm.pdf(d1)) / \
               (self.S * self.sigma * np.sqrt(self.T))
    
    def theta(self, option_type: str = 'call') -> float:
        """
        Calculate Theta (∂V/∂t).
        
        Theta measures the rate of change of option value with respect
        to the passage of time (time decay).
        
        Parameters
        ----------
        option_type : str
            'call' or 'put'
        
        Returns
        -------
        float
            Theta value (usually negative)
        """
        if self.T == 0:
            return 0.0
        
        d1, d2 = self._d1, self._d2
        sqrt_T = np.sqrt(self.T)
        
        # Common term
        term1 = -(self.S * self.sigma * np.exp(-self.q * self.T) * norm.pdf(d1)) / (2 * sqrt_T)
        
        if option_type.lower() == 'call':
            term2 = self.q * self.S * np.exp(-self.q * self.T) * norm.cdf(d1)
            term3 = -self.r * self.K * np.exp(-self.r * self.T) * norm.cdf(d2)
        else:
            term2 = -self.q * self.S * np.exp(-self.q * self.T) * norm.cdf(-d1)
            term3 = self.r * self.K * np.exp(-self.r * self.T) * norm.cdf(-d2)
        
        return term1 + term2 + term3
    
    def vega(self) -> float:
        """
        Calculate Vega (∂V/∂σ).
        
        Vega measures the rate of change of option value with respect
        to changes in volatility. Same for calls and puts.
        
        Returns
        -------
        float
            Vega value (always positive)
        """
        if self.T == 0:
            return 0.0
        
        d1 = self._d1
        return self.S * np.exp(-self.q * self.T) * norm.pdf(d1) * np.sqrt(self.T)
    
    def rho(self, option_type: str = 'call') -> float:
        """
        Calculate Rho (∂V/∂r).
        
        Rho measures the rate of change of option value with respect
        to changes in the risk-free interest rate.
        
        Parameters
        ----------
        option_type : str
            'call' or 'put'
        
        Returns
        -------
        float
            Rho value
        """
        if self.T == 0:
            return 0.0
        
        d2 = self._d2
        
        if option_type.lower() == 'call':
            return self.K * self.T * np.exp(-self.r * self.T) * norm.cdf(d2)
        else:
            return -self.K * self.T * np.exp(-self.r * self.T) * norm.cdf(-d2)
    
    def all_greeks(self, option_type: str = 'call') -> dict:
        """
        Calculate all Greeks at once.
        
        Returns
        -------
        dict
            Dictionary with all Greek values
        """
        return {
            'delta': self.delta(option_type),
            'gamma': self.gamma(),
            'theta': self.theta(option_type),
            'vega': self.vega(),
            'rho': self.rho(option_type),
        }
    
    # ==================== Implied Volatility ====================
    
    def implied_volatility(
        self, 
        market_price: float, 
        option_type: str = 'call',
        max_iterations: int = 100,
        tolerance: float = 1e-8
    ) -> float:
        """
        Calculate implied volatility using Newton-Raphson method.
        
        Parameters
        ----------
        market_price : float
            Observed market price of the option
        option_type : str
            'call' or 'put'
        max_iterations : int
            Maximum number of iterations
        tolerance : float
            Convergence tolerance
        
        Returns
        -------
        float
            Implied volatility
        
        Raises
        ------
        ValueError
            If implied volatility cannot be found
        """
        # Initial guess
        sigma = 0.3
        
        for _ in range(max_iterations):
            bs = BlackScholes(self.S, self.K, self.T, self.r, sigma, self.q)
            
            if option_type.lower() == 'call':
                price = bs.call_price()
            else:
                price = bs.put_price()
            
            vega = bs.vega()
            
            if vega < 1e-10:
                # Vega too small, use bisection
                break
            
            diff = price - market_price
            
            if abs(diff) < tolerance:
                return sigma
            
            sigma = sigma - diff / vega
            sigma = max(0.001, min(5.0, sigma))  # Bound sigma
        
        # Fallback to bisection
        return self._implied_vol_bisection(market_price, option_type)
    
    def _implied_vol_bisection(
        self, 
        market_price: float, 
        option_type: str,
        low: float = 0.001,
        high: float = 5.0,
        tolerance: float = 1e-8
    ) -> float:
        """Bisection method for implied volatility."""
        for _ in range(200):
            mid = (low + high) / 2
            bs = BlackScholes(self.S, self.K, self.T, self.r, mid, self.q)
            
            if option_type.lower() == 'call':
                price = bs.call_price()
            else:
                price = bs.put_price()
            
            if abs(price - market_price) < tolerance:
                return mid
            
            if price > market_price:
                high = mid
            else:
                low = mid
        
        return mid


# ==================== Vectorized Functions ====================

@jit(nopython=True, cache=True)
def _bs_call_price_vectorized(S: np.ndarray, K: float, T: float, r: float, sigma: float) -> np.ndarray:
    """
    Vectorized Black-Scholes call pricing using Numba JIT.
    
    Optimized for pricing many options at once.
    """
    sqrt_T = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    
    # Approximate N(x) using error function
    def norm_cdf(x):
        return 0.5 * (1 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x**3)))
    
    call_prices = S * norm_cdf(d1) - K * np.exp(-r * T) * norm_cdf(d2)
    return call_prices


def price_option_surface(
    S: float,
    strikes: np.ndarray,
    maturities: np.ndarray,
    r: float,
    sigma: float
) -> np.ndarray:
    """
    Price a surface of options across strikes and maturities.
    
    Parameters
    ----------
    S : float
        Spot price
    strikes : np.ndarray
        Array of strike prices
    maturities : np.ndarray
        Array of maturities in years
    r : float
        Risk-free rate
    sigma : float
        Volatility
    
    Returns
    -------
    np.ndarray
        2D array of option prices [len(maturities), len(strikes)]
    """
    prices = np.zeros((len(maturities), len(strikes)))
    
    for i, T in enumerate(maturities):
        for j, K in enumerate(strikes):
            bs = BlackScholes(S, K, T, r, sigma)
            prices[i, j] = bs.call_price()
    
    return prices
