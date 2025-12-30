"""
Monte Carlo Option Pricing
==========================

Implementation of Monte Carlo simulation methods for option pricing,
including variance reduction techniques.

Monte Carlo Simulation:
1. Simulate many possible price paths for the underlying asset
2. Calculate the option payoff for each path
3. Average the payoffs and discount to present value

Geometric Brownian Motion (GBM):
    dS = μS·dt + σS·dW

    Discretized: S(t+Δt) = S(t) · exp((μ - σ²/2)Δt + σ√Δt·Z)
    where Z ~ N(0,1)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple, List
from enum import Enum
from numba import jit, prange
import warnings


class OptionStyle(Enum):
    """Option exercise style."""
    EUROPEAN = "european"
    AMERICAN = "american"
    ASIAN = "asian"
    BARRIER = "barrier"
    LOOKBACK = "lookback"


class VarianceReduction(Enum):
    """Variance reduction technique."""
    NONE = "none"
    ANTITHETIC = "antithetic"
    CONTROL_VARIATE = "control_variate"
    IMPORTANCE_SAMPLING = "importance_sampling"


@dataclass
class MonteCarloPricer:
    """
    Monte Carlo option pricer with various exotic options and variance reduction.
    
    Parameters
    ----------
    S : float
        Current stock price
    K : float
        Strike price
    T : float
        Time to expiration in years
    r : float
        Risk-free interest rate
    sigma : float
        Volatility
    n_simulations : int
        Number of Monte Carlo simulations
    n_steps : int
        Number of time steps per simulation
    seed : Optional[int]
        Random seed for reproducibility
    
    Examples
    --------
    >>> pricer = MonteCarloPricer(S=100, K=105, T=1.0, r=0.05, sigma=0.2)
    >>> price, std_err = pricer.price_european_call()
    >>> print(f"Price: ${price:.2f} ± ${1.96*std_err:.2f}")
    """
    
    S: float
    K: float
    T: float
    r: float
    sigma: float
    n_simulations: int = 100_000
    n_steps: int = 252  # Daily steps for 1 year
    seed: Optional[int] = None
    q: float = 0.0  # Dividend yield
    
    _rng: np.random.Generator = field(init=False, repr=False)
    
    def __post_init__(self):
        """Initialize random generator."""
        self._rng = np.random.default_rng(self.seed)
    
    def _generate_paths(
        self, 
        variance_reduction: VarianceReduction = VarianceReduction.NONE
    ) -> np.ndarray:
        """
        Generate simulated price paths using GBM.
        
        Returns
        -------
        np.ndarray
            Array of shape (n_simulations, n_steps + 1)
        """
        dt = self.T / self.n_steps
        drift = (self.r - self.q - 0.5 * self.sigma**2) * dt
        vol = self.sigma * np.sqrt(dt)
        
        # Generate random increments
        Z = self._rng.standard_normal((self.n_simulations, self.n_steps))
        
        if variance_reduction == VarianceReduction.ANTITHETIC:
            # Use antithetic variates
            Z = np.vstack([Z, -Z])
        
        # Build price paths
        log_returns = drift + vol * Z
        log_paths = np.zeros((log_returns.shape[0], self.n_steps + 1))
        log_paths[:, 0] = np.log(self.S)
        log_paths[:, 1:] = log_returns.cumsum(axis=1) + np.log(self.S)
        
        return np.exp(log_paths)
    
    def price_european_call(
        self,
        variance_reduction: VarianceReduction = VarianceReduction.ANTITHETIC
    ) -> Tuple[float, float]:
        """
        Price a European call option.
        
        Returns
        -------
        Tuple[float, float]
            (price, standard_error)
        """
        paths = self._generate_paths(variance_reduction)
        final_prices = paths[:, -1]
        
        # Calculate payoffs
        payoffs = np.maximum(final_prices - self.K, 0)
        
        # Discount to present value
        discount = np.exp(-self.r * self.T)
        discounted_payoffs = discount * payoffs
        
        price = discounted_payoffs.mean()
        std_err = discounted_payoffs.std() / np.sqrt(len(payoffs))
        
        return price, std_err
    
    def price_european_put(
        self,
        variance_reduction: VarianceReduction = VarianceReduction.ANTITHETIC
    ) -> Tuple[float, float]:
        """
        Price a European put option.
        
        Returns
        -------
        Tuple[float, float]
            (price, standard_error)
        """
        paths = self._generate_paths(variance_reduction)
        final_prices = paths[:, -1]
        
        payoffs = np.maximum(self.K - final_prices, 0)
        discount = np.exp(-self.r * self.T)
        discounted_payoffs = discount * payoffs
        
        price = discounted_payoffs.mean()
        std_err = discounted_payoffs.std() / np.sqrt(len(payoffs))
        
        return price, std_err
    
    def price_asian_call(
        self,
        averaging: str = 'arithmetic'
    ) -> Tuple[float, float]:
        """
        Price an Asian call option (average price option).
        
        Parameters
        ----------
        averaging : str
            'arithmetic' or 'geometric'
        
        Returns
        -------
        Tuple[float, float]
            (price, standard_error)
        """
        paths = self._generate_paths(VarianceReduction.ANTITHETIC)
        
        if averaging == 'arithmetic':
            average_prices = paths.mean(axis=1)
        else:  # geometric
            average_prices = np.exp(np.log(paths).mean(axis=1))
        
        payoffs = np.maximum(average_prices - self.K, 0)
        discount = np.exp(-self.r * self.T)
        discounted_payoffs = discount * payoffs
        
        price = discounted_payoffs.mean()
        std_err = discounted_payoffs.std() / np.sqrt(len(payoffs))
        
        return price, std_err
    
    def price_barrier_call(
        self,
        barrier: float,
        barrier_type: str = 'down-and-out'
    ) -> Tuple[float, float]:
        """
        Price a barrier option.
        
        Parameters
        ----------
        barrier : float
            Barrier level
        barrier_type : str
            'down-and-out', 'down-and-in', 'up-and-out', 'up-and-in'
        
        Returns
        -------
        Tuple[float, float]
            (price, standard_error)
        """
        paths = self._generate_paths(VarianceReduction.ANTITHETIC)
        final_prices = paths[:, -1]
        
        # Check barrier crossing
        if 'down' in barrier_type:
            crossed = (paths.min(axis=1) <= barrier)
        else:  # up
            crossed = (paths.max(axis=1) >= barrier)
        
        # Calculate payoffs
        payoffs = np.maximum(final_prices - self.K, 0)
        
        if 'out' in barrier_type:
            payoffs[crossed] = 0
        else:  # in
            payoffs[~crossed] = 0
        
        discount = np.exp(-self.r * self.T)
        discounted_payoffs = discount * payoffs
        
        price = discounted_payoffs.mean()
        std_err = discounted_payoffs.std() / np.sqrt(len(payoffs))
        
        return price, std_err
    
    def price_lookback_call(self, floating_strike: bool = True) -> Tuple[float, float]:
        """
        Price a lookback option.
        
        Parameters
        ----------
        floating_strike : bool
            If True, strike is minimum price observed (floating strike)
            If False, strike is fixed K (fixed strike)
        
        Returns
        -------
        Tuple[float, float]
            (price, standard_error)
        """
        paths = self._generate_paths(VarianceReduction.ANTITHETIC)
        final_prices = paths[:, -1]
        min_prices = paths.min(axis=1)
        max_prices = paths.max(axis=1)
        
        if floating_strike:
            # Floating strike: payoff = S_T - min(S)
            payoffs = final_prices - min_prices
        else:
            # Fixed strike: payoff = max(S) - K
            payoffs = np.maximum(max_prices - self.K, 0)
        
        discount = np.exp(-self.r * self.T)
        discounted_payoffs = discount * payoffs
        
        price = discounted_payoffs.mean()
        std_err = discounted_payoffs.std() / np.sqrt(len(payoffs))
        
        return price, std_err
    
    def price_digital_call(self, payout: float = 1.0) -> Tuple[float, float]:
        """
        Price a digital (binary) call option.
        
        Pays fixed amount if S_T > K, otherwise 0.
        
        Parameters
        ----------
        payout : float
            Fixed payout amount
        
        Returns
        -------
        Tuple[float, float]
            (price, standard_error)
        """
        paths = self._generate_paths(VarianceReduction.ANTITHETIC)
        final_prices = paths[:, -1]
        
        payoffs = np.where(final_prices > self.K, payout, 0)
        discount = np.exp(-self.r * self.T)
        discounted_payoffs = discount * payoffs
        
        price = discounted_payoffs.mean()
        std_err = discounted_payoffs.std() / np.sqrt(len(payoffs))
        
        return price, std_err
    
    def price_custom(
        self,
        payoff_func: Callable[[np.ndarray], np.ndarray]
    ) -> Tuple[float, float]:
        """
        Price an option with custom payoff function.
        
        Parameters
        ----------
        payoff_func : Callable
            Function that takes paths array and returns payoffs
        
        Returns
        -------
        Tuple[float, float]
            (price, standard_error)
        
        Example
        -------
        >>> # Cliquet option
        >>> def cliquet_payoff(paths):
        ...     returns = paths[:, 1:] / paths[:, :-1] - 1
        ...     capped_returns = np.clip(returns, -0.05, 0.10)
        ...     return np.maximum(capped_returns.sum(axis=1), 0)
        >>> price, err = pricer.price_custom(cliquet_payoff)
        """
        paths = self._generate_paths(VarianceReduction.ANTITHETIC)
        payoffs = payoff_func(paths)
        
        discount = np.exp(-self.r * self.T)
        discounted_payoffs = discount * payoffs
        
        price = discounted_payoffs.mean()
        std_err = discounted_payoffs.std() / np.sqrt(len(payoffs))
        
        return price, std_err
    
    def calculate_greeks(self, option_type: str = 'call') -> dict:
        """
        Calculate Greeks using bump-and-revalue method.
        
        Returns
        -------
        dict
            Dictionary with Greek values and standard errors
        """
        bump_S = 0.01 * self.S
        bump_sigma = 0.01
        bump_r = 0.0001
        bump_T = 1/365
        
        # Base price
        if option_type == 'call':
            base_price, _ = self.price_european_call()
        else:
            base_price, _ = self.price_european_put()
        
        # Delta
        pricer_up = MonteCarloPricer(
            self.S + bump_S, self.K, self.T, self.r, self.sigma,
            self.n_simulations, self.n_steps, self.seed
        )
        pricer_down = MonteCarloPricer(
            self.S - bump_S, self.K, self.T, self.r, self.sigma,
            self.n_simulations, self.n_steps, self.seed
        )
        
        if option_type == 'call':
            price_up, _ = pricer_up.price_european_call()
            price_down, _ = pricer_down.price_european_call()
        else:
            price_up, _ = pricer_up.price_european_put()
            price_down, _ = pricer_down.price_european_put()
        
        delta = (price_up - price_down) / (2 * bump_S)
        gamma = (price_up - 2 * base_price + price_down) / (bump_S**2)
        
        # Vega
        pricer_vol_up = MonteCarloPricer(
            self.S, self.K, self.T, self.r, self.sigma + bump_sigma,
            self.n_simulations, self.n_steps, self.seed
        )
        if option_type == 'call':
            price_vol_up, _ = pricer_vol_up.price_european_call()
        else:
            price_vol_up, _ = pricer_vol_up.price_european_put()
        
        vega = (price_vol_up - base_price) / bump_sigma
        
        return {
            'delta': delta,
            'gamma': gamma,
            'vega': vega,
            'base_price': base_price,
        }


# ==================== Optimized Numba Functions ====================

@jit(nopython=True, parallel=True, cache=True)
def _monte_carlo_european_call_numba(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_simulations: int,
    n_steps: int
) -> Tuple[float, float]:
    """
    Highly optimized Monte Carlo using Numba parallel JIT.
    
    This version is ~100x faster than pure Python.
    """
    dt = T / n_steps
    drift = (r - 0.5 * sigma**2) * dt
    vol = sigma * np.sqrt(dt)
    discount = np.exp(-r * T)
    
    payoffs = np.zeros(n_simulations)
    
    for i in prange(n_simulations):
        S_t = S
        for _ in range(n_steps):
            Z = np.random.randn()
            S_t = S_t * np.exp(drift + vol * Z)
        
        payoffs[i] = max(S_t - K, 0) * discount
    
    price = payoffs.mean()
    std_err = payoffs.std() / np.sqrt(n_simulations)
    
    return price, std_err


def price_european_call_fast(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_simulations: int = 1_000_000
) -> Tuple[float, float]:
    """
    Fast Monte Carlo pricing using Numba JIT compilation.
    
    Parameters
    ----------
    S, K, T, r, sigma : float
        Standard option parameters
    n_simulations : int
        Number of simulations (can use millions)
    
    Returns
    -------
    Tuple[float, float]
        (price, standard_error)
    
    Example
    -------
    >>> price, err = price_european_call_fast(100, 105, 1.0, 0.05, 0.2, 10_000_000)
    >>> print(f"Price: ${price:.4f} ± ${1.96*err:.4f}")
    """
    return _monte_carlo_european_call_numba(S, K, T, r, sigma, n_simulations, 252)
