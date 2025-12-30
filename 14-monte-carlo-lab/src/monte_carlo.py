"""
Advanced Monte Carlo Methods

Variance reduction, quasi-Monte Carlo, and advanced simulation techniques.
"""

import numpy as np
from scipy.stats import norm
from typing import Tuple, Callable, Optional
from dataclasses import dataclass


@dataclass
class MCResult:
    """Monte Carlo result with statistics."""
    value: float
    std_error: float
    n_paths: int
    confidence_interval: Tuple[float, float]


# ============================================================
# VARIANCE REDUCTION TECHNIQUES
# ============================================================

def antithetic_variates(
    payoff_func: Callable,
    n_paths: int,
    **params
) -> MCResult:
    """
    Monte Carlo with antithetic variates.
    
    For each random draw Z, also use -Z.
    Reduces variance when payoff is monotonic in Z.
    
    Parameters
    ----------
    payoff_func : callable
        Function that takes (Z, **params) and returns payoff
    n_paths : int
        Number of path pairs
    **params : dict
        Parameters for payoff function
        
    Returns
    -------
    MCResult
        Estimate with statistics
    """
    Z = np.random.normal(size=n_paths)
    
    # Evaluate for Z and -Z
    payoffs_1 = payoff_func(Z, **params)
    payoffs_2 = payoff_func(-Z, **params)
    
    # Average of antithetic pair
    payoffs = (payoffs_1 + payoffs_2) / 2
    
    value = np.mean(payoffs)
    std_error = np.std(payoffs) / np.sqrt(n_paths)
    ci = (value - 1.96 * std_error, value + 1.96 * std_error)
    
    return MCResult(value, std_error, n_paths * 2, ci)


def control_variates(
    payoffs: np.ndarray,
    control: np.ndarray,
    control_mean: float
) -> MCResult:
    """
    Control variates variance reduction.
    
    Y_cv = Y - β(X - E[X])
    
    Parameters
    ----------
    payoffs : array
        Primary payoffs to estimate
    control : array
        Control variate values
    control_mean : float
        Known expectation of control
        
    Returns
    -------
    MCResult
        Adjusted estimate
    """
    n = len(payoffs)
    
    # Optimal beta
    cov = np.cov(payoffs, control)[0, 1]
    var_control = np.var(control)
    beta = cov / var_control if var_control > 0 else 0
    
    # Adjusted payoffs
    adjusted = payoffs - beta * (control - control_mean)
    
    value = np.mean(adjusted)
    std_error = np.std(adjusted) / np.sqrt(n)
    ci = (value - 1.96 * std_error, value + 1.96 * std_error)
    
    return MCResult(value, std_error, n, ci)


def importance_sampling(
    payoff_func: Callable,
    target_mean: float,
    n_paths: int,
    **params
) -> MCResult:
    """
    Importance sampling for rare event simulation.
    
    Shift the sampling distribution to sample more from
    important regions.
    
    Parameters
    ----------
    payoff_func : callable
        Payoff function
    target_mean : float
        Mean shift for importance distribution
    n_paths : int
        Number of paths
    **params : dict
        Additional parameters
        
    Returns
    -------
    MCResult
        Importance-sampled estimate
    """
    # Sample from shifted distribution
    Z = np.random.normal(loc=target_mean, size=n_paths)
    
    # Likelihood ratio (Radon-Nikodym derivative)
    likelihood_ratio = np.exp(-target_mean * Z + 0.5 * target_mean**2)
    
    # Weighted payoffs
    raw_payoffs = payoff_func(Z, **params)
    weighted_payoffs = raw_payoffs * likelihood_ratio
    
    value = np.mean(weighted_payoffs)
    std_error = np.std(weighted_payoffs) / np.sqrt(n_paths)
    ci = (value - 1.96 * std_error, value + 1.96 * std_error)
    
    return MCResult(value, std_error, n_paths, ci)


def stratified_sampling(
    payoff_func: Callable,
    n_strata: int,
    samples_per_stratum: int,
    **params
) -> MCResult:
    """
    Stratified sampling for variance reduction.
    
    Divide [0,1] into strata and sample uniformly within each.
    
    Parameters
    ----------
    payoff_func : callable
        Payoff function
    n_strata : int
        Number of strata
    samples_per_stratum : int
        Samples per stratum
    **params : dict
        Additional parameters
        
    Returns
    -------
    MCResult
        Stratified estimate
    """
    n_total = n_strata * samples_per_stratum
    payoffs = np.zeros(n_total)
    
    for i in range(n_strata):
        # Sample uniformly within stratum
        u = (i + np.random.uniform(size=samples_per_stratum)) / n_strata
        Z = norm.ppf(u)
        
        idx_start = i * samples_per_stratum
        idx_end = (i + 1) * samples_per_stratum
        payoffs[idx_start:idx_end] = payoff_func(Z, **params)
    
    value = np.mean(payoffs)
    std_error = np.std(payoffs) / np.sqrt(n_total)
    ci = (value - 1.96 * std_error, value + 1.96 * std_error)
    
    return MCResult(value, std_error, n_total, ci)


# ============================================================
# QUASI-MONTE CARLO
# ============================================================

def halton_sequence(n: int, base: int) -> np.ndarray:
    """
    Generate Halton sequence.
    
    Low-discrepancy sequence for QMC.
    
    Parameters
    ----------
    n : int
        Number of points
    base : int
        Prime base
        
    Returns
    -------
    array
        Halton sequence
    """
    sequence = np.zeros(n)
    
    for i in range(1, n + 1):
        f = 1.0
        r = 0.0
        k = i
        
        while k > 0:
            f /= base
            r += f * (k % base)
            k //= base
        
        sequence[i - 1] = r
    
    return sequence


def sobol_like_sequence(n: int, dim: int) -> np.ndarray:
    """
    Generate Sobol-like low-discrepancy sequence.
    
    Simplified implementation for demonstration.
    
    Parameters
    ----------
    n : int
        Number of points
    dim : int
        Dimensions
        
    Returns
    -------
    array
        n x dim sequence
    """
    # Use Halton with different prime bases
    primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37][:dim]
    
    sequence = np.zeros((n, dim))
    for d, p in enumerate(primes):
        sequence[:, d] = halton_sequence(n, p)
    
    return sequence


def quasi_monte_carlo_european(
    S: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    n_paths: int,
    is_call: bool = True
) -> MCResult:
    """
    Quasi-Monte Carlo pricing of European option.
    
    Uses Halton sequence instead of pseudo-random numbers.
    """
    # Generate low-discrepancy sequence
    u = halton_sequence(n_paths, 2)
    Z = norm.ppf(np.clip(u, 1e-10, 1 - 1e-10))
    
    # Simulate terminal prices
    drift = (r - 0.5 * sigma**2) * T
    vol_sqrt_T = sigma * np.sqrt(T)
    S_T = S * np.exp(drift + vol_sqrt_T * Z)
    
    # Payoffs
    if is_call:
        payoffs = np.maximum(S_T - K, 0)
    else:
        payoffs = np.maximum(K - S_T, 0)
    
    # Discount
    discount = np.exp(-r * T)
    discounted_payoffs = discount * payoffs
    
    value = np.mean(discounted_payoffs)
    std_error = np.std(discounted_payoffs) / np.sqrt(n_paths)
    ci = (value - 1.96 * std_error, value + 1.96 * std_error)
    
    return MCResult(value, std_error, n_paths, ci)


# ============================================================
# PATH-DEPENDENT OPTIONS
# ============================================================

def asian_option_mc(
    S: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    n_paths: int,
    n_steps: int,
    is_call: bool = True,
    average_type: str = 'arithmetic'
) -> MCResult:
    """
    Price Asian option using Monte Carlo.
    
    Parameters
    ----------
    S : float
        Spot price
    K : float
        Strike
    r : float
        Risk-free rate
    sigma : float
        Volatility
    T : float
        Time to maturity
    n_paths : int
        Number of paths
    n_steps : int
        Steps for averaging
    is_call : bool
        Call or put
    average_type : str
        'arithmetic' or 'geometric'
        
    Returns
    -------
    MCResult
        Option price estimate
    """
    dt = T / n_steps
    drift = (r - 0.5 * sigma**2) * dt
    vol_sqrt_dt = sigma * np.sqrt(dt)
    
    payoffs = np.zeros(n_paths)
    
    for i in range(n_paths):
        path = [S]
        for _ in range(n_steps):
            Z = np.random.normal()
            path.append(path[-1] * np.exp(drift + vol_sqrt_dt * Z))
        
        # Calculate average
        if average_type == 'arithmetic':
            avg = np.mean(path[1:])
        else:
            avg = np.exp(np.mean(np.log(path[1:])))
        
        # Payoff
        if is_call:
            payoffs[i] = max(avg - K, 0)
        else:
            payoffs[i] = max(K - avg, 0)
    
    # Discount
    discount = np.exp(-r * T)
    discounted = discount * payoffs
    
    value = np.mean(discounted)
    std_error = np.std(discounted) / np.sqrt(n_paths)
    ci = (value - 1.96 * std_error, value + 1.96 * std_error)
    
    return MCResult(value, std_error, n_paths, ci)


def barrier_option_mc(
    S: float,
    K: float,
    H: float,  # Barrier
    r: float,
    sigma: float,
    T: float,
    n_paths: int,
    n_steps: int,
    barrier_type: str = 'down-and-out',
    is_call: bool = True
) -> MCResult:
    """
    Price barrier option using Monte Carlo.
    
    Parameters
    ----------
    S : float
        Spot price
    K : float
        Strike
    H : float
        Barrier level
    r : float
        Risk-free rate
    sigma : float
        Volatility
    T : float
        Time to maturity
    n_paths : int
        Number of paths
    n_steps : int
        Time steps
    barrier_type : str
        'down-and-out', 'down-and-in', 'up-and-out', 'up-and-in'
    is_call : bool
        Call or put
        
    Returns
    -------
    MCResult
        Option price estimate
    """
    dt = T / n_steps
    drift = (r - 0.5 * sigma**2) * dt
    vol_sqrt_dt = sigma * np.sqrt(dt)
    
    payoffs = np.zeros(n_paths)
    
    for i in range(n_paths):
        S_t = S
        barrier_hit = False
        
        for _ in range(n_steps):
            Z = np.random.normal()
            S_t = S_t * np.exp(drift + vol_sqrt_dt * Z)
            
            # Check barrier
            if barrier_type.startswith('down'):
                if S_t <= H:
                    barrier_hit = True
                    break
            else:  # up
                if S_t >= H:
                    barrier_hit = True
                    break
        
        # Determine payoff based on barrier type
        if barrier_type.endswith('out'):
            if not barrier_hit:
                if is_call:
                    payoffs[i] = max(S_t - K, 0)
                else:
                    payoffs[i] = max(K - S_t, 0)
        else:  # in
            if barrier_hit:
                if is_call:
                    payoffs[i] = max(S_t - K, 0)
                else:
                    payoffs[i] = max(K - S_t, 0)
    
    discount = np.exp(-r * T)
    discounted = discount * payoffs
    
    value = np.mean(discounted)
    std_error = np.std(discounted) / np.sqrt(n_paths)
    ci = (value - 1.96 * std_error, value + 1.96 * std_error)
    
    return MCResult(value, std_error, n_paths, ci)


def american_option_lsm(
    S: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    n_paths: int,
    n_steps: int,
    is_call: bool = False,
    n_basis: int = 3
) -> MCResult:
    """
    Longstaff-Schwartz Monte Carlo for American options.
    
    Uses least-squares regression to estimate continuation value.
    
    Parameters
    ----------
    S : float
        Spot price
    K : float
        Strike
    r : float
        Risk-free rate
    sigma : float
        Volatility
    T : float
        Time to maturity
    n_paths : int
        Number of paths
    n_steps : int
        Time steps
    is_call : bool
        Call (True) or put (False)
    n_basis : int
        Number of basis functions (Laguerre polynomials)
        
    Returns
    -------
    MCResult
        Option price estimate
    """
    dt = T / n_steps
    discount = np.exp(-r * dt)
    
    drift = (r - 0.5 * sigma**2) * dt
    vol_sqrt_dt = sigma * np.sqrt(dt)
    
    # Generate all paths
    paths = np.zeros((n_paths, n_steps + 1))
    paths[:, 0] = S
    
    for t in range(1, n_steps + 1):
        Z = np.random.normal(size=n_paths)
        paths[:, t] = paths[:, t-1] * np.exp(drift + vol_sqrt_dt * Z)
    
    # Backward induction
    if is_call:
        exercise_value = np.maximum(paths - K, 0)
    else:
        exercise_value = np.maximum(K - paths, 0)
    
    # Cash flow matrix (will be updated backwards)
    cashflows = exercise_value[:, -1].copy()
    
    for t in range(n_steps - 1, 0, -1):
        # In-the-money paths
        itm = exercise_value[:, t] > 0
        
        if itm.sum() > n_basis:
            # Continuation value regression
            X = paths[itm, t]
            Y = cashflows[itm] * discount
            
            # Laguerre polynomial basis
            L0 = np.ones_like(X)
            L1 = 1 - X / S
            L2 = 1 - 2 * X / S + 0.5 * (X / S)**2
            
            basis = np.column_stack([L0, L1, L2][:n_basis])
            
            # Regression
            coeffs, _, _, _ = np.linalg.lstsq(basis, Y, rcond=None)
            continuation = basis @ coeffs
            
            # Exercise decision
            exercise_now = exercise_value[itm, t] > continuation
            
            # Update cashflows
            cashflows[itm] = np.where(
                exercise_now,
                exercise_value[itm, t],
                cashflows[itm] * discount
            )
        
        # Not ITM paths: just discount
        cashflows[~itm] *= discount
    
    # Discount to time 0
    cashflows *= discount
    
    value = np.mean(cashflows)
    std_error = np.std(cashflows) / np.sqrt(n_paths)
    ci = (value - 1.96 * std_error, value + 1.96 * std_error)
    
    return MCResult(value, std_error, n_paths, ci)


if __name__ == "__main__":
    # Example: Compare methods for European call
    S, K, r, sigma, T = 100, 100, 0.05, 0.2, 1.0
    
    # Black-Scholes analytical
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    bs_price = S*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
    
    print("Monte Carlo Methods Comparison")
    print("=" * 50)
    print(f"Black-Scholes Price: {bs_price:.4f}")
    print()
    
    # Standard MC
    n = 100000
    Z = np.random.normal(size=n)
    S_T = S * np.exp((r - 0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
    payoffs = np.maximum(S_T - K, 0) * np.exp(-r*T)
    print(f"Standard MC:     {np.mean(payoffs):.4f} (SE: {np.std(payoffs)/np.sqrt(n):.4f})")
    
    # Antithetic
    def call_payoff(Z, S=S, K=K, r=r, sigma=sigma, T=T):
        S_T = S * np.exp((r - 0.5*sigma**2)*T + sigma*np.sqrt(T)*Z)
        return np.maximum(S_T - K, 0) * np.exp(-r*T)
    
    av_result = antithetic_variates(call_payoff, n // 2)
    print(f"Antithetic:      {av_result.value:.4f} (SE: {av_result.std_error:.4f})")
    
    # QMC
    qmc_result = quasi_monte_carlo_european(S, K, r, sigma, T, n)
    print(f"Quasi-MC:        {qmc_result.value:.4f} (SE: {qmc_result.std_error:.4f})")
    
    # Asian option
    print()
    asian_result = asian_option_mc(S, K, r, sigma, T, 50000, 252)
    print(f"Asian Call:      {asian_result.value:.4f} (SE: {asian_result.std_error:.4f})")
    
    # American put with LSM
    print()
    am_result = american_option_lsm(S, K, r, sigma, T, 50000, 50, is_call=False)
    print(f"American Put:    {am_result.value:.4f} (SE: {am_result.std_error:.4f})")
