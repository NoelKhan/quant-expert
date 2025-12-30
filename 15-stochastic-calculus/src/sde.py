"""
Stochastic Calculus Numerical Methods

SDE simulation and numerical methods for stochastic processes.
"""

import numpy as np
from typing import Callable, Tuple, Optional
from scipy.stats import norm


# ============================================================
# BROWNIAN MOTION & BASIC PROCESSES
# ============================================================

def brownian_motion(
    T: float,
    n_steps: int,
    n_paths: int = 1
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate standard Brownian motion paths.
    
    Parameters
    ----------
    T : float
        Terminal time
    n_steps : int
        Number of time steps
    n_paths : int
        Number of paths
        
    Returns
    -------
    tuple
        (time grid, Brownian motion paths)
    """
    dt = T / n_steps
    t = np.linspace(0, T, n_steps + 1)
    
    # Increments
    dW = np.sqrt(dt) * np.random.normal(size=(n_paths, n_steps))
    
    # Cumulative sum (prepend 0)
    W = np.zeros((n_paths, n_steps + 1))
    W[:, 1:] = np.cumsum(dW, axis=1)
    
    return t, W


def geometric_brownian_motion(
    S0: float,
    mu: float,
    sigma: float,
    T: float,
    n_steps: int,
    n_paths: int = 1
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate Geometric Brownian Motion.
    
    dS = μS dt + σS dW
    
    Parameters
    ----------
    S0 : float
        Initial value
    mu : float
        Drift
    sigma : float
        Volatility
    T : float
        Terminal time
    n_steps : int
        Number of steps
    n_paths : int
        Number of paths
        
    Returns
    -------
    tuple
        (time grid, GBM paths)
    """
    dt = T / n_steps
    t = np.linspace(0, T, n_steps + 1)
    
    # Use exact solution
    t_grid = np.tile(t, (n_paths, 1))
    Z = np.random.normal(size=(n_paths, n_steps + 1))
    Z[:, 0] = 0
    
    # Cumulative standard Brownian motion
    W = np.cumsum(np.sqrt(dt) * Z, axis=1)
    
    # Exact GBM solution
    S = S0 * np.exp((mu - 0.5 * sigma**2) * t_grid + sigma * W)
    
    return t, S


def ornstein_uhlenbeck(
    X0: float,
    theta: float,  # Mean reversion speed
    mu: float,     # Long-term mean
    sigma: float,  # Volatility
    T: float,
    n_steps: int,
    n_paths: int = 1
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate Ornstein-Uhlenbeck process.
    
    dX = θ(μ - X) dt + σ dW
    
    Parameters
    ----------
    X0 : float
        Initial value
    theta : float
        Mean reversion speed
    mu : float
        Long-term mean
    sigma : float
        Volatility
    T : float
        Terminal time
    n_steps : int
        Number of steps
    n_paths : int
        Number of paths
        
    Returns
    -------
    tuple
        (time grid, OU paths)
    """
    dt = T / n_steps
    t = np.linspace(0, T, n_steps + 1)
    
    X = np.zeros((n_paths, n_steps + 1))
    X[:, 0] = X0
    
    # Exact transition distribution
    exp_theta_dt = np.exp(-theta * dt)
    std = sigma * np.sqrt((1 - exp_theta_dt**2) / (2 * theta))
    
    for i in range(n_steps):
        Z = np.random.normal(size=n_paths)
        X[:, i+1] = X[:, i] * exp_theta_dt + mu * (1 - exp_theta_dt) + std * Z
    
    return t, X


def cir_process(
    X0: float,
    kappa: float,  # Mean reversion speed
    theta: float,  # Long-term mean
    sigma: float,  # Volatility of volatility
    T: float,
    n_steps: int,
    n_paths: int = 1
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate Cox-Ingersoll-Ross process.
    
    dX = κ(θ - X) dt + σ√X dW
    
    Used for interest rates and stochastic volatility.
    Feller condition: 2κθ > σ² ensures X > 0
    
    Parameters
    ----------
    X0 : float
        Initial value
    kappa : float
        Mean reversion speed
    theta : float
        Long-term mean
    sigma : float
        Volatility of volatility
    T : float
        Terminal time
    n_steps : int
        Number of steps
    n_paths : int
        Number of paths
        
    Returns
    -------
    tuple
        (time grid, CIR paths)
    """
    dt = T / n_steps
    t = np.linspace(0, T, n_steps + 1)
    
    X = np.zeros((n_paths, n_steps + 1))
    X[:, 0] = X0
    
    # Euler-Maruyama with reflection (full truncation)
    for i in range(n_steps):
        Z = np.random.normal(size=n_paths)
        drift = kappa * (theta - np.maximum(X[:, i], 0)) * dt
        diffusion = sigma * np.sqrt(np.maximum(X[:, i], 0) * dt) * Z
        X[:, i+1] = np.maximum(X[:, i] + drift + diffusion, 0)
    
    return t, X


def heston_model(
    S0: float,
    v0: float,     # Initial variance
    mu: float,     # Drift
    kappa: float,  # Variance mean reversion
    theta: float,  # Long-term variance
    sigma: float,  # Vol of vol
    rho: float,    # Correlation
    T: float,
    n_steps: int,
    n_paths: int = 1
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate Heston stochastic volatility model.
    
    dS = μS dt + √v S dW₁
    dv = κ(θ - v) dt + σ√v dW₂
    dW₁ dW₂ = ρ dt
    
    Parameters
    ----------
    S0 : float
        Initial stock price
    v0 : float
        Initial variance
    mu : float
        Drift
    kappa : float
        Variance mean reversion speed
    theta : float
        Long-term variance
    sigma : float
        Volatility of variance
    rho : float
        Correlation between price and variance
    T : float
        Terminal time
    n_steps : int
        Number of steps
    n_paths : int
        Number of paths
        
    Returns
    -------
    tuple
        (time grid, stock paths, variance paths)
    """
    dt = T / n_steps
    t = np.linspace(0, T, n_steps + 1)
    
    S = np.zeros((n_paths, n_steps + 1))
    v = np.zeros((n_paths, n_steps + 1))
    S[:, 0] = S0
    v[:, 0] = v0
    
    for i in range(n_steps):
        # Correlated Brownian motions
        Z1 = np.random.normal(size=n_paths)
        Z2 = rho * Z1 + np.sqrt(1 - rho**2) * np.random.normal(size=n_paths)
        
        # Variance process (CIR with reflection)
        v_curr = np.maximum(v[:, i], 0)
        v[:, i+1] = np.maximum(
            v_curr + kappa * (theta - v_curr) * dt + sigma * np.sqrt(v_curr * dt) * Z2,
            0
        )
        
        # Stock price process
        S[:, i+1] = S[:, i] * np.exp(
            (mu - 0.5 * v_curr) * dt + np.sqrt(v_curr * dt) * Z1
        )
    
    return t, S, v


def merton_jump_diffusion(
    S0: float,
    r: float,
    sigma: float,
    lambda_: float,  # Jump intensity
    mu_j: float,     # Mean jump size
    sigma_j: float,  # Jump size std
    T: float,
    n_steps: int,
    n_paths: int = 1
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulate Merton Jump-Diffusion model.
    
    dS/S = (r - λk) dt + σ dW + (J-1) dN
    
    where N is a Poisson process with intensity λ,
    and ln(J) ~ N(μ_j, σ_j²)
    
    Parameters
    ----------
    S0 : float
        Initial price
    r : float
        Risk-free rate
    sigma : float
        Diffusion volatility
    lambda_ : float
        Jump intensity
    mu_j : float
        Mean log-jump size
    sigma_j : float
        Jump size volatility
    T : float
        Terminal time
    n_steps : int
        Number of steps
    n_paths : int
        Number of paths
        
    Returns
    -------
    tuple
        (time grid, stock paths)
    """
    dt = T / n_steps
    t = np.linspace(0, T, n_steps + 1)
    
    # Expected jump size
    k = np.exp(mu_j + 0.5 * sigma_j**2) - 1
    
    S = np.zeros((n_paths, n_steps + 1))
    S[:, 0] = S0
    
    for i in range(n_steps):
        # Diffusion
        Z = np.random.normal(size=n_paths)
        
        # Jump component
        N = np.random.poisson(lambda_ * dt, size=n_paths)
        jump_sizes = np.zeros(n_paths)
        for p in range(n_paths):
            if N[p] > 0:
                jumps = np.random.normal(mu_j, sigma_j, N[p])
                jump_sizes[p] = np.sum(jumps)
        
        # Combined dynamics
        drift = (r - lambda_ * k - 0.5 * sigma**2) * dt
        diffusion = sigma * np.sqrt(dt) * Z
        jump = jump_sizes
        
        S[:, i+1] = S[:, i] * np.exp(drift + diffusion + jump)
    
    return t, S


# ============================================================
# NUMERICAL SCHEMES FOR SDEs
# ============================================================

def euler_maruyama(
    drift: Callable,
    diffusion: Callable,
    X0: float,
    T: float,
    n_steps: int,
    n_paths: int = 1
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Euler-Maruyama scheme for SDE simulation.
    
    dX = μ(X,t) dt + σ(X,t) dW
    
    Strong order 0.5 convergence.
    
    Parameters
    ----------
    drift : callable
        μ(X, t) function
    diffusion : callable
        σ(X, t) function
    X0 : float
        Initial value
    T : float
        Terminal time
    n_steps : int
        Number of steps
    n_paths : int
        Number of paths
        
    Returns
    -------
    tuple
        (time grid, paths)
    """
    dt = T / n_steps
    t = np.linspace(0, T, n_steps + 1)
    
    X = np.zeros((n_paths, n_steps + 1))
    X[:, 0] = X0
    
    for i in range(n_steps):
        Z = np.random.normal(size=n_paths)
        X[:, i+1] = X[:, i] + \
                    drift(X[:, i], t[i]) * dt + \
                    diffusion(X[:, i], t[i]) * np.sqrt(dt) * Z
    
    return t, X


def milstein_scheme(
    drift: Callable,
    diffusion: Callable,
    diffusion_deriv: Callable,  # σ'(X, t)
    X0: float,
    T: float,
    n_steps: int,
    n_paths: int = 1
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Milstein scheme for SDE simulation.
    
    Includes correction term for strong order 1.0 convergence.
    
    dX = μ dt + σ dW + 0.5 σσ' (dW² - dt)
    
    Parameters
    ----------
    drift : callable
        μ(X, t) function
    diffusion : callable
        σ(X, t) function
    diffusion_deriv : callable
        ∂σ/∂X function
    X0 : float
        Initial value
    T : float
        Terminal time
    n_steps : int
        Number of steps
    n_paths : int
        Number of paths
        
    Returns
    -------
    tuple
        (time grid, paths)
    """
    dt = T / n_steps
    t = np.linspace(0, T, n_steps + 1)
    
    X = np.zeros((n_paths, n_steps + 1))
    X[:, 0] = X0
    
    for i in range(n_steps):
        Z = np.random.normal(size=n_paths)
        dW = np.sqrt(dt) * Z
        
        sigma = diffusion(X[:, i], t[i])
        sigma_prime = diffusion_deriv(X[:, i], t[i])
        
        # Milstein correction term
        correction = 0.5 * sigma * sigma_prime * (dW**2 - dt)
        
        X[:, i+1] = X[:, i] + \
                    drift(X[:, i], t[i]) * dt + \
                    sigma * dW + \
                    correction
    
    return t, X


# ============================================================
# FINITE DIFFERENCE FOR BLACK-SCHOLES PDE
# ============================================================

def black_scholes_pde_explicit(
    S_max: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    M: int,  # Time steps
    N: int,  # Space steps
    is_call: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Solve Black-Scholes PDE using explicit finite differences.
    
    ∂V/∂t + 0.5σ²S²∂²V/∂S² + rS∂V/∂S - rV = 0
    
    Parameters
    ----------
    S_max : float
        Maximum stock price in grid
    K : float
        Strike price
    r : float
        Risk-free rate
    sigma : float
        Volatility
    T : float
        Time to maturity
    M : int
        Number of time steps
    N : int
        Number of price steps
    is_call : bool
        True for call, False for put
        
    Returns
    -------
    tuple
        (stock prices, times, option values)
    """
    dt = T / M
    dS = S_max / N
    
    # Stability condition for explicit scheme
    stability = dt / dS**2
    if stability * sigma**2 * S_max**2 > 0.5:
        print(f"Warning: Scheme may be unstable. dt/dS² = {stability:.4f}")
    
    # Grids
    S = np.linspace(0, S_max, N + 1)
    t = np.linspace(0, T, M + 1)
    
    # Option values
    V = np.zeros((M + 1, N + 1))
    
    # Terminal condition (payoff at expiry)
    if is_call:
        V[-1, :] = np.maximum(S - K, 0)
    else:
        V[-1, :] = np.maximum(K - S, 0)
    
    # Boundary conditions
    for m in range(M, -1, -1):
        tau = T - t[m]  # Time to maturity
        if is_call:
            V[m, 0] = 0
            V[m, -1] = S_max - K * np.exp(-r * tau)
        else:
            V[m, 0] = K * np.exp(-r * tau)
            V[m, -1] = 0
    
    # Backward in time
    for m in range(M - 1, -1, -1):
        for n in range(1, N):
            # FD coefficients
            a = 0.5 * dt * (sigma**2 * n**2 - r * n)
            b = 1 - dt * (sigma**2 * n**2 + r)
            c = 0.5 * dt * (sigma**2 * n**2 + r * n)
            
            V[m, n] = a * V[m+1, n-1] + b * V[m+1, n] + c * V[m+1, n+1]
    
    return S, t, V


if __name__ == "__main__":
    np.random.seed(42)
    
    print("Stochastic Calculus Demonstrations")
    print("=" * 50)
    
    # 1. Brownian Motion
    t, W = brownian_motion(1.0, 1000, 5)
    print(f"\nBrownian Motion: {W.shape[0]} paths, final W(1) sample = {W[0, -1]:.4f}")
    
    # 2. GBM - should match Black-Scholes expectation
    t, S = geometric_brownian_motion(100, 0.05, 0.2, 1.0, 252, 10000)
    print(f"GBM: E[S(1)] = {np.mean(S[:, -1]):.2f} (analytical: {100*np.exp(0.05):.2f})")
    
    # 3. Heston model
    t, S, v = heston_model(
        S0=100, v0=0.04, mu=0.05,
        kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7,
        T=1.0, n_steps=252, n_paths=1000
    )
    print(f"Heston: E[S(1)] = {np.mean(S[:, -1]):.2f}, E[v(1)] = {np.mean(v[:, -1]):.4f}")
    
    # 4. Jump diffusion
    t, S_jump = merton_jump_diffusion(
        S0=100, r=0.05, sigma=0.15,
        lambda_=3.0, mu_j=-0.02, sigma_j=0.1,
        T=1.0, n_steps=252, n_paths=1000
    )
    print(f"Merton Jump: E[S(1)] = {np.mean(S_jump[:, -1]):.2f}")
    
    # 5. Black-Scholes PDE
    S_grid, t_grid, V = black_scholes_pde_explicit(
        S_max=200, K=100, r=0.05, sigma=0.2, T=1.0,
        M=200, N=200, is_call=True
    )
    
    # Compare with analytical
    idx = np.argmin(np.abs(S_grid - 100))  # ATM
    pde_price = V[0, idx]
    
    # Analytical
    d1 = (np.log(100/100) + (0.05 + 0.5*0.2**2)*1) / (0.2*np.sqrt(1))
    d2 = d1 - 0.2*np.sqrt(1)
    bs_price = 100*norm.cdf(d1) - 100*np.exp(-0.05)*norm.cdf(d2)
    
    print(f"\nPDE Call Price: {pde_price:.4f}")
    print(f"BS Analytical:  {bs_price:.4f}")
