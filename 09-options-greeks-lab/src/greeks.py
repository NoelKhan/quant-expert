"""
Options Greeks Calculator

Comprehensive implementation of option sensitivities.
Includes first-order, second-order, and third-order Greeks.
"""

import numpy as np
from scipy.stats import norm
from dataclasses import dataclass
from typing import Tuple, Optional


@dataclass
class OptionGreeks:
    """Container for option Greeks."""
    # First-order Greeks
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float
    
    # Second-order Greeks
    vanna: float        # ∂Delta/∂sigma = ∂Vega/∂S
    volga: float        # ∂Vega/∂sigma (also called Vomma)
    charm: float        # ∂Delta/∂t
    veta: float         # ∂Vega/∂t
    
    # Third-order Greeks
    speed: float        # ∂Gamma/∂S
    zomma: float        # ∂Gamma/∂sigma
    color: float        # ∂Gamma/∂t
    ultima: float       # ∂Volga/∂sigma


def d1_d2(S: float, K: float, r: float, sigma: float, T: float) -> Tuple[float, float]:
    """Calculate d1 and d2 for Black-Scholes."""
    if T <= 0 or sigma <= 0:
        return np.nan, np.nan
    
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2


def calculate_greeks(
    S: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    is_call: bool = True,
    q: float = 0.0  # dividend yield
) -> OptionGreeks:
    """
    Calculate all Greeks for a European option.
    
    Parameters
    ----------
    S : float
        Spot price
    K : float
        Strike price
    r : float
        Risk-free rate
    sigma : float
        Volatility
    T : float
        Time to maturity (years)
    is_call : bool
        True for call, False for put
    q : float
        Continuous dividend yield
        
    Returns
    -------
    OptionGreeks
        All calculated Greeks
    """
    if T <= 0:
        # At expiration
        return OptionGreeks(
            delta=1.0 if (is_call and S > K) else (-1.0 if (not is_call and S < K) else 0.0),
            gamma=0.0, vega=0.0, theta=0.0, rho=0.0,
            vanna=0.0, volga=0.0, charm=0.0, veta=0.0,
            speed=0.0, zomma=0.0, color=0.0, ultima=0.0
        )
    
    sqrt_T = np.sqrt(T)
    d1, d2 = d1_d2(S, K, r - q, sigma, T)
    
    # Standard normal PDF and CDF
    n_d1 = norm.pdf(d1)
    n_d2 = norm.pdf(d2)
    N_d1 = norm.cdf(d1)
    N_d2 = norm.cdf(d2)
    
    # Discount factors
    disc = np.exp(-r * T)
    div_disc = np.exp(-q * T)
    
    # =========================================
    # FIRST-ORDER GREEKS
    # =========================================
    
    # Delta: ∂V/∂S
    if is_call:
        delta = div_disc * N_d1
    else:
        delta = -div_disc * (1 - N_d1)
    
    # Gamma: ∂²V/∂S²
    gamma = div_disc * n_d1 / (S * sigma * sqrt_T)
    
    # Vega: ∂V/∂σ (scaled to 1% move)
    vega = S * div_disc * n_d1 * sqrt_T / 100
    
    # Theta: ∂V/∂t (scaled to 1 day)
    theta_term1 = -S * div_disc * n_d1 * sigma / (2 * sqrt_T)
    if is_call:
        theta_term2 = -r * K * disc * N_d2
        theta_term3 = q * S * div_disc * N_d1
    else:
        theta_term2 = r * K * disc * (1 - N_d2)
        theta_term3 = -q * S * div_disc * (1 - N_d1)
    theta = (theta_term1 + theta_term2 + theta_term3) / 365
    
    # Rho: ∂V/∂r (scaled to 1% move)
    if is_call:
        rho = K * T * disc * N_d2 / 100
    else:
        rho = -K * T * disc * (1 - N_d2) / 100
    
    # =========================================
    # SECOND-ORDER GREEKS
    # =========================================
    
    # Vanna: ∂Delta/∂sigma = ∂Vega/∂S
    vanna = -div_disc * n_d1 * d2 / sigma
    
    # Volga (Vomma): ∂Vega/∂sigma
    volga = S * div_disc * n_d1 * sqrt_T * d1 * d2 / sigma
    
    # Charm: ∂Delta/∂t (also called Delta Bleed)
    charm_factor = 2 * (r - q) * T - d2 * sigma * sqrt_T
    charm = div_disc * n_d1 * charm_factor / (2 * T * sigma * sqrt_T)
    if not is_call:
        charm = -charm
    
    # Veta: ∂Vega/∂t
    veta_term1 = q
    veta_term2 = (r - q) * d1 / (sigma * sqrt_T)
    veta_term3 = (1 + d1 * d2) / (2 * T)
    veta = S * div_disc * n_d1 * sqrt_T * (veta_term1 - veta_term2 - veta_term3)
    
    # =========================================
    # THIRD-ORDER GREEKS
    # =========================================
    
    # Speed: ∂Gamma/∂S
    speed = -gamma * (1 + d1 / (sigma * sqrt_T)) / S
    
    # Zomma: ∂Gamma/∂sigma
    zomma = gamma * (d1 * d2 - 1) / sigma
    
    # Color: ∂Gamma/∂t
    color_term = 2 * (r - q) * T - d2 * sigma * sqrt_T
    color = gamma * (q + color_term / (2 * T * sigma * sqrt_T))
    
    # Ultima: ∂Volga/∂sigma
    ultima_term = d1 * d2 * (1 - d1 * d2) + d1**2 + d2**2
    ultima = -vega * ultima_term / sigma**2
    
    return OptionGreeks(
        delta=delta,
        gamma=gamma,
        vega=vega,
        theta=theta,
        rho=rho,
        vanna=vanna,
        volga=volga,
        charm=charm,
        veta=veta,
        speed=speed,
        zomma=zomma,
        color=color,
        ultima=ultima
    )


def greeks_surface(
    S_range: np.ndarray,
    T_range: np.ndarray,
    K: float,
    r: float,
    sigma: float,
    greek: str = 'delta',
    is_call: bool = True
) -> np.ndarray:
    """
    Calculate a Greek surface over spot and time dimensions.
    
    Parameters
    ----------
    S_range : array
        Range of spot prices
    T_range : array
        Range of times to maturity
    K : float
        Strike price
    r : float
        Risk-free rate
    sigma : float
        Volatility
    greek : str
        Name of the Greek to calculate
    is_call : bool
        True for call option
        
    Returns
    -------
    np.ndarray
        2D array of Greek values
    """
    surface = np.zeros((len(T_range), len(S_range)))
    
    for i, T in enumerate(T_range):
        for j, S in enumerate(S_range):
            greeks = calculate_greeks(S, K, r, sigma, T, is_call)
            surface[i, j] = getattr(greeks, greek)
    
    return surface


def delta_hedge_ratio(
    S: float,
    K: float,
    r: float,
    sigma: float,
    T: float,
    is_call: bool = True
) -> float:
    """
    Calculate the delta hedge ratio.
    
    For a short option position, this is the number of shares
    to hold to be delta-neutral.
    """
    greeks = calculate_greeks(S, K, r, sigma, T, is_call)
    return greeks.delta


def gamma_p_and_l(
    S_initial: float,
    S_final: float,
    gamma: float
) -> float:
    """
    Estimate P&L from gamma for a spot price move.
    
    P&L ≈ 0.5 * Gamma * (ΔS)²
    """
    delta_S = S_final - S_initial
    return 0.5 * gamma * delta_S**2


def theta_decay(
    theta: float,
    days: int = 1
) -> float:
    """
    Calculate theta decay over a number of days.
    Theta is already in daily terms (scaled by /365).
    """
    return theta * days


def vega_pnl(
    vega: float,
    vol_change_pct: float
) -> float:
    """
    Calculate P&L from volatility change.
    
    Parameters
    ----------
    vega : float
        Option vega (already scaled to 1%)
    vol_change_pct : float
        Volatility change in percentage points
    """
    return vega * vol_change_pct


def portfolio_greeks(
    positions: list,
    S: float,
    r: float
) -> dict:
    """
    Calculate aggregate Greeks for a portfolio of options.
    
    Parameters
    ----------
    positions : list
        List of dicts with: quantity, K, T, sigma, is_call
    S : float
        Current spot price
    r : float
        Risk-free rate
        
    Returns
    -------
    dict
        Portfolio-level Greeks
    """
    portfolio = {
        'delta': 0.0,
        'gamma': 0.0,
        'vega': 0.0,
        'theta': 0.0,
        'rho': 0.0
    }
    
    for pos in positions:
        greeks = calculate_greeks(
            S=S,
            K=pos['K'],
            r=r,
            sigma=pos['sigma'],
            T=pos['T'],
            is_call=pos['is_call']
        )
        
        qty = pos['quantity']
        portfolio['delta'] += qty * greeks.delta
        portfolio['gamma'] += qty * greeks.gamma
        portfolio['vega'] += qty * greeks.vega
        portfolio['theta'] += qty * greeks.theta
        portfolio['rho'] += qty * greeks.rho
    
    return portfolio


def implied_volatility_from_delta(
    target_delta: float,
    S: float,
    K: float,
    r: float,
    T: float,
    is_call: bool = True,
    sigma_init: float = 0.2,
    tol: float = 1e-6,
    max_iter: int = 100
) -> Optional[float]:
    """
    Find the volatility that produces a target delta.
    
    Useful for expressing strikes in delta terms (e.g., 25-delta put).
    """
    sigma = sigma_init
    
    for _ in range(max_iter):
        greeks = calculate_greeks(S, K, r, sigma, T, is_call)
        delta = greeks.delta
        vanna = greeks.vanna
        
        if vanna == 0:
            return None
        
        diff = delta - target_delta
        if abs(diff) < tol:
            return sigma
        
        # Newton-Raphson update
        sigma = sigma - diff / vanna
        
        # Keep sigma positive
        sigma = max(sigma, 0.01)
    
    return None


if __name__ == "__main__":
    # Example calculation
    S = 100      # Spot price
    K = 100      # Strike price
    r = 0.05     # Risk-free rate
    sigma = 0.20 # Volatility
    T = 1.0      # Time to maturity
    
    # Calculate Greeks for a call option
    call_greeks = calculate_greeks(S, K, r, sigma, T, is_call=True)
    put_greeks = calculate_greeks(S, K, r, sigma, T, is_call=False)
    
    print("ATM Call Option Greeks:")
    print(f"  Delta: {call_greeks.delta:.4f}")
    print(f"  Gamma: {call_greeks.gamma:.4f}")
    print(f"  Vega:  {call_greeks.vega:.4f} (per 1% vol)")
    print(f"  Theta: {call_greeks.theta:.4f} (per day)")
    print(f"  Rho:   {call_greeks.rho:.4f} (per 1% rate)")
    print()
    print("Second-Order Greeks:")
    print(f"  Vanna: {call_greeks.vanna:.4f}")
    print(f"  Volga: {call_greeks.volga:.4f}")
    print(f"  Charm: {call_greeks.charm:.6f}")
    
    # Put-Call parity check for delta
    print()
    print(f"Put Delta: {put_greeks.delta:.4f}")
    print(f"Call Delta + |Put Delta|: {call_greeks.delta + abs(put_greeks.delta):.4f} (should be ~1)")
