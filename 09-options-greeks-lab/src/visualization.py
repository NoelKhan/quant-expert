"""
Visualization tools for Options Greeks

Interactive and static visualization of Greeks surfaces,
sensitivities, and P&L decomposition.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from typing import List, Tuple, Optional
import warnings

# Try to import plotly for interactive charts
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

from greeks import calculate_greeks, greeks_surface


def plot_greek_vs_spot(
    S_range: np.ndarray,
    K: float,
    r: float,
    sigma: float,
    T: float,
    greeks_to_plot: List[str] = ['delta', 'gamma', 'vega', 'theta'],
    is_call: bool = True,
    figsize: Tuple[int, int] = (12, 8)
) -> plt.Figure:
    """
    Plot Greeks as function of spot price.
    
    Parameters
    ----------
    S_range : array
        Range of spot prices
    K : float
        Strike price
    r : float
        Risk-free rate
    sigma : float
        Volatility
    T : float
        Time to maturity
    greeks_to_plot : list
        List of Greek names to plot
    is_call : bool
        True for call option
    figsize : tuple
        Figure size
        
    Returns
    -------
    plt.Figure
        Matplotlib figure
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    axes = axes.flatten()
    
    for idx, greek_name in enumerate(greeks_to_plot[:4]):
        values = []
        for S in S_range:
            greeks = calculate_greeks(S, K, r, sigma, T, is_call)
            values.append(getattr(greeks, greek_name))
        
        ax = axes[idx]
        ax.plot(S_range, values, 'b-', linewidth=2)
        ax.axvline(x=K, color='r', linestyle='--', alpha=0.5, label='Strike')
        ax.set_xlabel('Spot Price')
        ax.set_ylabel(greek_name.capitalize())
        ax.set_title(f'{greek_name.capitalize()} vs Spot')
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    plt.tight_layout()
    return fig


def plot_greek_surface(
    S_range: np.ndarray,
    T_range: np.ndarray,
    K: float,
    r: float,
    sigma: float,
    greek: str = 'gamma',
    is_call: bool = True,
    figsize: Tuple[int, int] = (10, 8)
) -> plt.Figure:
    """
    Plot a 3D Greek surface.
    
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
        Name of the Greek
    is_call : bool
        True for call option
    figsize : tuple
        Figure size
        
    Returns
    -------
    plt.Figure
        Matplotlib figure
    """
    surface = greeks_surface(S_range, T_range, K, r, sigma, greek, is_call)
    
    S_mesh, T_mesh = np.meshgrid(S_range, T_range)
    
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')
    
    surf = ax.plot_surface(S_mesh, T_mesh, surface, cmap='viridis', alpha=0.8)
    
    ax.set_xlabel('Spot Price')
    ax.set_ylabel('Time to Maturity')
    ax.set_zlabel(greek.capitalize())
    ax.set_title(f'{greek.capitalize()} Surface')
    
    fig.colorbar(surf, shrink=0.5, aspect=5)
    
    return fig


def plot_greek_heatmap(
    S_range: np.ndarray,
    sigma_range: np.ndarray,
    K: float,
    r: float,
    T: float,
    greek: str = 'vega',
    is_call: bool = True,
    figsize: Tuple[int, int] = (10, 8)
) -> plt.Figure:
    """
    Plot a Greek heatmap over spot and volatility.
    
    Parameters
    ----------
    S_range : array
        Range of spot prices
    sigma_range : array
        Range of volatilities
    K : float
        Strike price
    r : float
        Risk-free rate
    T : float
        Time to maturity
    greek : str
        Name of the Greek
    is_call : bool
        True for call option
    figsize : tuple
        Figure size
        
    Returns
    -------
    plt.Figure
        Matplotlib figure
    """
    heatmap = np.zeros((len(sigma_range), len(S_range)))
    
    for i, sig in enumerate(sigma_range):
        for j, S in enumerate(S_range):
            greeks = calculate_greeks(S, K, r, sig, T, is_call)
            heatmap[i, j] = getattr(greeks, greek)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    im = ax.imshow(heatmap, aspect='auto', origin='lower',
                   extent=[S_range[0], S_range[-1], sigma_range[0], sigma_range[-1]],
                   cmap='RdYlGn')
    
    ax.set_xlabel('Spot Price')
    ax.set_ylabel('Volatility')
    ax.set_title(f'{greek.capitalize()} Heatmap')
    ax.axvline(x=K, color='white', linestyle='--', alpha=0.7, label='Strike')
    
    fig.colorbar(im)
    
    return fig


def plot_pnl_decomposition(
    S_initial: float,
    S_final: float,
    K: float,
    r: float,
    sigma_initial: float,
    sigma_final: float,
    T_initial: float,
    dt: float = 1/365,
    is_call: bool = True,
    figsize: Tuple[int, int] = (10, 6)
) -> plt.Figure:
    """
    Decompose option P&L into Greek contributions.
    
    Parameters
    ----------
    S_initial, S_final : float
        Initial and final spot prices
    K : float
        Strike price
    r : float
        Risk-free rate
    sigma_initial, sigma_final : float
        Initial and final volatilities
    T_initial : float
        Initial time to maturity
    dt : float
        Time passed (default 1 day)
    is_call : bool
        True for call option
    figsize : tuple
        Figure size
        
    Returns
    -------
    plt.Figure
        Matplotlib figure
    """
    from scipy.stats import norm
    
    # Calculate initial Greeks
    greeks = calculate_greeks(S_initial, K, r, sigma_initial, T_initial, is_call)
    
    # Price changes
    dS = S_final - S_initial
    dsigma = (sigma_final - sigma_initial) * 100  # In percentage points
    
    # P&L components
    delta_pnl = greeks.delta * dS
    gamma_pnl = 0.5 * greeks.gamma * dS**2
    theta_pnl = greeks.theta * (dt * 365)  # Already in daily terms
    vega_pnl = greeks.vega * dsigma
    vanna_pnl = greeks.vanna * dS * dsigma / 100
    
    # Actual P&L (from repricing)
    d1_i, d2_i = (np.log(S_initial / K) + (r + 0.5 * sigma_initial**2) * T_initial) / (sigma_initial * np.sqrt(T_initial)), 0
    d2_i = d1_i - sigma_initial * np.sqrt(T_initial)
    
    T_final = T_initial - dt
    d1_f = (np.log(S_final / K) + (r + 0.5 * sigma_final**2) * T_final) / (sigma_final * np.sqrt(T_final))
    d2_f = d1_f - sigma_final * np.sqrt(T_final)
    
    if is_call:
        price_initial = S_initial * norm.cdf(d1_i) - K * np.exp(-r * T_initial) * norm.cdf(d2_i)
        price_final = S_final * norm.cdf(d1_f) - K * np.exp(-r * T_final) * norm.cdf(d2_f)
    else:
        price_initial = K * np.exp(-r * T_initial) * norm.cdf(-d2_i) - S_initial * norm.cdf(-d1_i)
        price_final = K * np.exp(-r * T_final) * norm.cdf(-d2_f) - S_final * norm.cdf(-d1_f)
    
    actual_pnl = price_final - price_initial
    unexplained = actual_pnl - (delta_pnl + gamma_pnl + theta_pnl + vega_pnl + vanna_pnl)
    
    # Plot
    fig, ax = plt.subplots(figsize=figsize)
    
    components = ['Delta', 'Gamma', 'Theta', 'Vega', 'Vanna', 'Unexplained', 'Total']
    values = [delta_pnl, gamma_pnl, theta_pnl, vega_pnl, vanna_pnl, unexplained, actual_pnl]
    colors = ['blue', 'green', 'red', 'purple', 'orange', 'gray', 'black']
    
    bars = ax.bar(components, values, color=colors, alpha=0.7)
    
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.set_ylabel('P&L ($)')
    ax.set_title('Option P&L Decomposition')
    
    # Add value labels
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.annotate(f'{val:.2f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    return fig


def plot_delta_hedge_simulation(
    S_path: np.ndarray,
    K: float,
    r: float,
    sigma: float,
    T: float,
    rebalance_freq: int = 1,
    is_call: bool = True,
    figsize: Tuple[int, int] = (12, 10)
) -> plt.Figure:
    """
    Simulate delta hedging along a price path.
    
    Parameters
    ----------
    S_path : array
        Simulated spot price path
    K : float
        Strike price
    r : float
        Risk-free rate
    sigma : float
        Volatility
    T : float
        Initial time to maturity
    rebalance_freq : int
        Rebalance every N steps
    is_call : bool
        True for call option
    figsize : tuple
        Figure size
        
    Returns
    -------
    plt.Figure
        Matplotlib figure
    """
    n_steps = len(S_path)
    dt = T / n_steps
    
    # Track hedge portfolio
    deltas = []
    option_values = []
    hedge_values = []
    pnl = []
    
    cash = 0
    shares = 0
    
    for i, S in enumerate(S_path):
        t_remaining = T - i * dt
        if t_remaining <= 0:
            t_remaining = 1e-6
        
        # Calculate option value and delta
        greeks = calculate_greeks(S, K, r, sigma, t_remaining, is_call)
        
        # Option value using Black-Scholes
        from scipy.stats import norm
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * t_remaining) / (sigma * np.sqrt(t_remaining))
        d2 = d1 - sigma * np.sqrt(t_remaining)
        
        if is_call:
            opt_val = S * norm.cdf(d1) - K * np.exp(-r * t_remaining) * norm.cdf(d2)
        else:
            opt_val = K * np.exp(-r * t_remaining) * norm.cdf(-d2) - S * norm.cdf(-d1)
        
        option_values.append(opt_val)
        deltas.append(greeks.delta)
        
        # Rebalance if needed
        if i % rebalance_freq == 0 or i == 0:
            new_shares = greeks.delta
            delta_shares = new_shares - shares
            cash -= delta_shares * S
            shares = new_shares
        
        # Hedge portfolio value
        hedge_val = shares * S + cash * np.exp(r * i * dt)
        hedge_values.append(hedge_val)
        
        if i == 0:
            pnl.append(0)
        else:
            pnl.append(hedge_val - option_values[0] - (opt_val - option_values[0]))
    
    # Plot
    fig, axes = plt.subplots(3, 1, figsize=figsize)
    
    # Spot price
    axes[0].plot(S_path, 'b-', label='Spot')
    axes[0].axhline(y=K, color='r', linestyle='--', label='Strike')
    axes[0].set_ylabel('Price')
    axes[0].set_title('Delta Hedging Simulation')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Delta
    axes[1].plot(deltas, 'g-', label='Delta')
    axes[1].set_ylabel('Delta')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Hedge P&L
    axes[2].plot(pnl, 'r-', label='Hedge Error')
    axes[2].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    axes[2].set_xlabel('Time Step')
    axes[2].set_ylabel('P&L')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def interactive_greek_surface(
    S_range: np.ndarray,
    T_range: np.ndarray,
    K: float,
    r: float,
    sigma: float,
    greek: str = 'gamma',
    is_call: bool = True
) -> 'go.Figure':
    """
    Create interactive Greek surface using Plotly.
    
    Requires plotly to be installed.
    """
    if not PLOTLY_AVAILABLE:
        warnings.warn("Plotly not available. Install with: pip install plotly")
        return None
    
    surface = greeks_surface(S_range, T_range, K, r, sigma, greek, is_call)
    
    fig = go.Figure(data=[go.Surface(
        x=S_range,
        y=T_range,
        z=surface,
        colorscale='Viridis'
    )])
    
    fig.update_layout(
        title=f'{greek.capitalize()} Surface',
        scene=dict(
            xaxis_title='Spot Price',
            yaxis_title='Time to Maturity',
            zaxis_title=greek.capitalize()
        ),
        width=800,
        height=600
    )
    
    return fig


if __name__ == "__main__":
    # Example visualizations
    S_range = np.linspace(80, 120, 50)
    T_range = np.linspace(0.01, 1.0, 50)
    sigma_range = np.linspace(0.1, 0.5, 50)
    
    K = 100
    r = 0.05
    sigma = 0.20
    T = 1.0
    
    # Greek vs spot
    fig1 = plot_greek_vs_spot(S_range, K, r, sigma, T)
    plt.savefig('greeks_vs_spot.png', dpi=150)
    plt.close()
    
    # Greek surface
    fig2 = plot_greek_surface(S_range, T_range, K, r, sigma, 'gamma')
    plt.savefig('gamma_surface.png', dpi=150)
    plt.close()
    
    # Heatmap
    fig3 = plot_greek_heatmap(S_range, sigma_range, K, r, T, 'vega')
    plt.savefig('vega_heatmap.png', dpi=150)
    plt.close()
    
    print("Visualizations saved!")
