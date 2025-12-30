"""
Cryptocurrency Market Analytics

Crypto-specific analysis tools including volatility,
funding rates, and liquidation analysis.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from datetime import datetime


@dataclass
class CryptoMetrics:
    """Cryptocurrency market metrics."""
    symbol: str
    price: float
    volume_24h: float
    realized_vol_30d: float
    funding_rate: float
    open_interest: float
    liquidations_24h: float


def realized_volatility(
    prices: np.ndarray,
    window: int = 30,
    annualize: bool = True
) -> np.ndarray:
    """
    Calculate realized volatility for crypto (24/7 trading).
    
    Parameters
    ----------
    prices : array
        Price series
    window : int
        Rolling window (days for daily data)
    annualize : bool
        Annualize to 365-day basis
        
    Returns
    -------
    array
        Rolling realized volatility
    """
    log_returns = np.diff(np.log(prices))
    
    rv = np.full(len(prices), np.nan)
    for i in range(window, len(prices)):
        window_returns = log_returns[i-window:i]
        rv[i] = np.std(window_returns)
    
    if annualize:
        rv *= np.sqrt(365)  # Crypto trades 365 days
    
    return rv


def parkinson_volatility(
    high: np.ndarray,
    low: np.ndarray,
    window: int = 30
) -> np.ndarray:
    """
    Parkinson volatility estimator using high-low range.
    
    More efficient than close-to-close volatility.
    """
    log_hl = np.log(high / low)
    factor = 1 / (4 * np.log(2))
    
    park_var = np.full(len(high), np.nan)
    for i in range(window, len(high)):
        park_var[i] = factor * np.mean(log_hl[i-window:i]**2)
    
    return np.sqrt(park_var * 365)  # Annualized


def garman_klass_volatility(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    window: int = 30
) -> np.ndarray:
    """
    Garman-Klass volatility estimator.
    
    Uses open, high, low, close for improved efficiency.
    """
    log_hl = np.log(high / low)**2
    log_co = np.log(close / open_)**2
    
    gk_var = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
    
    result = np.full(len(close), np.nan)
    for i in range(window, len(close)):
        result[i] = np.sqrt(np.mean(gk_var[i-window:i]) * 365)
    
    return result


def funding_rate_analysis(
    funding_rates: np.ndarray,
    timestamps: List[datetime]
) -> Dict:
    """
    Analyze perpetual swap funding rates.
    
    Parameters
    ----------
    funding_rates : array
        Historical funding rates (typically 8-hour)
    timestamps : list
        Corresponding timestamps
        
    Returns
    -------
    dict
        Funding rate analytics
    """
    # Annualized funding rate
    periods_per_year = 365 * 3  # 8-hour funding, 3 per day
    annualized = np.mean(funding_rates) * periods_per_year
    
    # Funding rate volatility
    fr_std = np.std(funding_rates)
    
    # Positive/negative ratio
    positive_ratio = np.sum(funding_rates > 0) / len(funding_rates)
    
    # Cumulative funding
    cumulative = np.cumsum(funding_rates)
    
    # Extreme funding events (> 3 std)
    extreme_threshold = np.mean(funding_rates) + 3 * fr_std
    extreme_events = np.sum(np.abs(funding_rates) > extreme_threshold)
    
    return {
        'mean_rate': np.mean(funding_rates),
        'annualized': annualized,
        'std': fr_std,
        'positive_ratio': positive_ratio,
        'max_rate': np.max(funding_rates),
        'min_rate': np.min(funding_rates),
        'cumulative_funding': cumulative[-1],
        'extreme_events': extreme_events
    }


def liquidation_analysis(
    liquidations: List[Dict],
    prices: np.ndarray
) -> Dict:
    """
    Analyze liquidation data.
    
    Parameters
    ----------
    liquidations : list
        List of liquidation events with 'side', 'size', 'price'
    prices : array
        Corresponding price series
        
    Returns
    -------
    dict
        Liquidation analytics
    """
    if not liquidations:
        return {'total_value': 0, 'long_ratio': 0, 'avg_size': 0}
    
    total_value = sum(liq['size'] * liq['price'] for liq in liquidations)
    long_liqs = sum(1 for liq in liquidations if liq['side'] == 'long')
    
    sizes = [liq['size'] for liq in liquidations]
    
    return {
        'count': len(liquidations),
        'total_value': total_value,
        'long_ratio': long_liqs / len(liquidations),
        'avg_size': np.mean(sizes),
        'max_size': np.max(sizes),
        'median_size': np.median(sizes)
    }


def cross_exchange_spread(
    prices_exchange_a: np.ndarray,
    prices_exchange_b: np.ndarray
) -> Tuple[np.ndarray, Dict]:
    """
    Calculate cross-exchange price spreads for arbitrage.
    
    Parameters
    ----------
    prices_exchange_a : array
        Prices from exchange A
    prices_exchange_b : array
        Prices from exchange B
        
    Returns
    -------
    tuple
        (spread series, spread statistics)
    """
    spread = prices_exchange_a - prices_exchange_b
    spread_pct = spread / prices_exchange_b * 100
    
    stats = {
        'mean_spread': np.mean(spread),
        'mean_spread_pct': np.mean(spread_pct),
        'std_spread': np.std(spread),
        'max_spread': np.max(np.abs(spread)),
        'arb_opportunities': np.sum(np.abs(spread_pct) > 0.1)  # > 10bp
    }
    
    return spread_pct, stats


def order_book_imbalance(
    bids: List[Tuple[float, float]],
    asks: List[Tuple[float, float]],
    depth_levels: int = 10
) -> float:
    """
    Calculate order book imbalance.
    
    Imbalance = (Bid Volume - Ask Volume) / (Bid Volume + Ask Volume)
    
    Parameters
    ----------
    bids : list
        List of (price, size) tuples
    asks : list
        List of (price, size) tuples
    depth_levels : int
        Number of levels to consider
        
    Returns
    -------
    float
        Imbalance ratio [-1, 1]
    """
    bid_volume = sum(size for _, size in bids[:depth_levels])
    ask_volume = sum(size for _, size in asks[:depth_levels])
    
    total = bid_volume + ask_volume
    if total == 0:
        return 0.0
    
    return (bid_volume - ask_volume) / total


def volume_profile(
    prices: np.ndarray,
    volumes: np.ndarray,
    n_bins: int = 50
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate volume profile (volume at price).
    
    Parameters
    ----------
    prices : array
        Price series
    volumes : array
        Volume series
    n_bins : int
        Number of price bins
        
    Returns
    -------
    tuple
        (price bins, volume at each bin)
    """
    price_range = (prices.min(), prices.max())
    bins = np.linspace(price_range[0], price_range[1], n_bins + 1)
    
    volume_at_price = np.zeros(n_bins)
    
    for i in range(n_bins):
        mask = (prices >= bins[i]) & (prices < bins[i + 1])
        volume_at_price[i] = volumes[mask].sum()
    
    bin_centers = (bins[:-1] + bins[1:]) / 2
    
    return bin_centers, volume_at_price


def point_of_control(
    prices: np.ndarray,
    volumes: np.ndarray,
    n_bins: int = 50
) -> float:
    """
    Find Point of Control (price with highest volume).
    """
    bin_centers, volume_at_price = volume_profile(prices, volumes, n_bins)
    poc_idx = np.argmax(volume_at_price)
    return bin_centers[poc_idx]


def whale_detection(
    trades: List[Dict],
    threshold_percentile: float = 99
) -> List[Dict]:
    """
    Detect whale trades based on size.
    
    Parameters
    ----------
    trades : list
        List of trades with 'size', 'price', 'side', 'timestamp'
    threshold_percentile : float
        Percentile for whale threshold
        
    Returns
    -------
    list
        Whale trades
    """
    sizes = [t['size'] for t in trades]
    threshold = np.percentile(sizes, threshold_percentile)
    
    return [t for t in trades if t['size'] >= threshold]


def market_impact_model(
    order_size: float,
    daily_volume: float,
    volatility: float,
    spread: float = 0.001
) -> Dict:
    """
    Estimate market impact of an order.
    
    Uses simplified Almgren-Chriss model.
    
    Parameters
    ----------
    order_size : float
        Order size
    daily_volume : float
        Average daily volume
    volatility : float
        Daily volatility
    spread : float
        Bid-ask spread
        
    Returns
    -------
    dict
        Impact estimates
    """
    # Participation rate
    participation = order_size / daily_volume
    
    # Temporary impact (immediate)
    temp_impact = spread / 2 + volatility * np.sqrt(participation)
    
    # Permanent impact
    perm_impact = volatility * participation * 0.1  # Simplified
    
    # Total impact
    total_impact = temp_impact + perm_impact
    
    return {
        'participation_rate': participation,
        'temporary_impact': temp_impact,
        'permanent_impact': perm_impact,
        'total_impact': total_impact,
        'cost_bps': total_impact * 10000
    }


if __name__ == "__main__":
    # Example usage
    np.random.seed(42)
    
    # Simulate crypto price data
    n = 365
    returns = np.random.normal(0.001, 0.05, n)  # High vol
    prices = 50000 * np.exp(np.cumsum(returns))  # BTC-like
    
    # Calculate volatility
    rv = realized_volatility(prices, window=30)
    print(f"30-day Realized Volatility: {rv[-1]*100:.1f}%")
    
    # Simulate funding rates
    funding_rates = np.random.normal(0.0001, 0.0003, n * 3)  # 8-hour
    fr_analysis = funding_rate_analysis(funding_rates, [datetime.now()] * len(funding_rates))
    print(f"Annualized Funding Rate: {fr_analysis['annualized']*100:.2f}%")
    
    # Order book imbalance
    bids = [(49900 - i * 10, 1.0 + np.random.random()) for i in range(20)]
    asks = [(50100 + i * 10, 0.8 + np.random.random()) for i in range(20)]
    imbalance = order_book_imbalance(bids, asks)
    print(f"Order Book Imbalance: {imbalance:.3f}")
