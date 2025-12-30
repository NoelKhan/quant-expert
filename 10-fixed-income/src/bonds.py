"""
Bond Pricing and Analytics

Comprehensive bond pricing with various conventions and analytics.
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple
from scipy.optimize import brentq
from enum import Enum


class DayCountConvention(Enum):
    """Day count conventions."""
    ACT_365 = "ACT/365"
    ACT_360 = "ACT/360"
    THIRTY_360 = "30/360"
    ACT_ACT = "ACT/ACT"


class Frequency(Enum):
    """Coupon frequency."""
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12


@dataclass
class Bond:
    """Bond specification."""
    face_value: float
    coupon_rate: float
    maturity_years: float
    frequency: Frequency = Frequency.SEMI_ANNUAL
    day_count: DayCountConvention = DayCountConvention.ACT_365


def price_bond(
    face_value: float,
    coupon_rate: float,
    ytm: float,
    maturity_years: float,
    frequency: int = 2
) -> float:
    """
    Price a bond using yield to maturity.
    
    Parameters
    ----------
    face_value : float
        Face/par value of bond
    coupon_rate : float
        Annual coupon rate
    ytm : float
        Yield to maturity (annual)
    maturity_years : float
        Years to maturity
    frequency : int
        Coupon payments per year
        
    Returns
    -------
    float
        Bond price
    """
    n_periods = int(maturity_years * frequency)
    period_rate = ytm / frequency
    coupon_payment = face_value * coupon_rate / frequency
    
    # Present value of coupons
    if period_rate == 0:
        pv_coupons = coupon_payment * n_periods
    else:
        pv_coupons = coupon_payment * (1 - (1 + period_rate)**(-n_periods)) / period_rate
    
    # Present value of principal
    pv_principal = face_value / (1 + period_rate)**n_periods
    
    return pv_coupons + pv_principal


def yield_to_maturity(
    price: float,
    face_value: float,
    coupon_rate: float,
    maturity_years: float,
    frequency: int = 2
) -> float:
    """
    Calculate yield to maturity from price.
    
    Uses root finding to solve for YTM.
    
    Parameters
    ----------
    price : float
        Current bond price
    face_value : float
        Face value
    coupon_rate : float
        Annual coupon rate
    maturity_years : float
        Years to maturity
    frequency : int
        Coupon payments per year
        
    Returns
    -------
    float
        Yield to maturity
    """
    def objective(ytm):
        return price_bond(face_value, coupon_rate, ytm, maturity_years, frequency) - price
    
    # Use Brent's method for root finding
    try:
        ytm = brentq(objective, -0.5, 1.0)
    except ValueError:
        # If bounds don't bracket root, try wider range
        ytm = brentq(objective, -0.99, 5.0)
    
    return ytm


def macaulay_duration(
    face_value: float,
    coupon_rate: float,
    ytm: float,
    maturity_years: float,
    frequency: int = 2
) -> float:
    """
    Calculate Macaulay duration.
    
    Macaulay duration is the weighted average time to receive cash flows.
    
    Returns
    -------
    float
        Macaulay duration in years
    """
    n_periods = int(maturity_years * frequency)
    period_rate = ytm / frequency
    coupon_payment = face_value * coupon_rate / frequency
    price = price_bond(face_value, coupon_rate, ytm, maturity_years, frequency)
    
    weighted_time = 0.0
    for t in range(1, n_periods + 1):
        cf = coupon_payment
        if t == n_periods:
            cf += face_value
        
        pv = cf / (1 + period_rate)**t
        time_years = t / frequency
        weighted_time += time_years * pv
    
    return weighted_time / price


def modified_duration(
    face_value: float,
    coupon_rate: float,
    ytm: float,
    maturity_years: float,
    frequency: int = 2
) -> float:
    """
    Calculate Modified duration.
    
    Modified duration = Macaulay duration / (1 + ytm/k)
    
    Returns
    -------
    float
        Modified duration in years
    """
    mac_dur = macaulay_duration(face_value, coupon_rate, ytm, maturity_years, frequency)
    return mac_dur / (1 + ytm / frequency)


def effective_duration(
    face_value: float,
    coupon_rate: float,
    ytm: float,
    maturity_years: float,
    frequency: int = 2,
    yield_change: float = 0.0001  # 1 bp
) -> float:
    """
    Calculate Effective duration using numerical differentiation.
    
    Effective duration = (P_down - P_up) / (2 * P_0 * Δy)
    
    Returns
    -------
    float
        Effective duration
    """
    p0 = price_bond(face_value, coupon_rate, ytm, maturity_years, frequency)
    p_up = price_bond(face_value, coupon_rate, ytm + yield_change, maturity_years, frequency)
    p_down = price_bond(face_value, coupon_rate, ytm - yield_change, maturity_years, frequency)
    
    return (p_down - p_up) / (2 * p0 * yield_change)


def convexity(
    face_value: float,
    coupon_rate: float,
    ytm: float,
    maturity_years: float,
    frequency: int = 2
) -> float:
    """
    Calculate bond convexity.
    
    Convexity measures the curvature of price-yield relationship.
    
    Returns
    -------
    float
        Convexity
    """
    n_periods = int(maturity_years * frequency)
    period_rate = ytm / frequency
    coupon_payment = face_value * coupon_rate / frequency
    price = price_bond(face_value, coupon_rate, ytm, maturity_years, frequency)
    
    weighted_time_sq = 0.0
    for t in range(1, n_periods + 1):
        cf = coupon_payment
        if t == n_periods:
            cf += face_value
        
        pv = cf / (1 + period_rate)**t
        time_years = t / frequency
        weighted_time_sq += time_years * (time_years + 1 / frequency) * pv
    
    return weighted_time_sq / (price * (1 + period_rate)**2)


def dv01(
    face_value: float,
    coupon_rate: float,
    ytm: float,
    maturity_years: float,
    frequency: int = 2
) -> float:
    """
    Calculate DV01 (Dollar Value of 01).
    
    DV01 is the change in price for a 1 basis point change in yield.
    
    Returns
    -------
    float
        DV01
    """
    bp = 0.0001  # 1 basis point
    p0 = price_bond(face_value, coupon_rate, ytm, maturity_years, frequency)
    p_up = price_bond(face_value, coupon_rate, ytm + bp, maturity_years, frequency)
    
    return -(p_up - p0)


def price_change_estimate(
    face_value: float,
    coupon_rate: float,
    ytm: float,
    yield_change: float,
    maturity_years: float,
    frequency: int = 2,
    use_convexity: bool = True
) -> Tuple[float, float]:
    """
    Estimate price change using duration and convexity.
    
    ΔP/P ≈ -D * Δy + 0.5 * C * (Δy)²
    
    Parameters
    ----------
    yield_change : float
        Change in yield
    use_convexity : bool
        Include convexity adjustment
        
    Returns
    -------
    tuple
        (estimated price change, actual price change)
    """
    mod_dur = modified_duration(face_value, coupon_rate, ytm, maturity_years, frequency)
    p0 = price_bond(face_value, coupon_rate, ytm, maturity_years, frequency)
    
    # Duration approximation
    pct_change = -mod_dur * yield_change
    
    if use_convexity:
        conv = convexity(face_value, coupon_rate, ytm, maturity_years, frequency)
        pct_change += 0.5 * conv * yield_change**2
    
    estimated_change = p0 * pct_change
    
    # Actual price change
    p1 = price_bond(face_value, coupon_rate, ytm + yield_change, maturity_years, frequency)
    actual_change = p1 - p0
    
    return estimated_change, actual_change


def accrued_interest(
    face_value: float,
    coupon_rate: float,
    days_since_last_coupon: int,
    days_in_period: int
) -> float:
    """
    Calculate accrued interest.
    
    Parameters
    ----------
    face_value : float
        Face value of bond
    coupon_rate : float
        Annual coupon rate
    days_since_last_coupon : int
        Days since last coupon payment
    days_in_period : int
        Days in coupon period
        
    Returns
    -------
    float
        Accrued interest
    """
    coupon = face_value * coupon_rate / 2  # Assuming semi-annual
    return coupon * days_since_last_coupon / days_in_period


def clean_to_dirty_price(
    clean_price: float,
    face_value: float,
    coupon_rate: float,
    days_since_last_coupon: int,
    days_in_period: int
) -> float:
    """Convert clean price to dirty (full) price."""
    ai = accrued_interest(face_value, coupon_rate, days_since_last_coupon, days_in_period)
    return clean_price + ai


def dirty_to_clean_price(
    dirty_price: float,
    face_value: float,
    coupon_rate: float,
    days_since_last_coupon: int,
    days_in_period: int
) -> float:
    """Convert dirty (full) price to clean price."""
    ai = accrued_interest(face_value, coupon_rate, days_since_last_coupon, days_in_period)
    return dirty_price - ai


def key_rate_duration(
    cash_flows: List[float],
    times: List[float],
    zero_rates: List[float],
    key_rate_maturity: float,
    bump_size: float = 0.0001
) -> float:
    """
    Calculate key rate duration for a specific maturity.
    
    Key rate duration measures sensitivity to changes in a specific
    point on the yield curve.
    
    Parameters
    ----------
    cash_flows : list
        Bond cash flows
    times : list
        Times to cash flows
    zero_rates : list
        Zero rates for each time
    key_rate_maturity : float
        Maturity point to bump
    bump_size : float
        Size of rate bump
        
    Returns
    -------
    float
        Key rate duration
    """
    # Price with current rates
    p0 = sum(cf * np.exp(-r * t) for cf, t, r in zip(cash_flows, times, zero_rates))
    
    # Bump rate at key maturity (simple interpolation effect)
    bumped_rates = []
    for t, r in zip(times, zero_rates):
        # Linear interpolation of bump effect
        if t <= key_rate_maturity:
            weight = t / key_rate_maturity if key_rate_maturity > 0 else 0
        else:
            weight = max(0, 1 - (t - key_rate_maturity) / key_rate_maturity)
        bumped_rates.append(r + bump_size * weight)
    
    # Price with bumped rates
    p_up = sum(cf * np.exp(-r * t) for cf, t, r in zip(cash_flows, times, bumped_rates))
    
    return -(p_up - p0) / (p0 * bump_size)


if __name__ == "__main__":
    # Example: 5-year bond, 5% coupon, semi-annual
    face_value = 1000
    coupon_rate = 0.05
    ytm = 0.04
    maturity_years = 5
    
    print("Bond Analytics Example")
    print("=" * 40)
    print(f"Face Value: ${face_value}")
    print(f"Coupon Rate: {coupon_rate*100}%")
    print(f"YTM: {ytm*100}%")
    print(f"Maturity: {maturity_years} years")
    print()
    
    price = price_bond(face_value, coupon_rate, ytm, maturity_years)
    print(f"Price: ${price:.2f}")
    
    mac_dur = macaulay_duration(face_value, coupon_rate, ytm, maturity_years)
    mod_dur = modified_duration(face_value, coupon_rate, ytm, maturity_years)
    conv = convexity(face_value, coupon_rate, ytm, maturity_years)
    dv = dv01(face_value, coupon_rate, ytm, maturity_years)
    
    print(f"Macaulay Duration: {mac_dur:.4f} years")
    print(f"Modified Duration: {mod_dur:.4f}")
    print(f"Convexity: {conv:.4f}")
    print(f"DV01: ${dv:.4f}")
    
    # Price change for 50bp yield increase
    yield_change = 0.005
    est_change, actual_change = price_change_estimate(
        face_value, coupon_rate, ytm, yield_change, maturity_years
    )
    print()
    print(f"For {yield_change*10000:.0f}bp yield increase:")
    print(f"  Estimated price change: ${est_change:.4f}")
    print(f"  Actual price change:    ${actual_change:.4f}")
    print(f"  Error: ${abs(est_change - actual_change):.4f}")
