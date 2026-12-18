"""
Yield Curve Construction

Bootstrap, interpolate, and fit parametric yield curve models.
"""

import numpy as np
from scipy.optimize import minimize_scalar, minimize, brentq
from scipy.interpolate import CubicSpline, interp1d
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class RateQuote:
    """Market rate quote."""

    maturity: float  # Years
    rate: float  # Rate value
    instrument: str  # "deposit", "future", "swap"


class YieldCurve:
    """Yield curve object with various interpolation methods."""

    def __init__(self, maturities: np.ndarray, zero_rates: np.ndarray):
        """
        Initialize yield curve.

        Parameters
        ----------
        maturities : array
            Maturities in years
        zero_rates : array
            Zero/spot rates
        """
        self.maturities = np.array(maturities)
        self.zero_rates = np.array(zero_rates)

        # Build interpolators
        self._linear_interp = interp1d(maturities, zero_rates, kind="linear", fill_value="extrapolate")

        if len(maturities) >= 4:
            self._cubic_interp = CubicSpline(maturities, zero_rates)
        else:
            self._cubic_interp = self._linear_interp

    def zero_rate(self, t: float, method: str = "cubic") -> float:
        """Get zero rate for maturity t."""
        if method == "linear":
            return float(self._linear_interp(t))
        return float(self._cubic_interp(t))

    def discount_factor(self, t: float) -> float:
        """Get discount factor for maturity t."""
        r = self.zero_rate(t)
        return np.exp(-r * t)

    def forward_rate(self, t1: float, t2: float) -> float:
        """Get forward rate from t1 to t2."""
        if t2 <= t1:
            raise ValueError("t2 must be greater than t1")

        df1 = self.discount_factor(t1)
        df2 = self.discount_factor(t2)

        return (np.log(df1 / df2)) / (t2 - t1)

    def instantaneous_forward(self, t: float, dt: float = 0.001) -> float:
        """Get instantaneous forward rate at t."""
        return self.forward_rate(t, t + dt)

    def par_rate(self, maturity: float, frequency: int = 2) -> float:
        """
        Calculate par swap rate for given maturity.

        The par rate is the fixed rate that makes a swap value zero.
        """
        n_periods = int(maturity * frequency)
        times = np.array([(i + 1) / frequency for i in range(n_periods)])

        discount_sum = sum(self.discount_factor(t) for t in times)
        df_final = self.discount_factor(maturity)

        return frequency * (1 - df_final) / discount_sum


def bootstrap_curve(quotes: List[RateQuote]) -> YieldCurve:
    """
    Bootstrap yield curve from market quotes.

    Handles deposits, futures/FRAs, and swaps.

    Parameters
    ----------
    quotes : list
        List of RateQuote objects sorted by maturity

    Returns
    -------
    YieldCurve
        Bootstrapped yield curve
    """
    quotes = sorted(quotes, key=lambda x: x.maturity)
    maturities = []
    zero_rates = []

    for quote in quotes:
        t = quote.maturity
        rate = quote.rate

        if quote.instrument == "deposit":
            # Simple interest deposit: DF = 1 / (1 + r * t)
            df = 1 / (1 + rate * t)
            zero_rate = -np.log(df) / t

        elif quote.instrument == "future":
            # Forward rate from previous maturity
            if len(maturities) == 0:
                raise ValueError("Need deposit rate before futures")

            prev_t = maturities[-1]
            prev_df = np.exp(-zero_rates[-1] * prev_t)

            # Future implies forward rate
            fwd_df = 1 / (1 + rate * (t - prev_t))
            df = prev_df * fwd_df
            zero_rate = -np.log(df) / t

        elif quote.instrument == "swap":
            # Swap rate implies par rate
            frequency = 2  # Semi-annual swaps
            n_periods = int(t * frequency)

            # Build temporary curve for interpolation
            if len(maturities) >= 2:
                YieldCurve(maturities, zero_rates)

            def swap_value(zr):
                # Calculate swap value with trial zero rate
                temp_mats = maturities + [t]
                temp_rates = list(zero_rates) + [zr]
                curve = YieldCurve(temp_mats, temp_rates)

                # Fixed leg
                fixed_leg = 0
                for i in range(1, n_periods + 1):
                    ti = i / frequency
                    fixed_leg += rate / frequency * curve.discount_factor(ti)
                fixed_leg += curve.discount_factor(t)

                # Floating leg = 1 (at inception)
                return fixed_leg - 1

            # Find zero rate that prices swap at par
            zero_rate = brentq(swap_value, -0.1, 0.5)

        else:
            raise ValueError(f"Unknown instrument: {quote.instrument}")

        maturities.append(t)
        zero_rates.append(zero_rate)

    return YieldCurve(np.array(maturities), np.array(zero_rates))


def nelson_siegel(t: np.ndarray, beta0: float, beta1: float, beta2: float, tau: float) -> np.ndarray:
    """
    Nelson-Siegel yield curve model.

    y(t) = β₀ + β₁ * (1 - e^(-t/τ)) / (t/τ) + β₂ * ((1 - e^(-t/τ)) / (t/τ) - e^(-t/τ))

    Parameters
    ----------
    t : array
        Maturities
    beta0 : float
        Long-term rate (level)
    beta1 : float
        Short-term rate adjustment (slope)
    beta2 : float
        Medium-term hump (curvature)
    tau : float
        Time constant

    Returns
    -------
    array
        Zero rates
    """
    t = np.maximum(t, 1e-6)  # Avoid division by zero
    x = t / tau

    factor1 = (1 - np.exp(-x)) / x
    factor2 = factor1 - np.exp(-x)

    return beta0 + beta1 * factor1 + beta2 * factor2


def svensson(
    t: np.ndarray, beta0: float, beta1: float, beta2: float, beta3: float, tau1: float, tau2: float
) -> np.ndarray:
    """
    Svensson extended Nelson-Siegel model.

    Adds a second hump factor for more flexibility.

    Parameters
    ----------
    t : array
        Maturities
    beta0, beta1, beta2, beta3 : float
        Model parameters
    tau1, tau2 : float
        Time constants

    Returns
    -------
    array
        Zero rates
    """
    t = np.maximum(t, 1e-6)

    x1 = t / tau1
    x2 = t / tau2

    factor1 = (1 - np.exp(-x1)) / x1
    factor2 = factor1 - np.exp(-x1)
    factor3 = (1 - np.exp(-x2)) / x2 - np.exp(-x2)

    return beta0 + beta1 * factor1 + beta2 * factor2 + beta3 * factor3


def fit_nelson_siegel(
    maturities: np.ndarray, rates: np.ndarray, initial_params: Optional[Tuple] = None
) -> Tuple[float, float, float, float]:
    """
    Fit Nelson-Siegel model to market rates.

    Parameters
    ----------
    maturities : array
        Market maturities
    rates : array
        Market rates
    initial_params : tuple, optional
        Initial (beta0, beta1, beta2, tau)

    Returns
    -------
    tuple
        Fitted parameters (beta0, beta1, beta2, tau)
    """
    maturities = np.asarray(maturities, dtype=float)
    rates = np.asarray(rates, dtype=float)

    # For a fixed tau the model is linear in the betas, so solve those by
    # least squares and search only over tau ("profiling"). This finds the
    # exact optimum where a 4-parameter Nelder-Mead stalls at ~1bp error.
    def betas_for(tau):
        x = maturities / tau
        f1 = (1 - np.exp(-x)) / x
        design = np.column_stack([np.ones_like(x), f1, f1 - np.exp(-x)])
        betas, *_ = np.linalg.lstsq(design, rates, rcond=None)
        return betas, np.sum((design @ betas - rates) ** 2)

    def sse(log_tau):
        return betas_for(np.exp(log_tau))[1]

    if initial_params is not None:
        start = np.log(max(initial_params[3], 1e-3))
        grid = np.append(np.linspace(np.log(0.05), np.log(30.0), 60), start)
    else:
        grid = np.linspace(np.log(0.05), np.log(30.0), 60)
    best = grid[np.argmin([sse(g) for g in grid])]
    result = minimize_scalar(sse, bracket=(best - 0.1, best, best + 0.1))
    tau = float(np.exp(result.x if result.fun <= sse(best) else best))
    betas, _ = betas_for(tau)
    return (float(betas[0]), float(betas[1]), float(betas[2]), tau)


def fit_svensson(
    maturities: np.ndarray, rates: np.ndarray, initial_params: Optional[Tuple] = None
) -> Tuple[float, float, float, float, float, float]:
    """
    Fit Svensson model to market rates.

    Parameters
    ----------
    maturities : array
        Market maturities
    rates : array
        Market rates
    initial_params : tuple, optional
        Initial parameters

    Returns
    -------
    tuple
        Fitted parameters
    """
    if initial_params is None:
        initial_params = (rates[-1], rates[0] - rates[-1], 0.0, 0.0, 1.0, 5.0)

    def objective(params):
        beta0, beta1, beta2, beta3, tau1, tau2 = params
        if tau1 <= 0 or tau2 <= 0:
            return 1e10
        fitted = svensson(maturities, beta0, beta1, beta2, beta3, tau1, tau2)
        return np.sum((fitted - rates) ** 2)

    result = minimize(objective, initial_params, method="Nelder-Mead", options={"maxiter": 20000})

    return tuple(result.x)


class NelsonSiegelCurve:
    """Nelson-Siegel yield curve model."""

    def __init__(self, beta0: float, beta1: float, beta2: float, tau: float):
        self.beta0 = beta0
        self.beta1 = beta1
        self.beta2 = beta2
        self.tau = tau

    @classmethod
    def fit(cls, maturities: np.ndarray, rates: np.ndarray) -> "NelsonSiegelCurve":
        """Fit model to market data."""
        params = fit_nelson_siegel(maturities, rates)
        return cls(*params)

    def zero_rate(self, t: float) -> float:
        """Get zero rate for maturity t."""
        return float(nelson_siegel(np.array([t]), self.beta0, self.beta1, self.beta2, self.tau)[0])

    def discount_factor(self, t: float) -> float:
        """Get discount factor for maturity t."""
        return np.exp(-self.zero_rate(t) * t)

    def forward_rate(self, t1: float, t2: float) -> float:
        """Get forward rate from t1 to t2."""
        df1 = self.discount_factor(t1)
        df2 = self.discount_factor(t2)
        return np.log(df1 / df2) / (t2 - t1)


if __name__ == "__main__":
    # Example: Bootstrap a curve from market quotes
    print("Yield Curve Example")
    print("=" * 40)

    # Sample market quotes
    quotes = [
        RateQuote(0.25, 0.045, "deposit"),  # 3M deposit at 4.5%
        RateQuote(0.5, 0.047, "deposit"),  # 6M deposit at 4.7%
        RateQuote(1.0, 0.048, "swap"),  # 1Y swap at 4.8%
        RateQuote(2.0, 0.049, "swap"),  # 2Y swap at 4.9%
        RateQuote(5.0, 0.050, "swap"),  # 5Y swap at 5.0%
        RateQuote(10.0, 0.052, "swap"),  # 10Y swap at 5.2%
    ]

    curve = bootstrap_curve(quotes)

    print("\nBootstrapped Zero Rates:")
    for t in [0.25, 0.5, 1, 2, 5, 10]:
        zr = curve.zero_rate(t)
        df = curve.discount_factor(t)
        print(f"  {t:5.2f}Y: {zr*100:5.3f}%  (DF: {df:.6f})")

    print("\nForward Rates:")
    for t1, t2 in [(1, 2), (2, 5), (5, 10)]:
        fwd = curve.forward_rate(t1, t2)
        print(f"  {t1}Y-{t2}Y: {fwd*100:.3f}%")

    # Fit Nelson-Siegel
    maturities = np.array([q.maturity for q in quotes])
    rates = np.array([curve.zero_rate(t) for t in maturities])

    params = fit_nelson_siegel(maturities, rates)
    print("\nNelson-Siegel Parameters:")
    print(f"  β₀ (level): {params[0]*100:.3f}%")
    print(f"  β₁ (slope): {params[1]*100:.3f}%")
    print(f"  β₂ (curvature): {params[2]*100:.3f}%")
    print(f"  τ: {params[3]:.3f}")
