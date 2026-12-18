"""Known-answer checks for quant_core option pricing.

Reference values: Hull, "Options, Futures and Other Derivatives",
S=100, K=100, T=1, r=5%, sigma=20% -> call 10.4506, put 5.5735.
"""

import numpy as np
import pytest

from quant_core import BinomialTree, BlackScholes, MonteCarloPricer
from quant_core.pricing.black_scholes import (
    _bs_call_price_vectorized,
    price_option_surface,
)
from quant_core.pricing.monte_carlo import VarianceReduction, price_european_call_fast

ATM = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2)


def test_black_scholes_reference_values():
    bs = BlackScholes(**ATM)
    assert bs.call_price() == pytest.approx(10.4506, abs=1e-4)
    assert bs.put_price() == pytest.approx(5.5735, abs=1e-4)


@pytest.mark.parametrize("K", [80.0, 100.0, 125.0])
@pytest.mark.parametrize("q", [0.0, 0.03])
def test_put_call_parity(K, q):
    bs = BlackScholes(S=100.0, K=K, T=0.75, r=0.04, sigma=0.3, q=q)
    lhs = bs.call_price() - bs.put_price()
    rhs = 100.0 * np.exp(-q * 0.75) - K * np.exp(-0.04 * 0.75)
    assert lhs == pytest.approx(rhs, abs=1e-10)


def test_expiry_is_intrinsic():
    assert BlackScholes(110, 100, 0.0, 0.05, 0.2).call_price() == 10
    assert BlackScholes(90, 100, 0.0, 0.05, 0.2).put_price() == 10


def _bumped(field, h, **base):
    up = dict(base, **{field: base[field] + h})
    dn = dict(base, **{field: base[field] - h})
    return BlackScholes(**up), BlackScholes(**dn)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_finite_differences(kind):
    base = dict(S=100.0, K=95.0, T=0.5, r=0.03, sigma=0.25, q=0.01)
    bs = BlackScholes(**base)

    def price(b):
        return b.call_price() if kind == "call" else b.put_price()

    up, dn = _bumped("S", 0.01, **base)
    assert bs.delta(kind) == pytest.approx((price(up) - price(dn)) / 0.02, abs=1e-6)
    assert bs.gamma() == pytest.approx((price(up) - 2 * price(bs) + price(dn)) / 0.01**2, rel=1e-4)
    up, dn = _bumped("sigma", 1e-5, **base)
    assert bs.vega() == pytest.approx((price(up) - price(dn)) / 2e-5, rel=1e-6)
    up, dn = _bumped("r", 1e-6, **base)
    assert bs.rho(kind) == pytest.approx((price(up) - price(dn)) / 2e-6, rel=1e-5)
    # theta is dV/dt (calendar time), i.e. minus the derivative in T
    up, dn = _bumped("T", 1e-6, **base)
    assert bs.theta(kind) == pytest.approx(-(price(up) - price(dn)) / 2e-6, rel=1e-5)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_implied_vol_round_trip(kind):
    bs = BlackScholes(S=100, K=110, T=0.5, r=0.02, sigma=0.35)
    target = bs.call_price() if kind == "call" else bs.put_price()
    guess = BlackScholes(S=100, K=110, T=0.5, r=0.02, sigma=0.2)
    assert guess.implied_volatility(target, kind) == pytest.approx(0.35, abs=1e-6)


def test_binomial_converges_to_black_scholes():
    tree = BinomialTree(**ATM, n_steps=1000)
    assert tree.price_call() == pytest.approx(10.4506, abs=0.01)
    assert tree.price_put() == pytest.approx(5.5735, abs=0.01)


def test_american_options_on_the_tree():
    tree = BinomialTree(**ATM, n_steps=500)
    # no dividends: early exercise of a call is never optimal
    assert tree.price_call("american") == pytest.approx(tree.price_call(), abs=1e-9)
    # an American put is worth more than the European one (~6.09 vs 5.57)
    assert tree.price_put("american") == pytest.approx(6.09, abs=0.01)


def test_monte_carlo_matches_black_scholes():
    mc = MonteCarloPricer(**ATM, n_simulations=200_000, n_steps=1, seed=7)
    price, se = mc.price_european_call()
    assert abs(price - 10.4506) < 4 * se
    assert se < 0.03
    put, se_put = mc.price_european_put()
    assert abs(put - 5.5735) < 4 * se_put


def test_antithetic_standard_error_is_honest():
    """Reported SE must match the real spread of estimates across seeds."""
    estimates, reported = [], []
    for seed in range(40):
        mc = MonteCarloPricer(**ATM, n_simulations=2_000, n_steps=1, seed=seed)
        price, se = mc.price_european_call(VarianceReduction.ANTITHETIC)
        estimates.append(price)
        reported.append(se)
    ratio = np.std(estimates, ddof=1) / np.mean(reported)
    assert 0.7 < ratio < 1.4


def test_fast_pricer_matches_black_scholes():
    price, se = price_european_call_fast(**ATM, n_simulations=400_000, seed=3)
    assert abs(price - 10.4506) < 4 * se


def test_vectorised_call_price_is_exact():
    spots = np.array([80.0, 100.0, 120.0])
    exact = [BlackScholes(s, 100, 1, 0.05, 0.2).call_price() for s in spots]
    np.testing.assert_allclose(_bs_call_price_vectorized(spots, 100, 1, 0.05, 0.2), exact, atol=1e-10)


def test_price_surface_shape_and_monotonicity():
    surface = price_option_surface(100, np.array([90.0, 100, 110]), np.array([0.5, 1.0]), 0.05, 0.2)
    assert surface.shape == (2, 3)
    assert np.all(np.diff(surface, axis=1) < 0)  # call falls as strike rises
    assert np.all(np.diff(surface, axis=0) > 0)  # and rises with maturity
