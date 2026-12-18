"""Module 10: bond maths and curve building against known answers."""

import numpy as np
import pytest

from bonds import (
    convexity,
    dv01,
    effective_duration,
    macaulay_duration,
    modified_duration,
    price_bond,
    yield_to_maturity,
)
from yield_curve import RateQuote, YieldCurve, bootstrap_curve, fit_nelson_siegel, nelson_siegel


def test_par_bond_prices_at_par():
    assert price_bond(100, 0.05, 0.05, 10) == pytest.approx(100.0, abs=1e-10)


def test_known_bond_price():
    # 10y 5% semi-annual coupon at a 6% yield: textbook 92.5613
    assert price_bond(100, 0.05, 0.06, 10) == pytest.approx(92.5613, abs=1e-4)


def test_price_equals_discounted_cash_flows():
    flows = [2.0] * 9 + [102.0]
    expected = sum(cf / 1.035 ** (i + 1) for i, cf in enumerate(flows))
    assert price_bond(100, 0.04, 0.07, 5) == pytest.approx(expected, abs=1e-10)


def test_zero_coupon_duration_is_maturity():
    assert macaulay_duration(100, 0.0, 0.05, 7) == pytest.approx(7.0)


@pytest.mark.parametrize("ytm", [0.02, 0.06, 0.11])
def test_yield_round_trip(ytm):
    price = price_bond(100, 0.045, ytm, 12)
    assert yield_to_maturity(price, 100, 0.045, 12) == pytest.approx(ytm, abs=1e-10)


def test_duration_and_convexity_match_finite_differences():
    args = dict(face_value=100, coupon_rate=0.05, maturity_years=10, frequency=2)
    y, h = 0.06, 1e-5
    p0 = price_bond(ytm=y, **args)
    up, dn = price_bond(ytm=y + h, **args), price_bond(ytm=y - h, **args)
    assert modified_duration(ytm=y, **args) == pytest.approx(-(up - dn) / (2 * h * p0), rel=1e-6)
    assert effective_duration(ytm=y, **args) == pytest.approx(modified_duration(ytm=y, **args), rel=1e-4)
    assert convexity(ytm=y, **args) == pytest.approx((up - 2 * p0 + dn) / (h * h * p0), rel=1e-4)
    assert dv01(ytm=y, **args) == pytest.approx(modified_duration(ytm=y, **args) * p0 * 1e-4, rel=1e-3)


def test_flat_curve_discount_and_forward():
    curve = YieldCurve(np.array([1.0, 2, 5, 10]), np.array([0.04] * 4))
    assert curve.discount_factor(3.0) == pytest.approx(np.exp(-0.12))
    assert curve.forward_rate(2, 5) == pytest.approx(0.04)


def test_bootstrap_reprices_its_inputs():
    quotes = [
        RateQuote(0.5, 0.030, "deposit"),
        RateQuote(1.0, 0.032, "deposit"),
        RateQuote(2.0, 0.035, "swap"),
        RateQuote(5.0, 0.040, "swap"),
        RateQuote(10.0, 0.043, "swap"),
    ]
    curve = bootstrap_curve(quotes)
    assert curve.discount_factor(0.5) == pytest.approx(1 / (1 + 0.030 * 0.5), abs=1e-6)
    for q in quotes[2:]:
        assert curve.par_rate(q.maturity) == pytest.approx(q.rate, abs=1e-4)


def test_nelson_siegel_fit_recovers_parameters():
    t = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30])
    true = (0.05, -0.02, 0.01, 1.5)
    rates = nelson_siegel(t, *true)
    params = fit_nelson_siegel(t, rates)
    fitted = nelson_siegel(t, *params)
    np.testing.assert_allclose(fitted, rates, atol=1e-5)
