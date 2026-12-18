"""Module 04: ARIMA, GARCH, unit-root and cointegration tests on simulated series."""

import numpy as np
import pytest

from time_series import (
    ARIMAModel,
    GARCHModel,
    GJRGARCHModel,
    adf_test,
    cointegration_test,
    kpss_test,
    ljung_box_test,
)


@pytest.fixture(scope="module")
def rng():
    return np.random.default_rng(0)


def simulate_garch(n, omega, alpha, beta, gamma=0.0, seed=1):
    z = np.random.default_rng(seed).standard_normal(n)
    r = np.zeros(n)
    s2 = omega / (1 - alpha - beta - gamma / 2)
    for t in range(n):
        if t:
            s2 = omega + (alpha + gamma * (r[t - 1] < 0)) * r[t - 1] ** 2 + beta * s2
        r[t] = np.sqrt(s2) * z[t]
    return r


def test_ar1_recovers_phi(rng):
    e = rng.standard_normal(3000)
    y = np.zeros_like(e)
    for t in range(1, len(y)):
        y[t] = 0.6 * y[t - 1] + e[t]
    model = ARIMAModel(order=(1, 0, 0)).fit(y)
    assert model.ar_params[0] == pytest.approx(0.6, abs=0.04)
    assert model.sigma2 == pytest.approx(1.0, abs=0.08)


def test_garch_recovers_params_on_daily_scale_returns():
    # Daily-scale returns (omega ~1e-6) used to leave the optimiser at its start point.
    r = simulate_garch(5000, 1e-6, 0.10, 0.85)
    g = GARCHModel().fit(r)
    assert g.alpha[0] == pytest.approx(0.10, abs=0.04)
    assert g.beta[0] == pytest.approx(0.85, abs=0.06)
    assert g.persistence < 1


def test_garch_is_scale_invariant():
    r = simulate_garch(3000, 1e-6, 0.10, 0.85)
    a, b = GARCHModel().fit(r), GARCHModel().fit(r * 100)
    assert a.alpha[0] == pytest.approx(b.alpha[0], abs=1e-3)
    assert a.beta[0] == pytest.approx(b.beta[0], abs=1e-3)
    assert b.omega == pytest.approx(a.omega * 1e4, rel=1e-2)


def test_gjr_garch_detects_leverage():
    r = simulate_garch(6000, 1e-6, 0.03, 0.85, gamma=0.12)
    g = GJRGARCHModel().fit(r)
    assert g.gamma[0] > g.alpha[0]
    assert g.gamma[0] == pytest.approx(0.12, abs=0.06)


def test_adf_and_kpss_agree_on_stationarity(rng):
    noise = rng.standard_normal(1000)
    walk = np.cumsum(rng.standard_normal(1000))
    assert adf_test(noise)[1] < 0.01  # reject unit root
    assert adf_test(walk)[1] > 0.05  # cannot reject
    assert kpss_test(noise)[1] > 0.05  # cannot reject stationarity
    assert kpss_test(walk)[1] < 0.01  # reject


def test_ljung_box_white_noise_passes(rng):
    _, p = ljung_box_test(rng.standard_normal(2000))
    assert p > 0.05


def test_engle_granger_finds_the_hedge_ratio(rng):
    x = np.cumsum(rng.standard_normal(1000))
    y = 2 * x + 1 + 0.5 * rng.standard_normal(1000)
    stat, _, res = cointegration_test(y, x)
    assert res["is_cointegrated"]
    assert res["hedge_ratio"] == pytest.approx(2.0, abs=0.02)
    assert res["intercept"] == pytest.approx(1.0, abs=0.2)
    other = np.cumsum(rng.standard_normal(1000))
    assert not cointegration_test(other, x)[2]["is_cointegrated"]
