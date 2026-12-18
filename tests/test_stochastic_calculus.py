"""Module 15: simulated processes match their analytic moments."""

import warnings

import numpy as np
import pytest

from quant_core import BlackScholes
from sde import (
    black_scholes_pde_explicit,
    brownian_motion,
    cir_process,
    euler_maruyama,
    geometric_brownian_motion,
    heston_model,
    merton_jump_diffusion,
    milstein_scheme,
    ornstein_uhlenbeck,
)


@pytest.fixture(autouse=True)
def _seed():
    np.random.seed(2024)


def test_brownian_variance_is_time():
    _, W = brownian_motion(2.0, 50, 50_000)
    assert W[:, -1].var() == pytest.approx(2.0, rel=0.03)


def test_gbm_moments():
    _, S = geometric_brownian_motion(100, 0.05, 0.2, 1.0, 12, 100_000)
    assert S[:, -1].mean() == pytest.approx(100 * np.exp(0.05), rel=0.005)
    assert np.log(S[:, -1]).std() == pytest.approx(0.2, rel=0.01)


def test_ou_mean_and_variance():
    theta, mu, sigma, T = 2.0, 1.0, 0.5, 1.0
    _, X = ornstein_uhlenbeck(0.0, theta, mu, sigma, T, 50, 100_000)
    assert X[:, -1].mean() == pytest.approx(mu * (1 - np.exp(-theta * T)), abs=0.01)
    var = sigma**2 / (2 * theta) * (1 - np.exp(-2 * theta * T))
    assert X[:, -1].var() == pytest.approx(var, rel=0.03)


def test_cir_mean_and_positivity():
    kappa, theta, T = 1.5, 0.04, 2.0
    _, X = cir_process(0.09, kappa, theta, 0.2, T, 200, 50_000)
    expected = theta + (0.09 - theta) * np.exp(-kappa * T)
    assert X[:, -1].mean() == pytest.approx(expected, rel=0.02)
    assert X.min() >= 0


def test_heston_is_a_martingale_after_discounting():
    _, S, v = heston_model(
        S0=100,
        v0=0.04,
        mu=0.03,
        kappa=2.0,
        theta=0.04,
        sigma=0.3,
        rho=-0.7,
        T=1.0,
        n_steps=100,
        n_paths=50_000,
    )
    assert S[:, -1].mean() == pytest.approx(100 * np.exp(0.03), rel=0.01)
    assert v.min() >= 0


def test_merton_is_a_martingale_after_discounting():
    _, S = merton_jump_diffusion(100, 0.05, 0.15, 3.0, -0.02, 0.1, 1.0, 50, 50_000)
    assert S[:, -1].mean() == pytest.approx(100 * np.exp(0.05), rel=0.01)


@pytest.mark.parametrize("scheme", ["euler", "milstein"])
def test_schemes_on_gbm(scheme):
    mu, sig = 0.05, 0.2
    drift = lambda x, t: mu * x  # noqa: E731
    diff = lambda x, t: sig * x  # noqa: E731
    if scheme == "euler":
        _, X = euler_maruyama(drift, diff, 100.0, 1.0, 100, 50_000)
    else:
        _, X = milstein_scheme(drift, diff, lambda x, t: sig, 100.0, 1.0, 100, 50_000)
    assert X[:, -1].mean() == pytest.approx(100 * np.exp(mu), rel=0.005)


@pytest.mark.parametrize("is_call", [True, False])
def test_explicit_pde_matches_black_scholes(is_call):
    S, _, V = black_scholes_pde_explicit(200, 100, 0.05, 0.2, 1.0, 2000, 200, is_call)
    bs = BlackScholes(100, 100, 1.0, 0.05, 0.2)
    exact = bs.call_price() if is_call else bs.put_price()
    assert V[0, np.argmin(abs(S - 100))] == pytest.approx(exact, abs=0.01)


def test_explicit_pde_refuses_unstable_grid():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        S, _, V = black_scholes_pde_explicit(200, 100, 0.05, 0.2, 1.0, 200, 200)
    assert any("unstable" in str(w.message) for w in caught)
    assert np.isfinite(V).all()
    assert V[0, np.argmin(abs(S - 100))] == pytest.approx(10.4506, abs=0.01)
