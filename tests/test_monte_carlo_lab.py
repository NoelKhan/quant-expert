"""Module 14: every estimator lands on the Black-Scholes price."""

import numpy as np
import pytest
from scipy.stats import norm

from monte_carlo import (
    american_option_lsm,
    antithetic_variates,
    asian_option_mc,
    barrier_option_mc,
    control_variates,
    halton_sequence,
    importance_sampling,
    quasi_monte_carlo_european,
    stratified_sampling,
)
from quant_core import BinomialTree, BlackScholes

S, K, r, sigma, T = 100.0, 100.0, 0.05, 0.2, 1.0
BS_CALL = BlackScholes(S, K, T, r, sigma).call_price()


def call_payoff(Z, S=S, K=K, r=r, sigma=sigma, T=T):
    S_T = S * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
    return np.maximum(S_T - K, 0) * np.exp(-r * T)


@pytest.fixture(autouse=True)
def _seed():
    np.random.seed(1234)


def test_halton_base_2_is_van_der_corput():
    np.testing.assert_allclose(halton_sequence(7, 2), [0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875])


def test_antithetic():
    res = antithetic_variates(call_payoff, 100_000)
    assert abs(res.value - BS_CALL) < 4 * res.std_error


def test_control_variate_beats_plain_mc():
    Z = np.random.normal(size=100_000)
    pay = call_payoff(Z)
    s_T = S * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
    res = control_variates(pay, np.exp(-r * T) * s_T, S)  # E[e^-rT S_T] = S
    assert abs(res.value - BS_CALL) < 4 * res.std_error
    assert res.std_error < 0.5 * pay.std() / np.sqrt(len(pay))


def test_importance_sampling_deep_otm():
    k_far = 160.0
    exact = BlackScholes(S, k_far, T, r, sigma).call_price()
    shift = (np.log(k_far / S) - (r - 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    res = importance_sampling(call_payoff, shift, 100_000, K=k_far)
    assert abs(res.value - exact) < 4 * res.std_error
    assert res.value == pytest.approx(exact, rel=0.02)


def test_stratified():
    res = stratified_sampling(call_payoff, 100, 1_000)
    assert res.value == pytest.approx(BS_CALL, abs=0.02)


def test_quasi_monte_carlo_is_close():
    res = quasi_monte_carlo_european(S, K, r, sigma, T, 2**14)
    assert res.value == pytest.approx(BS_CALL, abs=0.02)


def test_geometric_asian_matches_closed_form():
    n = 50
    res = asian_option_mc(S, K, r, sigma, T, 100_000, n, average_type="geometric")
    # discrete geometric-average call (Kemna-Vorst style closed form)
    sig_g = sigma * np.sqrt((n + 1) * (2 * n + 1) / (6 * n * n))
    mu_g = (r - 0.5 * sigma**2) * (n + 1) / (2 * n) + 0.5 * sig_g**2
    d1 = (np.log(S / K) + (mu_g + 0.5 * sig_g**2) * T) / (sig_g * np.sqrt(T))
    d2 = d1 - sig_g * np.sqrt(T)
    exact = np.exp(-r * T) * (S * np.exp(mu_g * T) * norm.cdf(d1) - K * norm.cdf(d2))
    assert abs(res.value - exact) < 4 * res.std_error


def test_barrier_in_out_parity():
    common = dict(S=S, K=K, H=90.0, r=r, sigma=sigma, T=T, n_paths=50_000, n_steps=50)
    np.random.seed(7)
    out = barrier_option_mc(barrier_type="down-and-out", **common)
    np.random.seed(7)
    knock_in = barrier_option_mc(barrier_type="down-and-in", **common)
    assert out.value + knock_in.value == pytest.approx(BS_CALL, abs=0.15)
    assert out.value < BS_CALL


def test_lsm_american_put_close_to_binomial():
    tree = BinomialTree(S, K, T, r, sigma, n_steps=500).price_put("american")
    res = american_option_lsm(S, K, r, sigma, T, 100_000, 50, is_call=False)
    assert res.value == pytest.approx(tree, abs=0.08)
    assert res.value > BlackScholes(S, K, T, r, sigma).put_price()
