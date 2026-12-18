"""Module 13: VaR and Expected Shortfall against normal-distribution answers."""

import numpy as np
import pytest
from scipy import stats

from risk import (
    component_var,
    expected_shortfall,
    historical_var,
    merton_pd,
    monte_carlo_var,
    parametric_var,
)

Z95 = 1.6448536269514722
ES95 = stats.norm.pdf(Z95) / 0.05  # 2.0627 for a standard normal


@pytest.fixture(scope="module")
def normal_returns():
    return np.random.default_rng(0).standard_normal(400_000)


def test_parametric_var_is_the_normal_quantile():
    assert parametric_var(0.0, 1.0, 0.95) == pytest.approx(Z95)
    assert parametric_var(0.001, 0.02, 0.99, horizon=10) == pytest.approx(
        -(0.01 + stats.norm.ppf(0.01) * 0.02 * np.sqrt(10))
    )


def test_historical_var_and_es_on_normal_data(normal_returns):
    assert historical_var(normal_returns, 0.95) == pytest.approx(Z95, abs=0.01)
    assert expected_shortfall(normal_returns, 0.95) == pytest.approx(ES95, abs=0.01)


def test_monte_carlo_var_normal_matches_parametric():
    assert monte_carlo_var(0, 1, 0.95, n_sims=400_000, seed=1) == pytest.approx(Z95, abs=0.01)


def test_monte_carlo_var_t_keeps_the_requested_volatility():
    # std-matched t(5): 5% quantile is t.ppf(0.05, 5) * sqrt(3/5) = -1.561
    expected = -stats.t.ppf(0.05, 5) * np.sqrt(3 / 5)
    assert monte_carlo_var(0, 1, 0.95, n_sims=400_000, distribution="t", seed=2) == pytest.approx(expected, abs=0.01)


def test_component_var_sums_to_total():
    cov = np.array([[0.04, 0.006, 0.0], [0.006, 0.09, 0.01], [0.0, 0.01, 0.0225]])
    w = np.array([0.5, 0.3, 0.2])
    total = Z95 * np.sqrt(w @ cov @ w)
    assert component_var(w, cov, 0.95).sum() == pytest.approx(total)


def test_merton_pd_known_value():
    # assets 100, debt 80, 25% vol, 5% rate, 1y: d2 = 0.9676 -> PD = 16.66%
    assert merton_pd(100, 80, 0.25, 0.05, 1.0) == pytest.approx(0.1666, abs=1e-4)
