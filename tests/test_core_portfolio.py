"""Portfolio optimisers: weights sum to 1 and match closed forms."""

import numpy as np
import pandas as pd
import pytest

from quant_core import (
    BlackLittermanOptimizer,
    MarkowitzOptimizer,
    PortfolioOptimizer,
    RiskParityOptimizer,
)


@pytest.fixture(scope="module")
def returns():
    rng = np.random.default_rng(42)
    cov = np.array([[1.0, 0.3, 0.1], [0.3, 2.0, 0.4], [0.1, 0.4, 3.0]]) * 1e-4
    mu = np.array([4e-4, 6e-4, 8e-4])
    data = rng.multivariate_normal(mu, cov, size=1500)
    return pd.DataFrame(data, columns=["AAA", "BBB", "CCC"])


def _weights(result):
    w = result.weights if hasattr(result, "weights") else result["weights"]
    return np.array(list(w.values()) if isinstance(w, dict) else w, dtype=float)


def test_markowitz_portfolios_are_fully_invested(returns):
    opt = MarkowitzOptimizer(returns)
    for res in (opt.min_variance(), opt.max_sharpe()):
        w = _weights(res)
        assert w.sum() == pytest.approx(1.0, abs=1e-6)
        assert np.all(w >= -1e-8)


def test_min_variance_matches_closed_form(returns):
    opt = MarkowitzOptimizer(returns)
    inv = np.linalg.inv(opt.cov_matrix)
    expected = inv @ np.ones(3) / (np.ones(3) @ inv @ np.ones(3))
    assert np.all(expected > 0)  # so the long-only answer is the same
    np.testing.assert_allclose(_weights(opt.min_variance()), expected, atol=2e-3)


def test_risk_parity_equalises_risk_contributions(returns):
    cov = returns.cov().values * 252
    res = RiskParityOptimizer(cov).optimize()
    w = _weights(res)
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    rc = np.array(list(res["risk_contributions"].values()))
    np.testing.assert_allclose(rc / rc.sum(), [1 / 3] * 3, atol=1e-3)


def test_risk_parity_two_assets_is_inverse_vol():
    cov = np.array([[0.04, 0.01], [0.01, 0.09]])
    w = _weights(RiskParityOptimizer(cov).optimize())
    np.testing.assert_allclose(w, [0.6, 0.4], atol=1e-4)


def test_black_litterman_without_views_returns_equilibrium(returns):
    bl = BlackLittermanOptimizer(returns)
    np.testing.assert_allclose(bl.posterior_returns(), bl.equilibrium_returns)
    w = _weights(bl.optimize())
    assert w.sum() == pytest.approx(1.0, abs=1e-6)


def test_black_litterman_view_moves_returns_towards_it(returns):
    bl = BlackLittermanOptimizer(returns)
    before = bl.posterior_returns()[0]
    bl.add_view("AAA", 1.0, 0.30, confidence=0.8)
    after = bl.posterior_returns()[0]
    assert before < after < 0.30
    assert _weights(bl.optimize()).sum() == pytest.approx(1.0, abs=1e-6)


def test_portfolio_optimizer_works_offline(returns):
    prices = 100 * (1 + returns).cumprod()
    opt = PortfolioOptimizer.from_prices(prices)
    res = opt.optimize("max_sharpe")
    assert _weights(res).sum() == pytest.approx(1.0, abs=1e-6)
