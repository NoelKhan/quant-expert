"""Module 05: regularised regression, trees, features and leakage-safe CV splits."""

import numpy as np
import pytest

from ml_finance import (
    GradientBoostingPredictor,
    LassoRegressor,
    RidgeRegressor,
    TechnicalFeatures,
    purged_kfold,
    time_series_split,
)


@pytest.fixture(scope="module")
def linear():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((800, 3))
    y = X @ np.array([1.0, -2.0, 0.5]) + 3 + 0.1 * rng.standard_normal(800)
    return X, y


def test_ridge_with_tiny_penalty_is_ols(linear):
    X, y = linear
    m = RidgeRegressor(alpha=1e-8).fit(X, y)
    A = np.column_stack([np.ones(len(X)), X])
    ols = np.linalg.lstsq(A, y, rcond=None)[0]
    assert m.intercept_ == pytest.approx(ols[0], abs=1e-6)
    assert m.coef_ == pytest.approx(ols[1:], abs=1e-6)


def test_lasso_zeros_an_irrelevant_feature():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((600, 4))
    y = 2 * X[:, 0] - X[:, 1] + 0.1 * rng.standard_normal(600)
    m = LassoRegressor(alpha=0.05).fit(X, y)
    assert abs(m.coef_[2]) < 1e-3 and abs(m.coef_[3]) < 1e-3
    assert m.coef_[0] == pytest.approx(2.0, abs=0.1)


def test_gradient_boosting_fits_a_linear_signal(linear):
    X, y = linear
    assert GradientBoostingPredictor(random_state=0).fit(X[:600], y[:600]).score(X[600:], y[600:]) > 0.9


def test_time_series_split_never_trains_on_the_future():
    for train, test in time_series_split(100, n_splits=4):
        assert train.max() < test.min()


def test_purged_kfold_embargo_gap():
    for train, test in purged_kfold(100, n_splits=4, embargo=3):
        near = np.arange(test.min() - 3, test.max() + 4)
        assert np.intersect1d(train, near).size == 0


def test_sma_and_rsi_known_answers():
    prices = np.arange(1, 41, dtype=float)
    tf = TechnicalFeatures(prices)
    assert tf.sma(5)[4] == pytest.approx(3.0)
    # Prices only rise: RSI must be 100 once the window is full.
    assert tf.rsi(14)[20] == pytest.approx(100.0)
    falling = TechnicalFeatures(prices[::-1]).rsi(14)
    assert falling[20] == pytest.approx(0.0)
