"""Modules 11 and 12: crypto realised volatility and CAPM on simulated returns."""

import numpy as np
import pytest

from analytics import garman_klass_volatility, parkinson_volatility, realized_volatility
from models import capm


def test_realized_vol_annualises_on_365_days():
    rng = np.random.default_rng(0)
    prices = 100 * np.exp(np.cumsum(0.02 * rng.standard_normal(5000)))
    rv = realized_volatility(prices, window=30)
    assert np.isnan(rv[:30]).all()
    assert np.nanmean(rv) == pytest.approx(0.02 * np.sqrt(365), rel=0.05)


def test_realized_vol_uses_only_past_returns():
    prices = np.r_[np.full(40, 100.0), 200.0]  # a jump on the last bar
    rv = realized_volatility(prices, window=10, annualize=False)
    assert rv[39] == 0.0


def test_range_estimators_are_positive():
    rng = np.random.default_rng(1)
    close = 100 * np.exp(np.cumsum(0.02 * rng.standard_normal(400)))
    high, low, open_ = close * 1.02, close * 0.98, close
    for est in (parkinson_volatility(high, low), garman_klass_volatility(open_, high, low, close)):
        vals = np.asarray(est, dtype=float)
        assert np.all(vals[~np.isnan(vals)] > 0)


def test_capm_recovers_beta_and_alpha():
    rng = np.random.default_rng(2)
    market = rng.normal(0.0005, 0.01, 20_000)
    asset = 0.0002 + 1.3 * market + rng.normal(0, 0.005, 20_000)
    res = capm(asset, market)
    assert res.betas["Market"] == pytest.approx(1.3, abs=0.01)
    assert res.alpha == pytest.approx(0.0002, abs=0.0001)
    assert 0.8 < res.r_squared < 0.95
