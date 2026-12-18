"""Module 02: the event-driven backtester on synthetic prices (no network)."""

import numpy as np
import pandas as pd
import pytest

from algo_engine import Backtest, Strategy
from algo_engine.analytics.performance import PerformanceAnalyzer
from algo_engine.core.backtest import ExecutionModel
from algo_engine.core.strategy import MovingAverageCrossover

FREE = ExecutionModel(commission_rate=0.0, commission_min=0.0, slippage_rate=0.0)


def frame(close, open_=None):
    close = np.asarray(close, dtype=float)
    open_ = close if open_ is None else np.asarray(open_, dtype=float)
    idx = pd.bdate_range("2024-01-01", periods=len(close))
    return pd.DataFrame(
        {"open": open_, "high": close, "low": close, "close": close, "volume": 1e6},
        index=idx,
    )


class BuyFirstBar(Strategy):
    def on_bar(self, bar):
        if self.is_flat and not self._orders and len(self.data) == 1:
            self.buy(quantity=10)


class RoundTrips(Strategy):
    """Buy on bar 0, sell on bar 2, buy on bar 4, sell on bar 6."""

    def on_bar(self, bar):
        i = len(self.data) - 1
        if i in (0, 4):
            self.buy(quantity=1)
        elif i in (2, 6):
            self.sell()


def test_market_order_fills_at_next_open_not_same_close():
    # Close is 100 on bar 0, but bar 1 opens at 105: no look-ahead fill at 100.
    data = frame([100, 110, 120], open_=[100, 105, 115])
    result = Backtest(BuyFirstBar(), data, initial_capital=10_000, execution_model=FREE).run(progress=False)
    assert len(result.trades) == 1
    assert result.trades[0].price == pytest.approx(105.0)
    # 10 shares bought at 105, marked at 120 on the last bar.
    assert result.equity_curve.iloc[-1] == pytest.approx(10_000 - 1050 + 1200)


def test_commission_and_slippage_are_charged():
    model = ExecutionModel(commission_rate=0.001, commission_min=1.0, slippage_rate=0.01)
    data = frame([100, 100, 100])
    result = Backtest(BuyFirstBar(), data, initial_capital=10_000, execution_model=model).run(progress=False)
    trade = result.trades[0]
    assert trade.price == pytest.approx(101.0)  # 1% slippage on a buy
    assert trade.commission == pytest.approx(1.01)  # 0.1% of 1010
    assert result.portfolio.cash == pytest.approx(10_000 - 1010 - 1.01)


def test_insufficient_cash_rejects_the_order():
    data = frame([100, 100, 100])
    result = Backtest(BuyFirstBar(), data, initial_capital=500, execution_model=FREE).run(progress=False)
    assert result.trades == []
    assert result.equity_curve.iloc[-1] == pytest.approx(500)


def test_win_rate_pairs_round_trips():
    # Trip 1: buy at open 101 (bar 1), sell at open 103 (bar 3) -> win.
    # Trip 2: buy at open 104 (bar 5), sell at open 90 (bar 7) -> loss.
    opens = [100, 101, 102, 103, 104, 104, 95, 90]
    data = frame(opens, open_=opens)
    result = Backtest(RoundTrips(), data, initial_capital=1_000, execution_model=FREE).run(progress=False)
    assert len(result.trades) == 4
    assert result.win_rate == pytest.approx(0.5)


def test_ma_crossover_is_long_through_an_uptrend():
    rng = np.random.default_rng(3)
    prices = np.r_[np.full(40, 100.0), 100 * np.exp(np.cumsum(0.01 + 0.001 * rng.standard_normal(60)))]
    result = Backtest(MovingAverageCrossover(5, 20), frame(prices), initial_capital=100_000, execution_model=FREE).run(
        progress=False
    )
    assert result.trades and result.trades[0].side.value == "buy"
    assert result.total_return > 0.3


def test_performance_analyzer_known_answers():
    returns = pd.Series([0.01, -0.02, 0.03, -0.01])
    pa = PerformanceAnalyzer(returns, risk_free_rate=0.0)
    assert pa.total_return == pytest.approx(1.01 * 0.98 * 1.03 * 0.99 - 1)
    # Peak 1.01*0.98*1.03, then -1%: worst drawdown is the -2% day.
    assert pa.max_drawdown == pytest.approx(-0.02)
    assert pa.win_rate == pytest.approx(0.5)
