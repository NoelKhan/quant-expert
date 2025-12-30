# Algorithmic Trading Engine

A complete backtesting and strategy development framework for algorithmic trading.

## Features

- **Strategy Framework**: Base classes for building trading strategies
- **Backtesting Engine**: Event-driven backtesting with realistic execution
- **Order Management**: Limit, market, stop-loss, take-profit orders
- **Risk Controls**: Position limits, drawdown limits, exposure management
- **Performance Analytics**: Sharpe, Sortino, Calmar, Maximum Drawdown
- **Execution Simulation**: Slippage, commission, market impact models

## Quick Start

```python
from algo_engine import Strategy, Backtest, Portfolio

class MovingAverageCrossover(Strategy):
    def __init__(self, short_window=20, long_window=50):
        self.short_window = short_window
        self.long_window = long_window
    
    def on_bar(self, bar):
        short_ma = self.data.close.rolling(self.short_window).mean()
        long_ma = self.data.close.rolling(self.long_window).mean()
        
        if short_ma[-1] > long_ma[-1] and short_ma[-2] <= long_ma[-2]:
            self.buy()
        elif short_ma[-1] < long_ma[-1] and short_ma[-2] >= long_ma[-2]:
            self.sell()

# Run backtest
backtest = Backtest(
    strategy=MovingAverageCrossover(),
    data='SPY',
    start='2020-01-01',
    end='2024-01-01',
    initial_capital=100000
)

results = backtest.run()
print(results.summary())
```

## Project Structure

```
02-algo-trading-engine/
├── algo_engine/
│   ├── core/           # Core backtesting engine
│   ├── strategies/     # Strategy base classes & examples
│   ├── execution/      # Order execution simulation
│   ├── risk/           # Risk management
│   ├── analytics/      # Performance analysis
│   └── data/           # Data loading & processing
├── examples/
├── tests/
└── strategies/         # User strategy library
```

## Example Strategies

1. **Moving Average Crossover** - Trend following
2. **Mean Reversion** - Statistical arbitrage
3. **Momentum** - Factor-based investing
4. **Pairs Trading** - Cointegration-based
5. **Machine Learning** - ML signal generation
