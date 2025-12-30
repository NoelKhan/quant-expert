# Python Quant Core

Core quantitative finance library implementing fundamental pricing models, portfolio optimization, and financial mathematics.

## Features

- **Pricing Models**: Black-Scholes, Binomial Trees, Monte Carlo
- **Portfolio Optimization**: Markowitz, Black-Litterman, Risk Parity
- **Fixed Income**: Bond pricing, yield curves, duration/convexity
- **Risk Metrics**: VaR, CVaR, Sharpe, Sortino, Maximum Drawdown
- **Statistical Tools**: Returns analysis, correlation, covariance estimation

## Installation

```bash
pip install -e .
```

## Quick Start

```python
from quant_core import BlackScholes, Portfolio, TimeSeries

# Option pricing
bs = BlackScholes(S=100, K=105, T=0.5, r=0.05, sigma=0.2)
print(f"Call: ${bs.call_price():.2f}, Put: ${bs.put_price():.2f}")

# Portfolio optimization
portfolio = Portfolio(['AAPL', 'GOOGL', 'MSFT', 'AMZN'])
weights = portfolio.optimize_sharpe(risk_free_rate=0.02)

# Time series analysis
ts = TimeSeries.from_yahoo('SPY', period='5y')
print(ts.annualized_return(), ts.annualized_volatility())
```

## Project Structure

```
01-python-quant-core/
├── quant_core/
│   ├── __init__.py
│   ├── pricing/           # Option & derivative pricing
│   ├── portfolio/         # Portfolio optimization
│   ├── fixed_income/      # Bonds & yield curves
│   ├── risk/              # Risk metrics
│   ├── timeseries/        # Time series analysis
│   └── utils/             # Utilities
├── tests/
├── examples/
└── docs/
```

## Dependencies

- numpy, scipy (numerical computing)
- pandas (data manipulation)
- yfinance (market data)
- matplotlib, plotly (visualization)
