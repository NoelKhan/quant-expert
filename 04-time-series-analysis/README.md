# Time Series Analysis for Finance

## Sub-project 04 of Quant Expert

A comprehensive Python library for time series analysis in quantitative finance.

## Overview

This module covers:

- ARIMA/SARIMA modeling
- GARCH volatility models
- Cointegration and Pairs Trading
- State Space Models (Kalman Filter)
- Regime Switching Models
- Wavelets and Signal Processing

## Installation

```bash
cd 04-time-series-analysis
pip install -e .
```

## Dependencies

- numpy, scipy, pandas
- statsmodels (ARIMA, VAR, cointegration)
- arch (GARCH models)
- filterpy (Kalman filtering)

## Key Concepts

### Stationarity

A time series is stationary if:
1. Mean is constant over time
2. Variance is constant over time
3. Autocovariance depends only on lag

### ARIMA(p,d,q)

- **AR(p)**: $X_t = c + \sum_{i=1}^{p} \phi_i X_{t-i} + \epsilon_t$
- **MA(q)**: $X_t = \mu + \sum_{i=1}^{q} \theta_i \epsilon_{t-i} + \epsilon_t$
- **I(d)**: Differencing to achieve stationarity

### GARCH(p,q)

Model conditional variance:
$$\sigma_t^2 = \omega + \sum_{i=1}^{p} \alpha_i \epsilon_{t-i}^2 + \sum_{j=1}^{q} \beta_j \sigma_{t-j}^2$$

### Cointegration

Two I(1) series are cointegrated if their linear combination is I(0):
$$y_t = \beta x_t + \epsilon_t$$

## Project Structure

```
04-time-series-analysis/
├── time_series/
│   ├── __init__.py
│   ├── arima/               # ARIMA models
│   ├── volatility/          # GARCH family
│   ├── cointegration/       # Pairs trading
│   ├── state_space/         # Kalman filter
│   └── regime/              # Regime switching
├── examples/
│   └── notebooks/
└── tests/
```

## Usage Examples

### ARIMA Forecasting

```python
from time_series.arima import ARIMAModel

model = ARIMAModel(order=(2, 1, 2))
model.fit(prices)
forecast = model.predict(steps=10)
```

### GARCH Volatility

```python
from time_series.volatility import GARCHModel

garch = GARCHModel(p=1, q=1)
garch.fit(returns)
vol_forecast = garch.forecast_volatility(horizon=5)
```

### Pairs Trading

```python
from time_series.cointegration import PairsTrader

trader = PairsTrader(stock_a, stock_b)
if trader.is_cointegrated():
    hedge_ratio = trader.hedge_ratio
    spread = trader.get_spread()
    signals = trader.generate_signals(z_entry=2.0, z_exit=0.5)
```

## Mathematical Background

### ADF Test for Unit Root

$H_0$: Series has unit root (non-stationary)
$$\Delta y_t = \alpha + \beta t + \gamma y_{t-1} + \sum_{i=1}^{p} \delta_i \Delta y_{t-i} + \epsilon_t$$

### Johansen Cointegration

Test for multiple cointegrating relationships among I(1) variables.

### Kalman Filter

State space representation:

- State equation: $x_t = A x_{t-1} + B u_t + w_t$
- Observation equation: $y_t = H x_t + v_t$

## Learning Path

1. Start with stationarity tests (ADF, KPSS)
2. Learn ACF/PACF analysis for model identification
3. Implement ARIMA from scratch, then use statsmodels
4. Study GARCH for volatility clustering
5. Explore cointegration for pairs trading
6. Advanced: Kalman filter, regime switching
