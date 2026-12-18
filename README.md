# quant-expert

[![CI](https://github.com/NoelKhan/quant-expert/actions/workflows/ci.yml/badge.svg)](https://github.com/NoelKhan/quant-expert/actions/workflows/ci.yml)

Small, readable quantitative-finance modules for learning: option pricing and Greeks, portfolio
optimisation, bonds, time series and GARCH, factor models, risk, Monte Carlo, SDEs, a
backtester and a C++ limit order book. Every module is plain numpy/scipy (or standard C++20)
and is checked by known-answer tests: closed forms, textbook values, or parameters recovered
from simulated data.

> **Educational only.** This is not financial advice and not a trading system. Nothing here
> places orders, connects to a broker or needs an API key. Models are simplified for
> teaching; do not use them to make investment decisions.

## Modules

| Module                       | What it covers                                                                                                  | Tested against                                                                       |
| ---------------------------- | --------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| `01-python-quant-core`       | Black-Scholes, binomial tree, Monte Carlo pricer; Markowitz, risk parity, Black-Litterman                       | closed-form prices, put-call parity, tree convergence, analytic min-variance weights |
| `02-algo-trading-engine`     | event-driven backtester, example strategies, performance metrics                                                | next-bar fills (no look-ahead), costs, round-trip win rate, drawdown by hand         |
| `04-time-series-analysis`    | ARIMA, GARCH / GJR / EGARCH, ADF, KPSS, Ljung-Box, Engle-Granger, Kalman filter                                 | AR(1) phi, GARCH and leverage parameters, hedge ratio on simulated series            |
| `05-ml-for-finance`          | ridge, lasso, trees, boosting; technical features; time-series and purged CV                                    | OLS limit, lasso sparsity, no train/test overlap                                     |
| `09-options-greeks-lab`      | analytic Greeks, portfolio Greeks, plots                                                                        | finite differences, put-call delta relation                                          |
| `10-fixed-income`            | bond price, yield, duration, convexity; bootstrapping, Nelson-Siegel                                            | textbook bond values, finite-difference duration, curves that reprice their inputs   |
| `11-cryptocurrency-analysis` | realised, Parkinson and Garman-Klass volatility; funding and order-book helpers                                 | known volatility on simulated prices                                                 |
| `12-factor-models`           | CAPM, Fama-French 3, Carhart 4, PCA factors, attribution                                                        | recovered beta and alpha                                                             |
| `13-risk-management`         | parametric, historical and Monte Carlo VaR, expected shortfall, Merton PD                                       | normal-distribution quantiles and ES                                                 |
| `14-monte-carlo-lab`         | antithetic, control variate, importance sampling, stratified, Halton; Asian, barrier and American (LSM) options | Black-Scholes, geometric-Asian closed form, in-out parity, binomial American put     |
| `15-stochastic-calculus`     | Brownian motion, GBM, OU, CIR, Heston, Merton jumps; Euler/Milstein; explicit PDE                               | analytic moments, discounted martingales, Black-Scholes                              |
| `07-cpp-low-latency`         | C++20 limit order book, lock-free SPSC queue, memory pool                                                       | price-time matching, FIFO across threads                                             |

## Quick start

You need Python 3.10+ and, for the C++ module, clang++ or g++ with C++20.

```bash
git clone https://github.com/NoelKhan/quant-expert.git
cd quant-expert
ci/run.sh --fast     # makes .venv, installs requirements, ruff, pytest, builds and runs the C++ tests
ci/run.sh            # + runs every module's demo script (plots go to the Agg backend)
```

Use a module directly:

```python
import sys; sys.path.insert(0, "01-python-quant-core")
from quant_core import BlackScholes

option = BlackScholes(S=100, K=105, T=0.5, r=0.05, sigma=0.2)
print(option.call_price(), option.delta())   # 4.58, 0.461
```

The demos run as scripts, for example `python 13-risk-management/src/risk.py`.

## How it is checked

- `tests/` holds the Python known-answer tests (about 100 cases, a few minutes; the GARCH fits are
  the slow part). They run offline on simulated data.
- `07-cpp-low-latency/tests/test_lowlatency.cpp` is a dependency-free assert test.
- `ci/run.sh` writes a report to `.data/ci/<run-id>/report.md`. GitHub Actions runs
  `ci/run.sh --fast` on Python 3.10 and 3.12.

## Honest limits

- Teaching code: simplified models, Gaussian assumptions in many places, no transaction-cost
  realism beyond a flat commission and slippage.
- The backtester is long-only in practice and single-asset. Stop-loss and take-profit fields
  exist on orders but are not enforced.
- ADF/KPSS p-values are interpolated from critical values, not exact MacKinnon surfaces.
- GARCH fitting is a pure-Python likelihood: correct but slow on long series.
- Some helpers (Kalman filter, Johansen, EGARCH, crypto funding and liquidation tools)
  run in the demos but have no known-answer tests yet. See [ROADMAP.md](ROADMAP.md).
- `02-algo-trading-engine` can download prices with yfinance if you install it and pass a
  ticker; nothing else touches the network.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

[MIT](LICENSE) © 2026 Noel Khan
