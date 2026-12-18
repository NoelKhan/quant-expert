# Contributing to quant-expert

Thanks for your interest! quant-expert is a set of small, readable quantitative-finance modules
for learning: option pricing, portfolios, time series, risk, Monte Carlo, SDEs and a C++ order
book. It is educational code, not a trading system.

## Getting started

You need Python 3.10+ and, for the C++ module, a C++20 compiler (clang++ or g++).

```bash
ci/run.sh --fast   # creates .venv, compiles, ruff, pytest, builds and runs the C++ tests
ci/run.sh          # + runs every module's demo script with the Agg backend
```

## Ground rules

- **Known answers first.** A new model or a fix comes with a test that checks it against a
  closed form, a textbook value or a parameter it must recover from simulated data. Tests run
  offline: no downloads, no API keys.
- **No live trading.** Nothing here may place orders, hold credentials or talk to a broker.
  Pull requests that add that will be closed.
- Keep modules self-contained: each one imports only numpy, scipy, pandas and matplotlib.
  Optional extras (yfinance, plotly, tqdm) must be lazy imports with a clear error.

## Pull requests

- One change per pull request, with a short what and why.
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/).

How changes land: this repository is published from the maintainer's main workspace. Accepted
pull requests are applied there with your authorship kept, then synced back here, so your PR may be
closed as "merged upstream" instead of merged with the button.
