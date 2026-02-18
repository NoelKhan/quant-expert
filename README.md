# Quant Expert - Comprehensive Quantitative Finance Learning Platform

A complete, platform-agnostic quantitative finance learning environment with multiple projects spanning algorithmic trading, mathematical finance, risk management, and machine learning.

## 🎯 Overview

This repository contains **16 interconnected projects** designed to teach quantitative finance from first principles to advanced production-level implementations.

## 📁 Project Structure

```
quant-expert/
├── 01-python-quant-core/        # Core Python: Black-Scholes, Monte Carlo, portfolio
├── 02-algo-trading-engine/      # Event-driven backtesting framework
├── 03-math-foundations/         # Julia: linear algebra, stochastic calculus
├── 04-time-series-analysis/     # ARIMA, GARCH, cointegration, Kalman filter
├── 05-ml-for-finance/           # ML models, feature engineering, validation
├── 06-rust-high-performance/    # Parallel pricing, risk engine, SIMD
├── 07-cpp-low-latency/          # Lock-free queues, order book, memory pools
├── 08-r-statistical-analysis/   # Regression, volatility modeling (R)
├── 09-options-greeks-lab/       # Greeks calculation and visualization
├── 10-fixed-income/             # Bonds, yield curves, duration
├── 11-cryptocurrency-analysis/  # Funding rates, liquidation, volatility
├── 12-factor-models/            # CAPM, Fama-French, PCA factors
├── 13-risk-management/          # VaR, ES, stress testing, credit risk
├── 14-monte-carlo-lab/          # Variance reduction, quasi-MC, Sobol
├── 15-stochastic-calculus/      # SDE simulation, Ito calculus
└── 16-haskell-derivatives/      # Functional pricing, contract DSL
```

## 🛠️ Technology Stack

| Language | Purpose | Free Tools |
|----------|---------|------------|
| Python 3.9+ | Core quant library, ML, analysis | Anaconda, VS Code |
| Julia 1.9+ | Mathematical computing, stochastic calc | Julia REPL, Pluto.jl |
| Rust 2021 | High-performance parallel computing | rustup, cargo |
| C++20 | Low-latency systems, lock-free code | GCC/Clang, CMake |
| R 4.x | Statistical analysis, econometrics | RStudio, R Markdown |
| Haskell GHC 9.x | Functional derivatives pricing | GHCup, Cabal |

## 🚀 Quick Start

### Prerequisites (All Free & Open Source)

```bash
# Python (via Miniconda)
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh

# Julia
curl -fsSL https://install.julialang.org | sh

# R
# Ubuntu: sudo apt install r-base
# macOS: brew install r

# Rust
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# Node.js
curl -fsSL https://fnm.vercel.app/install | bash
fnm install --lts
```

### Installation

```bash
# Clone and setup
cd quant-expert

# Setup Python environment
./scripts/setup-python.sh

# Setup all languages
./scripts/setup-all.sh

# Run tests
./scripts/test-all.sh
```

## 📚 Learning Paths

### Path 1: Foundations (Weeks 1-4)

1. `01-python-quant-core/` - Basic pricing and portfolio theory
2. `09-options-greeks-lab/` - Understanding sensitivities
3. `10-fixed-income/` - Bond mathematics

### Path 2: Statistical Analysis (Weeks 5-8)

1. `04-time-series-analysis/` - ARIMA, GARCH modeling
2. `08-r-statistical-analysis/` - Regression, econometrics
3. `12-factor-models/` - CAPM and multi-factor models

### Path 3: Algorithmic Trading (Weeks 9-12)

1. `02-algo-trading-engine/` - Build your first backtest
2. `05-ml-for-finance/` - ML predictions
3. `13-risk-management/` - VaR, stress testing

### Path 4: Advanced/Production (Weeks 13-16)

1. `03-math-foundations/` - Julia stochastic calculus
2. `15-stochastic-calculus/` - SDE simulation
3. `14-monte-carlo-lab/` - Advanced MC methods

### Path 5: High-Performance (Weeks 17-20)

1. `06-rust-high-performance/` - Parallel computing
2. `07-cpp-low-latency/` - Lock-free programming
3. `16-haskell-derivatives/` - Functional approach

## 📖 Key Concepts Covered

### Mathematics

- Linear Algebra (matrices, eigenvalues, SVD)
- Stochastic Calculus (Brownian motion, Itô's lemma)
- Probability Theory (distributions, measure theory)
- Numerical Methods (Monte Carlo, finite differences)
- Optimization (convex, quadratic programming)

### Finance

- Modern Portfolio Theory (Markowitz, CAPM)
- Options Pricing (Black-Scholes, binomial trees)
- Fixed Income (bonds, yield curves, duration)
- Risk Measures (VaR, CVaR, Greeks)
- Market Microstructure (order books, HFT)

### Programming

- Object-Oriented Design Patterns
- Functional Programming Paradigms
- Concurrent/Parallel Computing
- Memory Management & Optimization
- API Design & System Architecture

## 🆓 Free Data Sources

| Source | Data Type | API |
|--------|-----------|-----|
| Yahoo Finance | Stocks, ETFs | yfinance |
| Alpha Vantage | Stocks, Forex, Crypto | Free tier |
| FRED | Economic data | fredapi |
| Quandl | Various datasets | Free tier |
| Binance | Crypto | Free API |
| IEX Cloud | US stocks | Free tier |

## 🧪 Running Tests

```bash
# All tests
make test

# By project
make test-python
make test-julia
make test-rust
make test-cpp
```

## 📊 Example: Quick Option Pricing

```python
from quant_core import BlackScholes

# Price a European call option
option = BlackScholes(
    S=100,      # Stock price
    K=105,      # Strike price
    T=0.5,      # Time to expiry (years)
    r=0.05,     # Risk-free rate
    sigma=0.2   # Volatility
)

print(f"Call Price: ${option.call_price():.2f}")
print(f"Delta: {option.delta():.4f}")
print(f"Gamma: {option.gamma():.6f}")
```

## 🤝 Contributing

Each project has its own README with specific contribution guidelines.

## 📄 License

MIT License - Free for learning and personal use.

---

**Happy Learning! 📈**
