# Options Greeks Lab

Interactive exploration of option sensitivities (Greeks).

## Overview

This project provides deep understanding of:

- Delta, Gamma, Vega, Theta, Rho
- Higher-order Greeks
- Greek dynamics over time
- Interactive visualization

## Features

### Core Greeks

- **Delta**: First derivative w.r.t. spot price
- **Gamma**: Second derivative w.r.t. spot price
- **Vega**: Sensitivity to volatility
- **Theta**: Time decay
- **Rho**: Sensitivity to interest rate

### Higher-Order Greeks

- **Vanna**: ∂²V/∂S∂σ (Delta sensitivity to volatility)
- **Volga/Vomma**: ∂²V/∂σ² (Vega convexity)
- **Charm**: ∂Δ/∂t (Delta decay)
- **Speed**: ∂Γ/∂S (Gamma sensitivity to spot)
- **Color**: ∂Γ/∂t (Gamma decay)

### Visualization

- Greek surfaces
- Sensitivity analysis
- P&L decomposition
- Hedging scenarios

## Setup

```bash
cd 09-options-greeks-lab
pip install -r requirements.txt
jupyter lab notebooks/
```

## Project Structure

```
09-options-greeks-lab/
├── src/
│   ├── greeks.py         # Greeks calculations
│   ├── surfaces.py       # Greek surfaces
│   └── visualization.py  # Plotting
├── notebooks/
│   └── greeks_explorer.ipynb
└── requirements.txt
```

## License

MIT License
