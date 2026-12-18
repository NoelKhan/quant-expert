# Fixed Income Analytics

Comprehensive fixed income analysis: bonds, yield curves, and interest rate derivatives.

## Overview

This project covers:

- Bond pricing and analytics
- Yield curve construction
- Duration and convexity
- Interest rate risk

## Features

### Bond Analytics

- Bond pricing (bullet, amortizing, callable)
- Yield to maturity calculation
- Duration (Macaulay, Modified, Effective)
- Convexity
- DV01 (Dollar Value of 01)

### Yield Curves

- Bootstrapping
- Nelson-Siegel model
- Svensson model
- Cubic spline interpolation

### Interest Rate Derivatives

- Swaps pricing
- Forward rate agreements
- Caps and floors (Black model)

## Setup

```bash
cd 10-fixed-income
pip install -r ../requirements.txt
python -m src.bonds
```

## Project Structure

```
10-fixed-income/
├── src/
│   ├── bonds.py         # Bond pricing
│   ├── yield_curve.py   # Curve construction
│   └── risk.py          # Interest rate risk
├── tests/
└── requirements.txt
```

## License

MIT License
