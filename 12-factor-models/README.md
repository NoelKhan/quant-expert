# Factor Models

Multi-factor models for systematic investing and risk decomposition.

## Overview

Factor investing and factor-based risk analysis:

- CAPM, Fama-French, Carhart
- Statistical factor models (PCA)
- Factor construction
- Risk attribution

## Features

### Standard Factor Models

- CAPM (Market factor)
- Fama-French 3-factor (Market, SMB, HML)
- Carhart 4-factor (+ Momentum)
- Fama-French 5-factor (+ RMW, CMA)

### Factor Construction

- Value factors (P/E, P/B, EV/EBITDA)
- Momentum factors (1M, 3M, 12M)
- Quality factors (ROE, profitability)
- Size factors (Market cap)
- Low volatility factors

### Statistical Models

- PCA-based factor extraction
- Factor rotation
- Factor stability analysis

## Setup

```bash
cd 12-factor-models
pip install -r ../requirements.txt
```

## Project Structure

```
12-factor-models/
├── src/
│   ├── factors.py        # Factor construction
│   ├── models.py         # Factor models
│   └── attribution.py    # Risk attribution
├── tests/
└── requirements.txt
```
