# Cryptocurrency Analysis

Crypto-specific quantitative analysis and trading strategies.

## Overview

Cryptocurrency markets have unique characteristics:

- 24/7 trading
- High volatility
- Cross-exchange arbitrage
- On-chain analytics

## Features

### Market Analysis

- Exchange data aggregation
- Order book analysis
- Funding rate analytics
- Liquidation tracking

### On-Chain Analytics

- Wallet clustering
- Transaction flow analysis
- DeFi protocol analytics
- Network metrics

### Trading Strategies

- Arbitrage detection
- Market making
- Momentum strategies
- Mean reversion

## Setup

```bash
cd 11-cryptocurrency-analysis
pip install -r ../requirements.txt
python -m src.market_data
```

## Project Structure

```
11-cryptocurrency-analysis/
├── src/
│   ├── market_data.py    # Price and order book data
│   ├── analytics.py      # Market analytics
│   ├── strategies.py     # Trading strategies
│   └── risk.py           # Crypto-specific risk
├── tests/
└── requirements.txt
```
