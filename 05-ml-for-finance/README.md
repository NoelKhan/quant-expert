# Machine Learning for Finance

## Sub-project 05 of Quant Expert

A comprehensive Python library implementing machine learning techniques for quantitative finance.

## Overview

This module covers:

- Supervised Learning (regression, classification)
- Unsupervised Learning (clustering, dimensionality reduction)
- Deep Learning (LSTM, Transformers for time series)
- Reinforcement Learning (trading agents)
- Feature Engineering for Finance
- Model Validation and Backtesting

## Installation

```bash
cd 05-ml-for-finance
pip install -e .
```

## Dependencies

All free/open-source:

- scikit-learn: Traditional ML algorithms
- TensorFlow/Keras: Deep learning (free, open-source)
- PyTorch: Alternative deep learning framework
- XGBoost/LightGBM: Gradient boosting
- SHAP: Model interpretability

## Key Topics

### 1. Feature Engineering for Finance

**Returns-based Features:**
- Log returns, realized volatility
- Momentum indicators (RSI, MACD)
- Volatility measures

**Cross-sectional Features:**
- Sector/industry ranks
- Size/value factors
- Relative strength

### 2. Supervised Learning

**Regression:**
- Predict future returns
- Volatility forecasting
- Factor model estimation

**Classification:**
- Direction prediction (up/down)
- Regime identification
- Credit risk scoring

### 3. Ensemble Methods

**Random Forest:**
- Feature importance for alpha discovery
- Non-linear factor models

**Gradient Boosting:**
- XGBoost for return prediction
- LightGBM for high-frequency

### 4. Deep Learning

**LSTM for Time Series:**

```python
from ml_finance.deep import LSTMPredictor

model = LSTMPredictor(
    sequence_length=60,
    n_features=10,
    hidden_units=[64, 32]
)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

**Transformers:**
- Attention mechanisms for market prediction
- Multi-head attention for multi-asset

### 5. Reinforcement Learning

**Trading Agents:**
- Deep Q-Networks (DQN)
- Policy Gradient methods
- A2C/PPO for portfolio optimization

## Project Structure

```
05-ml-for-finance/
├── ml_finance/
│   ├── __init__.py
│   ├── features/           # Feature engineering
│   │   ├── technical.py    # Technical indicators
│   │   ├── fundamental.py  # Fundamental features
│   │   └── cross_sectional.py
│   ├── models/            # ML models
│   │   ├── linear.py      # Linear models
│   │   ├── ensemble.py    # RF, XGBoost
│   │   └── validation.py  # Walk-forward, purged CV
│   ├── deep/              # Deep learning
│   │   ├── lstm.py
│   │   ├── transformer.py
│   │   └── autoencoder.py
│   └── rl/                # Reinforcement learning
│       ├── environment.py
│       ├── dqn.py
│       └── ppo.py
├── notebooks/
│   ├── 01_feature_engineering.ipynb
│   ├── 02_return_prediction.ipynb
│   └── 03_trading_agent.ipynb
└── tests/
```

## Cross-Validation for Finance

**Walk-Forward Validation:**

```
Train: [1 2 3 4 5] Test: [6]
Train: [1 2 3 4 5 6] Test: [7]
Train: [1 2 3 4 5 6 7] Test: [8]
```

**Purged K-Fold:**

Prevents leakage by removing samples close to test set.

**Combinatorial Purged CV:**

Multiple test sets, all purged.

## Model Interpretability

- SHAP values for feature importance
- Partial dependence plots
- LIME for local explanations

## Mathematical Foundations

### Regularization

- **Ridge (L2)**: $\min \|y - X\beta\|^2 + \lambda\|\beta\|_2^2$
- **Lasso (L1)**: $\min \|y - X\beta\|^2 + \lambda\|\beta\|_1$
- **Elastic Net**: Combination of L1 and L2

### Neural Networks

- Forward propagation: $a^{[l]} = g(W^{[l]}a^{[l-1]} + b^{[l]})$
- Backpropagation: Gradient computation via chain rule

### LSTM

Gates control information flow:

- Forget gate: What to remove
- Input gate: What to add
- Output gate: What to output

## Learning Path

1. **Start**: Linear models, regularization
2. **Intermediate**: Random forests, XGBoost
3. **Advanced**: LSTM, attention mechanisms
4. **Expert**: RL trading agents, meta-learning
