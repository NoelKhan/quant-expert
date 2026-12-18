"""Put each kept module on sys.path so tests import them without installs."""

import os
import sys

import matplotlib

matplotlib.use("Agg")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for sub in (
    "01-python-quant-core",
    "02-algo-trading-engine",
    "04-time-series-analysis",
    "05-ml-for-finance",
    "09-options-greeks-lab/src",
    "10-fixed-income/src",
    "11-cryptocurrency-analysis/src",
    "12-factor-models/src",
    "13-risk-management/src",
    "14-monte-carlo-lab/src",
    "15-stochastic-calculus/src",
):
    path = os.path.join(ROOT, sub)
    if path not in sys.path:
        sys.path.insert(0, path)
