"""
Time Series Analysis for Quantitative Finance

A comprehensive library for time series modeling in finance.
"""

from .arima import ARIMAModel, AutoARIMA
from .volatility import GARCHModel, EGARCHModel, GJRGARCHModel
from .cointegration import cointegration_test, PairsTrader
from .state_space import KalmanFilter, DynamicLinearModel
from .tests import adf_test, kpss_test, ljung_box_test

__version__ = "0.1.0"
__all__ = [
    "ARIMAModel",
    "AutoARIMA",
    "GARCHModel",
    "EGARCHModel",
    "GJRGARCHModel",
    "cointegration_test",
    "PairsTrader",
    "KalmanFilter",
    "DynamicLinearModel",
    "adf_test",
    "kpss_test",
    "ljung_box_test",
]
