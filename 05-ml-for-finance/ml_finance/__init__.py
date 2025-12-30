"""
Machine Learning for Quantitative Finance

A library implementing ML techniques for financial applications.
"""

from .features import TechnicalFeatures, create_features
from .models import (
    RidgeRegressor,
    LassoRegressor,
    ElasticNetRegressor,
    RandomForestPredictor,
    GradientBoostingPredictor,
)
from .validation import (
    walk_forward_validation,
    purged_kfold,
    time_series_split,
)

__version__ = "0.1.0"
__all__ = [
    "TechnicalFeatures",
    "create_features",
    "RidgeRegressor",
    "LassoRegressor",
    "ElasticNetRegressor",
    "RandomForestPredictor",
    "GradientBoostingPredictor",
    "walk_forward_validation",
    "purged_kfold",
    "time_series_split",
]
