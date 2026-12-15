"""bankai-auto-arima: High-performance Rust and Python implementation of AutoARIMA and SARIMAX."""

from bankai_auto_arima._native import (
    ndiffs,
    nsdiffs,
    sarima_loglike,
    sarimax_fit,
    sarimax_predict,
    sarimax_search,
)
from bankai_auto_arima.arima import ARIMA
from bankai_auto_arima.auto import AutoARIMA, auto_arima
from bankai_auto_arima.context import StepwiseContext
from bankai_auto_arima.pipeline import Pipeline

__all__ = [
    "ARIMA",
    "AutoARIMA",
    "Pipeline",
    "StepwiseContext",
    "auto_arima",
    "ndiffs",
    "nsdiffs",
    "sarima_loglike",
    "sarimax_fit",
    "sarimax_predict",
    "sarimax_search",
]
__version__ = "0.1.0a1"
