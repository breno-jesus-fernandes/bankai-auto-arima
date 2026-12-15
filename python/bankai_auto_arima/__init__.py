"""bankai-auto-arima: High-performance Rust/Python AutoARIMA."""

from bankai_auto_arima._native import (
    ndiffs,
    nsdiffs,
    sarima_loglike,
    sarimax_fit,
    sarimax_predict,
    sarimax_search,
)

__all__ = [
    "ndiffs",
    "nsdiffs",
    "sarima_loglike",
    "sarimax_fit",
    "sarimax_predict",
    "sarimax_search",
]
__version__ = "0.1.0a1"
