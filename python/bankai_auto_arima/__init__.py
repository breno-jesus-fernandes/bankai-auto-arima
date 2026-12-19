"""bankai-auto-arima: High-performance Rust & Python AutoARIMA with Nixtla StatsForecast API."""

from bankai_auto_arima._native import arima_fit_fixed as fit_arima_fixed
from bankai_auto_arima._native import ndiffs, nsdiffs
from bankai_auto_arima.core import StatsForecast
from bankai_auto_arima.models import ARIMA, AutoARIMA

__all__ = ["ARIMA", "AutoARIMA", "StatsForecast", "fit_arima_fixed", "ndiffs", "nsdiffs"]
__version__ = "0.2.0a6"
