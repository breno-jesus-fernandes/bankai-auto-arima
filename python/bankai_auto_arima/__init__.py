"""bankai-auto-arima: High-performance Rust & Python AutoARIMA with Nixtla StatsForecast API."""

from bankai_auto_arima._native import ndiffs, nsdiffs
from bankai_auto_arima.core import StatsForecast
from bankai_auto_arima.models import AutoARIMA

__all__ = ["AutoARIMA", "StatsForecast", "ndiffs", "nsdiffs"]
__version__ = "0.2.0a1"
