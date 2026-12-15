# 🔥 Bankai Auto ARIMA
[![PyPI Latest Release](https://img.shields.io/pypi/v/bankai-auto-arima.svg)](https://pypi.org/project/bankai-auto-arima/)
[![Package Status](https://img.shields.io/pypi/status/bankai-auto-arima.svg)](https://pypi.org/project/bankai-auto-arima/)
[![Python versions](https://img.shields.io/pypi/pyversions/bankai-auto-arima.svg)](https://pypi.org/project/bankai-auto-arima/)
[![uv managed](https://img.shields.io/badge/uv-managed-blue)](https://docs.astral.sh/uv/)
[![Downloads](https://static.pepy.tech/badge/bankai-auto-arima)](https://pepy.tech/project/bankai-auto-arima)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![CI](https://github.com/breno-jesus-fernandes/bankai-auto-arima/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/breno-jesus-fernandes/bankai-auto-arima/actions/workflows/ci.yml)
[![Dependency security](https://github.com/breno-jesus-fernandes/bankai-auto-arima/actions/workflows/security.yml/badge.svg?branch=main)](https://github.com/breno-jesus-fernandes/bankai-auto-arima/actions/workflows/security.yml)
[![Coverage](https://codecov.io/gh/breno-jesus-fernandes/bankai-auto-arima/branch/main/graph/badge.svg)](https://codecov.io/gh/breno-jesus-fernandes/bankai-auto-arima)
[![GitHub Release](https://img.shields.io/github/v/release/breno-jesus-fernandes/bankai-auto-arima?include_prereleases)](https://github.com/breno-jesus-fernandes/bankai-auto-arima/releases)
[![PyPI deployment](https://img.shields.io/github/deployments/breno-jesus-fernandes/bankai-auto-arima/pypi?label=PyPI%20deployment)](https://github.com/breno-jesus-fernandes/bankai-auto-arima/deployments)
[![GitHub stars](https://img.shields.io/github/stars/breno-jesus-fernandes/bankai-auto-arima.svg?style=social)](https://github.com/breno-jesus-fernandes/bankai-auto-arima)

Bankai Auto ARIMA is a high-performance implementation of **AutoARIMA** and **SARIMAX** with a native Rust core and a familiar Python API. It uses a pure-Rust structured sparse Kalman filter, zero-copy NumPy bindings (`PyO3` + `rust-numpy`), and `Rayon` parallelism for fast seasonal and non-seasonal ARIMA modeling.

In the [stepwise AutoARIMA benchmark](benchmarks/auto_arima_vs_pmdarima.py), the Rust + Rayon engine ran **8.79× faster** on seasonal `wineind (m=12)` (`0.405s` vs `3.556s`, selecting the exact same `(0, 1, 2)(0, 1, 1)_12` order) and **13.83× faster** on non-seasonal `lynx` (`0.015s` vs `0.204s`) compared to `pmdarima`. Speedup depends on the hardware used.

⚠️ Bankai Auto ARIMA is currently in Alpha (Phases 0–4 complete — see [ROADMAP.md](ROADMAP.md)). The API may change.

## Install

Python 3.11 or newer is required. During early development, build and install from source with `uv` and `maturin`:

```bash
uv sync --python 3.11 --locked --extra dev --no-install-project
uv run --no-sync maturin develop --release --locked
```

## Quick start

Pass a one-dimensional NumPy `float64` array to `auto_arima` to automatically select and fit a seasonal or non-seasonal ARIMA model:

```python
import numpy as np
from bankai_auto_arima import auto_arima

t = np.arange(120, dtype=np.float64)
y = 50.0 + 0.3 * t + 5.0 * np.sin(2.0 * np.pi * t / 12.0)

model = auto_arima(y, m=12, seasonal=True, stepwise=True, n_jobs=-1)
preds, conf_int = model.predict(n_periods=12, return_conf_int=True)
print("Order:", model.order, model.seasonal_order, "AIC:", model.aic())
print("Forecast:", preds)
```

## Development

To run the test suites, parity checks, and benchmarks from the repository root:

```bash
cargo test --locked
uv run --no-sync pytest -q
uv run --no-sync python benchmarks/spike_vs_statsmodels.py
cargo deny check advisories licenses bans sources
```

## References

- Hyndman, R. J., and Khandakar, Y. (2008). [Automatic Time Series Forecasting: The forecast Package for R](https://doi.org/10.18637/jss.v027.i03). *Journal of Statistical Software*, 27(3), 1–22.
- Durbin, J., and Koopman, S. J. (2012). *Time Series Analysis by State Space Methods* (2nd ed.). Oxford University Press.
- Reference Python implementations: [pmdarima](https://github.com/alkaline-ml/pmdarima) (MIT) and [statsmodels](https://github.com/statsmodels/statsmodels) (BSD-3-Clause).

## License

See [LICENSE](LICENSE).
