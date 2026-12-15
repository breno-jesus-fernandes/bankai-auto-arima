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

In the [Phase 0 log-likelihood benchmark](benchmarks/spike_vs_statsmodels.py), the sparse Rust Kalman filter ran **6.02× faster** on seasonal `wineind (0,1,2)(0,1,1)_12` and **13.61× faster** on non-seasonal `lynx (2,0,1)` compared to `statsmodels` SARIMAX, with numerical parity within `1.2e-12`. Speedup depends on the hardware used.

⚠️ Bankai Auto ARIMA is currently in early Alpha (Phase 0/1 complete — see [ROADMAP.md](ROADMAP.md)). The API is under active development and may change.

## Install

Python 3.11 or newer is required. During early development, build and install from source with `uv` and `maturin`:

```bash
uv sync --python 3.11 --locked --extra dev --no-install-project
uv run --no-sync maturin develop --release --locked
```

## Quick start (Phase 0 Spike)

Pass a contiguous one-dimensional NumPy `float64` array to `sarima_loglike` to evaluate the exact Gaussian SARIMA log-likelihood:

```python
import numpy as np
from bankai_auto_arima import sarima_loglike

y = np.linspace(10.0, 50.0, 120, dtype=np.float64) + np.sin(np.arange(120) * 2 * np.pi / 12)
ll = sarima_loglike(
    y,
    order=(0, 1, 2),
    seasonal_order=(0, 1, 1, 12),
    ar_params=[],
    ma_params=[-0.55, 0.18],
    sar_params=[],
    sma_params=[-0.42],
    sigma2=5.0,
)
print("Log-likelihood:", ll)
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
