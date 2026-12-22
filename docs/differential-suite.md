# Reusable Differential Test Suite for ARIMA Implementations

One artifact of the `bankai-auto-arima` project is a **standalone, reusable differential test suite** designed to catch silent numerical, stationarity, and optimizer bugs in any ARIMA/AutoARIMA implementation.

## What the Suite Tests

| Test Module | Oracle / Invariant | Bug Classes Caught |
| :--- | :--- | :--- |
| `tests/test_etapa1_parity_and_fixed_arima.py` | Tabulated R 4.6.1 (`forecast 9.1.0`) `WWWusage` & `AirPassengers` (`CSS-ML`, pure `ML`, `drift`, `Box-Cox` + `biasadj`, 80%/95% intervals) + 50-series single-vs-panel determinism | Diffuse initial-state drift mismatch, CSS-only warm-start masking ML failure, parallel-vs-sequential search divergence, approximation threshold drift |
| `tests/test_stationarity_v2.py` | R `ndiffs` (KPSS/ADF/PP) & `nsdiffs` (`seas`/`ocsb`/`ch`) including exact `n = 2*m` vs `n = 2*m + 1` boundary | Double-trimmed `diff[1:]` in `ndiffs`, `stl()` two-period boundary mismatch (`n <= 2*m`) |
| `tests/test_vn1_regression.py` | Over-differenced `d=2` long `I(1)` series & intermittent zero-heavy series | MA invertibility root rejection (`1.01` vs `1.001`) causing collapse to `ARIMA(0,2,0)`, extreme forecast explosions |
| `tests/test_parity_statsforecast.py` & `tests/test_parity_v020a5.py` | Cross-engine parity against `statsforecast` (Apache-2.0) | Schema parity, prediction interval ordering, NaN/constant/short-series edge cases |
| `tests/test_fair_benchmark.py` | Symmetric warmup & explicit `approximation` parity gate | Unfair `approx=True` vs `approx=False` benchmark comparisons |

## Running the Suite

```bash
# Offline hermetic differential suite (no R or network required)
uv run pytest -q --cov=bankai_auto_arima

# Rust core unit & numerical invariant tests (Lyapunov, Companion Kalman, CSS, L-BFGS)
cargo test --locked
```

External ARIMA maintainers can adapt `tests/test_etapa1_parity_and_fixed_arima.py` and `tests/test_stationarity_v2.py` directly as black-box regression tests for their own estimators.
