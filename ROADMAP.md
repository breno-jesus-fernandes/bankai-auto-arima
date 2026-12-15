# Roadmap

## Phase 0: Go/No-Go Spike (SARIMA Log-Likelihood)
- [x] Implement structured/sparse SARIMA Kalman log-likelihood in pure Rust (no LAPACK).
- [x] Validate numerical parity (`< 1e-8` error) against `statsmodels` SARIMAX on non-seasonal and seasonal `(0,1,2)(0,1,1)_12` models.
- [x] Benchmark per-evaluation latency vs `statsmodels` (gate: `>= 3x` speedup — achieved 6.02x–13.61x).

## Phase 1: Setup & Infrastructure
- [x] Create `breno-jesus-fernandes/bankai-auto-arima` repository.
- [x] Initialize Python (`uv`, Python >= 3.11) and Rust/PyO3 (`maturin`, `abi3-py311`) project.
- [x] Set up CI/CD (`ci.yml` with 6-platform tests, `abi3-py311` wheels, parity job, benchmark gate; `security.yml` with `cargo-deny`, `pip-audit`, Dependency Review; Dependabot).

## Phase 2: Rust Core
- [x] Differencing and stationarity/seasonality tests (`KPSS`, `ADF`, `PP`, `OCSB`, `CH`).
- [x] Full SARIMAX Kalman filter (exogenous `X`, trend/intercept, missing values, forecasting + confidence intervals).
- [x] Pure-Rust L-BFGS optimizer with stationarity/invertibility parameter transforms.
- [x] Information criteria (`AIC`, `AICc`, `BIC`, `HQIC`).

## Phase 3: Model Search
- [x] Deterministic stepwise search matching `pmdarima` (including tie-breaking and `StepwiseContext`).
- [x] Grid search and random search.
- [x] Parallel candidate evaluation (`n_jobs`) via Rayon with GIL released.

## Phase 4: Python API (`pmdarima` Drop-in)
- [x] `ARIMA` class (`fit`, `predict`, `predict_in_sample`, `update`, `aic`/`aicc`/`bic`/`hqic`, `params`, `conf_int`, `resid`, `summary`, `to_dict`, pickle).
- [x] `auto_arima(...)` with full 40-parameter signature.
- [x] `AutoARIMA` (sklearn-compatible), `Pipeline`, `StepwiseContext`, `ndiffs`/`nsdiffs`.
- [x] On-demand `summary()` / `arima_res_` via optional `statsmodels` and automatic fallback to `pmdarima` for unsupported kwargs.

## Phase 5: Parity & Benchmarks
- [x] Port `pmdarima` compatibility and edge-case test suite.
- [x] Validate multi-series parity and benchmark against `pmdarima` and `statsmodels`.
- [x] Publish reproducible benchmark notebook (`notebooks/benchmark_auto_arima.ipynb`) and `benchmarks/RESULTS.md`.

## Phase 6: Alpha Release
- [x] Publish `v0.1.0a1` to PyPI via Trusted Publishing.
