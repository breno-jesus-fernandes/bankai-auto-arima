# Roadmap — v0.2 (Nixtla `StatsForecast` API & Pure-Rust Panel Engine)

## Phase 1: Architecture Reset & CI/CD Pivot
- [x] Bump version to `0.2.0a1` (`Cargo.toml` / `pyproject.toml`) and add `pandas>=2.0` core dependency.
- [x] Update `AGENTS.md` and CI workflows (`parity` and `benchmark_gate` targeting Nixtla `statsforecast`).

## Phase 2: Fast Differenced Kalman Filter + CSS-ML Hybrid (Rust Core)
- [x] Implement pure-Rust $O(n(p+q))$ Conditional Sum of Squares (`src/css.rs`) for `approximation=True` screening and fast CSS-ML warm starts.
- [x] Implement differenced-series $r$-state Gardner-Harvey-Phillips sparse Kalman filter (`r = max(p + sP, q + sQ + 1)`) with undifferenced point forecasts and analytical prediction intervals (`level=[80, 95]`).
- [x] Add drift (`allowdrift`), mean (`allowmean`), Box-Cox (`blambda`, `biasadj`), and STL seasonal strength heuristic (`seasonal_test="seas"`).

## Phase 3: Zero-Copy Multi-Series Panel Engine (Rust + Rayon)
- [x] Implement zero-copy flattened panel ingestion `(y_flat: &[f64], indptr: &[usize])` in `src/panel.rs`.
- [x] Parallelize `AutoARIMA` fitting and forecasting across all series using Rayon shared-memory threads (zero Python IPC / pickling).
- [x] Align stepwise search with R `forecast::auto.arima` / `statsforecast` (`ic="aicc"` default, `nmodels=94`, `approximation` auto-heuristic).

## Phase 4: Nixtla `StatsForecast`-Compatible Python API
- [x] Remove legacy `pmdarima` API modules (`ARIMA`, `auto_arima`, `Pipeline`, `StepwiseContext`).
- [x] Implement `AutoARIMA` (`fit`, `predict`, `predict_in_sample`, `forecast`) and `StatsForecast` (`fit`, `predict`, `forecast`, `cross_validation`) over `(unique_id, ds, y)` DataFrames.
- [x] Expand TDD test suite across Rust and Python for high code coverage (95% Python coverage).

## Phase 5: Foresight / M-Competition Benchmarks & Notebook
- [x] Benchmark `bankai-auto-arima` vs Nixtla `statsforecast` on RAM-safe subsets of M3 (`Monthly`, `Quarterly`), M4 (`Monthly`), and `TourismSmall` via `datasetsforecast`.
- [x] Record speedup and sMAPE accuracy in `benchmarks/RESULTS.md`, `notebooks/benchmark_foresight_m3_m4.ipynb`, and `README.md`.

## Phase 6: Release `v0.2.0a1`
- [x] Verify all unit tests, parity tests, `cargo deny`, and `ci_gate.py` pass locally and on CI.
- [x] Tag and publish `v0.2.0a1` to PyPI via Trusted Publishing.
