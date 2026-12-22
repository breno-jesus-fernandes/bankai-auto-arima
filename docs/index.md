# bankai-auto-arima (`v1.0.0`)

`bankai-auto-arima` is a clean-room, MIT-licensed implementation of **AutoARIMA** and fixed-order **SARIMA** in pure Rust (Edition 2024, zero LAPACK) with zero-copy PyO3 (`abi3-py311`) Python bindings and a drop-in Nixtla `StatsForecast`-compatible API.

## Highlights

- **Exact Kalman MLE Parity with R `forecast::Arima`:** median `|Δ log L| = 1.18e-05` (`ML`) to `1.68e-05` (`CSS-ML`) across 26,288 fixed-order fits on M1, M3, M4, Tourism, and VN1, with zero optimizer failures.
- **Bit-Identical Determinism:** `AutoARIMA.fit(y, n_jobs=-1)` and `StatsForecast(n_jobs=-1).fit(df)` produce `0.0` numerical difference across panels.
- **Single-Process Rayon Parallelism:** zero-copy `(y_flat, indptr)` dispatch with GIL release keeps memory flat as CPU cores scale (`102 → 105 MiB` from 1 to 8 cores vs `231 → 1,916 MiB` in Python `multiprocessing`).
- **Audited MIT Provenance:** see [PROVENANCE.md](https://github.com/breno-jesus-fernandes/bankai-auto-arima/blob/main/PROVENANCE.md) and verified `cargo deny` compliance.

## Quick Install

```bash
python -m pip install bankai-auto-arima
```
