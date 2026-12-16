# Benchmark Results — v0.2 (`bankai-auto-arima` vs Nixtla `statsforecast`)

Recorded on Apple Silicon (macOS ARM64), Python 3.11.11, `statsforecast 2.0.1`, `datasetsforecast 1.1.0`, with `n_jobs=-1` on both engines and Numba JIT warmed up in `statsforecast` prior to timing. Speedup depends on hardware and CPU core count.

## Foresight / M-Competition Subsets (`benchmarks/bench_foresight_vs_statsforecast.py`)

| Dataset (RAM-safe subset) | Series | Horizon (`h`) | `statsforecast` (s) | `bankai-auto-arima` (s) | Speedup | `statsforecast` sMAPE | `bankai-auto-arima` sMAPE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **M3-Monthly** (`m=12`) | 50 | 18 | 7.435 | **2.112** | **3.52×** | 8.60% | **8.46%** |
| **M3-Quarterly** (`m=4`) | 50 | 8 | 4.879 | **0.317** | **15.37×** | 10.68% | 10.70% |
| **M4-Monthly** (`m=12`) | 50 | 18 | 14.119 | **3.941** | **3.58×** | 12.40% | 14.28% |
| **TourismSmall** (`m=12`) | 50 | 12 | 3.873 | **0.363** | **10.67×** | 29.80% | **29.53%** |

## CI Panel Gate (`benchmarks/ci_gate.py`, 20 seasonal monthly series, `m=12, h=12`)

| Engine | Wall-clock (s) | Speedup | sMAPE |
| --- | ---: | ---: | ---: |
| `statsforecast` (`n_jobs=-1`, warmed up) | 5.464 | 1.00× | 0.91% |
| `bankai-auto-arima` (`n_jobs=-1`, Rust + Rayon) | **0.694** | **7.88×** | 0.94% |
