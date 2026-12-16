# Benchmark Results — v0.2.0a2 (`bankai-auto-arima` vs Nixtla `statsforecast`)

Recorded on Apple Silicon (macOS ARM64), Python 3.11.11, `statsforecast 2.0.1`, `datasetsforecast 1.1.0`, with `n_jobs=-1` on both engines and Numba JIT warmed up in `statsforecast` prior to timing. Speedup depends on hardware and CPU core count.

## Foresight / M-Competition Subsets (`benchmarks/bench_foresight_vs_statsforecast.py`)

| Dataset (RAM-safe subset) | Series | Horizon (`h`) | `statsforecast` (s) | `bankai-auto-arima` (s) | Speedup | `statsforecast` sMAPE | `bankai-auto-arima` sMAPE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **M3-Monthly** (`m=12`) | 50 | 18 | 7.142 | **1.704** | **4.19×** | 8.60% | **8.58%** |
| **M3-Quarterly** (`m=4`) | 50 | 8 | 4.532 | **0.229** | **19.77×** | 10.68% | 10.70% |
| **M4-Monthly** (`m=12`) | 50 | 18 | 14.892 | **1.013** | **14.70×** | 12.40% | 14.82% |
| **TourismSmall** (`m=12`) | 50 | 12 | 4.149 | **0.329** | **12.60×** | 29.80% | **29.53%** |

## CI Panel Gate (`benchmarks/ci_gate.py`, 20 seasonal monthly series, `m=12, h=12`)

| Engine | Wall-clock (s) | Speedup | sMAPE |
| --- | ---: | ---: | ---: |
| `statsforecast` (`n_jobs=-1`, warmed up) | 5.654 | 1.00× | 0.91% |
| `bankai-auto-arima` (`n_jobs=-1`, Rust + Rayon) | **0.418** | **13.52×** | 0.98% |

## Scaling & Throughput (`m=12, h=18, n_jobs=-1`)

### M3-Monthly (up to full 1,428-series dataset)

| Series | `bankai-auto-arima` (s) | Throughput (series/s) | `statsforecast` (s) | Speedup | `bankai` sMAPE | `statsforecast` sMAPE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | **1.690** | 29.6 | 7.281 | **4.31×** | **8.58%** | 8.60% |
| 200 | **3.416** | 58.5 | 27.546 | **8.06×** | 10.88% | 10.50% |
| 500 | **12.328** | 40.6 | 58.497 | **4.74×** | **12.63%** | 12.68% |
| **1,428 (full)** | **33.203** | **43.0** | — | — | **15.18%** | — |

### M4-Monthly

| Series | `bankai-auto-arima` (s) | Throughput (series/s) | `bankai` sMAPE |
| ---: | ---: | ---: | ---: |
| 50 | **1.121** | 44.6 | 14.82% |
| 200 | **6.206** | 32.2 | 7.30% |
| 500 | **14.774** | 33.8 | 6.78% |

## Reproducibility (100 M3-Monthly series, `level=[80, 95]`)

Verified across all forecast and prediction-interval columns (`AutoARIMA`, `lo-80`, `hi-80`, `lo-95`, `hi-95`):

| Comparison | Max abs diff | Bit-identical |
| --- | ---: | :---: |
| Parallel Run 1 vs Run 2 (`n_jobs=-1`) | `0.000e+00` | Yes |
| Parallel (`n_jobs=-1`) vs Serial (`n_jobs=1`) | `0.000e+00` | Yes |
