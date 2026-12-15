"""Phase 5 multi-series benchmark: bankai_auto_arima vs pmdarima (and optional statsforecast)."""

from __future__ import annotations

import time

import numpy as np
import pmdarima as pm

from bankai_auto_arima import auto_arima


def generate_seasonal_batch(n_series: int = 10, n: int = 120, m: int = 12, seed: int = 2026):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    batch = []
    for i in range(n_series):
        amp = 3.0 + (i % 5) * 2.0
        slope = 0.05 * (i % 4)
        eps = rng.normal(0.0, 1.2, size=n)
        ar = np.zeros(n, dtype=np.float64)
        phi = 0.3 + 0.08 * (i % 5)
        for k in range(1, n):
            ar[k] = phi * ar[k - 1] + eps[k]
        y = 50.0 + slope * t + amp * np.sin(2.0 * np.pi * t / m) + ar
        batch.append(np.ascontiguousarray(y, dtype=np.float64))
    return batch


def main() -> None:
    batch = generate_seasonal_batch(n_series=10, n=120, m=12, seed=2026)

    t0 = time.perf_counter()
    pm_aics = []
    for y in batch:
        m = pm.auto_arima(
            y,
            m=12,
            seasonal=True,
            stepwise=True,
            suppress_warnings=True,
            error_action="ignore",
        )
        pm_aics.append(float(m.aic()))
    pm_total = time.perf_counter() - t0

    t0 = time.perf_counter()
    rs_aics = []
    for y in batch:
        m = auto_arima(y, m=12, seasonal=True, stepwise=True, n_jobs=-1)
        rs_aics.append(float(m.aic()))
    rs_total = time.perf_counter() - t0

    print(f"10 seasonal monthly series (n=120, m=12, stepwise):")
    print(f"  pmdarima:          {pm_total:.2f} s  (mean AIC = {np.mean(pm_aics):.2f})")
    print(f"  bankai-auto-arima: {rs_total:.2f} s  (mean AIC = {np.mean(rs_aics):.2f})")
    print(f"  Speedup:           {pm_total / rs_total:.2f}x")


if __name__ == "__main__":
    main()
