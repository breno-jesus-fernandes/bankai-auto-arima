"""CI benchmark gate: fails if bankai-auto-arima is slower than the reference."""

from __future__ import annotations

import sys

from fit_vs_statsmodels import run_fit_benchmark
from spike_vs_statsmodels import run_benchmark


def main() -> int:
    failed = False

    for r in run_benchmark(n_evals=500):
        print(
            f"[gate:loglike] {r['case']}: rust={r['rust_ms']:.4f}ms, "
            f"statsmodels={r['statsmodels_ms']:.4f}ms, speedup={r['speedup']:.2f}x, "
            f"|diff|={r['abs_diff']:.3e}"
        )
        if r["abs_diff"] > 1e-8:
            print(f"::error::Parity drift on {r['case']}: |diff|={r['abs_diff']:.3e} > 1e-8")
            failed = True
        if r["speedup"] < 1.0:
            print(f"::error::Performance regression on {r['case']}: speedup={r['speedup']:.2f}x < 1.0x")
            failed = True

    for r in run_fit_benchmark(n_runs=3):
        print(
            f"[gate:fit] {r['case']}: rust={r['rust_ms']:.2f}ms, "
            f"statsmodels={r['statsmodels_ms']:.2f}ms, speedup={r['speedup']:.2f}x, "
            f"rs_aic={r['rs_aic']:.3f}, sm_aic={r['sm_aic']:.3f}"
        )
        if r["speedup"] < 1.0:
            print(f"::error::Fit performance regression on {r['case']}: speedup={r['speedup']:.2f}x < 1.0x")
            failed = True

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
