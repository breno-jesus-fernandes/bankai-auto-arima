"""CI benchmark gate: fails if bankai-auto-arima is slower than the reference."""

from __future__ import annotations

import sys

from spike_vs_statsmodels import run_benchmark


def main() -> int:
    results = run_benchmark(n_evals=500)
    failed = False
    for r in results:
        print(
            f"[gate] {r['case']}: rust={r['rust_ms']:.4f}ms, "
            f"statsmodels={r['statsmodels_ms']:.4f}ms, speedup={r['speedup']:.2f}x, "
            f"|diff|={r['abs_diff']:.3e}"
        )
        if r["abs_diff"] > 1e-8:
            print(f"::error::Parity drift on {r['case']}: |diff|={r['abs_diff']:.3e} > 1e-8")
            failed = True
        if r["speedup"] < 1.0:
            print(f"::error::Performance regression on {r['case']}: speedup={r['speedup']:.2f}x < 1.0x")
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
