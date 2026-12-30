## 1. Tech Stack & Boundaries
- Core: Pure Rust (Edition 2024), zero LAPACK dependencies.
- Python Bindings: PyO3 (`abi3-py311`) + `rust-numpy`.
- Constraints: Strictly Python >= 3.11.
- Tooling: `uv` (Python dependency management) and `maturin` (build system).
- Performance limits: ZERO-COPY dense array transfers are mandatory. Never copy a PyArray to a Rust Vec if you can read it by reference. All training, differencing, CSS, Kalman filtering, L-BFGS, stepwise search, and multi-series panel parallelism MUST run in Rust with the GIL released.
- Licensing: MIT. Porting algorithms/tests from MIT/BSD-3/Apache-2.0 references (`statsforecast`, R `forecast` ideas) is allowed with attribution. NEVER copy or derive code from GPL crates (e.g., `rustima`).

## 2. Mandatory Execution Loop
Every single implementation step MUST follow this exact micro-loop. Do not skip steps:
0. **TDD ALWAYS:** Write tests before implementation code, continuously increasing Rust and Python coverage.
1. **TEST FIRST:** Create a Rust/Python test describing the behavior and accuracy/schema parity against Nixtla `statsforecast`. Verify it FAILS.
2. **BENCHMARK FIRST:** Create a benchmark comparing our Rust implementation against Nixtla `statsforecast` on M3/M4/Tourism subsets. Our code must NEVER be slower.
3. **OPTIMIZE:** Optimize using safe Rust, differenced $r$-state sparse Kalman updates, $O(n(p+q))$ CSS screening, preallocated scratch buffers, and zero-copy `(y_flat, indptr)` Rayon panel parallelism. Use `unsafe`/SIMD only with documented invariants and undeniable benchmark proof.
4. **REGRESSION:** Run all tests, parity checks, `cargo deny`, and benchmarks. Update `ROADMAP.md` only when passing.
5. **COMMIT & PUSH (+ SESSION LOG):** After each new feature is implemented and its tests pass, commit the feature and push the commit to `main`. When closing a work session, run `harvest_sessions.py` in `bankai-auto-arima-knowledge` so prompt, model, active duration, and test pass/fail results are captured automatically for Section 9.
