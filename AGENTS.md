## 1. Tech Stack & Boundaries
- Core: Pure Rust (Edition 2024), zero LAPACK dependencies.
- Python Bindings: PyO3 (`abi3-py311`) + `rust-numpy`.
- Constraints: Strictly Python >= 3.11.
- Tooling: `uv` (Python dependency management) and `maturin` (build system).
- Performance limits: ZERO-COPY dense array transfers are mandatory. Never copy a PyArray to a Rust Vec if you can read it by reference. Release the GIL for all Rust numerical kernels.
- Licensing: MIT. Porting algorithms/tests from `pmdarima` (MIT) and `statsmodels` (BSD-3) is allowed with attribution. NEVER copy or derive code from GPL crates (e.g., `rustima`).

## 2. Mandatory Execution Loop
Every single implementation step MUST follow this exact micro-loop. Do not skip steps:
0. **TDD ALWAYS:** Write tests before implementation code.
1. **TEST FIRST:** Create a Rust/Python test describing the behavior and numerical parity against `statsmodels`/`pmdarima`. Verify it FAILS.
2. **BENCHMARK FIRST:** Create a benchmark comparing our Rust implementation against `statsmodels`/`pmdarima`. Our code must NEVER be slower.
3. **OPTIMIZE:** Optimize using safe Rust, structured/sparse SARIMA state-space updates, preallocated scratch buffers, and cache-locality. Use `unsafe`/SIMD only with documented invariants and undeniable benchmark proof. Use `Rayon` for embarrassingly parallel tasks (e.g., candidate model search and multi-series fitting).
4. **REGRESSION:** Run all tests, parity checks, `cargo deny`, and benchmarks. Update `ROADMAP.md` only when passing.
5. **COMMIT & PUSH:** After each new feature is implemented and its tests pass, commit the feature and push the commit to `main`.
