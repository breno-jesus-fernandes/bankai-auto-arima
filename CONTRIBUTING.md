# Contributing to `bankai-auto-arima`

Contributions are welcome! Because `bankai-auto-arima` is a clean-room MIT-licensed statistical library with strict numerical and performance guarantees, please follow the guidelines below.

## Development Setup

Requirements: **Rust (Edition 2024)**, **Python ≥ 3.11**, and **`uv`**.

```bash
uv sync --extra dev --extra parity
uv run maturin develop --release
cargo test --locked
uv run pytest -q --cov=bankai_auto_arima
```

## Engineering & Licensing Rules

1. **MIT Clean-Room Only:** Do not copy, port, or derive code from GPL-licensed packages or crates (such as R `forecast` or `rustima`). Implement from published mathematical papers and validate via black-box differential tests.
2. **Test-Driven Development (TDD):** Every bug fix or feature must start with a failing Rust or Python test (preferably differential against an independent reference or analytical property).
3. **Zero-Copy & GIL Release:** Never copy NumPy arrays to Rust `Vec` when a slice (`PyReadonlyArray1::as_slice`) suffices. All heavy computation must execute inside `py.detach(...)`.
4. **Performance Gate:** Run `uv run python benchmarks/ci_gate.py` before opening a PR. Changes must not regress speed or accuracy.
5. **Dependency Audit:** Run `cargo deny check advisories licenses bans sources` whenever `Cargo.toml` or `Cargo.lock` changes.

## Maintenance Policy

- **Python support:** Python ≥ 3.11 (`abi3-py311` wheels for Linux x86_64/ARM64, macOS x86_64/ARM64, Windows x86_64/ARM64).
- **Versioning:** Semantic Versioning (`MAJOR.MINOR.PATCH`). Stable releases (`v1.0.0+`) are published to PyPI via GitHub Actions Trusted Publishing with CycloneDX SBOMs and build provenance attestations.
- **Issue & PR triage:** Bug reports with minimal reproducible NumPy arrays and expected `order` / `llf` / `forecast` outputs are prioritized.
