# bankai-auto-arima

High-performance pure-Rust and Python drop-in replacement for `pmdarima` (`auto_arima` / `ARIMA`), built with PyO3 (`abi3-py311`), `rust-numpy` zero-copy arrays, and Rayon parallelism.

## Status

Currently executing **Phase 0 (Spike)** and **Phase 1 (Setup)** — see [ROADMAP.md](ROADMAP.md).

## Development

```bash
uv sync --python 3.11 --locked --extra dev --extra parity --no-install-project
uv run --no-sync maturin develop --release --locked
uv run --no-sync pytest -q
cargo test --locked
cargo deny check advisories licenses bans sources
```

## License

MIT — see [LICENSE](LICENSE).
