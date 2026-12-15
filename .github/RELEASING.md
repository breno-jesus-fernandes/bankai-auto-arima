# Releasing

Releases are created from version tags on `main`. A release tag must match the Python package version in `pyproject.toml`. The workflow builds `abi3-py311` wheels for Linux, Windows, and macOS on x86_64 and ARM64, plus a source distribution; it then publishes to PyPI and creates a GitHub Release with the distributions and SBOMs.

## One-time account setup

Create a **pending publisher** from your PyPI account's Publishing page:

| PyPI field | Value |
| --- | --- |
| Project name | `bankai-auto-arima` |
| Owner | `breno-jesus-fernandes` |
| Repository | `bankai-auto-arima` |
| Workflow filename | `ci.yml` |
| Environment | `pypi` |

In GitHub repository settings, create the `pypi` Actions environment restricted to tags matching `v*`.

## Publish a release

1. Update `project.version` in `pyproject.toml` and the crate version in `Cargo.toml`; update `uv.lock` and `Cargo.lock`.
2. Merge the release commit into `main` and wait for CI (including `parity` and `benchmark_gate`) to pass.
3. Create and push a tag matching the Python version:

   ```bash
   git switch main
   git pull --ff-only
   git tag -a v0.1.0a1 -m "Bankai Auto ARIMA 0.1.0a1"
   git push origin v0.1.0a1
   ```
