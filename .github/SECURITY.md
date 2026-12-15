# Security policy

## Reporting a vulnerability

Please do not report security vulnerabilities in public issues. Use GitHub's private vulnerability reporting for this repository.

## Dependency security

`Cargo.lock` and `uv.lock` are the reproducible dependency inputs. CI uses locked dependency resolution. Dependency Review checks pull requests for vulnerable dependencies, `cargo-deny` audits Rust advisories, licenses, duplicate versions, and dependency sources, and `pip-audit` scans the locked Python dependencies.

Rust advisory exceptions belong in `.cargo/deny.toml` with rationale, owner, and review date.
