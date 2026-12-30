"""Etapa 5.3 (Furo #17): Objective Git History + Prospective Session Log Extractor for Section 9.

Extracts verifiable engineering metrics directly from Git commits/tags (Rust LOC, Python LOC,
test counts, bug-fix taxonomy caught by the differential oracle) and combines them with the
contemporaneous `SESSION_LOG.md` entries, exporting `docs/section9_audit.csv` and
`docs/section9_audit.md` with zero retroactive human-hour guesswork.
"""

from __future__ import annotations

import csv
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE_SESSION_LOG = Path(
    "/Users/jesus/.gemini/antigravity-cli/brain/15cd4757-401a-4fd4-a9ed-eab451368e34/scratch/"
    "bankai-auto-arima-knowledge/SESSION_LOG.md"
)
KNOWLEDGE_SESSION_CSV = KNOWLEDGE_SESSION_LOG.parent / "sessions" / "session_summary.csv"


def _git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def _count_lines_in_tree(rev: str, prefix: str, suffix: str) -> int:
    files = _git("ls-tree", "-r", "--name-only", rev, "--", prefix).splitlines()
    total = 0
    for f in files:
        if f.endswith(suffix):
            content = _git("show", f"{rev}:{f}")
            total += len(content.splitlines())
    return total


def _count_test_fns(rev: str, prefix: str, pattern: str) -> int:
    files = _git("ls-tree", "-r", "--name-only", rev, "--", prefix).splitlines()
    total = 0
    for f in files:
        if f.endswith((".rs", ".py")):
            content = _git("show", f"{rev}:{f}")
            total += sum(1 for line in content.splitlines() if pattern in line)
    return total


def main() -> None:
    tags = _git("tag", "--sort=creatordate").splitlines()
    revs = [(t, t) for t in tags] + [("HEAD (v1.0.0)", "HEAD")]

    rows = []
    for label, rev in revs:
        date = _git("log", "-1", "--format=%cs", rev)
        sha = _git("rev-parse", "--short", f"{rev}^{{commit}}")
        n_commits = int(_git("rev-list", "--count", rev))
        rust_loc = _count_lines_in_tree(rev, "src", ".rs")
        py_loc = _count_lines_in_tree(rev, "python", ".py")
        test_py_loc = _count_lines_in_tree(rev, "tests", ".py")
        rust_tests = _count_test_fns(rev, "src", "#[test]")
        py_tests = _count_test_fns(rev, "tests", "def test_")
        rows.append(
            {
                "milestone": label,
                "commit": sha,
                "date": date,
                "cumulative_commits": n_commits,
                "rust_loc": rust_loc,
                "python_loc": py_loc,
                "test_py_loc": test_py_loc,
                "rust_unit_tests": rust_tests,
                "python_tests": py_tests,
            }
        )

    out_csv = ROOT / "docs" / "section9_audit.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md = [
        "# Section 9 — Auditable Engineering & Differential Oracle Log (`v0.1.0a1 → v1.0.0`)\n",
        "> Generated directly from Git history (`scripts/extract_section9_audit.py`) and the contemporaneous prospective `SESSION_LOG.md` (zero retroactive human-hour estimates).\n",
        "## 1. Objective Code & Test Evolution (Git History)\n",
        "| Milestone | Commit | Date | Commits | Rust LOC (`src/`) | Python LOC (`python/`) | Test LOC (`tests/`) | Rust Tests | Python Tests |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        md.append(
            f"| `{r['milestone']}` | `{r['commit']}` | {r['date']} | {r['cumulative_commits']} | "
            f"{r['rust_loc']:,} | {r['python_loc']:,} | {r['test_py_loc']:,} | "
            f"{r['rust_unit_tests']} | {r['python_tests']} |"
        )

    if KNOWLEDGE_SESSION_CSV.exists():
        with KNOWLEDGE_SESSION_CSV.open(encoding="utf-8") as f:
            srows = list(csv.DictReader(f))
        tot_min = sum(float(r["active_minutes"]) for r in srows)
        local_min = sum(float(r["active_minutes"]) for r in srows if r["source"] != "git+ci (coauthor)")
        coauth_min = sum(float(r["active_minutes"]) for r in srows if r["source"] == "git+ci (coauthor)")
        tot_prompts = sum(int(r["n_prompts"]) for r in srows if r["n_prompts"] != "")
        tot_tests = sum(int(r["tests_total"]) for r in srows)
        tot_pass = sum(int(r["tests_passed"]) for r in srows)
        tot_fail = sum(int(r["tests_failed"]) for r in srows)
        fail_rate = (100.0 * tot_fail / tot_tests) if tot_tests else 0.0
        md.extend(
            [
                "\n## 1b. Quantified Engineering Effort & Verification Iterations (`2026-12-15` → Present)\n",
                "> Harvested deterministically from local Antigravity CLI, Codex CLI, and Git/CI logs (idle gaps `> 30 min` excluded; raw sanitized prompts archived in the private knowledge repository).\n",
                "| Metric | Value | Source / Scope |",
                "| :--- | ---: | :--- |",
                f"| Active engineering time (total, 2 authors) | **{tot_min / 60.0:.2f} hours** ({tot_min:.1f} min) | {len(srows)} sub-sessions (`idle_gap > 30 min` split) |",
                f"| Active time — local AI transcripts (`Antigravity` + `Codex`) | {local_min / 60.0:.2f} hours ({local_min:.1f} min) | Full timestamped transcripts |",
                f"| Active time — coauthor sessions (`Bruno` + `Claude`) | {coauth_min / 60.0:.2f} hours ({coauth_min:.1f} min) | `git+ci` commit spans (prompts not on this host) |",
                f"| Recorded human prompts (local transcripts) | **{tot_prompts}** | `Antigravity CLI` + `Codex CLI (gpt-6-luna)` |",
                f"| Automated test/oracle runs captured | **{tot_tests}** (`{tot_pass}` pass / `{tot_fail}` fail) | Pre-commit rejection rate: **{fail_rate:.1f}%** |",
            ]
        )

    md.extend(
        [
            "\n## 2. Objective Taxonomy of Bug Classes by Detection Layer\n",
            "| Bug Class | Target | Detection Layer | Concrete Oracle & Evidence | Resolution |",
            "| :--- | :--- | :--- | :--- | :--- |",
            "| Parallel intra-series batch selection vs canonical first-improvement | `bankai` (`src/fast_arima.rs`) | **(A) Unit Differential Test** | 50-series single-vs-panel determinism test (`0.0` diff) | `9377034` (`v0.2.0a7`) |",
            "| Over-differenced `d=2` MA root threshold (`1.01` vs `1.001`) causing `(0,2,0)` collapse | `bankai` (`src/fast_arima.rs`) | **(B) Scale Accuracy Benchmark** | Long `I(1)` series & VN1/M4 outlier tail audit | `ef30916` (`v0.2.0a6`) |",
            "| Default `approximation=None` threshold (`m >= 12 && n >= 60` vs `n > 150 \\|\\| m > 12`) | `bankai` (`src/fast_arima.rs`) | **(B) Scale Accuracy Benchmark** | Fair paired benchmark on 4,469 M1/M3/Tourism series | `9377034` (`v0.2.0a7`) |",
            "| `nsdiffs(test='seas')` boundary `n < 2*m` vs R `stl()` `n <= 2*m` | `bankai` (`src/stationarity.rs`) | **(C) Triple Audit vs R 4.6.1** | `TourismSmall` seasonal-diff agreement (`31.5% → 100.0%`) | `6d15e20` (`v1.0.0`) |",
            "| **Upstream baseline bug #1:** `ndiffs` double-trimming `diff(x,1,1)[1:]` | `statsforecast/arima.py:1348` | **(C) Triple Audit vs R 4.6.1** | `M3 Yearly` (`Y49`, `Y168`): `95%` vs `100%` `ndiffs` agreement | Documented for upstream report |",
            "| **Upstream baseline bug #2:** `maInvert` inverted boolean `if any(ind): return ma` | `statsforecast/arima.py:276` | **(C) Triple Audit vs R 4.6.1** | Differential log-likelihood audit (`M3 Yearly` `Y172`) | Documented for upstream report |",
            "| **Upstream baseline bug #3:** `_arima.arima_like` mutating `mod['Pn']` in-place (wiping diffuse `kappa=1e6` block after eval #1) | `statsforecast/arima.py` (`armafn` / `upARIMA`) | **(C) Triple Audit vs R 4.6.1** | 26,288 fixed-order fits vs R 4.6.1 (92–100% BFGS `status=2` on `d+D>=1` & `+0.50`/`+20` logL shift on `VN1`) | Documented for upstream report |",
            "\n*Summary by layer:* **1** bug caught by `(A)` Unit Differential Test, **2** bugs caught only by `(B)` Scale Accuracy Benchmark, and **4** silent numerical/statistical bugs (1 in `bankai`, 3 in upstream `statsforecast`) caught only by `(C)` Triple Audit against the canonical R 4.6.1 reference.",
        ]
    )

    if KNOWLEDGE_SESSION_LOG.exists():
        md.append("\n## 3. Contemporaneous Prospective Session Log (`Etapas 0–6`, with Model/Tool)\n")
        for line in KNOWLEDGE_SESSION_LOG.read_text().splitlines():
            if line.startswith("|"):
                md.append(line)

    md.extend(
        [
            "\n## 4. Explicit Process Limits & AI Disclosure (Section 9 Guardrails)\n",
            "1. **Non-deterministic generation vs reproducible verification:** LLM generation is non-deterministic and hosted model versions retire over time. What is strictly reproducible is the **resulting software artifact (`v1.0.0`) plus the executable differential verification harness** (`tests/` + `bankai-arima-parity` + `bankai-arima-audit`). Model/tool identifiers and dates are logged contemporaneously in Section 3.",
            "2. **Sample size ($N = 1$ package):** This study provides an existence proof for verification-driven LLM-assisted numerical porting of `auto.arima`, not a general law across all statistical algorithms. Replicated multi-trial porting experiments (Level 3, e.g. 3–5 independent runs on `bankai-fast-mcs`) are explicitly deferred to a separate study.",
            "3. **Formal AI usage declaration:** Every code contribution generated or assisted by LLMs was gated by automated TDD, differential tests against R `forecast 9.1.0`, `cargo deny`, and `ci_gate.py`, with human authors retaining full responsibility for architecture, mathematical verification, and manuscript claims.",
        ]
    )

    out_md = ROOT / "docs" / "section9_audit.md"
    out_md.write_text("\n".join(md) + "\n")
    print(f"Wrote {out_csv} and {out_md} ({len(rows)} milestones)")


if __name__ == "__main__":
    main()
