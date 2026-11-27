"""Central paths, constants and the interpreter / entry-point contract (design blocker B-4).

**The contract, stated once (revision report §5 B-4; amendment report §7).**

*Everything that reads, transforms or asserts* is project code and runs on the project interpreter
`<repo>/.venv/Scripts/python.exe` (Python 3.12.10, the pins in `requirements.txt`).

*Everything that evaluates* runs on the **benchmark's own interpreter**
`%TEMP%/causrca_bench/.venv310/Scripts/python.exe` (Python 3.10.11) with the released, unmodified
`causrca` package importable from the checkout at `d932ab7a…`. The two never share a process: the
project writes a JSON job file, the runner writes a JSON result file, and nothing else crosses.

Rules enforced by this module and asserted at run time:

1. Corruption output is staged **outside** the benchmark checkout, in `STAGE_DIR` (a temp directory).
   No file inside the checkout is ever created, modified or deleted by Stage 6 code.
2. `eval/rca/results/*.csv` in the checkout is **never** written: the released `__main__` blocks are
   never executed, and the harness calls only library functions.
3. The raw data (`data/raw/**`) is read-only and is never written to.
4. A check of rule 1–2 (`benchmark_checkout_is_clean()`) is part of the self-check.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

# --------------------------------------------------------------------------------------- repository

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_RAW: Path = REPO_ROOT / "data" / "raw"
DIG_TWIN: Path = DATA_RAW / "dig_twin"
EXPERT_GRAPH_DIR: Path = DATA_RAW / "expert_graph"
EXPERT_GRAPH_GML: Path = EXPERT_GRAPH_DIR / "expert_graph.gml"

RESULTS_DIR: Path = REPO_ROOT / "results" / "stage6"
PILOT_DIR: Path = RESULTS_DIR / "pilot"
#: The stage 6b main-run evidence directory (plan now; log and condition table once it is executed).
MAIN_DIR: Path = RESULTS_DIR / "main"

PROJECT_PYTHON: Path = REPO_ROOT / ".venv" / "Scripts" / "python.exe"

# -------------------------------------------------------------------------------- benchmark checkout

#: The pinned benchmark checkout (Stage 5, verified byte-identical data and a clean `git status`).
BENCH_ROOT: Path = Path(os.environ.get("CAUSRCA_BENCH", Path(os.environ.get("TEMP", "/tmp")) / "causrca_bench"))
BENCH_PYTHON: Path = BENCH_ROOT / ".venv310" / "Scripts" / "python.exe"
BENCH_HELPERS: Path = BENCH_ROOT / "eval" / "rca" / "helpers_rca_eval.py"
BENCH_FULL_EXPERT_GRAPH_DIR: Path = BENCH_ROOT / "data" / "expert_graph"
BENCH_RELEASED_RESULTS: Path = BENCH_ROOT / "eval" / "rca" / "results"
BENCH_PINNED_COMMIT: str = "d932ab7ad91abe889b67e4d87186d0fccec7fbc1"

#: Corrupted / staged files live here — outside the checkout, so the checkout stays clean.
STAGE_DIR: Path = Path(os.environ.get("CAUSRCA_STAGE", Path(os.environ.get("TEMP", "/tmp")) / "stage6_stage"))

# --------------------------------------------------------------------------- approved configuration

#: The approved evaluation mode (design §7.9, §19.4; Amendment A1, C-1). `sub` is NOT approved.
APPROVED_MODE = "full"

#: The metric of the locked methodology (`AGENTS.md` §7 item 8; design §17.1).
PRIMARY_K = 3

#: Seed policy (design §18.1, H-8). Practical starting value, revised only by the §18.2 rule.
INITIAL_S = 10
BENCHMARK_SEED = 42

# --------------------------------------------------------------------------------------------------


class HarnessContractError(RuntimeError):
    """Raised when the interpreter / entry-point contract is violated."""


def check_paths(strict: bool = True) -> dict:
    """Verify the environment the harness needs. Returns a dict of what exists.

    :param strict: raise `HarnessContractError` on a missing required path.
    """
    found = {
        "repo_root": REPO_ROOT.exists(),
        "data_raw": DATA_RAW.exists(),
        "expert_graph_gml": EXPERT_GRAPH_GML.exists(),
        "project_python": PROJECT_PYTHON.exists(),
        "bench_root": BENCH_ROOT.exists(),
        "bench_python": BENCH_PYTHON.exists(),
        "bench_helpers": BENCH_HELPERS.exists(),
        "bench_full_expert_graph_dir": BENCH_FULL_EXPERT_GRAPH_DIR.exists(),
    }
    if strict:
        missing = [k for k, v in found.items() if not v]
        if missing:
            raise HarnessContractError(
                "Missing required paths: " + ", ".join(missing) + f" (bench root: {BENCH_ROOT})"
            )
    return found


def bench_git(*args: str) -> str:
    """Run a read-only git command inside the benchmark checkout and return stdout."""
    proc = subprocess.run(
        ["git", *args],
        cwd=str(BENCH_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return (proc.stdout or "") + (proc.stderr or "")


def enable_utf8_console() -> None:
    """Make the suite's own report printable on any console (incidental fix, 2026-10-14).

    The gate titles and run summaries carry the project's typography (`§`, `Δ`, `→`, `—`). On a Windows
    console whose stdout is cp1252 — e.g. whenever the output is piped — `print()` raised
    `UnicodeEncodeError` **after** the artefacts were written, so a fully passing run exited 1 and its
    status could not be trusted. Reconfiguring the streams to UTF-8 with `errors="replace"` changes the
    encoding of the printed report only; no gate result, artefact or exit code semantics change.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            continue


def benchmark_status() -> dict:
    """Read-only snapshot of the benchmark checkout's git state (design §16.2 S-10)."""
    return {
        "head": bench_git("rev-parse", "HEAD").strip(),
        "status_short": bench_git("status", "--short").strip(),
    }


def benchmark_checkout_is_clean() -> bool:
    """S-10: the released code is unmodified and nothing was staged into the checkout."""
    st = benchmark_status()
    return st["head"] == BENCH_PINNED_COMMIT and st["status_short"] == ""


def stage_dir(create: bool = True) -> Path:
    """Return the staging directory (outside the checkout), creating it if asked."""
    if create:
        STAGE_DIR.mkdir(parents=True, exist_ok=True)
    return STAGE_DIR


def results_dir(create: bool = True) -> Path:
    """Return the tracked evidence directory for Stage 6 pilot artefacts."""
    if create:
        PILOT_DIR.mkdir(parents=True, exist_ok=True)
    return PILOT_DIR


def main_dir(create: bool = True) -> Path:
    """Return the tracked evidence directory for Stage 6b main-run artefacts.

    Kept separate from the pilot directory so the main run can never overwrite pinned stage 6a evidence:
    the plan is written here now (`stage6b_plan.json`); the log and condition table follow only when the
    run is authorised and executed.
    """
    if create:
        MAIN_DIR.mkdir(parents=True, exist_ok=True)
    return MAIN_DIR
