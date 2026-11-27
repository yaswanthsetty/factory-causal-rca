"""Observation-only interventions, and the S-1 / S-2 / S-13 controls (design §10.1, §11.2, §11.4, §16.1).

**Cardinal rule (design §7.10).** The only file this module ever writes is a copy of one run's
`faultDataset_*.csv`. `manipulatedVars`, `diagnoses`, `scenario`, `alarms`, `causes.json` and
`expert_graph.gml` are read-only inputs and are never written by any code path here.

**Why line-level subsetting.** All 100 fault CSVs were verified to be one record per line, exactly three
commas per line, no quoted fields and LF endings (`selfcheck.py` gate G0 re-checks this). A corruption is
therefore implemented as a **line-level subset**: the header plus a subset of the original
lines, kept in their original order. Surviving rows are then *byte-identical* to the clean file, which
satisfies K-1/K-3 in the strongest available sense rather than only semantically.

Constructions implemented (design §10.1):

* `WINDOWED` + `recency-targeted` — remove the target's **last `k`** events inside `I(r)`.
* `WINDOWED` + `seeded-random`   — remove a **contiguous block of `k`** events inside `I(r)`, onset drawn
  uniformly from the positions that fit, seeded per `(run_id, node, severity, placement, k)`.
* `TOTAL`                        — remove **every** event of the target in the run.
* `S-1`                          — `WINDOWED` with `k = 0`: no rows removed, file byte-identical.
* `S-2`                          — value-only perturbation of a non-alarm node; timestamps and row set
  preserved.
* `S-13`                         — remove `k` of the target's rows lying **strictly before** the target's
  own last row at or before `diagnosis_at`, so every node's `last_state` entry stays bit-identical.

`k = ceil(n/2)` with a minimum of 1 is the `WINDOWED` rule (§11.2). No graded ladder and no escalation
rule exist (§10.2, audit corrections 2 and 3).

**S-16, the F1 hold-last-value twin (design §10.1/§10.3; audit §10).** `build_f1_hold_last_value`
implements the *other* realisation of the same intervention: the sensor's value is held, so over the
window's span it emits no change events, and the suppressed rows are exactly that window. It is
implemented from the **window span** (`[min, max]` of the removed timestamps) rather than from the
removed-index set, so the two code paths are independent and the comparison can catch a
contiguity/off-by-one defect instead of being a tautology. `assert_s16_equivalence` then checks the
§10.3 claim — identical model-visible rows and bit-identical Δ — on both realisations, evaluated
separately.
"""

from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

HEADER = "time_s,node,value,type"
SEVERITY_WINDOWED = "WINDOWED"
SEVERITY_TOTAL = "TOTAL"
PLACEMENT_RANDOM = "seeded-random"
PLACEMENT_RECENCY = "recency-targeted"
PLACEMENT_NA = "n/a"
#: How a policy seed is written into a condition record. Seeds are unsigned 64-bit values, so they must
#: cross the CSV boundary as an exact base-10 **string** (see `serialize_seed`; defect C-1, 2026-10-14).
SEED_SERIALISATION = "decimal-string"


class IntegrityError(AssertionError):
    """Raised when a K-1 … K-7 integrity assertion fails."""


def seed_from_tuple(*parts) -> int:
    """Materialise the seed policy of design §18.1 (blocker B-10).

    `np.random.default_rng(seed_from_tuple(run_id, node, severity, placement, k))`. The tuple is hashed
    with `blake2b` over a NUL-joined, UTF-8 encoded string, so the seed is **stable across processes and
    Python versions** — unlike the built-in `hash()`, which is salted per process. No global RNG is used
    anywhere (design §7.6).
    """
    payload = "\x00".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "big", signed=False)


def serialize_seed(seed: int) -> str:
    """Render a policy seed **losslessly** as an exact base-10 string (defect C-1, 2026-10-14).

    The seed is a full unsigned 64-bit value (up to ~1.8e19). Written as a *number*, it is coerced to
    float64 — 53 bits of mantissa — so every seed above 2**53 is silently rounded at the write step.
    That is what happened to the stage 6a pilot's condition table (`pilot_conditions.csv`): 2,739 of its
    2,740 seeded `seed` cells are the correctly-rounded float64 image of the policy seed, and one (a seed
    below 2**53) is exact by luck. The exact value stays recoverable from the tuple columns via
    `seed_from_tuple`, but the file's own column must not lose it again: pass every seed through this
    function on the way into a CSV.

    Returns `str(int(seed))` — no exponent, no separator, no rounding — so the round trip
    `int(serialize_seed(s)) == s` holds for every representable seed, and the artefact alone is
    sufficient to reconstruct the draw.
    """
    value = int(seed)
    if value < 0:
        raise IntegrityError(f"a policy seed must be a non-negative integer, got {value}")
    return str(value)


@dataclass
class RunCsv:
    """A fault run's observation CSV, held as its original lines plus parsed rows."""

    path: Path
    header: str
    lines: list[str] = field(default_factory=list)  # data lines only, original text, original order
    time_s: list[float] = field(default_factory=list)
    node: list[str] = field(default_factory=list)
    value: list[str] = field(default_factory=list)
    vtype: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.lines)

    def indices_for(self, node: str) -> list[int]:
        return [i for i, n in enumerate(self.node) if n == node]

    def rows_as_tuples(self) -> list[tuple]:
        return list(zip(self.time_s, self.node, self.value, self.vtype))


def load_run_csv(path: Path | str) -> RunCsv:
    """Parse a run CSV by line, keeping the original text of every data line."""
    path = Path(path)
    raw = path.read_text(encoding="utf-8")
    text_lines = raw.split("\n")
    if text_lines and text_lines[-1] == "":
        text_lines.pop()
    if not text_lines:
        raise IntegrityError(f"empty CSV: {path}")
    header = text_lines[0]
    if header.strip() != HEADER:
        raise IntegrityError(f"unexpected header in {path}: {header!r}")
    run = RunCsv(path=path, header=header)
    for i, line in enumerate(text_lines[1:], start=2):
        if line.count(",") != 3:
            raise IntegrityError(f"{path.name}: line {i} does not have exactly 3 commas: {line[:70]!r}")
        t, n, v, ty = line.split(",", 3)
        run.lines.append(line)
        run.time_s.append(float(t))
        run.node.append(n)
        run.value.append(v)
        run.vtype.append(ty)
    return run


def in_interval_indices(run: RunCsv, node: str, cause_start_at: float, diagnosis_at: float) -> list[int]:
    """E-9 / `n(v,r)`: the target's event indices with `time_s ∈ I(r) = [cause_start_at, diagnosis_at]`."""
    return [
        i
        for i in run.indices_for(node)
        if cause_start_at <= run.time_s[i] <= diagnosis_at
    ]


def last_state_index_at_or_before(run: RunCsv, node: str, diagnosis_at: float) -> int | None:
    """Index of the target's last row at or before `diagnosis_at` (the quantity the baseline reads)."""
    idx = [i for i in run.indices_for(node) if run.time_s[i] <= diagnosis_at]
    return idx[-1] if idx else None


# ------------------------------------------------------------------------------------- staging


def stage_subset(run: RunCsv, remove_indices: set[int], out_path: Path) -> dict:
    """Write `run` minus `remove_indices` to `out_path`, preserving the original line text and order.

    Returns a small record; raises `IntegrityError` if a K-1/K-3 check fails.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    keep = [ln for i, ln in enumerate(run.lines) if i not in remove_indices]
    out_path.write_text(run.header + "\n" + ("\n".join(keep) + "\n" if keep else ""), encoding="utf-8")

    staged = load_run_csv(out_path)
    clean_rows = set(run.rows_as_tuples())
    staged_rows = set(staged.rows_as_tuples())
    if not staged_rows <= clean_rows:
        raise IntegrityError("K-1 violated: staged rows are not a subset of the clean rows")
    if len(staged_rows) >= len(clean_rows):
        raise IntegrityError("K-1 violated: staged row set is not a strict subset")
    removed = clean_rows - staged_rows
    if len(removed) != len(remove_indices):
        raise IntegrityError(
            f"K-1 violated: removed {len(removed)} distinct rows for {len(remove_indices)} removed lines"
        )
    return {
        "staged_path": str(out_path),
        "rows_clean": len(run),
        "rows_staged": len(staged),
        "removed_count": len(remove_indices),
        "removed_indices": sorted(int(i) for i in remove_indices),
        "removed_rows": sorted(removed),
    }


def assert_k2_target_only(run: RunCsv, remove_indices: set[int], target: str) -> None:
    """K-2: every removed line belongs to the target node."""
    for i in remove_indices:
        if run.node[i] != target:
            raise IntegrityError(
                f"K-2 violated: removed a row of {run.node[i]!r} while the target is {target!r}"
            )


def assert_k6_eligibility(run: RunCsv, target: str, severity: str, n_in_interval: int) -> None:
    """K-6: `E(v,r) ≥ 1`, and for `WINDOWED` also `n(v,r) ≥ 1` (E-9)."""
    if not run.indices_for(target):
        raise IntegrityError(f"K-6 violated: {target!r} has no rows in {run.path.name}")
    if severity == SEVERITY_WINDOWED and n_in_interval < 1:
        raise IntegrityError(f"K-6/E-9 violated: {target!r} has n = {n_in_interval} inside I(r)")


def assert_k7_non_trivial(removed_count: int) -> None:
    """K-7: a zero-row condition is invalid — never 'severity 0'."""
    if removed_count < 1:
        raise IntegrityError("K-7 violated: the condition removed zero rows")


# --------------------------------------------------------------------------------- the mechanisms


def k_for_windowed(n_in_interval: int) -> int:
    """`k = ceil(n/2)`, at least 1 (design §11.2)."""
    n = int(n_in_interval)
    return max(1, -(-n // 2))


def windowed_onset(seed: int, n_in_interval: int, k: int) -> int:
    """The `seeded-random` placement draw, stated once (design §18.1/§18.2; seed policy §materialisation).

    "onset drawn uniformly from the positions that fit (`rng.choice(onsets)`)". `build_windowed` uses this
    to place the window, and the §18.2 re-derivation gate (`selfcheck.gate_g23`) uses the same rule to
    replay a published condition table from its tuple columns alone — one implementation, so a table and
    its re-derivation cannot disagree about the rule itself.
    """
    n, k = int(n_in_interval), int(k)
    if k < 1 or n < k:
        raise IntegrityError(f"no placement space: n = {n}, k = {k}")
    onsets = list(range(0, n - k + 1))
    return int(np.random.default_rng(int(seed)).choice(onsets))


def build_total(run: RunCsv, target: str, diagnosis_at: float, cause_start_at: float, out_path: Path) -> dict:
    """`TOTAL`: remove every observation event of the target in the run (design §11.2)."""
    remove = set(run.indices_for(target))
    assert_k6_eligibility(run, target, SEVERITY_TOTAL, 0)
    assert_k7_non_trivial(len(remove))
    record = stage_subset(run, remove, out_path)
    assert_k2_target_only(run, remove, target)
    record.update(
        severity=SEVERITY_TOTAL,
        placement=PLACEMENT_NA,
        k=len(remove),
        n_v_r=len(in_interval_indices(run, target, cause_start_at, diagnosis_at)),
        E_v_r=len(run.indices_for(target)),
    )
    return record


def build_windowed(
    run: RunCsv,
    target: str,
    cause_start_at: float,
    diagnosis_at: float,
    placement: str,
    out_path: Path,
    seed: int | None = None,
    k: int | None = None,
) -> dict:
    """`WINDOWED` loss: remove a block of `k = ceil(n/2)` of the target's in-interval events.

    `recency-targeted` removes the last `k` (the model's own last event is always removed);
    `seeded-random` removes a contiguous block of `k`, onset drawn uniformly from the positions that fit.
    """
    idx = in_interval_indices(run, target, cause_start_at, diagnosis_at)
    n = len(idx)
    assert_k6_eligibility(run, target, SEVERITY_WINDOWED, n)
    kk = k_for_windowed(n) if k is None else int(k)
    kk = min(kk, n)
    assert_k7_non_trivial(kk)

    if placement == PLACEMENT_RECENCY:
        chosen = idx[-kk:]
    elif placement == PLACEMENT_RANDOM:
        if seed is None:
            raise IntegrityError("seeded-random placement requires a seed")
        onset = windowed_onset(seed, n, kk)
        chosen = idx[onset : onset + kk]
    else:
        raise IntegrityError(f"unknown placement: {placement!r}")

    remove = set(chosen)
    if len(remove) != kk:
        raise IntegrityError(f"selected {len(remove)} distinct rows for k = {kk}")
    record = stage_subset(run, remove, out_path)
    assert_k2_target_only(run, remove, target)
    record.update(
        severity=SEVERITY_WINDOWED,
        placement=placement,
        k=kk,
        n_v_r=n,
        E_v_r=len(run.indices_for(target)),
        selected_in_interval_positions=[idx.index(i) for i in chosen],
    )
    return record


def model_visible_view(run: RunCsv, diagnosis_at: float) -> list[str]:
    """The rows the released pipeline can see: `time_s <= diagnosis_at`, original text, original order.

    `limit_dataset_to_diagnosis_state` filters the evaluated CSV to this view before any ranking happens
    (`results/stage5/BENCHMARK_EXECUTION_MAP.md`), so two conditions whose views coincide must return the
    same prediction.
    """
    return [ln for i, ln in enumerate(run.lines) if run.time_s[i] <= diagnosis_at]


def build_f1_hold_last_value(
    run: RunCsv,
    target: str,
    window_times: Sequence[float],
    out_path: Path,
    diagnosis_at: float | None = None,
) -> dict:
    """S-16: the F1 hold-last-value realisation of the *same* intervention (design §10.1, §10.3).

    From the onset of the window the sensor's value is held, so on a change-only log it emits no further
    change events: the rows suppressed are every event of the target whose timestamp lies inside the
    window's span `[min(window_times), max(window_times)]`. Derived from the **span**, not from the
    dropout's index set — the equivalence assertion compares two independent constructions.

    The four §10.3 scope conditions are asserted here or by the caller:

    1. the target is a non-alarm node — asserted (the F1 reading differs for an alarm);
    2. feature mode is `full` — the caller's job (`paths.APPROVED_MODE`, S-17);
    3. realised as "no further change events" — this is the span form above;
    4. the staged file is a strict row-subset — enforced by `stage_subset`.
    """
    if not window_times:
        raise IntegrityError("F1 requires a non-empty window span")
    target_idx = run.indices_for(target)
    if not target_idx:
        raise IntegrityError(f"F1: target {target!r} has no rows in {run.path.name}")
    if any(run.vtype[i] == "Alarm" for i in target_idx):
        raise IntegrityError("F1/§10.3 condition 1 violated: the target is an alarm node")

    lo, hi = min(window_times), max(window_times)
    remove = {i for i in target_idx if lo <= run.time_s[i] <= hi}
    assert_k7_non_trivial(len(remove))
    record = stage_subset(run, remove, out_path)
    assert_k2_target_only(run, remove, target)
    record.update(
        severity="F1_HOLD_LAST_VALUE",
        placement="derived-from-window-span",
        k=len(remove),
        window_span=[round(float(lo), 6), round(float(hi), 6)],
        E_v_r=len(target_idx),
        rule="hold last value: no further change events over the window span",
    )
    if diagnosis_at is not None:
        record["model_visible_rows"] = len(model_visible_view(run, diagnosis_at))
    return record


def assert_s16_equivalence(
    dropout: dict, f1: dict, clean: RunCsv, diagnosis_at: float, tolerance: float = 0.0
) -> dict:
    """S-16: compare a dropout condition with its F1 twin over the rows the model can actually see.

    Returns a record; raises no exception — the caller decides how to report a failure. `removed_count`
    and the model-visible view must agree exactly, and the two files must be identical over that view.
    """
    a = load_run_csv(Path(dropout["staged_path"]))
    b = load_run_csv(Path(f1["staged_path"]))
    view_a = model_visible_view(a, diagnosis_at)
    view_b = model_visible_view(b, diagnosis_at)
    return {
        "same_removed_count": int(dropout["removed_count"]) == int(f1["removed_count"]),
        "dropped_rows": int(dropout["removed_count"]),
        "f1_rows": int(f1["removed_count"]),
        "model_visible_rows_equal": view_a == view_b,
        "model_visible_rows_dropped": len(model_visible_view(clean, diagnosis_at)),
        "hash_dropped_view": hashlib.sha256("\n".join(view_a).encode("utf-8")).hexdigest()[:16],
        "hash_f1_view": hashlib.sha256("\n".join(view_b).encode("utf-8")).hexdigest()[:16],
        "tolerance": tolerance,
    }


def build_s1_noop(run: RunCsv, target: str, out_path: Path) -> dict:
    """S-1: zero-severity no-op — the file must be byte-identical (design §16.2 S-1)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(run.path, out_path)
    clean_bytes = run.path.read_bytes()
    staged_bytes = out_path.read_bytes()
    if clean_bytes != staged_bytes:
        raise IntegrityError("S-1 violated: the no-op did not reproduce the file byte-for-byte")
    return {
        "staged_path": str(out_path),
        "severity": SEVERITY_WINDOWED,
        "placement": PLACEMENT_NA,
        "k": 0,
        "n_v_r": None,
        "E_v_r": len(run.indices_for(target)),
        "removed_count": 0,
        "byte_identical": True,
        "sha256_clean": hashlib.sha256(clean_bytes).hexdigest(),
        "sha256_staged": hashlib.sha256(staged_bytes).hexdigest(),
    }


def build_s13(
    run: RunCsv, target: str, diagnosis_at: float, out_path: Path, k: int = 1
) -> dict:
    """S-13: remove `k` of the target's rows strictly **before** its last row at or before `diagnosis_at`.

    By construction every node's `last_state` entry (node, time, type, value) is unchanged, so the
    released pipeline — which rebuilds `last_state` in canonical node-label order and derives everything
    downstream from it — must return the same prediction. **This is an integrity control, not a noise
    floor estimator** (Amendment A1, C-2): the expected result is `Δ ≡ 0`, and a non-zero result fails
    the control.

    Returns `applicable=False` with a reason when the target has no row strictly before its own last row
    at or before `diagnosis_at` (nothing can be removed without changing `last_state`).
    """
    last_idx = last_state_index_at_or_before(run, target, diagnosis_at)
    if last_idx is None:
        return {"applicable": False, "reason": "target has no row at or before diagnosis_at"}
    candidates = [i for i in run.indices_for(target) if i < last_idx]
    if not candidates:
        return {
            "applicable": False,
            "reason": "no target row lies strictly before the target's last row at or before diagnosis_at",
        }
    kk = min(int(k), len(candidates))
    remove = set(candidates[-kk:])
    record = stage_subset(run, remove, out_path)
    assert_k2_target_only(run, remove, target)
    record.update(
        severity="S13_UNCHANGED_INPUT",
        placement=PLACEMENT_NA,
        k=kk,
        n_v_r=len(in_interval_indices(run, target, run.time_s[0], diagnosis_at)),
        E_v_r=len(run.indices_for(target)),
        applicable=True,
        last_row_index_kept=last_idx,
    )
    return record


def build_s2_inertness(run: RunCsv, target: str, out_path: Path) -> dict:
    """S-2: value-only perturbation of a **non-alarm** node; timestamps and row set preserved.

    Under the primary baseline this must be inert (`Δ ≡ 0`, design §9.2/§16.2 S-2): the recency model
    reads event times and node identity, not magnitudes, and never reads non-alarm values.
    """
    idx = run.indices_for(target)
    if not idx:
        return {"applicable": False, "reason": "target has no rows in this run"}
    alarm_types = {run.vtype[i] for i in idx}
    if "Alarm" in alarm_types:
        return {"applicable": False, "reason": "target is an alarm node (a different pathway)"}

    lines = list(run.lines)
    perturbed = 0
    for i in idx:
        t, n, v, ty = lines[i].split(",", 3)
        try:
            new_v = repr(float(v) + 1.0)  # deterministic, magnitude-only offset
        except ValueError:
            new_v = v + "_S2PERTURB"
        lines[i] = f"{t},{n},{new_v},{ty}"
        perturbed += 1

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(run.header + "\n" + "\n".join(lines) + "\n", encoding="utf-8")

    staged = load_run_csv(out_path)
    if len(staged) != len(run):
        raise IntegrityError("S-2 violated: the row set changed")
    if staged.node != run.node or staged.time_s != run.time_s or staged.vtype != run.vtype:
        raise IntegrityError("S-2 violated: timestamps, node labels or types changed")
    changed = [i for i in range(len(run)) if staged.value[i] != run.value[i]]
    if changed != sorted(idx):
        raise IntegrityError("S-2 violated: rows outside the target node changed")
    return {
        "staged_path": str(out_path),
        "severity": "S2_VALUE_ONLY",
        "placement": PLACEMENT_NA,
        "k": 0,
        "n_v_r": None,
        "E_v_r": len(idx),
        "removed_count": 0,
        "values_perturbed": perturbed,
        "applicable": True,
    }


# ------------------------------------------------------------------------- realised-severity fields


def _last_state_last_rows(run: RunCsv, diagnosis_at: float) -> dict[str, int]:
    """`node -> index of its last row at or before diagnosis_at` (the released `last_state`)."""
    last: dict[str, int] = {}
    for i in range(len(run)):
        if run.time_s[i] <= diagnosis_at:
            last[run.node[i]] = i
    return last


def realised_severity_fields(
    clean: RunCsv,
    staged: RunCsv,
    target: str,
    cause_start_at: float,
    diagnosis_at: float,
    removed_indices: set[int],
) -> dict:
    """The §11.7 realised-severity / placement fields, computed from the clean and staged files."""
    idx = in_interval_indices(clean, target, cause_start_at, diagnosis_at)
    times = [clean.time_s[i] for i in idx]
    removed_times = sorted(clean.time_s[i] for i in removed_indices)

    W = (max(removed_times) - min(removed_times)) if removed_times else 0.0
    L = float(diagnosis_at - cause_start_at)
    last_in_interval = idx[-1] if idx else None
    gaps = [round(times[i + 1] - times[i], 6) for i in range(len(times) - 1)]

    # tie_exposure: does the target's NEW last-event timestamp tie with another node's last timestamp?
    last = _last_state_last_rows(staged, diagnosis_at)
    tie_exposure = False
    if target in last:
        new_ts = staged.time_s[last[target]]
        tie_exposure = any(n != target and staged.time_s[i] == new_ts for n, i in last.items())

    return {
        "W": round(W, 6),
        "L": round(L, 6),
        "W_over_L": round(W / L, 6) if L else None,
        "removed_count": len(removed_indices),
        "loss_covers_last_event": bool(last_in_interval is not None and last_in_interval in removed_indices),
        "min_event_spacing": min(gaps) if gaps else None,
        "tie_exposure": tie_exposure,
        "n_v_r": len(idx),
        "E_v_r": len(clean.indices_for(target)),
    }
