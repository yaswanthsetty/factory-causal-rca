"""The §17.6 artefact-exposure diagnostic (Amendment A1, C-3).

The released ranking breaks `time_s` ties with pandas' default unstable sort, so an intervention that
changes the target's model-visible last timestamp (or removes the node) can reorder **other** nodes.
Control S-13 cannot observe this — it is a no-op integrity control with expected `Δ ≡ 0`. The artefact
is therefore **measured per condition** by the fields below.

Definitions are taken verbatim from `results/stage6/STAGE6_ACCEPTANCE_AMENDMENT_REPORT.md` §4.1:

============================ ============================================================================
`common_set`                 `set(P_clean) ∩ set(P_corrupt)`
`foreign_set`                `common_set \\ {v}`
`foreign_inversion_count`    unordered pairs `{x,y} ⊆ foreign_set` whose **relative order** differs
`foreign_displacement_count` `|{x ∈ foreign_set : pos_clean(x) ≠ pos_corrupt(x)}|`
`target_rank_move`           `pos_clean(v) − pos_corrupt(v)`, or `"removed"` when `v ∉ common_set`
`artefact_exposed`           `FI > 0`
`list_set_difference`        `|set(P_clean) ▲ set(P_corrupt)|`
============================ ============================================================================

**Decided configuration (2026-10-10, `STAGE6_PILOT_ENTRY_DECISION_RECORD.md` D-9/D-10/D-11).** The choices
U-A1-1, U-A1-2 and U-A1-5 were the human's; they are now recorded and encoded below. The *mechanism* for
the alternatives is kept (so a future change is a config change, not a rewrite), but the reporting rules
this project applies are the decided ones:

* **`PRIMARY_ARTEFACT_STATISTIC = "FI"`** — `FD` is reported alongside as secondary (U-A1-1, decision D-9).
* **stratified per node** (U-A1-2's pooling question, decision D-10); the *tolerance* half of U-A1-2 was
  **not explicitly settled by the supplied decisions**, so the amendment's proposed default (strict
  `FI = 0`) is what `SENSITIVITY_TOLERANCE` retains — recorded as a retained default, not as a decision.
* **`TOTAL` conditions are flagged and reported separately**, never pooled with `FI = 0` conditions
  (U-A1-5, decision D-11).

**No rule in this module claims that a small or zero Δ establishes robustness.**
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

#: The four fields that S-15 requires on every evaluated condition (design §16.2 S-15).
MANDATORY_EXPOSURE_FIELDS: tuple[str, ...] = (
    "foreign_inversion_count",
    "foreign_displacement_count",
    "target_rank_move",
    "artefact_exposed",
)

# ------------------------------------------------------------- decided configuration (2026-10-10)

#: U-A1-1 (decision D-9): `FI` is the primary artefact statistic, `FD` is reported alongside.
PRIMARY_ARTEFACT_STATISTIC: str = "FI"
SECONDARY_ARTEFACT_STATISTIC: str = "FD"

#: U-A1-2: stratified **per node** (decision D-10). The `tolerance` half was not explicitly decided;
#: `0` (strict) is the amendment's proposed default, retained and recorded as a default, not a decision.
SENSITIVITY_TOLERANCE: int = 0
SENSITIVITY_STRATIFICATION: str = "per_node"

#: U-A1-5 (decision D-11): `list_set_difference > 0` conditions (`TOTAL`) are reported separately.
TOTAL_REPORTED_SEPARATELY: bool = True

REMOVED = "removed"


def dedupe_keep_order(seq: Iterable[str]) -> list[str]:
    """De-duplicate preserving first appearance — the order `calculate_apk` effectively consumes."""
    seen: set[str] = set()
    out: list[str] = []
    for item in seq:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def position_map(seq: Sequence[str]) -> dict[str, int]:
    """1-based rank of each node in a prediction list."""
    return {node: i + 1 for i, node in enumerate(seq)}


def count_inversions(values: Sequence[int]) -> int:
    """Number of unordered pairs out of ascending order — the `FI` definition, directly."""
    arr = np.asarray(values, dtype=np.int64)
    n = arr.size
    if n < 2:
        return 0
    # Upper-triangular comparison; n <= 92 in this dataset, so the quadratic form is cheap.
    greater = arr[:, None] > arr[None, :]
    upper = np.triu(np.ones((n, n), dtype=bool), k=1)
    return int(np.count_nonzero(greater & upper))


def exposure_record(target: str, clean_pred: Sequence[str], corrupt_pred: Sequence[str]) -> dict:
    """Compute the §17.6 exposure fields for one evaluated condition.

    :param target: the corrupted node `v`.
    :param clean_pred: the clean run's full prediction list.
    :param corrupt_pred: the corrupted run's full prediction list.
    """
    clean = dedupe_keep_order(clean_pred)
    corrupt = dedupe_keep_order(corrupt_pred)

    pos_clean = position_map(clean)
    pos_corrupt = position_map(corrupt)
    set_clean, set_corrupt = set(clean), set(corrupt)

    common = set_clean & set_corrupt
    foreign = sorted(common - {target})

    # Relative order of the foreign nodes: take their clean order, read off their corrupt ranks.
    in_clean_order = sorted(foreign, key=lambda n: pos_clean[n])
    corrupt_ranks = [pos_corrupt[n] for n in in_clean_order]

    fi = count_inversions(corrupt_ranks)
    fd = sum(1 for n in foreign if pos_clean[n] != pos_corrupt[n])
    tm = (
        pos_clean[target] - pos_corrupt[target]
        if target in common
        else REMOVED
    )

    return {
        "target": target,
        "n_clean_pred": len(clean),
        "n_corrupt_pred": len(corrupt),
        "n_common": len(common),
        "n_foreign": len(foreign),
        "foreign_inversion_count": fi,
        "foreign_displacement_count": fd,
        "target_rank_move": tm,
        "artefact_exposed": fi > 0,
        "list_set_difference": len(set_clean ^ set_corrupt),
        "target_removed_from_list": target not in common,
        "clean_pred_had_duplicates": len(clean) != len(list(clean_pred)),
        "corrupt_pred_had_duplicates": len(corrupt) != len(list(corrupt_pred)),
    }


def is_zero_foreign_reordering(record: dict, statistic: str = None, tolerance: int = None) -> bool:
    """Membership test for the decided sensitivity set.

    Defaults are the **decided** configuration (D-9/D-10): strict `FI = 0`. The other variants remain
    available so a tolerated or `FD`-based rule can be *reported*, but they are never the primary one.

    :param statistic: `"FI"` (`foreign_inversion_count`) or `"FD"` (`foreign_displacement_count`).
    :param tolerance: the tolerance `t` in `statistic <= t`; `0` gives the strict variant.
    """
    statistic = statistic or PRIMARY_ARTEFACT_STATISTIC
    tolerance = SENSITIVITY_TOLERANCE if tolerance is None else tolerance
    key = "foreign_inversion_count" if statistic == "FI" else "foreign_displacement_count"
    return int(record.get(key, 0)) <= tolerance


def sensitivity_set_strata(records: Sequence[dict]) -> dict:
    """The decided sensitivity set, stratified per node, with `TOTAL` kept separate (D-10/D-11).

    Returns one stratum per target node (the primary rule is applied **within** the node, never pooled),
    plus the separately labelled `list_set_difference > 0` group when `TOTAL_REPORTED_SEPARATELY` holds.
    """
    by_node: dict[str, list[dict]] = {}
    for r in records:
        by_node.setdefault(str(r.get("target")), []).append(r)
    strata = {
        node: {
            "n_conditions": len(rs),
            "n_zero_foreign_reordering": sum(1 for r in rs if is_zero_foreign_reordering(r)),
            "fi_zero_fraction": (
                sum(1 for r in rs if is_zero_foreign_reordering(r)) / len(rs) if rs else None
            ),
        }
        for node, rs in sorted(by_node.items())
    }
    total_group = [
        r for r in records if int(r.get("list_set_difference", 0)) > 0
    ]
    return {
        "rule": f"{PRIMARY_ARTEFACT_STATISTIC} <= {SENSITIVITY_TOLERANCE}",
        "stratification": SENSITIVITY_STRATIFICATION,
        "per_node": strata,
        "separate_total_conditions": {
            "n_conditions": len(total_group),
        }
        if TOTAL_REPORTED_SEPARATELY
        else {},
    }


def exposure_summary(records: Sequence[dict]) -> dict:
    """Pooled distribution of the exposure fields over a set of evaluated conditions."""
    if not records:
        return {"n_conditions": 0}
    fi = [int(r["foreign_inversion_count"]) for r in records]
    fd = [int(r["foreign_displacement_count"]) for r in records]
    tm_numeric = [r["target_rank_move"] for r in records if r["target_rank_move"] != REMOVED]
    return {
        "n_conditions": len(records),
        "fi_mean": float(np.mean(fi)),
        "fi_median": float(np.median(fi)),
        "fi_max": int(np.max(fi)),
        "fi_zero_fraction": float(np.mean([v == 0 for v in fi])),
        "fd_mean": float(np.mean(fd)),
        "fd_median": float(np.median(fd)),
        "fd_zero_fraction": float(np.mean([v == 0 for v in fd])),
        "artefact_exposed_fraction": float(np.mean([bool(r["artefact_exposed"]) for r in records])),
        "n_target_removed": int(sum(1 for r in records if r["target_rank_move"] == REMOVED)),
        "n_list_set_difference_nonzero": int(sum(1 for r in records if r["list_set_difference"] > 0)),
        "n_zero_foreign_reordering_FI_strict": int(
            sum(1 for r in records if is_zero_foreign_reordering(r, "FI", 0))
        ),
        "target_rank_move_mean": float(np.mean(tm_numeric)) if tm_numeric else None,
    }
