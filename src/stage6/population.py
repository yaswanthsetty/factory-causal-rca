"""The one authoritative primary-analysis population, and the S-15 record check.

**The single definition (design §7.4, §12.5, §17.5, §19.1; Amendment A1 C-4):**

    PRIMARY-ANALYSIS PAIR  =  live ∧ E-9-eligible ∧ non-floored (informative) ∧ T1

Five qualifiers are used and they are **not** synonyms:

====================== ==========================================================================
`eligible`             satisfies the eligibility frame E-1 … E-8 for the condition's level
`live`                 `v` is a parent of an **active** alarm in the run
`tail`                 `v` is not in the causal candidate set, so only the tail tier reads it
`informative`          clean `AP@3(r) > 0` (the "non-floored" half of `informative`)
`PRIMARY_ANALYSIS`     the conjunction above, restricted to **T1**
====================== ==========================================================================

The tail-tier sensitivity set is a *separately labelled* set from which no primary number is drawn
(design §12.5). Nothing here claims that a non-live pair is inert.
"""

from __future__ import annotations

from typing import Iterable, Sequence

# --------------------------------------------------------------------------------- qualifier labels

PRIMARY_ANALYSIS = "PRIMARY_ANALYSIS"
TAIL_SENSITIVITY = "TAIL_SENSITIVITY"
NOT_ANALYSED = "NOT_ANALYSED"

#: Closed exclusion vocabulary (design §12.6). Every pair or condition that is not analysed carries one.
EXCLUSION_REASONS: dict[str, str] = {
    "E1_not_graph_member": "not one of the 92 expert-graph nodes (pair)",
    "E2_is_alarm": "type == 'Alarm' (pair)",
    "E3_structurally_isolated": "one of the 3 degree-0 nodes (pair)",
    "E4_not_observed_in_run": "0 rows in this run (pair)",
    "E5_no_in_interval_event": "0 rows inside I(r) (pair, windowed; TOTAL still allowed)",
    "E7_not_consulted": "the baseline cannot read the node in this run through any tier (pair)",
    "E8_missing_metadata": "no causes.json / description.json (pair)",
    "E9_windowed_infeasible": "a WINDOWED condition was requested for a pair with n = 0 (condition)",
    "FLOOR_AP3_zero": "clean AP@3 = 0 → degradation impossible by construction (condition, summary-level)",
    "NOT_LIVE_PAIR": "observed but not a parent of an active alarm — read only through the tail tier (pair)",
    "SEED_NOT_APPLICABLE": "condition structurally independent of the seed (condition)",
}

#: §11.7 mandatory intervention-record fields, plus the §17.6 exposure fields S-15 requires.
REQUIRED_CONDITION_FIELDS: tuple[str, ...] = (
    # §11.7
    "severity",
    "placement",
    "k",
    "n_v_r",
    "removed_count",
    "W",
    "L",
    "W_over_L",
    "E_v_r",
    "loss_covers_last_event",
    "min_event_spacing",
    "tie_exposure",
    "clean_AP3",
    "floor_ceiling_status",
    "is_live_pair",
    "exclusion_reason",
    # §17.6 (Amendment A1, C-3) — asserted by S-15
    "foreign_inversion_count",
    "foreign_displacement_count",
    "target_rank_move",
    "artefact_exposed",
)


# ------------------------------------------------------------------- tolerant field coercion
#
# The frozen frame is persisted as CSV (``results/stage6/pilot/frame_t1_pairs.csv``,
# ``frame_primary_pairs.csv``) so that the primary population can be re-asserted **against the
# artefact** later, after the in-memory records are gone. Every comparison below therefore coerces
# its input first: a field read back from that CSV is a string, and two string-typed failure modes
# are silent rather than loud -- ``bool("False") is True``, and ``"1.0" > 0.0`` raises. Coercion is
# behaviour-preserving for the typed in-memory records (bool/int/float/None pass through unchanged).


def _as_bool(value) -> bool:
    """Coerce a field to bool, treating the CSV spellings of false as false."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def _as_float(value) -> float | None:
    """Coerce a field to float; ``None``/empty/absent becomes ``None`` (unknown)."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def floor_ceiling_status(clean_ap3) -> str:
    """Classify a clean per-run `AP@3` (design §17.4)."""
    value = _as_float(clean_ap3)
    if value is None:
        return "unknown"
    if value == 0.0:
        return "floor"
    if value == 1.0:
        return "ceiling"
    return "interior"


def is_informative(clean_ap3) -> bool:
    """`informative` ≡ clean `AP@3 > 0` ≡ not floored (design §7.4, §17.4)."""
    value = _as_float(clean_ap3)
    return value is not None and value > 0.0


def is_e9_eligible(n_in_interval) -> bool:
    """E-9: the windowed-loss feasibility test — `n(v,r) ≥ 1`."""
    value = _as_float(n_in_interval)
    return value is not None and value >= 1


def primary_analysis_predicate(pair: dict) -> bool:
    """The one authoritative predicate: live ∧ E-9-eligible ∧ informative/non-floored ∧ T1.

    * `pair["tier"]` must be `"T1"` — T2 is a model-relevance sensitivity stratum (H-10);
    * `pair["is_live"]` must be true — the pair-level form of the causal-tier question;
    * `pair["n_in_interval"] ≥ 1` — E-9;
    * `pair["clean_ap3"] > 0` — informative / non-floored.
    """
    return (
        pair.get("tier") == "T1"
        and _as_bool(pair.get("is_live"))
        and is_e9_eligible(pair.get("n_in_interval", 0))
        and is_informative(pair.get("clean_ap3"))
    )


def pair_qualifiers(pair: dict) -> dict:
    """Return the qualifier flags a pair satisfies, plus its analysis class and reason."""
    tier = pair.get("tier")
    live = _as_bool(pair.get("is_live"))
    e9 = is_e9_eligible(pair.get("n_in_interval", 0))
    informative = is_informative(pair.get("clean_ap3"))

    if primary_analysis_predicate(pair):
        klass, reason = PRIMARY_ANALYSIS, ""
    elif live and tier == "T2":
        klass, reason = TAIL_SENSITIVITY, "NOT_LIVE_PAIR" if not live else "T2_MODEL_RELEVANCE_STRATUM"
    elif not live:
        klass, reason = TAIL_SENSITIVITY, "NOT_LIVE_PAIR"
    else:
        klass, reason = NOT_ANALYSED, ""

    return {
        "eligible": _as_bool(pair.get("observed")) and tier in {"T1", "T2"},
        "live": live,
        "tail": not live,
        "informative": informative,
        "e9_eligible": e9,
        "non_floored": informative,
        "tier": tier,
        "class": klass,
        "class_reason": reason,
    }


def primary_population(pairs: Iterable[dict]) -> list[dict]:
    """Filter a pair table to the authoritative primary-analysis population."""
    return [p for p in pairs if primary_analysis_predicate(p)]


def funnel_counts(pairs: Sequence[dict]) -> dict:
    """The measured analysis funnel of design §7.4 / §12.5 (T1 only, as the design reports it)."""
    t1 = [p for p in pairs if p.get("tier") == "T1"]
    live = [p for p in t1 if _as_bool(p.get("is_live"))]
    live_e9 = [p for p in live if is_e9_eligible(p.get("n_in_interval", 0))]
    live_e9_inf = [p for p in live_e9 if is_informative(p.get("clean_ap3"))]
    return {
        "nominal": len(t1),
        "live": len(live),
        "live_and_e9": len(live_e9),
        "live_and_e9_and_informative": len(live_e9_inf),
        "primary_analysis": len(primary_population(pairs)),
    }


def validate_condition_record(record: dict) -> list[str]:
    """S-15: return the list of missing mandatory fields (empty list = valid)."""
    missing = [f for f in REQUIRED_CONDITION_FIELDS if f not in record]
    exposure_missing = [
        f
        for f in (
            "foreign_inversion_count",
            "foreign_displacement_count",
            "target_rank_move",
            "artefact_exposed",
        )
        if f not in record
    ]
    return sorted(set(missing) | set(exposure_missing))


def assert_condition_record(record: dict) -> None:
    """S-15 assertion: a condition missing any mandatory field is invalid."""
    missing = validate_condition_record(record)
    if missing:
        raise AssertionError(f"S-15 condition record incomplete; missing: {missing}")


def assert_primary_population(pairs: Sequence[dict]) -> None:
    """Assert the invariant that defines the primary population (used by the self-check).

    Every primary pair must be T1, live, E-9-eligible and informative; and no pair outside that
    conjunction may be labelled primary.
    """
    for p in primary_population(pairs):
        if p.get("tier") != "T1":
            raise AssertionError(f"primary pair in non-T1 tier: {p}")
        if not _as_bool(p.get("is_live")):
            raise AssertionError(f"primary pair is not live: {p}")
        if not is_e9_eligible(p.get("n_in_interval", 0)):
            raise AssertionError(f"primary pair has no in-interval event: {p}")
        if not is_informative(p.get("clean_ap3")):
            raise AssertionError(f"primary pair is floored: {p}")
    for p in pairs:
        if primary_analysis_predicate(p) and p not in primary_population(pairs):
            raise AssertionError(f"pair satisfies the predicate but is not in the population: {p}")
