"""Pilot-node candidate audit — the read-only evidence behind the six-node decision (design §19.2).

**Why this exists.** Design §19.2 fixes the pilot's *shape* ("6 nodes spanning T1 and T2 and all three
subsystems") but names no node list; finding **F-4** recorded that gap, and `harness.py pilot` refuses to
run without an explicit list. A human supplied a proposed list on 2026-10-10. This module audits that
proposal **against the artefacts**, so the decision rests on measured properties rather than on the names
looking plausible:

* exact spelling and membership in the 92-node expert graph;
* subsystem (`path` root) and model-relevance tier (T1 / T2 / C-1 / alarm);
* per-node event coverage over the 100 fault runs, including `n(v,r) ≥ 1` (E-9 windowed feasibility);
* per-tier support: primary-analysis pairs (T1) or E-9-eligible pairs (T2) from the **frozen** frame;
* the score-composition facts the protocol cares about (ground-truth cause in how many scenarios);
* the structural span of the whole list (one T1 + one T2 per subsystem, all three subsystems).

**Scope.** Read-only over `data/raw/**` and the frozen frame under `results/stage6/pilot/`. No
intervention is built, no model is evaluated, no Δ is produced. Running this module is *not* the pilot.

**Status of the list.** Audited 2026-10-10, **approved by the researcher on 2026-10-11 for the Stage 6a
pilot only**. The approval is recorded in `PILOT_APPROVAL` and kept byte-identical to the audited list, so
`approval_status()` — and gate **G21** — can fail loudly if the approved list ever stops matching the
evidence it rests on. Approval of a node list is **not** authorisation of Stage 6b or 6c.
"""

from __future__ import annotations

import argparse
import csv
import json
from difflib import get_close_matches
from pathlib import Path

import pandas as pd

from . import frame as frame_mod
from . import graph as graph_mod, paths

#: The node list supplied by the human on 2026-10-10, **as first proposed**.
PROPOSED_PILOT_NODES: tuple[tuple[str, str], ...] = (
    ("HP_Pump_Ok", "T1"),
    ("Hyd_Pressure", "T1"),
    ("MPA_InitPos", "T1"),
    ("LP_Pump_On", "T2"),
    ("Hyd_IsEnabled", "T2"),
    ("MP_Inactive", "T2"),
)

#: **APPROVED — 2026-10-11, in writing, for the Stage 6a pilot ONLY.** Kept identical to the list that
#: was actually audited (`PROPOSED_PILOT_NODES`), so gate **G21b** can fail loudly if the approval ever
#: drifts from the evidence it rests on. Setting this non-empty is what lets `harness.py pilot` proceed
#: past its approval gate; it does **not** authorise Stage 6b or 6c.
APPROVED_PILOT_NODES: tuple[tuple[str, str], ...] = (
    ("HP_Pump_Ok", "T1"),
    ("Hyd_Pressure", "T1"),
    ("MPA_InitPos", "T1"),
    ("LP_Pump_On", "T2"),
    ("Hyd_IsEnabled", "T2"),
    ("MP_Inactive", "T2"),
)

#: The approval, as a record — the audit trail for `APPROVED_PILOT_NODES` (a bare constant cannot carry
#: "who approved what, when, on what evidence, and with which limits accepted").
PILOT_APPROVAL: dict = {
    "approved_by": "the researcher (project owner)",
    "approved_at_utc": "2026-10-11",
    "scope": "Stage 6a pilot ONLY — does not authorise Stage 6b (main) or Stage 6c (position analysis)",
    "channel": "written approval supplied in the project thread",
    "record": "results/stage6/STAGE6_PILOT_ENTRY_DECISION_RECORD.md §8",
    "evidence": "results/stage6/pilot/pilot_node_candidates_audit.json (gate G20)",
    "list_as_approved": [
        "T1: HP_Pump_Ok",
        "T1: Hyd_Pressure",
        "T1: MPA_InitPos",
        "T2: LP_Pump_On",
        "T2: Hyd_IsEnabled",
        "T2: MP_Inactive",
    ],
    "accepted_constraints": [
        "HP_Pump_Ok has n ≡ 1, so every WINDOWED condition on it is k = 1 (W = 0): the minimal window",
        "MP_Inactive likewise has n ≤ 2, so its windowed conditions are k = 1 only",
        "T2 nodes are read as a MODEL-RELEVANCE sensitivity stratum, never as a position sample (H-10); "
        "no position measure is computed across T1 ∪ T2",
        "TOTAL is reported separately from WINDOWED (D-11)",
        "the graded-severity sub-study is not run anywhere (D-3)",
    ],
}

#: The pilot's structural requirement (design §19.2) — checked, not assumed.
REQUIRED_SUBSYSTEMS: tuple[str, ...] = ("Coolant", "Hydraulics", "MeasuringProbe")
REQUIRED_TIER_COUNTS: dict[str, int] = {"T1": 3, "T2": 3}


def _tier_of(node: str, g=None) -> str:
    """Model-relevance tier of a node, or its non-eligible class."""
    g = g or graph_mod.load_graph()
    if node in graph_mod.alarm_nodes(g):
        return "Alarm"
    if node in set(graph_mod.control_c1_nodes(g)):
        return "C1"
    if node in set(graph_mod.t1_nodes(g)):
        return "T1"
    if node in set(graph_mod.t2_nodes(g)):
        return "T2"
    return "OTHER"


def _close_labels(node: str) -> list[str]:
    """Near-miss graph labels, so a typo is *shown* rather than silently accepted."""
    return get_close_matches(node, sorted(graph_mod.graph_members()), n=3, cutoff=0.6)


def pilot_node_names() -> list[str]:
    """The names the pilot may use: the **approved** list when one exists, else the audited proposal.

    Used by the harness to keep pilot nodes out of non-pilot diagnostics. When no list is approved this
    still returns the proposal, so the *diagnostics* stay stable across the approval boundary while the
    pilot gate itself (which reads `APPROVED_PILOT_NODES` directly) remains closed.
    """
    source = APPROVED_PILOT_NODES or PROPOSED_PILOT_NODES
    return [n for n, _ in source]


def approval_status() -> dict:
    """Is a pilot node list approved, and does it still match the list that was audited?

    `gate G15c` reads this to decide whether the "pilot node list fixed and approved" entry condition is
    satisfied. The check is deliberately *relational*: it is not enough that a list is non-empty, it must
    be the same list the audit evidence covers, with the same tier claims.
    """
    approved = list(APPROVED_PILOT_NODES)
    names = [n for n, _ in approved]
    tiers = {t: sum(1 for _, x in approved if x == t) for t in ("T1", "T2")}
    expected_tiers = {t: sum(1 for _, x in PROPOSED_PILOT_NODES if x == t) for t in ("T1", "T2")}
    return {
        "approved": bool(approved),
        "approved_nodes": names,
        "n_nodes": len(approved),
        "unique_nodes": len(set(names)) == len(names),
        "matches_audited_list": approved == list(PROPOSED_PILOT_NODES),
        "tier_counts": tiers,
        "tier_counts_as_audited": tiers == expected_tiers,
        "tier_counts_as_required": tiers == REQUIRED_TIER_COUNTS,
        "approval": PILOT_APPROVAL,
    }


def audited_verdicts() -> dict:
    """Per-node verdicts recorded in the audit artefact, plus the list-level checks (gate G20 input)."""
    path = paths.results_dir(create=False) / "pilot_node_candidates_audit.json"
    if not path.exists():
        return {"artifact": str(path), "present": False, "verdicts": {}, "list_level": {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "artifact": str(path),
        "present": True,
        "verdicts": {a["node"]: a["verdict"] for a in data.get("nodes", [])},
        "flags": {a["node"]: a.get("flags", []) for a in data.get("nodes", [])},
        "proposal_status": data.get("proposal_status"),
        "list_level": data.get("list_level", {}),
    }


def node_evidence(node: str, t1_pairs: pd.DataFrame, frame: dict, runs: dict[str, dict]) -> dict:
    """Per-node audit evidence, all of it measured from the frozen frame and the raw runs."""
    g = graph_mod.load_graph()
    members = graph_mod.graph_members()
    tier = _tier_of(node, g)
    table = graph_mod.node_table().get(node, {})
    measures = graph_mod.structural_measures(g).get(node, {})

    # ---- per-run observation coverage, read directly from the raw fault CSVs (read-only)
    runs_observed = runs_n_ge_1 = 0
    events_total = 0
    per_run_n: list[int] = []
    per_run_events: list[int] = []
    for run in frame_mod.discover_runs():
        if not run["has_metadata"]:
            continue
        df = frame_mod.load_run_rows(run["csv"])
        events = int((df["node"] == node).sum())
        if events == 0:
            continue
        causes = json.loads(run["causes"].read_text(encoding="utf-8"))
        cs, dt = float(causes["cause_start_at"]), float(causes["diagnosis_at"])
        n_interval = int(((df["node"] == node) & (df["time_s"] >= cs) & (df["time_s"] <= dt)).sum())
        runs_observed += 1
        events_total += events
        per_run_events.append(events)
        per_run_n.append(n_interval)
        if n_interval >= 1:
            runs_n_ge_1 += 1

    # ---- tier-specific support from the frozen frame
    support: dict = {"tier": tier}
    if tier == "T1":
        pairs = t1_pairs[t1_pairs["node"] == node]
        live = pairs[pairs["is_live"]]
        live_e9 = live[live["n_in_interval"] >= 1]
        primary = live_e9[live_e9["clean_ap3"] > 0]
        status = primary["floor_ceiling_status"].value_counts().to_dict() if len(primary) else {}
        support.update(
            {
                "nominal_pairs": int(len(pairs)),
                "live_pairs": int(len(live)),
                "live_and_e9_pairs": int(len(live_e9)),
                "primary_analysis_pairs": int(len(primary)),
                "primary_pair_status_counts": {str(k): int(v) for k, v in status.items()},
                "runs_live_and_e9": sorted(live_e9["run_id"].tolist()),
            }
        )
    elif tier == "T2":
        support.update(
            {
                "e9_eligible_pairs": int(frame["t2_node_eligible_pairs"].get(node, 0)),
                "primary_analysis_pairs": 0,
                "note": "T2 is never live by construction (T1 = parents of alarms); read only via the tail tier",
            }
        )

    # ---- score composition: is this node ever the ground-truth cause?
    cause_in = sorted(
        r["run_id"] for r in runs.values() if node in list(r.get("manipulated_vars", []))
    )

    # `flags` are eligibility-affecting; `notes` describe the condition landscape without judging it.
    flags: list[str] = []
    notes: list[str] = []
    if node not in members:
        flags.append("NOT_A_GRAPH_MEMBER")
    if tier == "Alarm":
        flags.append("IS_ALARM (E-2 excludes alarm nodes from the candidate pool)")
    if tier == "C1":
        flags.append("STRUCTURALLY_ISOLATED (E-3)")
    if tier == "OTHER":
        flags.append("NOT_IN_AN_ELIGIBLE_TIER")
    if runs_observed == 0:
        flags.append("NEVER_OBSERVED_IN_ANY_FAULT_RUN (E-7)")
    if runs_observed and runs_n_ge_1 == 0:
        flags.append("NO_IN_INTERVAL_EVENT_ANYWHERE (E-9: TOTAL only)")
    if tier == "T1" and support.get("primary_analysis_pairs", 0) == 0:
        flags.append("NO_PRIMARY_ANALYSIS_PAIRS (no analysable Δ for the primary summary)")
    if tier == "T2" and support.get("e9_eligible_pairs", 0) == 0:
        flags.append("NO_E9_ELIGIBLE_PAIRS (no windowed condition is possible)")
    if per_run_n and max(per_run_n) < 3:
        notes.append("MAX_n_<_3: a graded ladder is infeasible here (the sub-study is decided OUT)")
    if per_run_n and max(per_run_n) == 1:
        notes.append("n is never > 1: every WINDOWED condition is k = 1 (W = 0 by F-1)")

    return {
        "node": node,
        "in_graph": node in members,
        "close_label_matches": _close_labels(node) if node not in members else [],
        "tier": tier,
        "subsystem": graph_mod.subsystem(node),
        "type": table.get("type"),
        "io": table.get("io"),
        "datatype": table.get("datatype"),
        "graph_measures": {
            "out_degree": measures.get("out_degree"),
            "in_degree": measures.get("in_degree"),
            "ancestor_count": measures.get("ancestor_count"),
        },
        "fault_run_coverage": {
            "runs_observed": runs_observed,
            "runs_with_n_ge_1": runs_n_ge_1,
            "events_total": events_total,
            "min_n": min(per_run_n) if per_run_n else None,
            "median_n": float(pd.Series(per_run_n).median()) if per_run_n else None,
            "max_n": max(per_run_n) if per_run_n else None,
            "median_events_per_observed_run": float(pd.Series(per_run_events).median())
            if per_run_events
            else None,
        },
        "support": support,
        "ground_truth_cause_in_runs": cause_in,
        "n_runs_where_ground_truth_cause": len(cause_in),
        "flags": flags,
        "notes": notes,
        "verdict": "ELIGIBLE" if not flags else "NEEDS_REVIEW",
    }


def list_level_checks(audited: list[dict]) -> dict:
    """The pilot's structural requirement (design §19.2), measured on the audited list."""
    tiers = [a["tier"] for a in audited]
    subsystems = [a["subsystem"] for a in audited]
    per_subsystem: dict[str, dict] = {}
    for a in audited:
        per_subsystem.setdefault(a["subsystem"], {"T1": [], "T2": [], "other": []})[
            a["tier"] if a["tier"] in {"T1", "T2"} else "other"
        ].append(a["node"])

    tier_counts = {t: tiers.count(t) for t in ("T1", "T2")}
    return {
        "n_nodes": len(audited),
        "tier_counts": tier_counts,
        "tier_counts_as_required": tier_counts == REQUIRED_TIER_COUNTS,
        "subsystems_present": sorted(set(subsystems)),
        "required_subsystems": list(REQUIRED_SUBSYSTEMS),
        "spans_all_three_subsystems": set(REQUIRED_SUBSYSTEMS) <= set(subsystems),
        "one_per_tier_per_subsystem": per_subsystem,
        "all_nodes_eligible": all(a["verdict"] == "ELIGIBLE" for a in audited),
        "unique_nodes": len({a["node"] for a in audited}) == len(audited),
        "any_ground_truth_cause_nodes": sorted(
            a["node"] for a in audited if a["n_runs_where_ground_truth_cause"] > 0
        ),
    }


def alternatives(frame: dict, t1_pairs: pd.DataFrame) -> dict:
    """Per-tier replacement evidence, so a rejected node has a documented next candidate."""
    t1 = []
    for node in graph_mod.t1_nodes():
        pairs = t1_pairs[t1_pairs["node"] == node]
        primary = pairs[(pairs["is_live"]) & (pairs["n_in_interval"] >= 1) & (pairs["clean_ap3"] > 0)]
        t1.append(
            {
                "node": node,
                "subsystem": graph_mod.subsystem(node),
                "primary_analysis_pairs": int(len(primary)),
                "live_and_e9_pairs": int(
                    len(pairs[(pairs["is_live"]) & (pairs["n_in_interval"] >= 1)])
                ),
            }
        )
    t2 = [
        {
            "node": node,
            "subsystem": graph_mod.subsystem(node),
            "e9_eligible_pairs": int(count),
        }
        for node, count in frame["t2_node_eligible_pairs"].items()
        if count > 0
    ]
    return {
        "T1_all_18": sorted(t1, key=lambda r: (-r["primary_analysis_pairs"], r["node"])),
        "T2_with_eligible_pairs": sorted(t2, key=lambda r: (-r["e9_eligible_pairs"], r["node"])),
    }


def run_audit(nodes: list[tuple[str, str]] | None = None, out_path: Path | None = None) -> dict:
    """Audit `nodes` (default: the 2026-10-10 proposal) and write the evidence artefact."""
    nodes = nodes or list(PROPOSED_PILOT_NODES)
    frame = json.loads((paths.results_dir(create=False) / "frozen_frame.json").read_text(encoding="utf-8"))
    t1_pairs = pd.read_csv(paths.results_dir(create=False) / "frame_t1_pairs.csv")
    runs = {r["run_id"]: r for r in frame["runs"] if r.get("ok")}

    audited = [node_evidence(n, t1_pairs, frame, runs) for n, _ in nodes]
    for a, (_, claimed_tier) in zip(audited, nodes):
        a["claimed_tier"] = claimed_tier
        a["claimed_tier_matches"] = a["tier"] == claimed_tier

    result = {
        "scope": "read-only pilot-node candidate audit — no intervention, no evaluation, no Δ",
        "proposal_status": "SUPPLIED BY THE HUMAN (2026-10-10), NOT APPROVED",
        "frame_used": "results/stage6/pilot/frozen_frame.json (frozen before the first staged file)",
        "nodes": audited,
        "list_level": list_level_checks(audited),
        "alternatives": alternatives(frame, t1_pairs),
    }
    out = out_path or (paths.results_dir() / "pilot_node_candidates_audit.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit pilot-node candidates against the artefacts")
    parser.add_argument("--nodes", default="", help="comma-separated node list (default: the proposal)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    nodes = (
        [(n.strip(), "?") for n in args.nodes.split(",") if n.strip()]
        if args.nodes
        else None
    )
    result = run_audit(nodes, Path(args.out) if args.out else None)
    for a in result["nodes"]:
        print(
            f"  {a['node']:<16} tier={a['tier']:<4} subsystem={a['subsystem']:<15} "
            f"{a['verdict']:<12} flags={a['flags']}"
        )
    ll = result["list_level"]
    print(
        f"list: {ll['n_nodes']} nodes | tiers {ll['tier_counts']} "
        f"| subsystems {ll['subsystems_present']} | all three = {ll['spans_all_three_subsystems']} "
        f"| all eligible = {ll['all_nodes_eligible']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
