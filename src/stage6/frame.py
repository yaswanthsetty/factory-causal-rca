"""The frozen eligible frame (design §12, §13.1 steps 1–6; blockers B-2 and B-3).

Builds, **read-only** from `data/raw/**`, the per-`(node, run)` eligibility table the whole experiment
depends on:

* E-1 graph membership, E-2 not an alarm, E-3 not structurally isolated, E-4 observed in the run,
  E-5/E-9 at least one event inside `I(r)`, E-7 consulted at least once, E-8 metadata present;
* the T1 / T2 model-relevance tier (H-3) and the C-1 isolated control group;
* `is_live` — the node is a parent of an **active** alarm in that run;
* the closed-vocabulary **exclusion register** (§12.6);
* S-18's run-level check (≥ 1 active alarm at `diagnosis_at`).

The clean per-run `AP@3` is **not** computed here — it comes from the benchmark runner and is merged by
`finalise()`, which is what turns the eligibility table into the frozen frame with the
informative/non-floored filter applied.

Nothing in this module writes to `data/raw/**`, the expert graph or any ground-truth file.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import graph as graph_mod
from . import paths, population

GROUPS = ("exp_coolant", "exp_hydraulics", "exp_probe")


# ------------------------------------------------------------------------------------------ reading


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def discover_runs(limit: int | None = None) -> list[dict]:
    """Enumerate the 100 fault runs with their metadata paths (design §7.1)."""
    runs: list[dict] = []
    for group in GROUPS:
        for scenario_dir in sorted((paths.DIG_TWIN / group).glob("exp_*")):
            if not scenario_dir.is_dir():
                continue
            desc = scenario_dir / f"{scenario_dir.name}_description.json"
            for run_dir in sorted(scenario_dir.glob("run_*"), key=lambda p: int(p.name.split("_")[1])):
                csvs = sorted(run_dir.glob("*.csv"))
                causes = run_dir / "causes.json"
                runs.append(
                    {
                        "run_id": f"{group}/{scenario_dir.name}/{run_dir.name}",
                        "group": group,
                        "scenario": scenario_dir.name,
                        "run": run_dir.name,
                        "csv": csvs[0] if csvs else None,
                        "causes": causes,
                        "description": desc,
                        "has_metadata": bool(csvs) and causes.exists() and desc.exists(),
                    }
                )
    runs.sort(key=lambda r: r["run_id"])
    return runs[:limit] if limit else runs


def load_run_rows(csv_path: Path) -> pd.DataFrame:
    """Load a run CSV with the released column contract (`time_s, node, value, type`)."""
    df = pd.read_csv(csv_path)
    expected = ["time_s", "node", "value", "type"]
    if list(df.columns) != expected:
        raise ValueError(f"{csv_path.name}: unexpected columns {list(df.columns)}")
    return df


def active_alarms(df: pd.DataFrame, diagnosis_at: float, graph_nodes: set[str]) -> dict:
    """Active alarms at `diagnosis_at`, using the released convention `type=='Alarm' & value=='True'`."""
    last_state = df[df["time_s"] <= diagnosis_at].groupby("node").last().reset_index()
    alarms = last_state[last_state["type"] == "Alarm"]
    active = alarms[alarms["value"] == "True"]
    active_nodes = [n for n in active["node"].tolist() if n in graph_nodes]
    return {
        "n_alarm_rows": int(len(alarms)),
        "n_active_alarms": int(len(active)),
        "active_alarm_nodes": sorted(active_nodes),
        "last_state_nodes": int(last_state["node"].nunique()),
        "would_fall_back_to_all_nodes": bool(len(active) == 0),
    }


# ----------------------------------------------------------------------------------------- the frame


def build_frame(limit: int | None = None, verbose: bool = True) -> dict:
    """Build the eligibility table, the tiers, the register and the S-18 run check."""
    g = graph_mod.load_graph()
    members = graph_mod.graph_members()
    alarms = graph_mod.alarm_nodes(g)
    t1 = set(graph_mod.t1_nodes(g))
    t2 = set(graph_mod.t2_nodes(g))
    c1 = set(graph_mod.control_c1_nodes(g))
    graph_fp = graph_mod.graph_fingerprint()

    runs = discover_runs(limit=limit)
    observed_anywhere: dict[str, int] = {n: 0 for n in members}

    run_records: list[dict] = []
    pair_records: list[dict] = []
    register: dict[str, int] = {code: 0 for code in population.EXCLUSION_REASONS}
    register_nodes: dict[str, dict[str, int]] = {code: {} for code in population.EXCLUSION_REASONS}

    for run in runs:
        if not run["has_metadata"]:
            run_records.append({**{k: run[k] for k in ("run_id", "group", "scenario", "run")},
                                "ok": False, "exclusion_reason": "E8_missing_metadata"})
            register["E8_missing_metadata"] += 1
            continue

        causes = _read_json(run["causes"])
        desc = _read_json(run["description"])
        cause_start_at = float(causes["cause_start_at"])
        diagnosis_at = float(causes["diagnosis_at"])
        df = load_run_rows(run["csv"])

        aa = active_alarms(df, diagnosis_at, members)
        for node in set(df["node"].tolist()) & members:
            observed_anywhere[node] += 1

        # Causal candidate set = active alarms ∪ their direct graph predecessors (released logic).
        causal_candidates: set[str] = set(aa["active_alarm_nodes"])
        for alarm in aa["active_alarm_nodes"]:
            causal_candidates.update(g.predecessors(alarm))

        per_node_events = df.groupby("node").size().to_dict()
        in_interval = df[(df["time_s"] >= cause_start_at) & (df["time_s"] <= diagnosis_at)]
        per_node_in_interval = in_interval.groupby("node").size().to_dict()
        nodes_in_csv = set(df["node"].tolist())

        live_t1 = sorted(t1 & causal_candidates)

        run_records.append(
            {
                "run_id": run["run_id"],
                "group": run["group"],
                "scenario": run["scenario"],
                "run": run["run"],
                "csv": str(run["csv"].relative_to(paths.REPO_ROOT)),
                "cause_start_at": cause_start_at,
                "diagnosis_at": diagnosis_at,
                "L": round(diagnosis_at - cause_start_at, 6),
                "rows": int(len(df)),
                "nodes_in_csv": len(nodes_in_csv),
                "causal_candidate_size": len(causal_candidates),
                "live_t1_count": len(live_t1),
                "live_t1_nodes": live_t1,
                "manipulated_vars": list(desc.get("manipulatedVars", [])),
                "scenario_alarms": list(desc.get("alarms", [])),
                "ok": True,
                **aa,
            }
        )

        for node in sorted(members):
            events = int(per_node_events.get(node, 0))
            n_interval = int(per_node_in_interval.get(node, 0))
            reasons: list[str] = []
            if node in alarms:
                reasons.append("E2_is_alarm")
            if node in c1:
                reasons.append("E3_structurally_isolated")
            if events == 0:
                reasons.append("E4_not_observed_in_run")

            is_live = node in causal_candidates and node not in alarms
            if not is_live and events > 0:
                reasons.append("NOT_LIVE_PAIR")
            if events > 0 and n_interval == 0:
                reasons.append("E5_no_in_interval_event")

            tier = "T1" if node in t1 else ("C1" if node in c1 else ("T2" if node in t2 else "OTHER"))
            pair_records.append(
                {
                    "run_id": run["run_id"],
                    "node": node,
                    "tier": tier,
                    "observed": events > 0,
                    "events_in_run": events,
                    "n_in_interval": n_interval,
                    "is_live": bool(is_live),
                    "clean_ap3": None,  # merged by finalise()
                    "exclusion_reasons": reasons,
                }
            )

    # E-7 / E-1 register entries are node-level.
    for node in sorted(members):
        if observed_anywhere.get(node, 0) == 0:
            register["E7_not_consulted"] += 1
            register_nodes["E7_not_consulted"][node] = 1

    # The 4 graph-external labels are ineligible by E-1 (design §12): 0 fault runs each.
    e1 = {label: 0 for label in graph_mod.EXPECTED_NON_GRAPH_LABELS}
    register["E1_not_graph_member"] = len(e1)

    for pair in pair_records:
        for reason in pair["exclusion_reasons"]:
            if reason in register:
                register[reason] += 1
                register_nodes[reason][pair["node"]] = register_nodes[reason].get(pair["node"], 0) + 1

    t1_pairs = [p for p in pair_records if p["tier"] == "T1"]
    t2_pairs = [p for p in pair_records if p["tier"] == "T2"]

    frame = {
        "frame_version": "stage6-pilot-frame-1",
        "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "PRE_CLEAN — clean AP@3 not yet merged",
        "inputs": {
            "data_raw": "data/raw (read-only, immutable)",
            "expert_graph": graph_fp,
            "runs_discovered": len(runs),
        },
        "tiers": {
            "T1_count": len(t1),
            "T2_count": len(t2),
            "C1_isolated_count": len(c1),
            "alarm_count": len(alarms),
            "T1_nodes": sorted(t1),
            "T2_nodes": sorted(t2),
            "C1_nodes": sorted(c1),
        },
        "runs": run_records,
        "counts": {
            "run_count": len([r for r in run_records if r.get("ok")]),
            "t1_pairs": len(t1_pairs),
            "t2_pairs": len(t2_pairs),
            "observed_graph_nodes_anywhere": sum(1 for v in observed_anywhere.values() if v > 0),
        },
        "exclusion_register": register,
        "exclusion_register_by_node": {k: v for k, v in register_nodes.items() if v},
        "t2_node_eligible_pairs": {
            node: sum(
                1
                for p in t2_pairs
                if p["node"] == node and p["observed"] and p["n_in_interval"] >= 1
            )
            for node in sorted(t2)
        },
        "s18_runs_failing": [r["run_id"] for r in run_records if r.get("ok") and r["n_active_alarms"] == 0],
    }
    if verbose:
        print(f"  frame built: {frame['counts']} | S-18 failures: {len(frame['s18_runs_failing'])}")
    return {"frame": frame, "t1_pairs": t1_pairs, "pair_records": pair_records}


# --------------------------------------------------------------------------------------- finalise


def finalise(built: dict, clean_runs: dict) -> dict:
    """Merge the clean per-run `AP@3` and compute the authoritative primary population."""
    frame = built["frame"]
    ap3_by_run = {r["run_id"]: r for r in clean_runs["runs"]}

    pair_records = built["pair_records"]
    for pair in pair_records:
        clean = ap3_by_run.get(pair["run_id"])
        if clean is None:
            continue
        pair["clean_ap3"] = clean["ap3"]
        pair["floor_ceiling_status"] = population.floor_ceiling_status(clean["ap3"])

    for run in frame["runs"]:
        clean = ap3_by_run.get(run["run_id"])
        if clean is None:
            continue
        run["clean_ap3"] = clean["ap3"]
        run["clean_prec3"] = clean["prec3"]
        run["floor_ceiling_status"] = population.floor_ceiling_status(clean["ap3"])

    t1_pairs = [p for p in pair_records if p["tier"] == "T1"]
    for p in t1_pairs:
        p.update(population.pair_qualifiers(p))

    funnel = population.funnel_counts(pair_records)
    frame["funnel"] = funnel
    frame["status"] = "FROZEN — clean AP@3 merged"

    if funnel["primary_analysis"] and funnel["primary_analysis"] != funnel["live_and_e9_and_informative"]:
        raise AssertionError(
            "the primary population disagrees with the funnel's last row: "
            f"{funnel['primary_analysis']} != {funnel['live_and_e9_and_informative']}"
        )

    per_node = {}
    for p in population.primary_population(pair_records):
        per_node[p["node"]] = per_node.get(p["node"], 0) + 1
    frame["primary_pairs_per_node"] = dict(sorted(per_node.items()))
    frame["clean_ap3_distribution"] = {
        "mean": round(sum(r.get("clean_ap3", 0.0) for r in frame["runs"]) / max(len(frame["runs"]), 1), 6),
        "ceiling": sum(1 for r in frame["runs"] if r.get("floor_ceiling_status") == "ceiling"),
        "floor": sum(1 for r in frame["runs"] if r.get("floor_ceiling_status") == "floor"),
        "interior": sum(1 for r in frame["runs"] if r.get("floor_ceiling_status") == "interior"),
    }
    frame["primary_pairs"] = population.primary_population(pair_records)

    # S-18 must hold for every in-frame run.
    if frame["s18_runs_failing"]:
        raise AssertionError(f"S-18 violated by {frame['s18_runs_failing']}")

    return {"frame": frame, "t1_pairs": t1_pairs, "primary_pairs": frame["primary_pairs"]}


# ---------------------------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    """`build` (freeze the eligibility frame) and `finalise` (merge clean AP@3 → frozen frame)."""
    import argparse

    parser = argparse.ArgumentParser(description="Stage 6 frozen eligible frame (design §12–§13)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="build the pre-clean eligibility frame")
    p_build.add_argument("--out", default=str(paths.results_dir(create=False)))
    p_build.add_argument("--limit", type=int, default=None)

    p_fin = sub.add_parser("finalise", help="merge clean AP@3 and freeze the primary population")
    p_fin.add_argument("--clean", default=str(paths.results_dir(create=False) / "clean_runs.json"))
    p_fin.add_argument("--out", default=str(paths.results_dir(create=False)))
    p_fin.add_argument("--limit", type=int, default=None)

    args = parser.parse_args(argv)

    if args.command == "build":
        built = build_frame(limit=args.limit)
        info = write_frame(built["frame"], built["t1_pairs"], Path(args.out))
        print(f"pre-clean frame -> {info}")
        return 0

    clean = json.loads(Path(args.clean).read_text(encoding="utf-8"))
    built = build_frame(limit=args.limit, verbose=False)
    fin = finalise(built, clean)
    info = write_frame(fin["frame"], fin["t1_pairs"], Path(args.out), primary_pairs=fin["primary_pairs"])
    print(f"funnel: {fin['frame']['funnel']}")
    print(f"primary pairs per node: {fin['frame']['primary_pairs_per_node']}")
    print(f"frozen frame -> {info}")
    return 0


# ------------------------------------------------------------------------------------------- output


def write_frame(
    frame: dict, t1_pairs: list[dict], out_dir: Path, primary_pairs: list[dict] | None = None
) -> dict:
    """Write the tracked evidence: the frame spec, the T1 pair table and the exclusion summary."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # The per-pair detail lives in the CSV tables; the JSON keeps the spec, the counts and the
    # per-node summary so the tracked evidence stays lean.
    serialisable = {k: v for k, v in frame.items() if k != "primary_pairs"}
    serialisable["primary_pairs_table"] = "frame_primary_pairs.csv"
    (out_dir / ("frozen_frame.json" if frame["status"].startswith("FROZEN") else "frame_pre_clean.json")).write_text(
        json.dumps(serialisable, indent=1, sort_keys=False), encoding="utf-8"
    )

    columns = [
        "run_id",
        "node",
        "tier",
        "observed",
        "events_in_run",
        "n_in_interval",
        "is_live",
        "clean_ap3",
        "floor_ceiling_status",
        "class",
        "class_reason",
        "exclusion_reasons",
    ]
    with (out_dir / "frame_t1_pairs.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for p in t1_pairs:
            row = dict(p)
            row["exclusion_reasons"] = "|".join(p.get("exclusion_reasons", []))
            writer.writerow(row)

    reg = frame["exclusion_register"]
    with (out_dir / "frame_exclusion_summary.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["reason_code", "count", "applies_to"])
        for code, count in reg.items():
            target = population.EXCLUSION_REASONS.get(code, "")
            writer.writerow([code, count, target.split("(")[-1].rstrip(")") if "(" in target else target])

    if primary_pairs is not None:
        with (out_dir / "frame_primary_pairs.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for p in primary_pairs:
                row = dict(p)
                row["exclusion_reasons"] = "|".join(p.get("exclusion_reasons", []))
                writer.writerow(row)

    return {
        "dir": str(out_dir),
        "files": sorted(p.name for p in out_dir.glob("frame_*")),
    }


if __name__ == "__main__":
    raise SystemExit(main())
