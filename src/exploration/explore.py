"""
Stage 4 — causRCA data exploration (READ-ONLY).

Scope discipline (AGENTS.md 10 / PROJECT_CONTEXT.md 21 Stage 4):
  This module ONLY inspects and describes the extracted raw dataset. It deliberately does NOT
  implement: RCA, causal discovery, sensor corruption, imputation, baseline models, train/test
  splits, or statistical hypothesis tests. Descriptive statistics only.

Every read is from data/raw (never written to). All outputs go to results/stage4/.

Usage:
    python -m src.exploration.explore [--raw data/raw] [--out results/stage4]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW = REPO_ROOT / "data" / "raw"
DEFAULT_OUT = REPO_ROOT / "results" / "stage4"

TS_COLUMNS = ["time_s", "node", "value", "type"]
GRAPH_SUBSYSTEMS = {"Coolant": 15, "Hydraulics": 17, "MeasuringProbe": 11}


# --------------------------------------------------------------------------------------
# loading helpers
# --------------------------------------------------------------------------------------
def read_ts(path: Path) -> pd.DataFrame:
    """Read one long-format time-series CSV (time_s,node,value,type)."""
    df = pd.read_csv(path, dtype={"node": "string", "value": "string", "type": "string"})
    df["time_s"] = pd.to_numeric(df["time_s"], errors="coerce")
    return df


def read_csv_robust(path: Path) -> pd.DataFrame:
    """Read an edge/node CSV (multi-line quoted comments -> real CSV parser required)."""
    return pd.read_csv(path)


def discover(raw: Path) -> dict:
    """Phase A — directory / file structure."""
    real_op = sorted((raw / "real_op").glob("*.csv"))
    fault_files = sorted((raw / "dig_twin").rglob("faultDataset_*.csv"))
    desc_files = sorted((raw / "dig_twin").rglob("*_description.json"))
    cause_files = sorted((raw / "dig_twin").rglob("causes.json"))
    graph_files = sorted((raw / "expert_graph").glob("*")) + sorted(
        (raw / "dig_twin").rglob("*_expert_graph.gml")
    )
    return {
        "real_op_files": real_op,
        "fault_files": fault_files,
        "description_files": desc_files,
        "cause_files": cause_files,
        "graph_files": graph_files,
    }


def scenario_index(raw: Path) -> list[dict]:
    """Fault scenarios: group/exp folder -> runs, description, causes."""
    out = []
    for desc_path in sorted((raw / "dig_twin").rglob("*_description.json")):
        desc = json.loads(desc_path.read_text(encoding="utf-8"))
        exp_dir = desc_path.parent
        runs = sorted(p for p in exp_dir.glob("run_*") if p.is_dir())
        run_records = []
        for r in runs:
            causes_path = r / "causes.json"
            causes = json.loads(causes_path.read_text(encoding="utf-8")) if causes_path.exists() else None
            csvs = sorted(r.glob("faultDataset_*.csv"))
            run_records.append(
                {
                    "run": r.name,
                    "csv": csvs[0].name if csvs else None,
                    "causes": causes,
                }
            )
        out.append(
            {
                "exp_id": desc.get("exp_id"),
                "group": desc.get("group"),
                "dir": exp_dir.relative_to(raw).as_posix(),
                "n_runs": len(runs),
                "manipulatedVars": desc.get("manipulatedVars", []),
                "alarms": desc.get("alarms", []),
                "diagnoses": [
                    {"id": d.get("id"), "name": d.get("name"), "variablesStates": d.get("variablesStates", {})}
                    for d in desc.get("diagnoses", [])
                ],
                "scenario": desc.get("scenario", {}),
                "runs": run_records,
            }
        )
    return out


# --------------------------------------------------------------------------------------
# graph
# --------------------------------------------------------------------------------------
def load_graph(raw: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    nodes = read_csv_robust(raw / "expert_graph" / "all_nodes.csv")
    edges = read_csv_robust(raw / "expert_graph" / "all_edges.csv")
    return nodes, edges


def graph_properties(nodes: pd.DataFrame, edges: pd.DataFrame, raw: Path) -> dict:
    """Structural facts about the expert graph. No causal-position metric is *defined* here."""
    G = nx.DiGraph()
    for _, r in nodes.iterrows():
        G.add_node(str(r["label"]))
    for _, r in edges.iterrows():
        G.add_edge(str(r["source_label"]), str(r["target_label"]))

    is_dag = nx.is_directed_acyclic_graph(G)
    degrees = {n: {"in": int(G.in_degree(n)), "out": int(G.out_degree(n))} for n in G.nodes}

    sinks = sorted(n for n in G.nodes if G.out_degree(n) == 0)
    sources = sorted(n for n in G.nodes if G.in_degree(n) == 0)
    isolated = sorted(nx.isolates(G))

    longest_path_len = None
    if is_dag:
        longest_path_len = len(nx.dag_longest_path(G)) - 1  # edges on the longest path

    wcc = sorted((sorted(c) for c in nx.weakly_connected_components(G)), key=len, reverse=True)
    scc = sorted((sorted(c) for c in nx.strongly_connected_components(G)), key=len, reverse=True)

    # tag each node with its machine subsystem path root
    path_root = {
        str(r["label"]): (str(r["path"]).split("/")[1] if "/" in str(r["path"]) else "?")
        for _, r in nodes.iterrows()
    }
    subsystem_of = Counter(path_root.values())

    # subgraph node/edge counts from the per-group CSVs (CSV-parsed, not line counts)
    subgraphs = {}
    for grp in ("coolant", "hydraulics", "probe"):
        n_path = raw / "dig_twin" / f"exp_{grp}" / f"{grp}_nodes.csv"
        e_path = raw / "dig_twin" / f"exp_{grp}" / f"{grp}_edges.csv"
        if n_path.exists() and e_path.exists():
            subgraphs[grp] = {
                "nodes": len(read_csv_robust(n_path)),
                "edges": len(read_csv_robust(e_path)),
                "node_types": dict(Counter(read_csv_robust(n_path)["type"])),
            }

    in_deg_hist = Counter(d["in"] for d in degrees.values())
    out_deg_hist = Counter(d["out"] for d in degrees.values())

    return {
        "n_nodes": G.number_of_nodes(),
        "n_edges": G.number_of_edges(),
        "is_dag": bool(is_dag),
        "n_weakly_connected_components": len(wcc),
        "component_sizes": [len(c) for c in wcc][:10],
        "n_strongly_connected_components": len(scc),
        "largest_scc_size": len(scc[0]) if scc else 0,
        "longest_path_length_edges": longest_path_len,
        "n_sources": len(sources),
        "n_sinks": len(sinks),
        "n_isolated": len(isolated),
        "isolated_nodes": isolated[:50],
        "in_degree_histogram": dict(sorted(in_deg_hist.items())),
        "out_degree_histogram": dict(sorted(out_deg_hist.items())),
        "max_in_degree": max(in_deg_hist) if in_deg_hist else 0,
        "max_out_degree": max(out_deg_hist) if out_deg_hist else 0,
        "top_by_total_degree": sorted(
            ({"node": n, "in": d["in"], "out": d["out"], "total": d["in"] + d["out"]} for n, d in degrees.items()),
            key=lambda d: -d["total"],
        )[:15],
        "subsystem_node_counts": dict(subsystem_of),
        "subgraphs_from_csv": subgraphs,
        "node_class_counts": dict(Counter(str(t) for t in nodes["type"])),
        "node_io_counts": dict(Counter(str(i) for i in nodes["io"].fillna("(none)"))),
        "node_datatype_counts": dict(Counter(str(t) for t in nodes["datatype"])),
        "edge_has_comment": int(edges["comment"].notna().sum()),
    }


# --------------------------------------------------------------------------------------
# main exploration
# --------------------------------------------------------------------------------------
def explore(raw: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    inv = discover(raw)
    nodes_df, edges_df = load_graph(raw)
    graph_labels = {str(x) for x in nodes_df["label"]}
    node_path = {str(r["label"]): str(r["path"]) for _, r in nodes_df.iterrows()}
    node_class = {str(r["label"]): str(r["type"]) for _, r in nodes_df.iterrows()}

    scenarios = scenario_index(raw)

    # ---------------- per-recording scan ----------------
    recording_rows = []
    value_type_totals = Counter()
    node_file_count = Counter()          # node -> number of recordings it appears in
    node_event_count = Counter()         # node -> total events across all recordings
    node_types_seen = defaultdict(set)   # node -> value types seen
    node_values = defaultdict(list)      # node -> numeric values (Continuous/Counter only)
    binary_counts = defaultdict(Counter) # node -> True/False counts
    cat_values = defaultdict(Counter)    # node -> categorical value counts
    node_dt = defaultdict(list)          # node -> inter-event deltas within a recording
    global_dt = []
    node_ts_monotonic = Counter()
    node_ts_nonmonotonic = Counter()
    node_dup_timestamps = Counter()
    coverage_rows = []                   # per recording: which graph nodes observed
    ts_spacing_modes = Counter()

    def scan(path: Path, kind: str, scenario_id: str | None, run: str | None):
        df = read_ts(path)
        n_rows = len(df)
        t = df["time_s"].to_numpy(dtype=float)
        present = set(df["node"].astype(str).unique())
        value_type_totals.update(df["type"].astype(str))

        for n, v, ty in zip(df["node"].astype(str), df["value"].astype(str), df["type"].astype(str)):
            node_file_count[n] += 1
            node_event_count[n] += 1
            node_types_seen[n].add(ty)
            if ty in ("Continuous", "Counter"):
                try:
                    node_values[n].append(float(v))
                except (TypeError, ValueError):
                    pass
            elif ty in ("Binary", "Alarm"):
                binary_counts[n][v] += 1
            elif ty == "Categorical":
                cat_values[n][v] += 1

        # temporal structure
        if n_rows > 1:
            diffs = np.diff(t)
            global_dt.extend(diffs.tolist())
            for nd, sub in df.groupby("node", sort=False):
                s = np.sort(sub["time_s"].to_numpy(dtype=float))
                if len(s) > 1:
                    node_dt[str(nd)].extend(np.diff(s).tolist())
                if np.all(np.diff(s) >= 0):
                    node_ts_monotonic[str(nd)] += 1
                else:
                    node_ts_nonmonotonic[str(nd)] += 1
                if len(set(sub["time_s"])) != len(sub):
                    node_dup_timestamps[str(nd)] += 1
            spacing = np.round(diffs[diffs > 0], 3)
            ts_spacing_modes.update(pd.Series(spacing).round(1).value_counts().head(3).index.tolist())

        cov = len(present & graph_labels) / len(graph_labels)
        recording_rows.append(
            {
                "recording": path.relative_to(raw).as_posix(),
                "kind": kind,
                "scenario": scenario_id or "",
                "run": run or "",
                "rows": n_rows,
                "t_min_s": float(t.min()) if n_rows else None,
                "t_max_s": float(t.max()) if n_rows else None,
                "duration_s": float(t.max() - t.min()) if n_rows else None,
                "distinct_nodes": len(present),
                "graph_labels_present": len(present & graph_labels),
                "graph_coverage": round(cov, 4),
                "labels_not_in_graph": ";".join(sorted(present - graph_labels)),
            }
        )
        coverage_rows.append((path.relative_to(raw).as_posix(), present))

    for p in inv["real_op_files"]:
        scan(p, "real_op", None, None)
    for sc in scenarios:
        for r in sc["runs"]:
            if r["csv"]:
                scan(Path(raw) / sc["dir"] / r["run"] / r["csv"], "fault", sc["exp_id"], r["run"])

    rec_df = pd.DataFrame(recording_rows)

    # ---------------- node coverage vs graph ----------------
    all_labels_seen = set(node_file_count)
    cov_rows = []
    for label in sorted(graph_labels | all_labels_seen):
        files_real = 0
        files_fault = 0
        for (rel, present) in coverage_rows:
            if label in present:
                if rel.startswith("real_op/"):
                    files_real += 1
                else:
                    files_fault += 1
        cov_rows.append(
            {
                "node": label,
                "in_expert_graph": label in graph_labels,
                "graph_path": node_path.get(label, ""),
                "graph_class": node_class.get(label, ""),
                "recordings_observed": node_file_count.get(label, 0),
                "recordings_real_op": files_real,
                "recordings_fault": files_fault,
                "events_total": node_event_count.get(label, 0),
                "value_types": ";".join(sorted(node_types_seen.get(label, []))),
            }
        )
    cov_df = pd.DataFrame(cov_rows).sort_values(["in_expert_graph", "recordings_observed"], ascending=[False, False])

    # ---------------- value statistics ----------------
    val_rows = []
    for label in sorted(node_file_count):
        types = sorted(node_types_seen[label])
        row = {
            "node": label,
            "value_types": ";".join(types),
            "events": node_event_count[label],
            "recordings": node_file_count[label],
        }
        if node_values[label]:
            a = np.asarray(node_values[label], dtype=float)
            row.update(
                {
                    "n_numeric": int(a.size),
                    "min": float(np.min(a)),
                    "p25": float(np.percentile(a, 25)),
                    "median": float(np.median(a)),
                    "p75": float(np.percentile(a, 75)),
                    "max": float(np.max(a)),
                    "mean": float(np.mean(a)),
                    "n_distinct": int(np.unique(a).size),
                    "n_negative": int((a < 0).sum()),
                }
            )
        if binary_counts[label]:
            c = binary_counts[label]
            tot = sum(c.values())
            row.update(
                {
                    "binary_true": c.get("True", 0),
                    "binary_false": c.get("False", 0),
                    "binary_other": tot - c.get("True", 0) - c.get("False", 0),
                    "binary_true_share": round(c.get("True", 0) / tot, 4) if tot else None,
                }
            )
        if cat_values[label]:
            c = cat_values[label]
            row.update(
                {
                    "n_categorical_distinct": len(c),
                    "categorical_top": ";".join(f"{k}({v})" for k, v in c.most_common(3)),
                }
            )
        val_rows.append(row)
    val_df = pd.DataFrame(val_rows)

    # ---------------- temporal summary ----------------
    dt = np.asarray(global_dt, dtype=float)
    dt_pos = dt[dt > 0]
    temporal = {
        "n_inter_event_gaps": int(dt.size),
        "gap_min_s": float(dt_pos.min()) if dt_pos.size else None,
        "gap_p25_s": float(np.percentile(dt_pos, 25)) if dt_pos.size else None,
        "gap_median_s": float(np.median(dt_pos)) if dt_pos.size else None,
        "gap_p75_s": float(np.percentile(dt_pos, 75)) if dt_pos.size else None,
        "gap_p95_s": float(np.percentile(dt_pos, 95)) if dt_pos.size else None,
        "gap_max_s": float(dt_pos.max()) if dt_pos.size else None,
        "n_zero_gaps": int((dt == 0).sum()),
        "n_negative_gaps": int((dt < 0).sum()),
        "fraction_gaps_below_1ms": float((dt_pos < 0.001).mean()) if dt_pos.size else None,
        "modal_gap_rounded_0.1s": ts_spacing_modes.most_common(5),
        "nodes_with_duplicate_timestamps": {k: v for k, v in node_dup_timestamps.items() if v},
        "nodes_compared": len(node_ts_monotonic),
        "nodes_always_monotonic": int(sum(1 for k in node_ts_monotonic if node_ts_nonmonotonic.get(k, 0) == 0)),
        "nodes_ever_nonmonotonic": sorted(node_ts_nonmonotonic),
    }

    # ---------------- normal vs fault ----------------
    def agg(sub: pd.DataFrame) -> dict:
        if sub.empty:
            return {}
        return {
            "n_recordings": int(len(sub)),
            "rows_total": int(sub["rows"].sum()),
            "rows_min": int(sub["rows"].min()),
            "rows_median": float(sub["rows"].median()),
            "rows_max": int(sub["rows"].max()),
            "duration_min_s": float(sub["duration_s"].min()),
            "duration_median_s": float(sub["duration_s"].median()),
            "duration_max_s": float(sub["duration_s"].max()),
            "distinct_nodes_median": float(sub["distinct_nodes"].median()),
            "graph_coverage_mean": round(float(sub["graph_coverage"].mean()), 4),
            "graph_coverage_min": round(float(sub["graph_coverage"].min()), 4),
            "graph_coverage_max": round(float(sub["graph_coverage"].max()), 4),
        }

    normal_vs_fault = {
        "real_op": agg(rec_df[rec_df["kind"] == "real_op"]),
        "fault": agg(rec_df[rec_df["kind"] == "fault"]),
    }

    # ---------------- scenario metadata ----------------
    diag_names = defaultdict(set)
    diag_scenarios = Counter()
    manip_counts = Counter()
    alarm_counts = Counter()
    for sc in scenarios:
        for m in sc["manipulatedVars"]:
            manip_counts[m] += 1
        for a in sc["alarms"]:
            alarm_counts[a] += 1
        for d in sc["diagnoses"]:
            diag_names[d["id"]].add(d["name"])
            diag_scenarios[d["id"]] += 1

    scenario_summary = {
        "n_scenarios": len(scenarios),
        "n_runs_total": sum(sc["n_runs"] for sc in scenarios),
        "by_group": dict(Counter(sc["group"] for sc in scenarios)),
        "runs_by_scenario": {f"{sc['group']}/{sc['exp_id']}": sc["n_runs"] for sc in scenarios},
        "distinct_manipulated_vars": sorted(manip_counts),
        "n_distinct_manipulated_vars": len(manip_counts),
        "manipulated_var_scenario_counts": dict(manip_counts.most_common()),
        "distinct_alarms": sorted(alarm_counts),
        "n_distinct_alarms": len(alarm_counts),
        "alarm_scenario_counts": dict(alarm_counts.most_common()),
        "diagnoses": {
            k: {"n_scenarios": diag_scenarios[k], "name_variants": sorted(diag_names[k])}
            for k in sorted(diag_names, key=lambda s: int(s.split("_")[1]))
        },
        "n_diagnosis_ids": len(diag_names),
        "cause_timing_fields": sorted({k for sc in scenarios for r in sc["runs"] for k in (r["causes"] or {})}),
    }

    # per-run timing deltas (descriptive only)
    timing = defaultdict(list)
    for sc in scenarios:
        for r in sc["runs"]:
            c = r["causes"] or {}
            if {"cause_start_at", "alarms_detected_at", "diagnosis_at", "cause_end_at", "alarms_resolved_at"} <= set(c):
                timing["cause_to_alarm"].append(c["alarms_detected_at"] - c["cause_start_at"])
                timing["alarm_to_diagnosis"].append(c["diagnosis_at"] - c["alarms_detected_at"])
                timing["cause_duration"].append(c["cause_end_at"] - c["cause_start_at"])
                timing["cause_to_resolved"].append(c["alarms_resolved_at"] - c["cause_start_at"])
    scenario_summary["timing_descriptives_s"] = {
        k: {
            "n": len(v),
            "min": round(float(np.min(v)), 3),
            "median": round(float(np.median(v)), 3),
            "max": round(float(np.max(v)), 3),
        }
        for k, v in timing.items()
    }

    # ---------------- real_op id probe ----------------
    ids = sorted(int(p.stem.replace("dataset_real_op_", "")) for p in inv["real_op_files"])
    id_meta = {
        "n_ids": len(ids),
        "id_min": ids[0] if ids else None,
        "id_max": ids[-1] if ids else None,
        "n_distinct": len(set(ids)),
        "gaps_sample": [
            {"after": ids[i], "next": ids[i + 1], "gap": ids[i + 1] - ids[i]}
            for i in range(len(ids) - 1)
            if ids[i + 1] - ids[i] > 1
        ][:15],
        "n_gaps": sum(1 for i in range(len(ids) - 1) if ids[i + 1] - ids[i] > 1),
        "id_sign_convention": "all positive" if all(i > 0 for i in ids) else "mixed",
    }
    # does id correlate with anything observable? (descriptive, no hypothesis test)
    ro = rec_df[rec_df["kind"] == "real_op"].copy()
    ro["id"] = ro["recording"].str.extract(r"dataset_real_op_(\d+)\.csv").astype(int)
    id_meta["rows_corr_with_id"] = round(float(ro["rows"].corr(ro["id"])), 4) if len(ro) > 2 else None
    id_meta["duration_corr_with_id"] = (
        round(float(ro["duration_s"].corr(ro["id"])), 4) if len(ro) > 2 else None
    )

    # ---------------- extra real_op labels probe ----------------
    extra = sorted(all_labels_seen - graph_labels)
    extra_probe = {}
    for label in extra:
        files = [rel for rel, present in coverage_rows if label in present]
        sub_files = [f for f in files if f.startswith("real_op/")]
        vals = Counter()
        for rel in sub_files:
            d = read_ts(raw / rel)
            vals.update(d.loc[d["node"].astype(str) == label, "value"].astype(str))
        # do the companion graph labels co-occur?
        companions = {}
        for comp in ("WC_inPos",):
            n = 0
            for rel in sub_files:
                d = read_ts(raw / rel)
                if comp in set(d["node"].astype(str)):
                    n += 1
            companions[comp] = n
        extra_probe[label] = {
            "n_recordings": len(files),
            "n_real_op_recordings": len(sub_files),
            "n_fault_recordings": len(files) - len(sub_files),
            "value_counts": dict(vals),
            "first_recordings": files[:4],
            "co_occurring_with": companions,
        }

    # ---------------- per-variable observation coverage ----------------
    per_var_coverage = {
        "graph_labels_total": len(graph_labels),
        "graph_labels_observed": len(graph_labels & all_labels_seen),
        "graph_labels_never_observed": sorted(graph_labels - all_labels_seen),
        "observed_labels_not_in_graph": extra,
        "nodes_in_all_real_op": sorted(
            l for l in all_labels_seen if sum(1 for rel, p in coverage_rows if rel.startswith("real_op/") and l in p) == len(inv["real_op_files"])
        ),
        "coverage_note": (
            "Recordings store value CHANGES only; a node absent from a recording means it did not "
            "change, not that it is unobserved by the control system."
        ),
    }

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generated_by": "src/exploration/explore.py",
        "raw_root": raw.relative_to(REPO_ROOT).as_posix(),
        "structure": {
            "n_real_op": len(inv["real_op_files"]),
            "n_fault": len(inv["fault_files"]),
            "n_descriptions": len(inv["description_files"]),
            "n_causes": len(inv["cause_files"]),
            "n_graph_files": len(inv["graph_files"]),
        },
        "value_type_totals": dict(value_type_totals),
        "graph": graph_properties(nodes_df, edges_df, raw),
        "temporal": temporal,
        "normal_vs_fault": normal_vs_fault,
        "scenarios": scenario_summary,
        "real_op_id_probe": id_meta,
        "extra_label_probe": extra_probe,
        "node_coverage": per_var_coverage,
        "missingness_note": (
            "This dataset has no explicit null/missing cells: it is an event log of value changes. "
            "'Missingness' is therefore observable only as ABSENCE OF EVENTS, which is confounded "
            "with 'value did not change'. Per-node event counts and per-recording coverage are "
            "reported instead; no imputation is performed."
        ),
    }

    # ---------------- write outputs ----------------
    rec_df.to_csv(out_dir / "recording_index.csv", index=False)
    cov_df.to_csv(out_dir / "node_coverage.csv", index=False)
    val_df.to_csv(out_dir / "value_stats.csv", index=False)
    (out_dir / "exploration_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "graph_properties.json").write_text(json.dumps(summary["graph"], indent=2) + "\n", encoding="utf-8")
    (out_dir / "scenarios.json").write_text(json.dumps(scenarios, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    s = explore(args.raw, args.out)
    print(json.dumps({k: s[k] for k in ("structure", "value_type_totals")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
