"""The Stage 6 pilot-harness assertion suite.

Every gate is an executable check over a produced artefact or over the immutable inputs — never a
restatement of the design. A gate reports `PASS`, `FAIL` or `NOT_RUN`; `NOT_RUN` is never reported as a
pass (the protocol's own rule: do not claim success for a test that was not executed).

Usage::

    .venv/Scripts/python.exe -m src.stage6.selfcheck              # verify existing artefacts
    .venv/Scripts/python.exe -m src.stage6.selfcheck --pipeline    # build the artefacts first
    .venv/Scripts/python.exe -m src.stage6.selfcheck --pipeline --with-anchor
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import exposure, frame as frame_mod, graph as graph_mod, interventions as iv, paths, population

PASS, FAIL, NOT_RUN = "PASS", "FAIL", "NOT_RUN"


# ------------------------------------------------------------------------------------------- helpers


class Gates:
    """Collects gate results; nothing is silently dropped."""

    def __init__(self) -> None:
        self.items: list[dict] = []

    def add(self, gate: str, title: str, status: str, evidence=None, note: str = "") -> None:
        self.items.append(
            {"gate": gate, "title": title, "status": status, "note": note, "evidence": evidence}
        )

    def check(self, gate: str, title: str, condition: bool, evidence=None, note: str = "") -> bool:
        self.add(gate, title, PASS if condition else FAIL, evidence, note)
        return bool(condition)

    @property
    def failed(self) -> list[dict]:
        return [i for i in self.items if i["status"] == FAIL]

    @property
    def not_run(self) -> list[dict]:
        return [i for i in self.items if i["status"] == NOT_RUN]


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _manifest_verify() -> tuple[bool, str]:
    """K-5: the raw dataset still matches its recorded SHA-256 manifest."""
    proc = subprocess.run(
        [str(paths.PROJECT_PYTHON), "src/exploration/dataset_manifest.py", "verify"],
        cwd=str(paths.REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    out = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode == 0 and "VERIFY OK" in out, out.strip().splitlines()[-1] if out.strip() else ""


# ------------------------------------------------------------------------------------------------ gates


def gate_g0_csv_format(g: Gates) -> None:
    """The line-level subsetting assumption: one record per line, 3 commas, no quotes, LF endings."""
    bad_commas = bad_quotes = crlf = 0
    files = sorted(paths.DIG_TWIN.rglob("faultDataset*.csv"))
    for f in files:
        text = f.read_bytes().decode("utf-8")
        crlf += int("\r\n" in text)
        for line in text.split("\n"):
            if not line:
                continue
            bad_commas += int(line.count(",") != 3)
            bad_quotes += int('"' in line)
    g.check(
        "G0",
        "fault CSVs are one-record-per-line with exactly 3 commas, no quotes, LF endings",
        len(files) == 100 and bad_commas == 0 and bad_quotes == 0 and crlf == 0,
        {"files": len(files), "lines_with_wrong_comma_count": bad_commas, "lines_with_quotes": bad_quotes, "files_with_crlf": crlf},
    )


def gate_g1_graph(g: Gates) -> None:
    """The graph must be built exactly as design §14.1 mandates."""
    fp = graph_mod.graph_fingerprint()
    g.check(
        "G1a",
        "expert graph: 92 nodes, 102 unique edges from 104 records, DAG",
        fp["nodes"] == graph_mod.EXPECTED_NODE_COUNT
        and fp["unique_edges"] == graph_mod.EXPECTED_UNIQUE_EDGES
        and fp["edge_records_read"] == graph_mod.EXPECTED_EDGE_RECORDS
        and fp["is_dag"] is True,
        fp,
    )
    t1 = graph_mod.t1_nodes()
    g.check(
        "G1b",
        "T1 derived from the graph equals the 18-node pool enumerated in design §12.2",
        set(t1) == set(graph_mod.EXPECTED_T1),
        {"n_t1": len(t1), "only_in_derivation": sorted(set(t1) - set(graph_mod.EXPECTED_T1))},
    )
    g.check(
        "G1c",
        "T2 = 53 (non-alarm, non-T1, non-isolated) and the 3 isolated nodes are the C-1 control group",
        len(graph_mod.t2_nodes()) == 53 and graph_mod.isolated_nodes() == list(graph_mod.EXPECTED_ISOLATED),
        {"n_t2": len(graph_mod.t2_nodes()), "isolated": graph_mod.isolated_nodes()},
    )


def gate_g2_frame_structure(g: Gates, pre: dict) -> None:
    """The frame must reproduce the structural counts measured in the audit/design."""
    runs = [r for r in pre["runs"] if r.get("ok")]
    live_hist: dict[str, int] = {}
    for r in runs:
        live_hist[str(r["live_t1_count"])] = live_hist.get(str(r["live_t1_count"]), 0) + 1
    expected_hist = {"1": 18, "2": 41, "3": 17, "4": 21, "5": 3}
    g.check(
        "G2a",
        "100 fault runs discovered with complete metadata",
        len(runs) == 100 and pre["counts"]["run_count"] == 100,
        pre["counts"],
    )
    g.check(
        "G2b",
        "live-T1-nodes-per-run distribution matches design §12.3 {1:18, 2:41, 3:17, 4:21, 5:3}",
        live_hist == expected_hist,
        live_hist,
    )
    sizes = [r["causal_candidate_size"] for r in runs]
    g.check(
        "G2c",
        "causal candidate set size 2–8, with 18 runs below k=3 (design §12.3)",
        min(sizes) == 2 and max(sizes) == 8 and sum(1 for s in sizes if s < 3) == 18,
        {"min": min(sizes), "max": max(sizes), "below_3": sum(1 for s in sizes if s < 3)},
    )
    g.check(
        "G2d",
        "T1 pair table has exactly 1800 rows (18 nodes x 100 runs)",
        pre["counts"]["t1_pairs"] == 1800,
        pre["counts"],
    )
    g.check(
        "G2e",
        "T2 has 37 nodes eligible for at least one pair (design §12.3)",
        sum(1 for c in pre["t2_node_eligible_pairs"].values() if c > 0) == 37,
        {"eligible_t2_nodes": sum(1 for c in pre["t2_node_eligible_pairs"].values() if c > 0)},
    )
    g.check(
        "G2f",
        "90 graph nodes observed in at least one fault run (2 never observed: E7_not_consulted)",
        pre["counts"]["observed_graph_nodes_anywhere"] == 90
        and pre["exclusion_register"]["E7_not_consulted"] == 2,
        {"observed": pre["counts"]["observed_graph_nodes_anywhere"]},
    )


def gate_g3_primary_population(g: Gates, frozen: dict, pair_records: list[dict]) -> None:
    """The authoritative predicate must reproduce the measured funnel, exactly."""
    funnel = frozen["funnel"]
    g.check(
        "G3a",
        "funnel reproduces design §7.4: 1800 nominal -> 250 live -> 229 live+E-9 -> 193 primary",
        funnel["nominal"] == 1800
        and funnel["live"] == 250
        and funnel["live_and_e9"] == 229
        and funnel["live_and_e9_and_informative"] == 193,
        funnel,
    )
    g.check(
        "G3b",
        "the primary population equals the funnel's last row (one definition, no drift)",
        funnel["primary_analysis"] == funnel["live_and_e9_and_informative"] == 193,
        funnel,
    )
    population.assert_primary_population(pair_records)
    g.check("G3c", "assert_primary_population passes on all 9200 pairs", True, {"n_pairs": len(pair_records)})

    per_node = frozen["primary_pairs_per_node"]
    g.check(
        "G3d",
        "per-node primary-pair counts lie in the design's 3–21 range",
        min(per_node.values()) == 3 and max(per_node.values()) == 21,
        {"min": min(per_node.values()), "max": max(per_node.values()), "n_nodes": len(per_node)},
    )
    g.check(
        "G3e",
        "informative-pair cross-check (design §11.5): Hyd_Pressure 9, Prog_Name_LineNo 8, Prog_Name 3",
        per_node.get("Hyd_Pressure") == 9
        and per_node.get("Prog_Name_LineNo") == 8
        and per_node.get("Prog_Name") == 3,
        {k: per_node.get(k) for k in ("Hyd_Pressure", "Prog_Name_LineNo", "Prog_Name")},
    )
    # Artifact-level checks on the serialised primary-pair table (not on an in-memory rebuild).
    table_path = paths.results_dir(create=False) / "frame_primary_pairs.csv"
    rows = list(csv.DictReader(table_path.open("r", encoding="utf-8", newline="")))
    violations = [
        r
        for r in rows
        if r["tier"] != "T1"
        or r["is_live"] not in {"True", "true"}
        or int(r["n_in_interval"]) < 1
        or float(r["clean_ap3"]) <= 0
    ]
    g.check(
        "G3f",
        "the serialised primary-pair table contains no T2 / non-live / E-9-ineligible / floored pair",
        len(rows) == 193 and not violations,
        {"n_rows": len(rows), "violations": violations[:3]},
    )
    g.check(
        "G3g",
        "every serialised primary pair belongs to one of the 18 T1 nodes",
        all(r["node"] in set(graph_mod.t1_nodes()) for r in rows),
        sorted({r["node"] for r in rows}),
    )

    # --------------------------------------------------------------------------------------- G3h
    # The authoritative predicate must be applicable to the *frozen artefact*, not only to the
    # in-memory records. The frozen frame is persisted as CSV precisely so that the primary
    # population can be re-asserted later, when the in-memory records are gone; a predicate that
    # raises (or, worse, silently mis-reads `"False"` as true) on a re-read CSV does not support
    # that. G3f above is an independent ad-hoc re-statement of the same qualifiers, which is how the
    # string-coercion defect stayed invisible: two implementations, only one of them exercised on
    # CSV. This gate forces them to agree.
    t1_path = paths.results_dir(create=False) / "frame_t1_pairs.csv"
    t1_rows = list(csv.DictReader(t1_path.open("r", encoding="utf-8", newline="")))
    csv_predicted = {(r["run_id"], r["node"]) for r in t1_rows if population.primary_analysis_predicate(r)}
    serialised = {(r["run_id"], r["node"]) for r in rows}
    adhoc = {
        (r["run_id"], r["node"])
        for r in t1_rows
        if r["tier"] == "T1" and r["is_live"] in {"True", "true"} and int(r["n_in_interval"]) >= 1 and float(r["clean_ap3"]) > 0
    }
    coercion_ok = (
        population._as_bool("False") is False
        and population._as_bool("True") is True
        and population.is_informative("0.0") is False
        and population.is_informative("1.0") is True
        and population.is_e9_eligible("0") is False
        and population.floor_ceiling_status("0.0") == "floor"
    )
    g.check(
        "G3h",
        "the authoritative predicate, applied to the frozen CSV, reproduces the primary table and agrees with G3f",
        csv_predicted == serialised == adhoc and coercion_ok,
        {
            "predicate_reads_csv": len(csv_predicted),
            "serialised": len(serialised),
            "adhoc_g3f": len(adhoc),
            "csv_coercion_behaviour": coercion_ok,
        },
    )


def gate_g4_clean_distribution(g: Gates, frozen: dict) -> None:
    """The clean-value anchor must reproduce the released floor/ceiling split."""
    dist = frozen["clean_ap3_distribution"]
    g.check(
        "G4a",
        "clean AP@3 distribution: 70 ceiling / 17 floor / 13 interior (design §17.4)",
        dist["ceiling"] == 70 and dist["floor"] == 17 and dist["interior"] == 13,
        dist,
    )
    g.check("G4b", "clean mean AP@3 = 0.7458 (4 dp) as in design §17.4", round(dist["mean"], 4) == 0.7458, dist["mean"])


def gate_g5_s18(g: Gates, frozen: dict, clean: dict) -> None:
    """S-18: every in-frame run has at least one active alarm at `diagnosis_at`."""
    g.check(
        "G5a",
        "S-18 holds for all 100 runs at frame level (0 runs fall back to all-nodes)",
        frozen["s18_runs_failing"] == [],
        {"failing_runs": frozen["s18_runs_failing"]},
    )
    bad = [r["run_id"] for r in clean["runs"] if not r["s18_ok"]]
    g.check("G5b", "S-18 asserted at run time on every clean evaluation", not bad, bad)


def gate_g6_s17(g: Gates, clean: dict, controls: dict) -> None:
    """S-17: the mode invariant, plus the deliberate negative control."""
    bad_mode = [r["run_id"] for r in clean["runs"] if not r["s17_ok"]]
    g.check(
        "G6a",
        "S-17 passed on every clean evaluation (mode 'full', relevant_nodes None, tail == CSV nodes)",
        not bad_mode and clean["mode"] == "full",
        {"mode": clean["mode"], "violations": bad_mode},
    )
    neg = [r for r in controls["records"] if r.get("guard_failed")]
    g.check(
        "G6b",
        "S-17 NEGATIVE CONTROL: the guard FIRES on a deliberate `sub`-mode invocation",
        len(neg) == 1 and neg[0]["status"] == "guard_failed_recorded",
        {"n_fired": len(neg), "error": neg[0].get("guard_error") if neg else None},
    )
    err = (neg[0].get("guard_error") if neg else "") or ""
    g.check(
        "G6c",
        "the negative control names all three broken conditions (mode, relevant_nodes, tail-tier reach)",
        "(1) mode is 'sub'" in err and "(2) relevant_nodes is not None" in err and "(3) tail-tier candidate set" in err,
        err,
    )


def gate_g7_s13(g: Gates, controls: dict) -> None:
    """S-13: the no-op integrity control — Δ ≡ 0, identical predictions, identical `last_state`."""
    s13 = [c for c in controls["controls"] if c["control"] == "S-13" and c.get("applicable")]
    recs = {r["job_id"]: r for r in controls["records"]}
    obs = [
        {
            "run_id": c["run_id"],
            "target": c["target"],
            "delta": recs[f"S13::{c['run_id']}::{c['target']}"].get("delta"),
            "predictions_identical": recs[f"S13::{c['run_id']}::{c['target']}"].get("predictions_identical"),
        }
        for c in s13
    ]
    g.check(
        "G7a",
        "S-13 produces exactly Δ = 0 on every condition",
        len(obs) >= 3 and all(o["delta"] == 0.0 for o in obs),
        obs,
    )
    g.check(
        "G7b",
        "S-13 prediction lists are identical (not merely equal AP@3)",
        all(o["predictions_identical"] is True for o in obs),
        obs,
    )
    states = controls["s13_last_state_identity"]
    g.check(
        "G7c",
        "S-13 leaves `limit_dataset_to_diagnosis_state(...)` bit-identical — the cause of Δ ≡ 0",
        len(states) >= 3 and all(s["identical"] for s in states),
        states,
    )
    g.check(
        "G7d",
        "S-13 removes only the target's rows and strictly fewer rows than clean",
        all(s["rows_staged"] < s["rows_clean"] and s["staged_nodes_subset_of_clean"] for s in states),
        [{"run": s["run_id"], "rows": [s["rows_clean"], s["rows_staged"]]} for s in states],
    )


def gate_g8_s1(g: Gates, controls: dict) -> None:
    """S-1: the zero-severity no-op must be byte-identical and produce Δ ≡ 0."""
    s1 = [c for c in controls["controls"] if c["control"] == "S-1"]
    recs = {r["job_id"]: r for r in controls["records"]}
    g.check(
        "G8a",
        "S-1 staged file is byte-identical to the clean file (sha256 match)",
        len(s1) >= 3 and all(c["sha256_clean"] == c["sha256_staged"] and c["byte_identical"] for c in s1),
        [{"run": c["run_id"], "sha": c["sha256_staged"][:16]} for c in s1],
    )
    deltas = [recs[f"S1::{c['run_id']}"].get("delta") for c in s1]
    g.check("G8b", "S-1 produces exactly Δ = 0 on every condition", all(d == 0.0 for d in deltas), deltas)


def gate_g9_s2(g: Gates, controls: dict) -> None:
    """S-2: the value-only perturbation of a non-alarm node must be inert."""
    s2 = [c for c in controls["controls"] if c["control"] == "S-2" and c.get("applicable")]
    recs = {r["job_id"]: r for r in controls["records"]}
    deltas = [recs[f"S2::{c['run_id']}::{c['target']}"].get("delta") for c in s2]
    g.check(
        "G9a",
        "S-2 (inertness) produces exactly Δ = 0 on every condition",
        len(s2) >= 3 and all(d == 0.0 for d in deltas),
        {"targets": [c["target"] for c in s2], "deltas": deltas},
    )
    g.check(
        "G9b",
        "S-2 preserved the row set, timestamps, node labels and types",
        all(c["removed_count"] == 0 for c in s2),
        [{"run": c["run_id"], "removed": c["removed_count"]} for c in s2],
    )


def gate_g10_exposure_units(g: Gates) -> None:
    """Unit tests of the §17.6 diagnostic on synthetic prediction lists."""
    base = ["A", "T", "B", "C", "D"]

    r_same = exposure.exposure_record("T", base, list(base))
    ok_same = (
        r_same["foreign_inversion_count"] == 0
        and r_same["foreign_displacement_count"] == 0
        and r_same["target_rank_move"] == 0
        and r_same["artefact_exposed"] is False
        and r_same["list_set_difference"] == 0
    )
    g.check("G10a", "identical lists → FI=0, FD=0, TM=0, not exposed", ok_same, r_same)

    swapped = ["A", "T", "C", "B", "D"]  # B and C exchange places
    r_swap = exposure.exposure_record("T", base, swapped)
    ok_swap = (
        r_swap["foreign_inversion_count"] == 1
        and r_swap["foreign_displacement_count"] == 2
        and r_swap["target_rank_move"] == 0
        and r_swap["artefact_exposed"] is True
    )
    g.check("G10b", "one foreign pair swapped → FI=1, FD=2, TM=0, exposed", ok_swap, r_swap)

    reversed_foreign = ["D", "T", "C", "B", "A"]  # foreign nodes A,B,C,D fully reversed
    r_rev = exposure.exposure_record("T", base, reversed_foreign)
    g.check(
        "G10c",
        "4 fully reversed foreign nodes → FI = C(4,2) = 6 inversions",
        r_rev["foreign_inversion_count"] == 6,
        r_rev,
    )

    removed = ["A", "B", "C", "D"]  # target leaves the list (the TOTAL case)
    r_rm = exposure.exposure_record("T", base, removed)
    g.check(
        "G10d",
        "target removed → TM='removed', set difference 1, foreign order preserved so FI=0",
        r_rm["target_rank_move"] == exposure.REMOVED
        and r_rm["list_set_difference"] == 1
        and r_rm["foreign_inversion_count"] == 0
        and r_rm["target_removed_from_list"] is True,
        r_rm,
    )

    target_moved = ["T", "A", "B", "C", "D"]  # target rank 2 → 1, foreign order unchanged
    r_tm = exposure.exposure_record("T", base, target_moved)
    g.check(
        "G10e",
        "target promoted inside the list → TM=+1, FI=0 (foreign order untouched)",
        r_tm["target_rank_move"] == 1 and r_tm["foreign_inversion_count"] == 0,
        r_tm,
    )

    g.check(
        "G10f",
        "sensitivity-set mechanism supports both variants without choosing one (U-A1-2 unresolved)",
        exposure.is_zero_foreign_reordering({"foreign_inversion_count": 0}, "FI", 0)
        and not exposure.is_zero_foreign_reordering({"foreign_inversion_count": 3}, "FI", 0)
        and exposure.is_zero_foreign_reordering({"foreign_inversion_count": 3}, "FI", 5)
        and exposure.is_zero_foreign_reordering({"foreign_displacement_count": 0}, "FD", 0),
        "strict FI=0 and tolerated variants both compute",
    )

    summary = exposure.exposure_summary([r_same, r_swap, r_rev, r_rm])
    g.check(
        "G10g",
        "exposure_summary counts the exposed fraction and the strict sensitivity set",
        summary["n_conditions"] == 4 and summary["n_zero_foreign_reordering_FI_strict"] == 2,
        summary,
    )


def gate_g11_s15(g: Gates, controls: dict) -> None:
    """S-15: every evaluated condition carries the full §11.7 + §17.6 record."""
    conds = controls.get("condition_records", [])
    g.check(
        "G11a",
        "S-15 passes on every assembled condition record (no missing mandatory field)",
        len(conds) >= 3 and all(c["s15_valid"] for c in conds),
        [{"run": c["run_id"], "missing": c["s15_missing_fields"]} for c in conds],
    )
    # The check must be able to FAIL — a record missing an exposure field is rejected.
    broken = dict(conds[0]) if conds else {}
    broken.pop("foreign_inversion_count", None)
    missing = population.validate_condition_record(broken)
    g.check(
        "G11b",
        "S-15 rejects a record missing an exposure field (the check is live, not vacuous)",
        "foreign_inversion_count" in missing,
        missing,
    )


def gate_g12_k_checks(g: Gates) -> None:
    """K-1/K-2/K-3 on the staged control files, re-derived from disk (not from the build record)."""
    picks = _control_targets_from_controls()
    k_ok = True
    detail = []
    for run_id, target, staged_path in picks:
        clean_csv = paths.REPO_ROOT / _run_csv_for(run_id)
        clean = iv.load_run_csv(clean_csv)
        stg = iv.load_run_csv(Path(staged_path))
        clean_rows = set(clean.rows_as_tuples())
        stg_rows = set(stg.rows_as_tuples())
        subset = stg_rows < clean_rows
        removed = clean_rows - stg_rows
        target_only = all(r[1] == target for r in removed)
        schema_ok = list(stg.lines) == [ln for ln in clean.lines if ln in set(stg.lines)]
        detail.append({"run": run_id, "target": target, "subset": subset, "target_only": target_only, "schema_ok": schema_ok})
        k_ok = k_ok and subset and target_only and schema_ok
    g.check(
        "G12",
        "K-1/K-2/K-3 hold for every staged condition: strict row-subset, target rows only, order preserved",
        k_ok and bool(detail),
        detail,
    )


def _run_csv_for(run_id: str) -> str:
    group, scenario, run = run_id.split("/")
    candidates = sorted((paths.DIG_TWIN / group / scenario / run).glob("*.csv"))
    return str(candidates[0].relative_to(paths.REPO_ROOT))


def _control_targets_from_controls() -> list[tuple[str, str, str]]:
    controls_path = paths.results_dir(create=False) / "controls.json"
    if not controls_path.exists():
        return []
    controls = _read_json(controls_path)
    out = []
    for c in controls.get("controls", []):
        if c["control"] in {"S-13", "WINDOWED"} and c.get("applicable"):
            out.append((c["run_id"], c["target"], c["staged_path"]))
    return out


def gate_g16_determinism(g: Gates) -> None:
    """S-9: rebuilding every staged condition from its tuple must reproduce identical bytes."""
    controls_path = paths.results_dir(create=False) / "controls.json"
    pre_path = paths.results_dir(create=False) / "frame_pre_clean.json"
    if not (controls_path.exists() and pre_path.exists()):
        g.add("G16", "S-9 deterministic regeneration", NOT_RUN, None, "controls.json/frame not found")
        return
    controls = _read_json(controls_path)
    runs = {r["run_id"]: r for r in _read_json(pre_path)["runs"] if r.get("ok")}
    out_dir = paths.stage_dir() / "determinism"
    rows = []
    for entry in controls.get("controls", []):
        if entry["control"] not in {"S-13", "WINDOWED"} or not entry.get("applicable"):
            continue
        run = runs[entry["run_id"]]
        clean = iv.load_run_csv(paths.REPO_ROOT / run["csv"])
        out = out_dir / Path(entry["staged_path"]).name
        if entry["control"] == "S-13":
            iv.build_s13(clean, entry["target"], float(run["diagnosis_at"]), out, k=entry["k"])
        else:
            iv.build_windowed(
                clean,
                entry["target"],
                float(run["cause_start_at"]),
                float(run["diagnosis_at"]),
                entry["placement"],
                out,
            )
        a = hashlib.sha256(Path(entry["staged_path"]).read_bytes()).hexdigest()
        b = hashlib.sha256(out.read_bytes()).hexdigest()
        rows.append({"run": entry["run_id"], "control": entry["control"], "identical": a == b})
    g.check(
        "G16",
        "S-9: regenerating every staged condition reproduces byte-identical files",
        bool(rows) and all(r["identical"] for r in rows),
        rows,
    )


def gate_g13_raw_integrity(g: Gates) -> None:
    """K-5 plus the zip checksum: the immutable inputs are untouched."""
    ok, last = _manifest_verify()
    g.check("G13a", "K-5: dataset manifest verifies (406 files, archive hash matches)", ok, last)
    digest = hashlib.sha256((paths.REPO_ROOT / "dataset_causRCA.zip").read_bytes()).hexdigest()
    g.check(
        "G13b",
        "dataset zip SHA-256 is unchanged (bf4f9099…e5100)",
        digest.startswith("bf4f9099c0a61d83"),
        digest[:24],
    )
    gml = paths.EXPERT_GRAPH_GML
    g.check("G13c", "expert graph file present and readable as an immutable input", gml.exists(), str(gml))


def gate_g14_benchmark(g: Gates) -> None:
    """S-10: the released code is unmodified and nothing was staged into the checkout."""
    st = paths.benchmark_status()
    g.check("G14a", "benchmark checkout is clean and at the pinned commit", paths.benchmark_checkout_is_clean(), st)
    dirty = st["status_short"]
    g.check("G14b", "no file was created or modified inside the checkout by this harness", dirty == "", dirty or "(clean)")
    # Causal-discovery reference CSVs must be untouched (Stage 5 preserved them).
    ref = paths.BENCH_RELEASED_RESULTS
    if ref.exists():
        mtime_state = sorted(p.name for p in ref.glob("*.csv"))
        g.check("G14c", "released eval/rca/results/*.csv still present and not overwritten", bool(mtime_state), mtime_state)


def gate_g17_s16(g: Gates, controls: dict) -> None:
    """S-16: the F1 hold-last-value twin must reproduce the dropout condition exactly.

    This gate covers the **control conditions** only. Pilot-node S-16 remains G15a (`NOT_RUN`).
    """
    s16 = controls.get("s16", [])
    if not s16:
        g.add("G17", "S-16 F1-vs-dropout control gates", NOT_RUN, None, "no S-16 records in controls.json")
        return
    g.check(
        "G17a",
        "S-16: Δ(F1) == Δ(dropout) exactly on every control twin",
        all(e.get("s16_ok") for e in s16),
        [
            {"placement": e["placement"], "run": e["run_id"], "target": e["target"],
             "delta_dropout": e.get("delta_dropout"), "delta_f1": e.get("delta_f1")}
            for e in s16
        ],
    )
    g.check(
        "G17b",
        "S-16: model-visible row sets are byte-identical for every twin (independent constructions)",
        all(e["equivalence"]["model_visible_rows_equal"] and e["equivalence"]["same_removed_count"] for e in s16),
        [{"placement": e["placement"], "hash_dropout": e["equivalence"]["hash_dropped_view"],
          "hash_f1": e["equivalence"]["hash_f1_view"]} for e in s16],
    )
    non_zero = [e for e in s16 if e.get("delta_dropout") not in (0.0, None)]
    g.check(
        "G17c",
        "S-16 is exercised with a NON-ZERO Δ (a 0 == 0 comparison alone would be vacuous)",
        bool(non_zero),
        [{"run": e["run_id"], "target": e["target"], "placement": e["placement"], "delta": e["delta_dropout"]}
         for e in non_zero],
    )
    interior = [e for e in s16 if e.get("diagnostic") and not e.get("window_is_terminal")]
    g.check(
        "G17d",
        "S-16 covers a NON-terminal window (the case where the target's last event survives)",
        bool(interior),
        [{"run": e["run_id"], "target": e["target"], "rows": e["equivalence"]["dropped_rows"]} for e in interior],
    )


def gate_g18_seed_policy(g: Gates) -> None:
    """B-1: the seed-policy artefact must exist and agree with the implementation, in any process."""
    import yaml

    path = paths.REPO_ROOT / "configs" / "stage6_seed_policy.yaml"
    if not path.exists():
        g.add("G18", "seed-policy artefact gates", NOT_RUN, None, f"{path} not found")
        return
    policy = yaml.safe_load(path.read_text(encoding="utf-8"))
    rule_ok = policy.get("materialisation", {}).get("rule", "").startswith("blake2b(digest_size=8)")
    g.check("G18a", "seed policy names the blake2b-8 NUL-joined rule implemented in the code", rule_ok,
            policy.get("materialisation", {}).get("rule"))

    vectors = policy.get("golden_vectors", [])
    mismatches = [
        {"tuple": v["tuple"], "recorded": v["seed"], "computed": iv.seed_from_tuple(*v["tuple"])}
        for v in vectors
        if iv.seed_from_tuple(*v["tuple"]) != v["seed"]
    ]
    g.check("G18b", "every golden vector reproduces the recorded seed", bool(vectors) and not mismatches,
            {"n_vectors": len(vectors), "mismatches": mismatches})

    s_ok = int(policy.get("purposes", {}).get("repetitions", {}).get("S", -1)) == paths.INITIAL_S
    bench_ok = (
        int(policy.get("purposes", {}).get("benchmark_internal_randomness", {}).get("seed", -1))
        == paths.BENCHMARK_SEED
    )
    g.check("G18c", "policy S and the benchmark seed match paths.py", s_ok and bench_ok,
            {"policy_S": policy.get("purposes", {}).get("repetitions", {}).get("S"), "paths_S": paths.INITIAL_S})

    # Process stability: builtin `hash()` would differ here; blake2b must not.
    script = (
        "from src.stage6.interventions import seed_from_tuple as f;"
        "print(f('exp_coolant/exp_22/run_1','HP_Pump_Ok','WINDOWED','seeded-random',0))"
    )
    outputs = []
    for salt in ("0", "12345"):
        proc = subprocess.run(
            [str(paths.PROJECT_PYTHON), "-c", script],
            cwd=str(paths.REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env={**__import__("os").environ, "PYTHONHASHSEED": salt},
            check=False,
        )
        outputs.append((proc.stdout or "").strip())
    expected = str(vectors[0]["seed"]) if vectors else ""
    g.check("G18d", "the seed is process-stable across PYTHONHASHSEED values (not builtin hash)",
            outputs[0] == outputs[1] == expected, {"PYTHONHASHSEED=0": outputs[0], "PYTHONHASHSEED=12345": outputs[1]})

    seeded = [e for e in (_read_json(paths.results_dir(create=False) / "controls.json").get("controls", [])
                          if (paths.results_dir(create=False) / "controls.json").exists() else [])
              if e.get("control") in {"WINDOWED_seeded", "S16_interior_dropout"}]
    g.check("G18e", "seeded control conditions record their tuple-derived seed in the run log",
            bool(seeded) and all(e.get("seed") is not None for e in seeded),
            [{"control": e["control"], "run": e["run_id"], "seed": e.get("seed")} for e in seeded])


def gate_g19_decided_exposure(g: Gates) -> None:
    """U-A1-1/2/5: the human's decision must be recorded AND be what the code applies."""
    doc = paths.RESULTS_DIR / "STAGE6_PILOT_ENTRY_DECISION_RECORD.md"
    recorded = doc.exists() and "D-9" in doc.read_text(encoding="utf-8")
    g.check("G19a", "the decision record exists and records the artefact-exposure decisions", recorded, str(doc.name))
    g.check(
        "G19b",
        "encoded config: FI primary / FD secondary / FI = 0 per node / TOTAL separate "
        "(the FI = 0 tolerance is the retained proposed default; U-A1-2's pooling half is decided)",
        exposure.PRIMARY_ARTEFACT_STATISTIC == "FI"
        and exposure.SECONDARY_ARTEFACT_STATISTIC == "FD"
        and exposure.SENSITIVITY_TOLERANCE == 0
        and exposure.SENSITIVITY_STRATIFICATION == "per_node"
        and exposure.TOTAL_REPORTED_SEPARATELY is True,
        {
            "primary": exposure.PRIMARY_ARTEFACT_STATISTIC,
            "secondary": exposure.SECONDARY_ARTEFACT_STATISTIC,
            "tolerance": exposure.SENSITIVITY_TOLERANCE,
            "stratification": exposure.SENSITIVITY_STRATIFICATION,
            "total_separate": exposure.TOTAL_REPORTED_SEPARATELY,
        },
    )
    # The decided rule must be the one the helpers apply by default, on a worked example.
    sample = [
        {"target": "A", "foreign_inversion_count": 0, "foreign_displacement_count": 5,
         "list_set_difference": 0, "target_rank_move": 0},
        {"target": "A", "foreign_inversion_count": 3, "foreign_displacement_count": 0,
         "list_set_difference": 0, "target_rank_move": 1},
        {"target": "B", "foreign_inversion_count": 0, "foreign_displacement_count": 1,
         "list_set_difference": 1, "target_rank_move": "removed"},
    ]
    strata = exposure.sensitivity_set_strata(sample)
    ok = (
        exposure.is_zero_foreign_reordering(sample[0]) is True
        and exposure.is_zero_foreign_reordering(sample[1]) is False
        and strata["per_node"]["A"]["n_conditions"] == 2
        and strata["per_node"]["A"]["n_zero_foreign_reordering"] == 1
        and strata["separate_total_conditions"]["n_conditions"] == 1
    )
    g.check("G19c", "the sensitivity set is applied per node, strictly, with the list-set-difference group separate",
            ok, strata)


def gate_g20_node_audit(g: Gates) -> None:
    """The pilot-node audit artefact must be internally consistent, and approval must stay unrecorded."""
    from . import node_audit

    path = paths.results_dir(create=False) / "pilot_node_candidates_audit.json"
    if not path.exists():
        g.add("G20", "pilot-node audit gates", NOT_RUN, None, f"{path.name} not found")
        return
    audit = _read_json(path)
    nodes = audit["nodes"]
    members = graph_mod.graph_members()
    consistent = all(
        a["in_graph"] == (a["node"] in members) and a["tier"] == node_audit._tier_of(a["node"])
        for a in nodes
    )
    g.check("G20a", "every audited node is a graph member and its recorded tier matches the derivation",
            bool(nodes) and consistent, [{"node": a["node"], "tier": a["tier"]} for a in nodes])
    g.check(
        "G20b",
        "the audited list's structural span is reported (tiers and subsystems), as design §19.2 requires",
        "tier_counts" in audit["list_level"] and "spans_all_three_subsystems" in audit["list_level"],
        audit["list_level"],
    )
    g.check(
        "G20c",
        "the audit artefact covers exactly the list the approval rests on, with no node verdict changed",
        [a["node"] for a in nodes] == [n for n, _ in node_audit.PROPOSED_PILOT_NODES]
        and all(a["verdict"] == "ELIGIBLE" for a in nodes),
        {
            "audited": [a["node"] for a in nodes],
            "verdicts": {a["node"]: a["verdict"] for a in nodes},
            "proposal_status": audit["proposal_status"],
        },
    )


def gate_g21_approval(g: Gates) -> None:
    """The pilot-node approval must be recorded, attributable, and still backed by its evidence."""
    from . import node_audit

    status = node_audit.approval_status()
    approval = status["approval"]
    decision_doc = paths.RESULTS_DIR / "STAGE6_PILOT_ENTRY_DECISION_RECORD.md"
    doc_text = decision_doc.read_text(encoding="utf-8") if decision_doc.exists() else ""
    cited = all(n in doc_text for n in status["approved_nodes"])
    g.check(
        "G21a",
        "the pilot-node approval is recorded with who/when/scope/evidence, and cited in the decision record",
        bool(status["approved"])
        and all(approval.get(k) for k in ("approved_by", "approved_at_utc", "scope", "record", "evidence"))
        and cited,
        {"approved": status["approved"], "approved_at_utc": approval.get("approved_at_utc"), "cited_in_record": cited},
    )
    g.check(
        "G21b",
        "the approved list is the audited list element for element (names and tiers) — approval cannot drift",
        status["matches_audited_list"] and status["tier_counts_as_audited"],
        {"approved": list(node_audit.APPROVED_PILOT_NODES), "audited": list(node_audit.PROPOSED_PILOT_NODES)},
    )
    g.check(
        "G21c",
        "the approval is scoped to the pilot only, and every approved node is ELIGIBLE in the audit",
        "ONLY" in str(approval.get("scope", ""))
        and all(v == "ELIGIBLE" for v in node_audit.audited_verdicts()["verdicts"].values()),
        {"scope": approval.get("scope"), "verdicts": node_audit.audited_verdicts()["verdicts"]},
    )


def gate_g22_pilot_plan(g: Gates) -> None:
    """The reported plan must match the frozen frame, and must be a plan (nothing executed).

    The cross-check is deliberately **independent of `build_pilot_plan`**: the pair counts come from the
    frame's own persisted tables (a direct read), and the condition count is recomputed from the design's
    own arithmetic (`S + 5` per E-9-eligible pair, `2` per E-9-ineligible pair at one S-13 repetition).
    """
    from . import node_audit

    path = paths.results_dir(create=False) / "pilot_plan.json"
    if not path.exists():
        g.add("G22", "pilot plan gates", NOT_RUN, None, f"{path.name} not found")
        return
    plan = _read_json(path)
    approved = [n for n, _ in node_audit.APPROVED_PILOT_NODES]
    g.check(
        "G22a",
        "the plan is marked PLAN ONLY, covers exactly the approved nodes, and staged nothing",
        "PLAN ONLY" in str(plan.get("status", "")) and [p["node"] for p in plan["nodes"]] == approved,
        {"status": plan.get("status"), "nodes": [p["node"] for p in plan["nodes"]]},
    )

    frame = _read_json(paths.results_dir(create=False) / "frozen_frame.json")
    t1_pairs = pd.read_csv(paths.results_dir(create=False) / "frame_t1_pairs.csv")
    t1_approved = [n for n, t in node_audit.APPROVED_PILOT_NODES if t == "T1"]
    t2_approved = [n for n, t in node_audit.APPROVED_PILOT_NODES if t == "T2"]
    live = int(t1_pairs[(t1_pairs["node"].isin(t1_approved)) & (t1_pairs["is_live"].astype(bool))].shape[0])
    live_e9 = int(
        t1_pairs[
            (t1_pairs["node"].isin(t1_approved))
            & (t1_pairs["is_live"].astype(bool))
            & (t1_pairs["n_in_interval"] >= 1)
        ].shape[0]
    )
    t2_pairs = sum(int(frame["t2_node_eligible_pairs"].get(n, 0)) for n in t2_approved)
    expected_pairs = live + t2_pairs
    s = int(plan["s"])
    s13 = int(plan["s13_conditions_per_pair"])
    expected_conditions = (live_e9 + t2_pairs) * (s + 4 + s13) + (live - live_e9) * 2
    g.check(
        "G22b",
        "an independent re-derivation from the frame reproduces the plan's pairs and condition count",
        int(plan["totals"]["pairs"]) == expected_pairs
        and int(plan["totals"]["conditions"]) == expected_conditions,
        {
            "plan_pairs": plan["totals"]["pairs"],
            "derived_pairs": expected_pairs,
            "plan_conditions": plan["totals"]["conditions"],
            "derived_conditions": expected_conditions,
            "t1_live": live,
            "t1_live_e9": live_e9,
            "t2_eligible_pairs_from_frame": t2_pairs,
        },
    )
    disk = plan["disk_strategy"]
    g.check(
        "G22c",
        "the plan states the generate-evaluate-discard envelope (batches, peak staged files/bytes, retained set)",
        disk.get("mode", "").startswith("generate-evaluate-discard")
        and int(disk.get("peak_staged_files", 0)) <= int(plan["batch_size"]) + int(plan["s"]) + 20
        and disk.get("retained_examples_cap") == len(disk.get("retained_examples", [])),
        disk,
    )

    # The estimate must describe the run that will actually happen: the executor groups conditions with
    # `_pilot_batches` (never splitting a pair), which is *not* `ceil(N / batch)`. A plan that reported
    # the ceiling while the executor produced more batches understated the invocation overhead — this gate
    # exists because exactly that drift was found and fixed on 2026-10-11.
    from . import harness as harness_mod

    frame_runs = {r["run_id"]: r for r in frame["runs"] if r.get("ok")}
    conditions, _per_node, _pairs = harness_mod._pilot_enumerate(
        list(node_audit.APPROVED_PILOT_NODES),
        frame_runs,
        int(plan["s"]),
        int(plan["s13_conditions_per_pair"]),
    )
    groups = harness_mod._pilot_batches(conditions, int(plan["batch_size"]))
    g.check(
        "G22d",
        "the plan's batch count and largest batch equal the executor's pair-preserving grouping",
        int(plan["cost_model"]["batches"]) == len(groups)
        and int(disk.get("largest_batch", -1)) == max(len(b) for b in groups),
        {
            "plan_batches": plan["cost_model"]["batches"],
            "executor_batches": len(groups),
            "plan_largest_batch": disk.get("largest_batch"),
            "executor_largest_batch": max(len(b) for b in groups),
        },
    )


def gate_g23_seed_rederivation(g: Gates) -> None:
    """§18.2 must be re-derivable from the published condition table plus the seed policy alone.

    Drift guard added with the 2026-10-14 audit corrections (audit findings F-8 and F-A). The pilot log's
    `s_revision_measurement` is the quantity the `S` decision rests on, so it is not taken on trust: this
    gate recomputes it from `pilot_conditions.csv` — reading only the tuple columns (`run_id`, `target`,
    `severity`, `placement`, `seed_index`) and the measured fields (`n_v_r`, `k`, `delta`) — by
    re-materialising each seed through the versioned policy (`seed_from_tuple`) and replaying the
    placement rule (`windowed_onset`), then comparing every per-pair number with the log.

    It deliberately never reads the table's own `seed` column: that column is the pre-C-1 lossy
    serialisation of the seed and must not be the basis of any check (G24 covers it instead).
    """
    conditions_path = paths.results_dir(create=False) / "pilot_conditions.csv"
    log_path = paths.results_dir(create=False) / "pilot_log.json"
    if not (conditions_path.exists() and log_path.exists()):
        g.add("G23", "§18.2 independent re-derivation gates", NOT_RUN, None,
              "pilot_conditions.csv and pilot_log.json are both required")
        return
    srev = _read_json(log_path).get("s_revision_measurement") or {}
    if not srev.get("pairs"):
        g.add("G23", "§18.2 independent re-derivation gates", NOT_RUN, None,
              "the pilot log carries no §18.2 measurement to re-derive")
        return

    table = pd.read_csv(conditions_path, dtype={"seed": "string"})
    seeded = table[table["class"] == "WINDOWED_seeded_random"]
    if seeded.empty:
        g.add("G23", "§18.2 independent re-derivation gates", NOT_RUN, None,
              "the condition table holds no seeded conditions")
        return

    rows: dict[tuple, dict] = {}
    for row in seeded.to_dict("records"):
        n, k = int(float(row["n_v_r"])), int(float(row["k"]))
        seed = iv.seed_from_tuple(row["run_id"], row["target"], row["severity"], row["placement"],
                                  int(float(row["seed_index"])))
        entry = rows.setdefault((row["run_id"], row["target"]),
                                {"onsets": set(), "deltas": [], "n": n, "k": k})
        entry["onsets"].add(iv.windowed_onset(seed, n, k))
        if not pd.isna(row["delta"]):
            entry["deltas"].append(float(row["delta"]))

    logged: dict[tuple, dict] = {}
    for grp in srev.get("groups", []):
        for p in grp.get("pairs", []):
            logged[(p["run_id"], grp["node"])] = p

    def freedom(key: tuple) -> int:
        return max(rows[key]["n"] - rows[key]["k"] + 1, 1)

    def spread(key: tuple):
        d = rows[key]["deltas"]
        return (max(d) - min(d)) if d else None

    distinct_diff = [
        {"pair": list(key), "logged": int(logged[key]["distinct_realised_removals"]),
         "rederived": len(rows[key]["onsets"])}
        for key in sorted(set(rows) & set(logged))
        if len(rows[key]["onsets"]) != int(logged[key]["distinct_realised_removals"])
    ]
    spread_diff = [
        {"pair": list(key), "logged": logged[key]["delta_spread"], "rederived": spread(key)}
        for key in sorted(set(rows) & set(logged))
        if spread(key) is None
        or abs(spread(key) - float(logged[key]["delta_spread"] or 0.0)) > 1e-9
    ]
    g.check(
        "G23a",
        "every seeded pair's distinct-removal-set count re-derives from the table + policy",
        not distinct_diff and set(rows) == set(logged),
        {"pairs": len(rows), "logged_pairs": len(logged), "mismatches": distinct_diff[:5]},
    )
    g.check(
        "G23b",
        "every seeded pair's seed-to-seed Δ spread re-derives from the table + policy",
        not spread_diff,
        {"pairs": len(rows), "mismatches": spread_diff[:5]},
    )

    free = [key for key in rows if freedom(key) > 1]
    totals = {
        "pairs": len(rows),
        "degenerate": sum(1 for key in rows if freedom(key) <= 1),
        "freedom": len(free),
        "variation": sum(1 for key in free if len(rows[key]["onsets"]) >= 2),
        "max_spread_over_free": max((spread(key) or 0.0 for key in free), default=0.0),
    }
    decision_ok = str(srev.get("decision", "")).startswith(
        "keep S" if totals["max_spread_over_free"] == 0 else "REVIEW"
    )
    g.check(
        "G23c",
        "the log's §18.2 pair totals and decision follow from the re-derivation",
        int(srev.get("pairs", -1)) == totals["pairs"]
        and int(srev.get("pairs_degenerate", -1)) == totals["degenerate"]
        and int(srev.get("pairs_with_placement_freedom", -1)) == totals["freedom"]
        and int(srev.get("pairs_with_seed_variation", -1)) == totals["variation"]
        and abs(float(srev.get("max_delta_spread_over_non_degenerate_pairs", -1))
                - totals["max_spread_over_free"]) <= 1e-9
        and decision_ok,
        {**totals, "decision": srev.get("decision")},
    )

    hist: dict[int, int] = {}
    by_node: dict[str, list[int]] = {}
    for key in free:
        d = len(rows[key]["onsets"])
        hist[d] = hist.get(d, 0) + 1
        by_node.setdefault(key[1], []).append(d)
    structural_ok = all(
        1 <= len(rows[key]["onsets"]) <= freedom(key) for key in rows
    ) and sum(hist.values()) == len(free) == totals["variation"]
    g.check(
        "G23d",
        "the recorded distinctness distribution is structurally valid and fully enumerated",
        structural_ok,
        {
            "histogram": dict(sorted(hist.items())),
            "pairs_above_5": sum(v for k, v in hist.items() if k > 5),
            "min": min(hist) if hist else None,
            "max": max(hist) if hist else None,
            "per_node_range": {n: [min(v), max(v)] for n, v in sorted(by_node.items())},
            "note": "the corrected documents quote 2–10 distinct removal sets (median 2); the evidence "
                    "here is what makes that sentence checkable",
        },
    )


#: Date from which a condition table must carry every seed **exactly** (`interventions.serialize_seed`).
#: A table whose run log predates it keeps its pinned bytes: its cell is accepted as the correctly-rounded
#: float64 image of the policy seed (corrections report §4; the run-4 evidence was deliberately not
#: rewritten). The comparison is against the log's `generated_at_utc` — the run-time fact on record.
SEED_EXACTNESS_REQUIRED_FROM = "2026-10-14"


def classify_seed_cell(exact: int, cell) -> str:
    """Classify one recorded `seed` cell against its tuple-derived policy seed.

    The **literal is tested first**: for a seed above 2**53 the float64 image is not the seed, so a
    numeric test alone misclassifies an exact decimal-string cell as `rounded` (independent-review
    finding F-1, 2026-10-14). Kinds:

    * `exact-literal` — the cell is exactly `str(seed)`, the form `interventions.serialize_seed` writes;
    * `exact-numeric` — the cell parses to a float exactly equal to the seed (possible only when float64
      represents it: below 2**53, or with enough trailing zero bits);
    * `rounded`       — the cell is the correctly-rounded float64 image of a seed float64 cannot hold
      exactly (the pre-fix form of the run-4 table);
    * `wrong`         — parses, but is neither the seed nor its float64 image (a mis-bound cell);
    * `invalid`       — does not parse as a number at all.
    """
    text = "" if cell is None else str(cell)
    if text == str(int(exact)):
        return "exact-literal"
    try:
        numeric = float(text)
    except (TypeError, ValueError):
        return "invalid"
    if numeric == int(exact):
        return "exact-numeric"
    if numeric == float(exact):
        return "rounded"
    return "wrong"


def audit_seed_column(derived: list[int], cells, generated_at_utc: str) -> dict:
    """Tally one condition table's seed column and decide whether it satisfies the seed policy.

    Exactness is **required** for any table whose run log is generated on or after
    `SEED_EXACTNESS_REQUIRED_FROM`: every cell must be exact (the decimal string, or an exact numeric
    image where float64 represents the seed). Before that date the historical `rounded` form is accepted
    (the run-4 evidence is pinned and was deliberately not rewritten — corrections report §4).
    """
    tally = {"exact-literal": 0, "exact-numeric": 0, "rounded": 0, "wrong": 0, "invalid": 0}
    examples: list[dict] = []
    for exact, cell in zip(derived, cells):
        kind = classify_seed_cell(exact, cell)
        tally[kind] += 1
        if kind in ("rounded", "wrong", "invalid") and len(examples) < 5:
            examples.append(
                {"recorded": "" if cell is None else str(cell), "exact": str(int(exact)), "kind": kind}
            )
    exact_required = str(generated_at_utc or "") >= SEED_EXACTNESS_REQUIRED_FROM
    exact_total = tally["exact-literal"] + tally["exact-numeric"]
    bad = tally["wrong"] + tally["invalid"]
    return {
        "seeded_rows": len(derived),
        "exact_literal_cells": tally["exact-literal"],
        "exact_numeric_cells": tally["exact-numeric"],
        "rounded_image_cells": tally["rounded"],
        "wrong_cells": tally["wrong"],
        "invalid_cells": tally["invalid"],
        "examples": examples,
        "log_generated_at_utc": str(generated_at_utc or ""),
        "exact_required": exact_required,
        "exact_required_from": SEED_EXACTNESS_REQUIRED_FROM,
        "ok": bad == 0 and (exact_total == len(derived) if exact_required else True),
    }


def gate_g24_seed_serialisation(g: Gates) -> None:
    """Every governed condition table must carry its policy seeds **losslessly** (C-1, 2026-10-14).

    A uint64 seed written as a number is coerced to float64 and rounded above 2**53. The stage 6a run-4
    table predates the fix (`interventions.serialize_seed`), so its cells are verified as the
    correctly-rounded image of the exact policy seed instead of being called exact; any condition table
    whose log is generated on or after `SEED_EXACTNESS_REQUIRED_FROM` must carry each seed exactly (the
    decimal string the serialiser writes).

    *Independent-review remediation (2026-10-14).* The first version of G24b parsed the recorded cell to
    `float` **before** testing it against the exact integer, so an exact decimal-string cell for a seed
    above 2**53 was classified `rounded` and a correct post-fix table failed — the guard was broken in the
    direction that mattered (review finding F-1). The classification now tests the literal first
    (`classify_seed_cell`) and is exercised by G24d on scratch copies, not only against the artefacts.
    """
    import yaml

    policy_path = paths.REPO_ROOT / "configs" / "stage6_seed_policy.yaml"

    vectors: list[int] = []
    if policy_path.exists():
        policy = yaml.safe_load(policy_path.read_text(encoding="utf-8")) or {}
        vectors = [int(v["seed"]) for v in policy.get("golden_vectors", [])]

    # Every *current* governed table — the pilot's, the stage 6b main table (once it exists) and the
    # stage 6b smoke table (once a bounded diagnostic has run) — each with its own run log. One writer,
    # so one check: no path into this pipeline can quietly introduce a second serialiser. The smoke table
    # is the strongest case, because it is *built by the fixed code* rather than merely read afterwards.
    candidates: list[dict] = []
    for label, table_path, log_name in (
        ("pilot", paths.results_dir(create=False) / "pilot_conditions.csv", "pilot_log.json"),
        ("stage6b", paths.main_dir(create=False) / "stage6b_conditions.csv", "stage6b_log.json"),
        (
            "stage6b_smoke",
            paths.main_dir(create=False) / "smoke" / "stage6b_smoke_conditions.csv",
            "stage6b_smoke_log.json",
        ),
    ):
        if not table_path.exists():
            continue
        table = pd.read_csv(table_path, dtype={"seed": "string"})
        derived, cells = [], []
        for row in table[table["class"] == "WINDOWED_seeded_random"].to_dict("records"):
            derived.append(
                iv.seed_from_tuple(row["run_id"], row["target"], row["severity"],
                                   row["placement"], int(float(row["seed_index"])))
            )
            cells.append("" if pd.isna(row["seed"]) else str(row["seed"]))
        log_path = table_path.with_name(log_name)
        generated = str(_read_json(log_path).get("generated_at_utc", "")) if log_path.exists() else ""
        candidates.append(
            {
                "label": label,
                "table": table_path.name,
                "log": log_path.name,
                "derived": derived,
                "cells": cells,
                "generated": generated,
                "audit": audit_seed_column(derived, cells, generated),
            }
        )

    probe = list(dict.fromkeys(vectors + [s for c in candidates for s in c["derived"]]))
    not_lossless = [s for s in probe if iv.serialize_seed(s) != str(s) or int(iv.serialize_seed(s)) != s]
    rejects_negative = False
    try:
        iv.serialize_seed(-1)
    except iv.IntegrityError:
        rejects_negative = True
    g.check(
        "G24a",
        "the serialiser is lossless for every policy seed (exact base-10, no exponent)",
        iv.SEED_SERIALISATION == "decimal-string" and bool(probe) and not not_lossless and rejects_negative,
        {
            "seeds_checked": len(probe),
            "serialisation": iv.SEED_SERIALISATION,
            "failures": not_lossless[:3],
            "rejects_negative": rejects_negative,
        },
    )

    if not candidates:
        g.add("G24b", "every recorded seed cell is exact, or a pre-2026-10-14 cell's correctly-rounded image",
              NOT_RUN, None, "no condition table on disk (pilot or stage6b)")
        g.add("G24c", "a seed written through the pandas/CSV path round-trips exactly",
              NOT_RUN, None, "no seeded rows to check")
        return

    tables = {
        c["label"]: {
            "table": c["table"],
            "log": c["log"],
            **{k: v for k, v in c["audit"].items() if k != "log_generated_at_utc"},
        }
        for c in candidates
    }
    g.check(
        "G24b",
        "every recorded seed cell is exact — or, for a table whose log predates "
        f"{SEED_EXACTNESS_REQUIRED_FROM}, its correctly-rounded image",
        all(c["audit"]["ok"] for c in candidates),
        {
            "tables": tables,
            "note": "the literal is tested before any numeric conversion, so an exact decimal-string "
                    "cell passes for any seed; a rounded cell fails a table whose log is generated on or "
                    f"after {SEED_EXACTNESS_REQUIRED_FROM} and is reported (not named exact) for earlier ones",
        },
    )

    flat = [s for c in candidates for s in c["derived"]]
    frame = pd.DataFrame({"seed": [iv.serialize_seed(s) for s in flat]})
    back = pd.read_csv(io.StringIO(frame.to_csv(index=False)), dtype={"seed": "string"})
    round_trip_exact = [int(x) for x in back["seed"].tolist()] == flat
    g.check(
        "G24c",
        "a seed written through the pandas/CSV path round-trips exactly",
        round_trip_exact,
        {"rows": len(flat), "tables": [c["label"] for c in candidates], "round_trip_exact": round_trip_exact},
    )


def gate_g24d_seed_exactness_controls(g: Gates) -> None:
    """Controls for the G24b seed-exactness check itself — exercised on **scratch copies only**.

    The guard must pass a post-fix table of exact decimal strings, fail a post-fix table of rounded
    float64 images, detect a cell bound to the wrong seed, and still accept the historical pre-fix form
    (the pinned run-4 table's class). Everything happens in a temporary directory: no tracked file is
    read or written, so this gate can never disturb the evidence it exists to protect.
    """
    import tempfile

    tuples = [
        ("exp_coolant/exp_22/run_1", "HP_Pump_Ok", "WINDOWED", "seeded-random", 0),
        ("exp_coolant/exp_22/run_1", "HP_Pump_Ok", "WINDOWED", "seeded-random", 9),
        ("exp_hydraulics/exp_14/run_1", "Hyd_Pressure", "WINDOWED", "seeded-random", 0),
    ]
    derived = [iv.seed_from_tuple(*t) for t in tuples]
    post_fix = f"{SEED_EXACTNESS_REQUIRED_FROM}T00:00:00+00:00"
    pre_fix = "2026-10-11T06:48:56+00:00"

    def scratch(cells: list[str], generated: str) -> dict:
        with tempfile.TemporaryDirectory(prefix="stage6_g24d_") as tmp:
            table_path = Path(tmp) / "scratch_conditions.csv"
            pd.DataFrame(
                {
                    "class": ["WINDOWED_seeded_random"] * len(cells),
                    "seed_index": list(range(len(cells))),
                    "seed": cells,
                }
            ).to_csv(table_path, index=False)
            log_path = Path(tmp) / "scratch_log.json"
            log_path.write_text(json.dumps({"generated_at_utc": generated}), encoding="utf-8")
            back = pd.read_csv(table_path, dtype={"seed": "string"})["seed"].tolist()
            return audit_seed_column(derived, back, str(_read_json(log_path).get("generated_at_utc", "")))

    def summary(audit: dict) -> dict:
        return {
            "ok": audit["ok"],
            "exact_required": audit["exact_required"],
            "exact_literal": audit["exact_literal_cells"],
            "exact_numeric": audit["exact_numeric_cells"],
            "rounded": audit["rounded_image_cells"],
            "wrong": audit["wrong_cells"],
            "invalid": audit["invalid_cells"],
        }

    exact = scratch([iv.serialize_seed(s) for s in derived], post_fix)
    rounded = scratch([repr(float(s)) for s in derived], post_fix)
    misbound = scratch(
        [iv.serialize_seed(derived[1]), iv.serialize_seed(derived[0]), iv.serialize_seed(derived[2])],
        post_fix,
    )
    historical = scratch([repr(float(s)) for s in derived], pre_fix)
    controls = {
        "exact_decimal_strings_post_fix_must_pass": {"expected_ok": True, **summary(exact)},
        "rounded_float64_images_post_fix_must_fail": {"expected_ok": False, **summary(rounded)},
        "misbound_seed_must_be_detected": {"expected_ok": False, **summary(misbound)},
        "rounded_pre_fix_historical_form_must_pass": {"expected_ok": True, **summary(historical)},
    }
    all_ok = all(c["ok"] == c["expected_ok"] for c in controls.values())
    g.check(
        "G24d",
        "the seed-exactness check itself is exercised on scratch copies (exact passes, rounded fails "
        "post-fix, mis-binding is detected, the pre-fix historical form is accepted)",
        all_ok,
        {"controls": controls, "seeds_probed": [str(s) for s in derived]},
    )


def gate_g25_stage6b_plan(g: Gates) -> None:
    """The stage 6b plan must re-derive from the frozen frame (the G22 lesson, applied frame-wide).

    The plan's workload is the quantity the researcher approves before the main run. This gate recomputes
    it from `frozen_frame.json` + `frame_t1_pairs.csv` with the executor's own enumeration, compares the
    pair counts with the frame's own T2 eligibility map, and checks the executor's pair-preserving batch
    grouping and the recorded B-8 disk check. **Nothing here stages or evaluates anything.**
    """
    from . import harness as harness_mod

    plan_path = paths.main_dir(create=False) / "stage6b_plan.json"
    frame_path = paths.results_dir(create=False) / "frozen_frame.json"
    if not plan_path.exists() or not frame_path.exists():
        g.add(
            "G25",
            "stage 6b plan gates",
            NOT_RUN,
            None,
            "no stage6b plan / frozen frame on disk (`harness.py stage6b --dry-run` writes the plan)",
        )
        return
    plan = _read_json(plan_path)
    frame = _read_json(frame_path)
    runs = {r["run_id"]: r for r in frame["runs"] if r.get("ok")}
    conditions, per_node, _pairs = harness_mod._stage6b_enumerate(
        frame, runs, int(plan["s"]), int(plan["s13_conditions_per_pair"])
    )

    t1 = [p for p in per_node if p["tier"] == "T1"]
    t2 = [p for p in per_node if p["tier"] == "T2"]
    frame_t2 = frame.get("t2_node_eligible_pairs", {})
    t2_matches = len(t2) == sum(1 for c in frame_t2.values() if int(c) > 0) and all(
        int(p["pairs"]) == int(frame_t2.get(p["node"], -1)) for p in t2
    )
    g.check(
        "G25a",
        "the plan's pairs re-derive from the frozen frame: T1 live pairs + T2 E-9-eligible pairs",
        len(t1) == 18
        and len(t2) == 37
        and int(plan["totals"]["pairs"]) == sum(p["pairs"] for p in per_node)
        and int(plan["totals"]["pairs_t1"]) == sum(p["pairs"] for p in t1)
        and int(plan["totals"]["pairs_t2"]) == sum(p["pairs"] for p in t2)
        and t2_matches,
        {
            "plan_pairs": plan["totals"]["pairs"],
            "rederived_pairs": sum(p["pairs"] for p in per_node),
            "plan_t1": plan["totals"]["pairs_t1"],
            "rederived_t1": sum(p["pairs"] for p in t1),
            "plan_t2": plan["totals"]["pairs_t2"],
            "rederived_t2": sum(p["pairs"] for p in t2),
            "t2_matches_frame_per_node": t2_matches,
        },
    )

    by_class: dict[str, int] = {}
    by_severity: dict[str, int] = {}
    for c in conditions:
        by_class[c["class"]] = by_class.get(c["class"], 0) + 1
        by_severity[c["severity"]] = by_severity.get(c["severity"], 0) + 1
    g.check(
        "G25b",
        "the plan's conditions re-derive: totals, per class and per severity",
        int(plan["totals"]["conditions"]) == len(conditions)
        and plan["totals"]["by_class"] == by_class
        and plan["totals"]["by_severity"] == by_severity,
        {
            "plan_conditions": plan["totals"]["conditions"],
            "rederived": len(conditions),
            "by_class": by_class,
            "by_severity": by_severity,
        },
    )

    groups = harness_mod._pilot_batches(conditions, int(plan["batch_size"]))
    largest = max((len(b) for b in groups), default=0)
    disk = plan.get("disk_strategy", {})
    g.check(
        "G25c",
        "the plan's batch count and peak staging equal the executor's pair-preserving grouping",
        int(plan["cost_model"]["batches"]) == len(groups)
        and int(disk.get("largest_batch", -1)) == largest
        and int(disk.get("peak_staged_files", -1))
        == largest + len(harness_mod.STAGE6B_RETAINED_EXAMPLE_CLASSES),
        {
            "plan_batches": plan["cost_model"]["batches"],
            "executor_batches": len(groups),
            "plan_largest_batch": disk.get("largest_batch"),
            "executor_largest_batch": largest,
            "plan_peak_files": disk.get("peak_staged_files"),
        },
    )

    check = plan.get("disk_check") or {}
    criteria = {c["criterion"]: c["ok"] for c in (plan.get("entry_criteria") or [])}
    stage6b_log = paths.main_dir(create=False) / "stage6b_log.json"
    staged_main = (harness_mod.paths.stage_dir(create=False) / "main").exists()
    plan_only_ok = str(plan.get("status", "")).startswith("PLAN ONLY") and (stage6b_log.exists() or not staged_main)
    g.check(
        "G25d",
        "the plan records the B-8 check, its entry criteria, and that nothing was staged",
        bool(check)
        and bool(check.get("checked_at_utc"))
        and int(check.get("free_bytes", -1)) >= int(check.get("required_bytes_with_safety_factor", 0))
        and bool(criteria)
        and plan_only_ok,
        {
            "disk_check": check,
            "entry_criteria": criteria,
            "plan_only": plan_only_ok,
            "stage6b_log_exists": stage6b_log.exists(),
            "staging_main_dir_exists": staged_main,
        },
    )


def gate_g15(g: Gates, controls: dict) -> None:
    """Pilot **output** gates: `NOT_RUN` while the pilot has not run, computed from the log once it has.

    Never reported as a pass when `pilot_log.json` is absent.
    """
    from . import node_audit

    log_path = paths.results_dir(create=False) / "pilot_log.json"
    log = _read_json(log_path) if log_path.exists() else None
    asserts = {a["check"]: a for a in (log or {}).get("assertions", [])}
    not_run_note = (
        "requires the pilot's outputs (`pilot --confirm-entry` has not been executed); the plan and "
        "workload are recorded — see G22 and results/stage6/pilot/pilot_plan.json"
    )

    if not log:
        g.add(
            "G15a",
            "S-16 implementation equivalence (Δ(hold-last-value F1) == Δ(dropout)) on pilot conditions",
            NOT_RUN, None, not_run_note,
        )
        g.add(
            "G15b",
            "stage 6a pilot sweep (6 nodes x both severities x S seeds x their eligible pairs)",
            NOT_RUN, None, not_run_note,
        )
    else:
        s16 = asserts.get("S-16 Δ(F1) == Δ(dropout) exactly on every pilot pair (G15a)")
        g.check(
            "G15a",
            "S-16 implementation equivalence (Δ(hold-last-value F1) == Δ(dropout)) on pilot conditions",
            bool(s16 and s16["passed"] and int((s16.get("detail") or {}).get("checked", 0)) > 0),
            (s16 or {}).get("detail"),
            note="was NOT_RUN while the pilot had not run",
        )
        executed = log.get("executed", {})
        planned = int(log.get("planned_conditions", -1))
        g.check(
            "G15b",
            "stage 6a pilot sweep (6 nodes x both severities x S seeds x their eligible pairs)",
            log.get("status") == "COMPLETE"
            and not (log.get("halt") or {}).get("halted")
            and int(log.get("assertions_failed", 1)) == 0
            and int(executed.get("jobs_with_status_ok", 0)) == planned
            and int(executed.get("model_predictions", 0)) == 2 * planned,
            {
                "status": log.get("status"),
                "planned_conditions": planned,
                "jobs_with_status_ok": executed.get("jobs_with_status_ok"),
                "model_predictions": executed.get("model_predictions"),
                "invocations": executed.get("invocations"),
                "assertions_failed": log.get("assertions_failed"),
            },
            note="was NOT_RUN while the pilot had not run",
        )

    status = node_audit.approval_status()
    if not status["approved"]:
        g.add(
            "G15c",
            "pilot node list fixed by the protocol and approved",
            NOT_RUN,
            None,
            "no approved node list (`node_audit.APPROVED_PILOT_NODES` is empty)",
        )
    else:
        g.check(
            "G15c",
            "pilot node list supplied, audited AND approved (2026-10-11, Stage 6a only)",
            status["matches_audited_list"] and status["tier_counts_as_required"],
            {
                "approved_nodes": status["approved_nodes"],
                "tier_counts": status["tier_counts"],
                "approval": status["approval"],
            },
            note="was NOT_RUN while the list was unapproved; the approval satisfies this entry condition",
        )
    decision_doc = paths.RESULTS_DIR / "STAGE6_PILOT_ENTRY_DECISION_RECORD.md"
    decisions_recorded = decision_doc.exists() and all(
        tag in decision_doc.read_text(encoding="utf-8") for tag in ("D-9", "D-10", "D-11")
    )
    g.check(
        "G15d",
        "§17.6 primary statistic chosen (U-A1-1 / U-A1-2 / U-A1-5) — DECIDED 2026-10-10, encoded in G19",
        decisions_recorded,
        {"decision_record": decision_doc.name, "exists": decision_doc.exists()},
        note="formerly NOT_RUN (unresolved human decision); the decision is now recorded",
    )
    if not log:
        g.add(
            "G15e",
            "S per §18.2 revision decision (raise S or keep S = 10)",
            NOT_RUN, None, not_run_note,
        )
        g.add(
            "G15f",
            "generate-evaluate-discard retains one example per condition class on disk (§19.3)",
            NOT_RUN, None, not_run_note,
        )
    else:
        srev = log.get("s_revision_measurement", {})
        decision = str(srev.get("decision", ""))
        # F-8 guard (2026-10-11): `keep S = 10` only counts when the measurement actually saw per-seed
        # realisations. With the seed-collapse defect the decision reads "keep S" while no pair shows any
        # seed-driven variation — the decision would be vacuous, so that state must fail, not pass.
        seed_evidence_ok = int(srev.get("pairs_with_seed_variation", 0)) >= 1
        srev_evidence = {
            "decision": decision,
            "unit": srev.get("unit"),
            "groups": len(srev.get("groups", [])),
            "non_degenerate_groups": len(srev.get("non_degenerate_groups", [])),
            "pairs": srev.get("pairs"),
            "pairs_degenerate": srev.get("pairs_degenerate"),
            "pairs_with_placement_freedom": srev.get("pairs_with_placement_freedom"),
            "pairs_with_seed_variation": srev.get("pairs_with_seed_variation"),
            "max_delta_spread_over_non_degenerate_pairs": srev.get(
                "max_delta_spread_over_non_degenerate_pairs"
            ),
        }
        if decision.startswith("keep S") and seed_evidence_ok:
            g.check(
                "G15e",
                "S per §18.2 revision decision (raise S or keep S = 10)",
                True,
                srev_evidence,
                note="was NOT_RUN while the pilot had not run; the F-8 guard requires at least one "
                     "non-degenerate pair with seed-driven variation",
            )
        elif decision.startswith("keep S"):
            g.check(
                "G15e",
                "S per §18.2 revision decision (raise S or keep S = 10)",
                False,
                srev_evidence,
                note="the §18.2 decision reads 'keep S' but no non-degenerate pair shows seed-driven "
                     "variation anywhere — the seed-collapse defect class (F-8) is back",
            )
        else:
            # The pilot produced the measurement, but §18.2's decision is not settled and must not be
            # reported as a pass — the measurer may not choose the S it will then be judged at.
            g.add(
                "G15e",
                "S per §18.2 revision decision (raise S or keep S = 10)",
                NOT_RUN,
                srev_evidence,
                f"the pilot produced the §18.2 measurement, but the decision is not settled "
                f"(decision={decision!r}); the S value needs the researcher's confirmation before 6b",
            )
        ret = asserts.get("one retained example per condition class persists on disk (design §19.3)")
        disk = log.get("disk_strategy", {})
        g.check(
            "G15f",
            "generate-evaluate-discard retains one example per condition class on disk (§19.3)",
            bool(ret and ret["passed"]),
            {
                "assertion_passed": bool(ret),
                "retained_on_disk": (ret or {}).get("detail"),
                "peak_staged_files": disk.get("peak_staged_files"),
                "peak_staged_bytes": disk.get("peak_staged_bytes"),
                "discarded_files": disk.get("discarded_files"),
                "final_stage_dir_files": disk.get("final_stage_dir_files"),
            },
        )


# -------------------------------------------------------------------------------------------- pipeline


def run_pipeline(with_anchor: bool) -> None:
    """Build every artefact the gates read (frame -> clean -> finalise -> controls [-> anchor])."""
    from . import harness

    print("[pipeline] frame build")
    frame_mod.main(["build"])
    print("[pipeline] clean runs")
    harness.main(["clean"])
    print("[pipeline] frame finalise")
    frame_mod.main(["finalise"])
    print("[pipeline] controls")
    harness.main(["controls"])
    if with_anchor:
        print("[pipeline] released-group anchor")
        harness.main(["anchor"])


# -------------------------------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 6 pilot-harness assertion suite")
    parser.add_argument("--pipeline", action="store_true", help="build the artefacts first")
    parser.add_argument("--with-anchor", action="store_true", help="also run the released-group anchor")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    paths.enable_utf8_console()

    if args.pipeline:
        run_pipeline(args.with_anchor)

    pilot = paths.results_dir(create=False)
    g = Gates()

    pre_path = pilot / "frame_pre_clean.json"
    frozen_path = pilot / "frozen_frame.json"
    clean_path = pilot / "clean_runs.json"
    controls_path = pilot / "controls.json"

    gate_g0_csv_format(g)
    gate_g1_graph(g)
    gate_g10_exposure_units(g)
    gate_g13_raw_integrity(g)
    gate_g14_benchmark(g)
    gate_g18_seed_policy(g)
    gate_g19_decided_exposure(g)
    gate_g20_node_audit(g)

    if pre_path.exists():
        pre = _read_json(pre_path)
        gate_g2_frame_structure(g, pre)
    else:
        g.add("G2", "frame structure gates", NOT_RUN, None, f"{pre_path.name} not found")

    if frozen_path.exists() and pre_path.exists():
        frozen = _read_json(frozen_path)
        built = frame_mod.build_frame(verbose=False)
        gate_g3_primary_population(g, frozen, built["pair_records"])
        gate_g4_clean_distribution(g, frozen)
    else:
        g.add("G3", "primary-population gates", NOT_RUN, None, f"{frozen_path.name} not found")
        g.add("G4", "clean-distribution gates", NOT_RUN, None, "frozen frame not found")

    if clean_path.exists() and frozen_path.exists():
        clean = _read_json(clean_path)
        frozen = _read_json(frozen_path)
        gate_g5_s18(g, frozen, clean)
        if controls_path.exists():
            gate_g6_s17(g, clean, _read_json(controls_path))
        else:
            g.add("G6", "S-17 gates", NOT_RUN, None, "controls.json not found")
    else:
        g.add("G5", "S-18 gates", NOT_RUN, None, "clean_runs.json or frozen frame not found")
        g.add("G6", "S-17 gates", NOT_RUN, None, "clean_runs.json not found")

    if controls_path.exists():
        controls = _read_json(controls_path)
        gate_g7_s13(g, controls)
        gate_g8_s1(g, controls)
        gate_g9_s2(g, controls)
        gate_g11_s15(g, controls)
        gate_g12_k_checks(g)
        gate_g16_determinism(g)
        gate_g17_s16(g, controls)
    else:
        for gate, title in (
            ("G7", "S-13 gates"),
            ("G8", "S-1 gates"),
            ("G9", "S-2 gates"),
            ("G11", "S-15 gates"),
            ("G12", "K-1…K-3 gates"),
            ("G16", "S-9 determinism gate"),
            ("G17", "S-16 F1-vs-dropout control gates"),
        ):
            g.add(gate, title, NOT_RUN, None, "controls.json not found")

    gate_g15(g, _read_json(controls_path) if controls_path.exists() else {})
    gate_g21_approval(g)
    gate_g22_pilot_plan(g)
    gate_g23_seed_rederivation(g)
    gate_g24_seed_serialisation(g)
    gate_g24d_seed_exactness_controls(g)
    gate_g25_stage6b_plan(g)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "bench_head_commit": paths.benchmark_status()["head"],
        "scope": "Stage 6a pilot-harness validation — no main sweep, no position analysis, no hypothesis test",
        "summary": {
            "total": len(g.items),
            "passed": sum(1 for i in g.items if i["status"] == PASS),
            "failed": len(g.failed),
            "not_run": len(g.not_run),
        },
        "gates": g.items,
    }
    out_path = Path(args.out) if args.out else pilot / "selfcheck_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1), encoding="utf-8")

    for item in g.items:
        mark = {"PASS": "PASS", "FAIL": "FAIL", "NOT_RUN": "SKIP"}[item["status"]]
        print(f"  [{mark}] {item['gate']:5s} {item['title']}")
        if item["status"] == FAIL:
            print(f"         evidence: {json.dumps(item['evidence'])[:300]}")
        elif item["status"] == NOT_RUN and item["note"]:
            print(f"         note: {item['note']}")
    s = report["summary"]
    print(f"\n{s['passed']}/{s['total']} gates passed | {s['failed']} failed | {s['not_run']} not run")
    print(f"-> {out_path}")
    return 1 if s["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
