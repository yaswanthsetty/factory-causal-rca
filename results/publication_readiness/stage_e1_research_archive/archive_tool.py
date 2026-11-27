#!/usr/bin/env python3
"""Stage E1 — build and verify the immutable research archive.

The archive is a byte-for-byte copy of every retained artefact the measurement-validity paper
depends on, plus the benchmark configuration and the derived tables. It is deterministic:
the same sources produce the same relative paths and the same manifest.

Subcommands
-----------
build   copy sources into results/publication_readiness/research_archive/ (refuses to overwrite)
verify  compare file hashes, counts and sizes; --archive-only verifies an exported copy
trace   rebuild the primary population from the ARCHIVE ONLY (2,316 conditions, 193 pairs,
        59 non-cause pairs), re-derive AP@3 / Prec@3 from the retained prediction lists and
        check the strata and mechanism fields against the archived derived tables

No model is executed and no frozen output is modified.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
ARCHIVE = PROJECT / "results" / "publication_readiness" / "research_archive"

# label -> package name used in the derived tables
LABEL_TO_PACKAGE = {
    "TOTAL_observation_loss": "TOTAL",
    "WINDOWED_seeded_random": "seeded",
    "WINDOWED_recency_targeted": "recency",
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def work_dir() -> Path:
    return Path(os.environ.get("TEMP", "/tmp")) / "stage6_stage" / "work"


def flat(name: str) -> str:
    """Deterministic flat archive name for a repository-relative source path."""
    return name.replace("/", "__")


def spec():
    """(category, source path, note) — archive subdirectory is the category."""
    w = work_dir()
    r = PROJECT
    items = []

    # ---- retained outputs: 192 batches + the control block --------------------------------
    for f in sorted(w.glob("results_main_b*.json")):
        items.append(("raw_predictions", f,
                      "per-job record: ranked prediction + clean_prediction lists, ap3, prec3, "
                      "clean_ap3, exposure and mechanism fields"))
    if (w / "results_main_control.json").exists():
        items.append(("raw_predictions", w / "results_main_control.json",
                      "control-block records (S1_noop, S13_unchanged_input): negative and "
                      "invariance controls"))
    for f in sorted(w.glob("jobs_main_b*.json")):
        items.append(("job_records", f,
                      "job payload: job_id, true_vars (ground-truth cause set), run_id, target, "
                      "diagnosis_at, mode, staged and clean CSV paths"))
    if (w / "jobs_main_control.json").exists():
        items.append(("job_records", w / "jobs_main_control.json",
                      "control-block jobs (S1_noop, S13_unchanged_input)"))

    # ---- original ground truth -------------------------------------------------------------
    for f in sorted((r / "data/raw/dig_twin").glob("*/exp_*/*_description.json")):
        rel = f.relative_to(r / "data/raw/dig_twin").as_posix().replace("/", "__")
        items.append(("ground_truth", f,
                      f"original scenario annotation ({rel}): manipulatedVars, diagnoses, alarms, "
                      "expected/instead failure"))
    for f in sorted((r / "data/raw/dig_twin").glob("*/exp_*/run_*/causes.json")):
        rel = f.relative_to(r / "data/raw/dig_twin").as_posix().replace("/", "__")
        items.append(("ground_truth", f, f"per-run timing metadata ({rel})"))

    # ---- benchmark configuration and run spine ---------------------------------------------
    for name, note in [
        ("results/stage6/pilot/frozen_frame.json",
         "the frozen frame: runs, manipulated_vars, clean scores"),
        ("results/stage6/pilot/frame_primary_pairs.csv", "the 193 frozen primary pairs"),
        ("results/stage6/pilot/frame_t1_pairs.csv", "all T1 pair records with status and exclusions"),
        ("results/stage6/main/analysis_2026-11-03/exclusions.csv",
         "the 57 live-T1 exclusions (36 floor + 21 E-9)"),
        ("results/stage6/main/stage6c_design_audit_2026-11-03/design_matrix.csv",
         "6C design matrix (input of complete_reporting.py)"),
        ("results/stage6/main/stage6b_plan.json", "the planned workload (2,696 pairs / 37,492 conditions)"),
        ("results/stage6/main/stage6b_log.json", "the executed sweep log"),
        ("results/stage6/main/stage6b_conditions.csv",
         "canonical condition spine: 32,121 intervention rows, exact seeds"),
        ("configs/stage6_seed_policy.yaml", "seed policy (BENCHMARK_SEED = 42)"),
        ("data/raw/expert_graph/expert_graph.gml", "expert graph used by the benchmark"),
        ("data/raw/expert_graph/all_nodes.csv", "expert graph node table"),
        ("data/raw/expert_graph/all_edges.csv", "expert graph edge records"),
        ("data/raw/README_DATASET.md", "dataset provenance and licence"),
        ("requirements.txt", "project dependency pins"),
        ("environment.yml", "conda/mamba equivalent of the project stack"),
        ("ENVIRONMENT.md", "environment record and dataset checksum"),
    ]:
        p = r / name
        if p.exists():
            items.append(("benchmark_configuration", p, note))

    # ---- derived outputs --------------------------------------------------------------------
    derived = [
        # Stage 6B primary descriptive analysis
        ("results/stage6/main/analysis_2026-11-03/primary_conditions.csv", "the 2,316 primary conditions"),
        ("results/stage6/main/analysis_2026-11-03/primary_pairs.csv", "the 193 primary pairs"),
        ("results/stage6/main/analysis_2026-11-03/summary.json", "6B descriptive summary"),
        ("results/stage6/main/analysis_2026-11-03/node_level.csv", "per-node means"),
        ("results/stage6/main/analysis_2026-11-03/delta_histogram.csv", "Δ histogram by package"),
        ("results/stage6/main/analysis_2026-11-03/STAGE6B_PRIMARY_DESCRIPTIVE_ANALYSIS.md",
         "6B descriptive analysis report"),
        ("results/stage6/main/analysis_2026-11-03/analyze_attempt3.py", "reproduction script: 6B primary analysis"),
        # Stage A reporting completion
        ("results/stage6/main/reporting_completion_2026-11-04/prec3_conditions.csv", "Prec@3 recovery, 2,316 rows"),
        ("results/stage6/main/reporting_completion_2026-11-04/prec3_crosstab.csv",
         "demotion/ejection crosstab (AP@3 × Prec@3)"),
        ("results/stage6/main/reporting_completion_2026-11-04/prec3_summary.csv", "Prec@3 by package"),
        ("results/stage6/main/reporting_completion_2026-11-04/prec3_by_node.csv", "Prec@3 by node"),
        ("results/stage6/main/reporting_completion_2026-11-04/summary.json", "the 27 reporting requirements"),
        ("results/stage6/main/reporting_completion_2026-11-04/FROZEN_REPORTING_COMPLETION_REPORT.md",
         "reporting-completion report"),
        ("results/stage6/main/reporting_completion_2026-11-04/REPORTING_TRACEABILITY_MATRIX.csv",
         "requirement -> evidence matrix"),
        ("results/stage6/main/reporting_completion_2026-11-04/AGGREGATE_LABEL_CORRECTION.md",
         "the 0.108004 -> 0.024209 label correction"),
        ("results/stage6/main/reporting_completion_2026-11-04/aggregate_label_check.json",
         "machine-readable label check"),
        ("results/stage6/main/reporting_completion_2026-11-04/c16_position_paircounts.csv",
         "C-16 position pair counts"),
        ("results/stage6/main/reporting_completion_2026-11-04/diagnostics_17_3.csv", "§17.3 diagnostics"),
        ("results/stage6/main/reporting_completion_2026-11-04/exposure_distribution.csv",
         "artefact-exposure distribution"),
        ("results/stage6/main/reporting_completion_2026-11-04/exposure_summary.csv", "exposure summary"),
        ("results/stage6/main/reporting_completion_2026-11-04/fi0_aggregate.csv", "FI0 aggregate"),
        ("results/stage6/main/reporting_completion_2026-11-04/p1_robustness_excluding_outlier.csv",
         "P1 robustness excluding the outlier"),
        ("results/stage6/main/reporting_completion_2026-11-04/per_node_fi0_comparison.csv",
         "per-node FI0 comparison"),
        ("results/stage6/main/reporting_completion_2026-11-04/position_fi0_supplementary.csv",
         "position FI0 supplementary"),
        ("results/stage6/main/reporting_completion_2026-11-04/scenario_factor.csv", "scenario factor"),
        ("results/stage6/main/reporting_completion_2026-11-04/seed_spread_by_node.csv", "seed spread by node"),
        ("results/stage6/main/reporting_completion_2026-11-04/sensitivity_measures_theta.csv",
         "four pre-selected sensitivity measures"),
        ("results/stage6/main/reporting_completion_2026-11-04/theta_tie_sensitivity.csv",
         "tie sensitivity of θ"),
        ("results/stage6/main/reporting_completion_2026-11-04/provenance_work_dir.json",
         "work-dir provenance (path, size, hash) at reporting time"),
        ("results/stage6/main/reporting_completion_2026-11-04/complete_reporting.py",
         "reproduction script: reporting completion"),
        # Stage 6C descriptive
        ("results/stage6/main/stage6c_descriptive_2026-11-04/STAGE6C_DESCRIPTIVE_REPORT.md", "6C report"),
        ("results/stage6/main/stage6c_descriptive_2026-11-04/associations.csv", "6C θ table"),
        ("results/stage6/main/stage6c_descriptive_2026-11-04/pair_means.csv", "6C pair means"),
        ("results/stage6/main/stage6c_descriptive_2026-11-04/node_means.csv", "6C node means"),
        ("results/stage6/main/stage6c_descriptive_2026-11-04/denominators.csv", "6C denominators"),
        ("results/stage6/main/stage6c_descriptive_2026-11-04/summary.json", "6C summary"),
        ("results/stage6/main/stage6c_descriptive_2026-11-04/STAGE6C_AMENDED_SPECIFICATION.md",
         "6C amended specification"),
        ("results/stage6/main/stage6c_descriptive_2026-11-04/STAGE6C_DOCUMENTATION_CORRECTIONS.md",
         "6C documentation corrections"),
        ("results/stage6/main/stage6c_descriptive_2026-11-04/prog_name_lineno_comparison.csv",
         "Prog_Name_LineNo comparison"),
        ("results/stage6/main/stage6c_descriptive_2026-11-04/analyze_stage6c.py",
         "reproduction script: 6C descriptive analysis"),
        # execution and validation records
        ("results/stage6/main/execution_2026-11-03/STAGE6B_ATTEMPT3_EXECUTION_REPORT.md",
         "attempt-3 execution report"),
        ("results/stage6/main/execution_2026-11-03/attempt_metadata.json", "attempt-3 metadata"),
        ("results/stage6/main/execution_2026-11-03/g24_gates_after_attempt3.json",
         "G24 gate results after attempt 3"),
        ("results/stage6/main/execution_2026-11-03/prelaunch_checks.txt", "pre-launch checks"),
        ("results/stage6/main/validation_2026-11-03/STAGE6B_ATTEMPT3_VALIDATION_REPORT.md",
         "attempt-3 validation report"),
        ("results/stage6/main/validation_2026-11-03/validation_results.json", "validation results (13/13)"),
        ("results/stage6/main/validation_2026-11-03/validate_attempt3.py",
         "reproduction script: attempt-3 validation"),
        ("results/stage6/main/attempt3_evidence/console.log", "attempt-3 console log"),
        ("results/stage6/main/attempt3_evidence/launcher.jsonl", "attempt-3 launcher log"),
        ("results/stage6/main/attempt3_evidence/monitor.jsonl", "attempt-3 resource monitor"),
        # Stage C1
        ("results/publication_readiness/stage_c1_metric_investigation/METRIC_INVESTIGATION_REPORT.md",
         "C1 report"),
        ("results/publication_readiness/stage_c1_metric_investigation/METRIC_DEFINITIONS.md",
         "C1 metric definitions (AP@3, Prec@3, candidates)"),
        ("results/publication_readiness/stage_c1_metric_investigation/VERIFICATION.md", "C1 verification"),
        ("results/publication_readiness/stage_c1_metric_investigation/METRIC_COMPARISON.csv", "C1 comparison"),
        ("results/publication_readiness/stage_c1_metric_investigation/metrics_per_condition.csv",
         "C1 per-condition metrics"),
        ("results/publication_readiness/stage_c1_metric_investigation/metric_summary.csv", "C1 metric summary"),
        ("results/publication_readiness/stage_c1_metric_investigation/metric_sign_agreement.csv",
         "C1 sign agreement"),
        ("results/publication_readiness/stage_c1_metric_investigation/metric_pair_means.csv",
         "C1 pair means"),
        ("results/publication_readiness/stage_c1_metric_investigation/metric_by_package.csv",
         "C1 by package"),
        ("results/publication_readiness/stage_c1_metric_investigation/metric_by_population.csv",
         "C1 by population"),
        ("results/publication_readiness/stage_c1_metric_investigation/metric_by_target_truth.csv",
         "C1 by target truth"),
        ("results/publication_readiness/stage_c1_metric_investigation/metric_resolution.csv", "C1 resolution"),
        ("results/publication_readiness/stage_c1_metric_investigation/metric_inventory.json", "C1 inventory"),
        ("results/publication_readiness/stage_c1_metric_investigation/metrics_floor_pairs_supplementary.csv",
         "C1 supplementary floor-pair table"),
        ("results/publication_readiness/stage_c1_metric_investigation/verification.json", "C1 verification.json"),
        ("results/publication_readiness/stage_c1_metric_investigation/metric_investigation.py",
         "reproduction script: C1 metric investigation"),
        # Stage C2
        ("results/publication_readiness/stage_c2_target_truth_audit/TARGET_TRUTH_VALIDITY_REPORT.md",
         "C2 report"),
        ("results/publication_readiness/stage_c2_target_truth_audit/MECHANISM_ANALYSIS.md",
         "C2 mechanism report"),
        ("results/publication_readiness/stage_c2_target_truth_audit/CAUSE_NONCAUSE_DECOMPOSITION.csv",
         "C2 central table (cause/non-cause x ceiling/interior x package)"),
        ("results/publication_readiness/stage_c2_target_truth_audit/mechanism_analysis.csv",
         "C2 mechanism table"),
        ("results/publication_readiness/stage_c2_target_truth_audit/mechanism_summary.json",
         "C2 mechanism summary"),
        ("results/publication_readiness/stage_c2_target_truth_audit/TARGET_TRUTH_PROVENANCE.csv",
         "C2 provenance at every hop"),
        ("results/publication_readiness/stage_c2_target_truth_audit/CLAIM_REASSESSMENT.csv",
         "C2 claim reassessment"),
        ("results/publication_readiness/stage_c2_target_truth_audit/provenance_checks.json",
         "C2 provenance checks"),
        ("results/publication_readiness/stage_c2_target_truth_audit/reconstruction.json",
         "C2 reconstruction"),
        ("results/publication_readiness/stage_c2_target_truth_audit/verification.json",
         "C2 verification (2,316 / 193 / 1,608 / 708)"),
        ("results/publication_readiness/stage_c2_target_truth_audit/target_truth_audit.py",
         "reproduction script: C2 target-truth audit"),
    ]
    for name, note in derived:
        p = r / name
        if p.exists():
            items.append(("derived_outputs", p, note))
    return items


def build() -> int:
    if ARCHIVE.exists() and any(ARCHIVE.iterdir()):
        print("REFUSED: archive exists and is non-empty:", ARCHIVE)
        return 2
    rows = []
    seen = set()
    for cat, src, note in spec():
        if cat == "ground_truth":
            rel = f"{cat}/{flat(src.relative_to(PROJECT / 'data/raw/dig_twin').as_posix())}"
        elif PROJECT in src.parents:
            rel = f"{cat}/{src.parent.name}__{src.name}"
        else:
            rel = f"{cat}/{src.name}"
        if rel in seen:
            print("DUPLICATE ARCHIVE PATH:", rel)
            return 3
        seen.add(rel)
        dst = ARCHIVE / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        s, d = sha256(src), sha256(dst)
        if s != d:
            print("HASH MISMATCH DURING BUILD:", src)
            return 3
        rows.append([cat, src.as_posix(), rel, src.stat().st_size, s, note])
    mans = ARCHIVE / "manifests"
    mans.mkdir(parents=True, exist_ok=True)
    with (mans / "ARCHIVE_MANIFEST.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["category", "original_source_location", "archive_relative_path",
                    "size_bytes", "sha256", "note"])
        w.writerows(rows)
    summary = {
        "files": len(rows),
        "bytes": sum(r[3] for r in rows),
        "by_category": {},
        "built_from": str(work_dir()),
        "built_from_exists": work_dir().exists(),
    }
    for r in rows:
        c = summary["by_category"].setdefault(r[0], {"files": 0, "bytes": 0})
        c["files"] += 1
        c["bytes"] += r[3]
    (mans / "archive_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def verify(archive: Path = ARCHIVE, archive_only: bool = False) -> int:
    archive = archive.resolve()
    man = archive / "manifests" / "ARCHIVE_MANIFEST.csv"
    if not man.exists():
        print("no manifest at", man)
        return 2
    with man.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    relative_paths = [r["archive_relative_path"] for r in rows]
    if (not rows or len(set(relative_paths)) != len(rows)
            or any(Path(name).is_absolute() or not (archive / name).resolve().is_relative_to(archive)
                   for name in relative_paths)):
        print("Archive manifest has empty, duplicate, or out-of-archive entries")
        return 2
    bad_hash, missing, size_bad, src_missing = [], [], [], []
    for r in rows:
        dst = archive / r["archive_relative_path"]
        src = Path(r["original_source_location"])
        if not dst.exists():
            missing.append(r["archive_relative_path"])
            continue
        if sha256(dst) != r["sha256"]:
            bad_hash.append(r["archive_relative_path"])
        if dst.stat().st_size != int(r["size_bytes"]):
            size_bad.append(r["archive_relative_path"])
        if archive_only:
            continue
        if not src.exists():
            src_missing.append(str(src))
        elif sha256(src) != r["sha256"]:
            bad_hash.append("SOURCE:" + str(src))
    total = sum(int(r["size_bytes"]) for r in rows)
    allowed = set(relative_paths)
    extra = [p.relative_to(archive).as_posix() for p in archive.rglob("*")
             if p.is_file() and p.relative_to(archive).as_posix() not in allowed
             and not p.relative_to(archive).as_posix().startswith("manifests/")]
    cats = {}
    for r in rows:
        c = cats.setdefault(r["category"], {"files": 0, "bytes": 0})
        c["files"] += 1
        c["bytes"] += int(r["size_bytes"])
    summary_path = archive / "manifests" / "archive_summary.json"
    summary_ok = False if archive_only else None
    if summary_path.exists():
        s = json.loads(summary_path.read_text(encoding="utf-8"))
        summary_ok = s["files"] == len(rows) and s["bytes"] == total and s["by_category"] == cats
    out = {"manifest_rows": len(rows), "manifest_bytes": total, "by_category": cats,
           "missing_in_archive": missing, "hash_mismatches": bad_hash,
           "size_mismatches": size_bad, "source_missing": None if archive_only else src_missing,
           "unexpected_archive_files": extra, "summary_matches": summary_ok,
           "ok": not (missing or bad_hash or size_bad or src_missing or extra) and summary_ok is not False}
    print(json.dumps(out, indent=2))
    return 0 if out["ok"] else 1


# ------------------------------------------------------------------ trace helpers
def ap_at_k(y_true, y_pred, k=3):
    """Released calculate_apk: hits/i accumulated, divided by min(n_true, k)."""
    truth = list(y_true)
    n_true = len(truth)
    cut = min(len(y_pred), k)
    hits, score = 0, 0.0
    for i, item in enumerate(y_pred[:cut], start=1):
        if item in truth:
            hits += 1
            score += hits / i
            truth.remove(item)
    return score / min(n_true, k) if n_true else 0.0


def prec_at_3(y_true, y_pred):
    """Released get_in_k_counters(...)['in_3']: all truths within min(len(pred), n_true+2)."""
    limit = min(len(y_pred), len(y_true) + 2)
    return 1 if set(y_true).issubset(set(y_pred[:limit])) else 0


def read_csv(p: Path) -> list[dict]:
    with p.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def trace() -> int:
    """Rebuild the primary population from the archive only."""
    frame = read_csv(ARCHIVE / "benchmark_configuration" / "pilot__frame_primary_pairs.csv")
    keys = {(r["run_id"], r["node"]) for r in frame}
    conditions = read_csv(ARCHIVE / "benchmark_configuration" / "main__stage6b_conditions.csv")
    rows = [r for r in conditions if (r["run_id"], r["target"]) in keys]

    jobs = {}
    for f in sorted((ARCHIVE / "job_records").glob("jobs_main_b*.json")):
        for j in json.loads(f.read_text(encoding="utf-8"))["jobs"]:
            jobs[j["job_id"]] = j
    results = {}
    for f in sorted((ARCHIVE / "raw_predictions").glob("results_main_b*.json")):
        for rec in json.loads(f.read_text(encoding="utf-8"))["results"]:
            results[rec["job_id"]] = rec

    def job_id_for(r):
        base = f"{r['class']}::{r['run_id']}::{r['target']}"
        if r["class"] == "WINDOWED_seeded_random":
            return f"{base}::k{int(float(r['seed_index']))}"
        if base in jobs:
            return base
        return f"{base}::k0"

    missing_job, missing_res, field_mismatch = [], [], []
    ap3_bad, clean_ap3_bad, prec_bad = [], [], []
    no_lists = []
    noncause_pairs, noncause_rows = set(), 0
    strata = {}
    pred_len_sum = 0
    seen_job_ids = set()
    for r in rows:
        jid = job_id_for(r)
        seen_job_ids.add(jid)
        j, rec = jobs.get(jid), results.get(jid)
        if j is None:
            missing_job.append(jid)
            continue
        if rec is None:
            missing_res.append(jid)
            continue
        if (j["run_id"], j["target"], j["label"]) != (r["run_id"], r["target"], r["class"]):
            field_mismatch.append(jid)
        ap3 = ap_at_k(j["true_vars"], rec["prediction"], 3)
        clean_ap3 = ap_at_k(j["true_vars"], rec["clean_prediction"], 3)
        if abs(ap3 - float(r["AP3"])) > 1e-9 or abs(ap3 - float(rec["ap3"])) > 1e-9:
            ap3_bad.append(jid)
        if abs(clean_ap3 - float(r["clean_AP3"])) > 1e-9 or abs(clean_ap3 - float(rec["clean_ap3"])) > 1e-9:
            clean_ap3_bad.append(jid)
        p = prec_at_3(j["true_vars"], rec["prediction"])
        if p != int(float(rec["prec3"])):
            prec_bad.append(jid)
        if not rec.get("prediction") or not rec.get("clean_prediction"):
            no_lists.append(jid)
        pred_len_sum += len(rec["prediction"])
        is_cause = r["target"] in j["true_vars"]
        if not is_cause:
            noncause_pairs.add((r["run_id"], r["target"]))
            noncause_rows += 1
        status = "ceiling" if float(r["clean_AP3"]) == 1.0 else (
            "interior" if 0.0 < float(r["clean_AP3"]) < 1.0 else "floor")
        cell = strata.setdefault(("cause" if is_cause else "noncause", status),
                                 {"rows": 0, "pairs": set(), "deltas": []})
        cell["rows"] += 1
        cell["pairs"].add((r["run_id"], r["target"]))
        cell["deltas"].append(float(r["delta"]))

    per_pair = {}
    for r in rows:
        key = (r["run_id"], r["target"])
        per_pair[key] = per_pair.get(key, 0) + 1

    # archived derived tables, for cross-checks
    c2 = read_csv(ARCHIVE / "derived_outputs" /
                  "stage_c2_target_truth_audit__CAUSE_NONCAUSE_DECOMPOSITION.csv")
    c2_all = {(int(x["target_is_truth"]), x["status"]): x for x in c2 if x["package"] == "all"}
    strata_check = {}
    for (kind, status), cell in strata.items():
        ref = c2_all.get((1 if kind == "cause" else 0, status))
        mean = sum(cell["deltas"]) / len(cell["deltas"])
        strata_check[f"{kind}|{status}"] = {
            "rows": cell["rows"], "pairs": len(cell["pairs"]),
            "delta_mean": round(mean, 6),
            "c2_rows": int(ref["n_conditions"]) if ref else None,
            "c2_delta_mean": float(ref["delta_mean"]) if ref else None,
            "rows_match": (int(ref["n_conditions"]) == cell["rows"]) if ref else None,
            "mean_match": (abs(float(ref["delta_mean"]) - mean) < 1e-6) if ref else None,
        }

    prec3 = read_csv(ARCHIVE / "derived_outputs" /
                     "reporting_completion_2026-11-04__prec3_conditions.csv")
    prec3_by_key = {x["job_id"]: x for x in prec3}
    prec_table_mismatch = 0
    prec_table_missing = 0
    prec_table_clean_mismatch = 0
    for r in rows:
        jid = job_id_for(r)
        rec = results.get(jid)
        if rec is None:
            continue
        row = prec3_by_key.get(jid)
        if row is None:
            prec_table_missing += 1
        else:
            if int(float(row["prec3"])) != int(float(rec["prec3"])):
                prec_table_mismatch += 1
            cp = prec_at_3(jobs[jid]["true_vars"], rec["clean_prediction"])
            if int(float(row["clean_prec3"])) != cp:
                prec_table_clean_mismatch += 1

    controls = {lab: sum(1 for j in jobs.values() if j["label"] == lab)
                for lab in ("S1_noop", "S13_unchanged_input")}

    out = {
        "archive_root": ARCHIVE.as_posix(),
        "sources_read": {"frame_pairs": len(frame), "conditions_rows": len(conditions),
                         "job_records": len(jobs), "result_records": len(results)},
        "primary_conditions": len(rows),
        "primary_pairs": len(per_pair),
        "conditions_per_pair": {str(k): v for k, v in sorted(
            {v: sum(1 for x in per_pair.values() if x == v) for v in set(per_pair.values())}.items())},
        "noncause_pairs": len(noncause_pairs),
        "noncause_conditions": noncause_rows,
        "cause_conditions": len(rows) - noncause_rows,
        "strata": strata_check,
        "mechanism_lists": {"conditions_with_both_lists": len(rows) - len(no_lists),
                           "missing_lists": no_lists[:5],
                           "mean_prediction_list_length": round(pred_len_sum / max(1, len(rows) - len(no_lists)), 3)},
        "recomputation": {"ap3_mismatches": len(ap3_bad), "clean_ap3_mismatches": len(clean_ap3_bad),
                          "prec3_mismatches": len(prec_bad),
                          "prec3_table_mismatches": prec_table_mismatch,
                          "prec3_table_clean_mismatches": prec_table_clean_mismatch,
                          "prec3_table_missing": prec_table_missing},
        "trace_links": {"missing_job_records": len(missing_job), "missing_result_records": len(missing_res),
                        "field_mismatches": len(field_mismatch),
                        "distinct_job_ids_used": len(seen_job_ids)},
        "control_records": controls,
        "assertions": {
            "conditions_2316": len(rows) == 2316,
            "pairs_193": len(per_pair) == 193,
            "twelve_conditions_per_pair": all(v == 12 for v in per_pair.values()),
            "noncause_pairs_59": len(noncause_pairs) == 59,
            "noncause_conditions_708": noncause_rows == 708,
            "every_condition_has_job": not missing_job,
            "every_condition_has_result": not missing_res,
            "no_field_mismatch": not field_mismatch,
            "ap3_recomputed_exactly": not ap3_bad,
            "clean_ap3_recomputed_exactly": not clean_ap3_bad,
            "prec3_recomputed_exactly": not prec_bad,
            "prec3_table_agrees": not prec_table_mismatch and not prec_table_missing
                                 and not prec_table_clean_mismatch,
            "all_prediction_lists_preserved": not no_lists,
            "strata_match_c2": all(v["rows_match"] and v["mean_match"] for v in strata_check.values()),
            "four_strata_present": len(strata) == 4,
            "controls_present": controls["S1_noop"] > 0 and controls["S13_unchanged_input"] > 0,
        },
    }
    (ARCHIVE / "manifests" / "TRACE_REPORT.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0 if all(out["assertions"].values()) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["build", "verify", "trace"])
    ap.add_argument("--archive", type=Path, help="location of an evidence copy for verification")
    ap.add_argument("--archive-only", action="store_true", help="verify without reading the original source paths")
    a = ap.parse_args()
    if a.command == "verify":
        return verify(a.archive or ARCHIVE, a.archive_only)
    if a.archive or a.archive_only:
        ap.error("--archive and --archive-only apply only to verify")
    return {"build": build, "trace": trace}[a.command]()


if __name__ == "__main__":
    sys.exit(main())
