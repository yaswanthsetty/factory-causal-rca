"""Benchmark-side runner — executes INSIDE the benchmark's Python 3.10 environment.

This is **project code** (design §16.2 S-17: "the assertion lives in the project's own evaluation
wrapper, never in the released benchmark"). It calls only released *library* functions; it never runs a
released `__main__` block, never writes inside the checkout, and never patches, wraps or monkey-patches a
released function (S-10).

Run it with the benchmark interpreter::

    %TEMP%/causrca_bench/.venv310/Scripts/python.exe src/stage6/bench_runner.py per-run \\
        --jobs <jobs.json> --out <results.json>

Sub-commands
------------
``per-run``        evaluate a list of jobs (each: one CSV + optional clean CSV for the same run),
                   with the S-17 mode guard, the S-18 active-alarm invariant, the released metric
                   helpers and the §17.6 artefact-exposure fields.
``released-group`` call the *released* ``evaluate_unsupervised_rca_model`` on one real dataset group in
                   ``full`` mode — an independent cross-check of the harness's own route (design §17.1's
                   clean-value anchor).

The released call chain the S-17 guard binds to::

    eval/rca/rca_eval.py:  if mode != 'sub': rel_nodes = None
    unsupervised_rca_models.CausalPrioTimeRecencyRCA.predict(dataset_csv_path, diagnosis_time,
                                                              relevant_nodes)
        prio1 = time_recency.predict(..., filtered_nodes)
        prio2 = time_recency.predict(..., causal_nodes)
        prio3 = time_recency.predict(..., relevant_nodes)      # <-- the tail tier IS relevant_nodes
    unsupervised_rca_models.TimeRecency_BaselineUnsupervisedRCA.predict(...)
        dataset_df = utils.load_dataset_csv_to_df(csv_path, limit_nodes_to=relevant_nodes)
        last_state = rcacom.limit_dataset_to_diagnosis_state(dataset_df, diagnosis_time)
                     # = filtered.groupby('node').last()   (canonical node-label order, sort=True)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# The §17.6 exposure diagnostic is single-sourced in the project package: the same definition is used
# wherever a prediction pair is compared, so "foreign reordering" cannot drift between code paths.
from src.stage6 import exposure as exposure_mod  # noqa: E402


class ModeGuardError(AssertionError):
    """S-17 failure: the evaluation is not in the approved configuration."""


def _load_helpers(bench_root: Path):
    """Import the released helpers module from its absolute path (no package/name assumptions)."""
    path = bench_root / "eval" / "rca" / "helpers_rca_eval.py"
    spec = importlib.util.spec_from_file_location("helpers_rca_eval", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_released(bench_root: Path):
    """Import the released library modules, with the checkout root on `sys.path`."""
    sys.path.insert(0, str(bench_root))
    from causrca.rca_models.unsupervised_rca_models import CausalPrioTimeRecencyRCA  # noqa: PLC0415
    from causrca.utils.utils import load_dataset_csv_to_df  # noqa: PLC0415

    return CausalPrioTimeRecencyRCA, load_dataset_csv_to_df


# ------------------------------------------------------------------------------------- the guards


def active_alarm_rows(load_dataset_csv_to_df, csv_path: str, diagnosis_at: float):
    """The released `last_state` view, and the active-alarm test it uses (`type=='Alarm' & value=='True'`)."""
    df = load_dataset_csv_to_df(csv_path, None)
    last_state = df[df["time_s"] <= diagnosis_at].groupby("node").last().reset_index()
    alarms = last_state[last_state["type"] == "Alarm"]
    active = alarms[alarms["value"] == "True"]
    return last_state, active, alarms


def s18_guard(load_dataset_csv_to_df, csv_path: str, diagnosis_at: float, graph_nodes: set[str]) -> dict:
    """S-18: every in-frame run has ≥ 1 active alarm at `diagnosis_at` (Amendment A1, MINOR-4).

    Without one, `__get_relevant_nodes_by_causal_structure` falls back to *all* observed nodes, which is
    a different experiment.
    """
    last_state, active, alarms = active_alarm_rows(load_dataset_csv_to_df, csv_path, diagnosis_at)
    active_in_graph = [n for n in active["node"].tolist() if n in graph_nodes]
    ok = len(active_in_graph) >= 1
    return {
        "s18_ok": ok,
        "n_alarm_rows_in_last_state": int(len(alarms)),
        "n_active_alarms": int(len(active)),
        "n_active_alarms_in_graph": len(active_in_graph),
        "active_alarm_nodes": sorted(active_in_graph),
        "would_fall_back_to_all_nodes": bool(len(active) == 0),
        "last_state_nodes": int(last_state["node"].nunique()),
    }


def s17_guard(mode: str, relevant_nodes, csv_path: str, load_dataset_csv_to_df) -> dict:
    """S-17: the evaluation-mode invariant (Amendment A1, C-1).

    (1) `mode == 'full'`; (2) `relevant_nodes is None`; (3) the tail-tier candidate set equals the node
    set of the evaluated CSV. Check (3) is re-derived **without calling the model**, by loading the file
    twice (`limit_nodes_to=None` vs `limit_nodes_to=<candidate set>`).
    """
    details: dict = {"mode": mode, "relevant_nodes_is_none": relevant_nodes is None}
    failures: list[str] = []

    if mode != "full":
        failures.append(f"(1) mode is {mode!r}, not 'full'")

    if relevant_nodes is not None:
        failures.append(f"(2) relevant_nodes is not None (len={len(relevant_nodes)})")

    df_all = load_dataset_csv_to_df(csv_path, None)
    csv_nodes = set(df_all["node"].tolist())
    if relevant_nodes is None:
        df_restricted = df_all
    else:
        df_restricted = load_dataset_csv_to_df(csv_path, list(relevant_nodes))
    reachable = set(df_restricted["node"].tolist())

    details.update(
        nodes_in_csv=len(csv_nodes),
        tail_tier_candidates=len(reachable),
        tail_equals_csv=reachable == csv_nodes,
        nodes_lost_to_sub_mode=len(csv_nodes - reachable),
    )
    if reachable != csv_nodes:
        failures.append(
            f"(3) tail-tier candidate set ({len(reachable)}) != nodes in the evaluated CSV ({len(csv_nodes)})"
        )

    details["s17_ok"] = not failures
    details["s17_failures"] = failures
    if failures:
        raise ModeGuardError("S-17 evaluation-mode invariant violated: " + "; ".join(failures))
    return details


# ------------------------------------------------------------------------------- the per-run route


def evaluate_job(job: dict, model, helpers, load_dataset_csv_to_df, graph_nodes: set[str]) -> dict:
    """Evaluate one job: S-18, S-17, the released call, the released metric, and the exposure fields."""
    t0 = time.perf_counter()
    record: dict = {
        "job_id": job["job_id"],
        "label": job.get("label", "condition"),
        "run_id": job["run_id"],
        "mode": job["mode"],
        "csv": job["csv"],
    }

    # ---- S-18 first: it decides whether the run belongs in the frame at all.
    record["s18"] = s18_guard(load_dataset_csv_to_df, job["csv"], job["diagnosis_at"], graph_nodes)
    if not record["s18"]["s18_ok"]:
        record["status"] = "excluded"
        record["exclusion_reason"] = "S18_no_active_alarm"
        record["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        return record

    # ---- S-17: the released mode rule, then the guard on the arguments we are about to pass.
    relevant_nodes = None if job["mode"] != "sub" else job.get("sub_relevant_nodes")
    record["s17"] = s17_guard(job["mode"], relevant_nodes, job["csv"], load_dataset_csv_to_df)

    # ---- the released call, verbatim.
    true_vars = job["true_vars"]
    prediction = model.predict(
        dataset_csv_path=job["csv"],
        diagnosis_time=job["diagnosis_at"],
        relevant_nodes=relevant_nodes,
    )
    if not isinstance(prediction, list):
        raise TypeError(f"released predict returned {type(prediction).__name__}, expected list")

    record["prediction"] = prediction
    record["n_prediction"] = len(prediction)
    record["n_true"] = len(true_vars)
    record["ap3"] = float(helpers.calculate_apk(true_vars, prediction, 3))
    record["prec3"] = int(helpers.get_in_k_counters(true_vars, prediction, max_k=3)["in_3"])
    record["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 3)

    # ---- the paired clean value, same process / same code path (§8.3).
    if job.get("clean_csv"):
        clean_pred = model.predict(
            dataset_csv_path=job["clean_csv"],
            diagnosis_time=job["diagnosis_at"],
            relevant_nodes=relevant_nodes,
        )
        record["clean_prediction"] = clean_pred
        record["clean_ap3"] = float(helpers.calculate_apk(true_vars, clean_pred, 3))
        record["delta"] = round(record["clean_ap3"] - record["ap3"], 12)
        record["predictions_identical"] = clean_pred == prediction
        # ---- §17.6 artefact exposure (Amendment A1, C-3), single-sourced definition.
        if job.get("target"):
            record["exposure"] = exposure_mod.exposure_record(job["target"], clean_pred, prediction)
            record.update(record["exposure"])  # flattened so S-15 can check the fields directly
    record["status"] = "ok"
    return record


def run_jobs(payload: dict, bench_root: Path) -> dict:
    """Evaluate every job in one process (so clean and corrupted share the model object and code path)."""
    helpers = _load_helpers(bench_root)
    CausalPrioTimeRecencyRCA, load_dataset_csv_to_df = _load_released(bench_root)
    import networkx as nx  # noqa: PLC0415

    graph = nx.read_gml(payload["graph_gml"])
    graph_nodes = set(graph.nodes())
    model = CausalPrioTimeRecencyRCA(causal_graph=graph)

    results = []
    for job in payload["jobs"]:
        try:
            results.append(evaluate_job(job, model, helpers, load_dataset_csv_to_df, graph_nodes))
        except ModeGuardError as exc:
            # The guard fired. For a deliberate negative control we RECORD it; otherwise it is fatal.
            policy = job.get("on_guard_error", "raise")
            entry = {
                "job_id": job["job_id"],
                "label": job.get("label", "condition"),
                "run_id": job["run_id"],
                "mode": job["mode"],
                "csv": job["csv"],
                "guard_failed": True,
                "guard_error": str(exc),
                "status": "guard_failed_recorded" if policy == "record" else "guard_failed",
            }
            results.append(entry)
            if policy != "record":
                return {"results": results, "aborted_on_guard_error": job["job_id"]}
        except Exception as exc:  # noqa: BLE001 — record, never swallow silently
            results.append(
                {
                    "job_id": job["job_id"],
                    "label": job.get("label", "condition"),
                    "run_id": job["run_id"],
                    "mode": job["mode"],
                    "csv": job["csv"],
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc()[-1500:],
                }
            )
    return {"results": results, "aborted_on_guard_error": None}


# ------------------------------------------------------------------- the released group evaluator


def run_released_group(payload: dict, bench_root: Path) -> dict:
    """Call the *released* `evaluate_unsupervised_rca_model` on a real group in `full` mode.

    This is the independent cross-check of the harness's own route, and the source of the clean-value
    anchor of design §17.1 (probe `0.5735294117647058`, coolant `0.9933333333333333`,
    hydraulics `0.7378048780487805`). No corrupted file is involved and the mode is `full` only.
    """
    mode = payload.get("mode", "full")
    if mode != "full":
        raise ModeGuardError("S-17: only the approved 'full' mode may be used for the anchor cross-check")

    sys.path.insert(0, str(bench_root))
    sys.path.insert(0, str(bench_root / "eval" / "rca"))
    import importlib  # noqa: PLC0415

    import networkx as nx  # noqa: PLC0415

    rca_eval = importlib.import_module("rca_eval")
    CausalPrioTimeRecencyRCA, load_dataset_csv_to_df = _load_released(bench_root)

    graph = nx.read_gml(str(rca_eval.FULL_EXPERT_GRAPH_PATH / "expert_graph.gml"))
    model = CausalPrioTimeRecencyRCA(causal_graph=graph)

    # S-17 conditions around the released call, re-derived independently of the model.
    helpers = _load_helpers(bench_root)
    csv_to_truth, rel_nodes = helpers.load_datasets_truth_data_and_relevant_nodes(payload["group_dir"])
    effective_rel = None if mode != "sub" else rel_nodes
    guard_notes = {"mode": mode, "relevant_nodes_is_none": effective_rel is None}
    per_run_ok = 0
    for csv_path in csv_to_truth:
        df = load_dataset_csv_to_df(csv_path, None)
        if effective_rel is None:
            per_run_ok += int(set(df["node"]) == set(df["node"]))
        else:
            restricted = load_dataset_csv_to_df(csv_path, list(effective_rel))
            per_run_ok += int(set(restricted["node"]) == set(df["node"]))
    guard_notes["runs_with_tail_equal_csv"] = per_run_ok
    guard_notes["runs_evaluated"] = len(csv_to_truth)
    if guard_notes["relevant_nodes_is_none"] is not True:
        raise ModeGuardError("S-17: relevant_nodes must be None in 'full' mode")

    t0 = time.perf_counter()
    result = rca_eval.evaluate_unsupervised_rca_model(model=model, path=payload["group_dir"], mode=mode)
    elapsed = time.perf_counter() - t0
    return {
        "group": Path(payload["group_dir"]).name,
        "mode": mode,
        "s17_notes": guard_notes,
        "n_runs": len(csv_to_truth),
        "map_at_1": result.get("map_at_1"),
        "map_at_3": result.get("map_at_3"),
        "map_at_5": result.get("map_at_5"),
        "elapsed_s": round(elapsed, 3),
    }


# ---------------------------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 6 benchmark-side runner (S-17 / S-18 enforced)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_jobs = sub.add_parser("per-run", help="evaluate a job list")
    p_jobs.add_argument("--jobs", required=True)
    p_jobs.add_argument("--out", required=True)
    p_jobs.add_argument("--bench-root", required=True)

    p_group = sub.add_parser("released-group", help="run the released group evaluator in full mode")
    p_group.add_argument("--payload", required=True)
    p_group.add_argument("--out", required=True)
    p_group.add_argument("--bench-root", required=True)

    args = parser.parse_args(argv)
    bench_root = Path(args.bench_root)

    if args.command == "per-run":
        payload = json.loads(Path(args.jobs).read_text(encoding="utf-8"))
        out = run_jobs(payload, bench_root)
    else:
        payload = json.loads(Path(args.payload).read_text(encoding="utf-8"))
        out = run_released_group(payload, bench_root)

    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "results"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
