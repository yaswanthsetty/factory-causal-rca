"""Project-side orchestrator (interpreter / entry-point contract, blocker B-4).

The project interpreter (3.12.10) builds job files, stages files **outside** the benchmark checkout and
validates every returned record; the benchmark interpreter (3.10.11) evaluates. Nothing else crosses the
boundary, and no released file is written.

Sub-commands
------------
``clean``      evaluate the 100 clean runs once each (the clean-value anchor, design §8.3) and record
               `S-17` / `S-18` per run.
``anchor``     call the *released* group evaluator in `full` mode and compare with design §17.1's
               published `MAP@3` values — an independent cross-check of the harness's own route.
``controls``   build and evaluate the S-1 / S-2 / S-13 controls, the S-16 F1-vs-dropout twins (recency,
               seeded-random and `TOTAL`, plus one non-terminal window on a non-pilot node), and the
               S-17 invalid-`sub`-mode negative control, and assert their expected outcomes.
``pilot``      the stage 6a pilot driver. Requires an **approved** node list (`node_audit.APPROVED_PILOT_NODES`, approved 2026-10-11 for this stage only), an exact match if `--nodes` is passed, and
               `--confirm-entry`; it refuses to run otherwise. `--dry-run` writes the condition plan and
               the workload estimate **without generating, staging or evaluating anything**. The real run
               implements the generate-evaluate-discard requirement of design §19.3 (decision **D-2**):
               each corrupted file is staged in batches, evaluated, and deleted, except one retained
               example per condition class, with the peak staged footprint logged. Stage 6b and 6c are
               **not** authorised by this driver.
``stage6b``    the stage 6b main-run driver (design §19.2), **frame-wide** and separate from the six-node
               pilot driver. `--dry-run` writes the plan, the workload recalculated from the frozen
               frame and the B-8 free-disk check, staging and evaluating nothing. Execution requires
               `--confirm-entry` and refuses while any design §19.2 entry criterion is unmet; it reuses
               the validated intervention generation, GED staging, control assertions and condition-record
               writer through the shared `_run_sweep`. Not authorised until the researcher's go-ahead.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import exposure, frame as frame_mod, graph as graph_mod, interventions as iv, paths, population

#: The clean-value anchor published in design §17.1 (reproduced byte-exactly by Stage 5).
PUBLISHED_GROUP_MAP3 = {
    "exp_probe": 0.5735294117647058,
    "exp_coolant": 0.9933333333333333,
    "exp_hydraulics": 0.7378048780487805,
}


# ----------------------------------------------------------------------------------- subprocess glue


def _run_bench(command: str, payload_path: Path, out_path: Path, bench_root: Path) -> dict:
    """Invoke the benchmark-side runner on the benchmark interpreter."""
    runner = Path(__file__).resolve().with_name("bench_runner.py")
    argv = [
        str(paths.BENCH_PYTHON),
        str(runner),
        command,
        "--bench-root",
        str(bench_root),
    ]
    argv += ["--jobs", str(payload_path)] if command == "per-run" else ["--payload", str(payload_path)]
    argv += ["--out", str(out_path)]

    proc = subprocess.run(
        argv,
        cwd=str(bench_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"bench_runner {command} failed (exit {proc.returncode})\n"
            f"--- stdout ---\n{proc.stdout[-3000:]}\n--- stderr ---\n{proc.stderr[-3000:]}"
        )
    return json.loads(out_path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return path


def _job(job_id: str, run: dict, csv_path: Path, label: str, mode: str = paths.APPROVED_MODE, **extra) -> dict:
    job = {
        "job_id": job_id,
        "label": label,
        "run_id": run["run_id"],
        "csv": str(csv_path),
        "diagnosis_at": float(run["diagnosis_at"]),
        "mode": mode,
        "true_vars": list(run["manipulated_vars"]),
    }
    job.update(extra)
    return job


def _load_frame_runs(frame_path: Path) -> dict[str, dict]:
    frame = json.loads(frame_path.read_text(encoding="utf-8"))
    return {r["run_id"]: r for r in frame["runs"] if r.get("ok")}


def _expert_graph_for_bench() -> Path:
    """The full expert graph **from the checkout** — the graph the released `full` mode loads."""
    gml = paths.BENCH_FULL_EXPERT_GRAPH_DIR / "expert_graph.gml"
    if not gml.exists():
        raise FileNotFoundError(f"benchmark expert graph not found: {gml}")
    return gml


# --------------------------------------------------------------------------- S-17 guard, project side


def assert_s17_record(record: dict, expect_ok: bool = True) -> None:
    """Validate the `S-17` block the runner returned (fail loudly, never silently)."""
    if record.get("guard_failed"):
        if expect_ok:
            raise AssertionError(f"S-17 guard fired for {record['job_id']}: {record.get('guard_error')}")
        return
    s17 = record.get("s17")
    if not s17:
        raise AssertionError(f"S-17 block missing for {record['job_id']}")
    if bool(s17.get("s17_ok")) is not expect_ok:
        raise AssertionError(f"S-17 s17_ok={s17.get('s17_ok')} for {record['job_id']}: {s17}")
    if s17.get("mode") != paths.APPROVED_MODE:
        raise AssertionError(f"S-17 mode is {s17.get('mode')!r}, approved is {paths.APPROVED_MODE!r}")
    if expect_ok and s17.get("tail_equals_csv") is not True:
        raise AssertionError(f"S-17 check (3) failed for {record['job_id']}: {s17}")


def assert_s18_record(record: dict) -> None:
    """Validate the `S-18` block: every evaluated run must have at least one active alarm."""
    s18 = record.get("s18")
    if not s18:
        raise AssertionError(f"S-18 block missing for {record['job_id']}")
    if not s18.get("s18_ok"):
        raise AssertionError(f"S-18 violated by {record['run_id']}: {s18}")


# ----------------------------------------------------------------------------------------- clean run


def cmd_clean(args) -> int:
    """Evaluate every clean run once and record the clean-value anchor."""
    paths.check_paths()
    runs = _load_frame_runs(Path(args.frame))
    work = paths.stage_dir() / "work"
    jobs = {
        "graph_gml": str(_expert_graph_for_bench()),
        "jobs": [
            _job(
                f"clean::{run_id}",
                run,
                paths.REPO_ROOT / run["csv"],
                label="clean",
            )
            for run_id, run in sorted(runs.items())
        ],
    }
    payload = _write_json(work / "jobs_clean.json", jobs)
    out = _run_bench("per-run", payload, work / "results_clean.json", paths.BENCH_ROOT)

    records = out["results"]
    errors = [r for r in records if r.get("status") != "ok"]
    if errors:
        raise AssertionError(f"{len(errors)} clean evaluations did not complete: {errors[:3]}")
    for rec in records:
        assert_s17_record(rec)
        assert_s18_record(rec)

    clean = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "bench_head_commit": paths.benchmark_status()["head"],
        "mode": paths.APPROVED_MODE,
        "k": paths.PRIMARY_K,
        "n_runs": len(records),
        "total_elapsed_ms": round(sum(r["elapsed_ms"] for r in records), 3),
        "mean_elapsed_ms": round(sum(r["elapsed_ms"] for r in records) / len(records), 3),
        "runs": [
            {
                "run_id": r["run_id"],
                "ap3": r["ap3"],
                "prec3": r["prec3"],
                "n_true": r["n_true"],
                "n_prediction": r["n_prediction"],
                "elapsed_ms": r["elapsed_ms"],
                "s17_ok": r["s17"]["s17_ok"],
                "s18_ok": r["s18"]["s18_ok"],
            }
            for r in sorted(records, key=lambda x: x["run_id"])
        ],
    }
    out_path = Path(args.out) if args.out else paths.results_dir() / "clean_runs.json"
    _write_json(out_path, clean)
    print(f"clean runs: {clean['n_runs']} | mean {clean['mean_elapsed_ms']} ms/eval -> {out_path}")
    return 0


# ---------------------------------------------------------------------------------- anchor cross-check


def cmd_anchor(args) -> int:
    """Run the *released* evaluator per group in `full` mode and compare with the published values."""
    paths.check_paths()
    work = paths.stage_dir() / "work"
    results = {}
    for group in frame_mod.GROUPS:
        group_dir = paths.BENCH_ROOT / "data" / "dig_twin" / group
        payload = _write_json(
            work / f"payload_anchor_{group}.json",
            {"group_dir": str(group_dir), "mode": paths.APPROVED_MODE},
        )
        res = _run_bench("released-group", payload, work / f"results_anchor_{group}.json", paths.BENCH_ROOT)
        expected = PUBLISHED_GROUP_MAP3[group]
        res["published_map_at_3"] = expected
        res["matches_published_exactly"] = res["map_at_3"] == expected
        results[group] = res
        print(
            f"  {group}: released map@3={res['map_at_3']!r} published={expected!r} "
            f"exact={res['matches_published_exactly']}"
        )

    all_match = all(r["matches_published_exactly"] for r in results.values())
    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "purpose": "cross-check the harness's own per-run route against the released group evaluator",
        "all_groups_match_published": all_match,
        "groups": results,
    }
    out_path = Path(args.out) if args.out else paths.results_dir() / "released_group_anchor.json"
    _write_json(out_path, out)
    if not all_match:
        raise AssertionError(f"anchor cross-check failed: {json.dumps(results, indent=1)[:1500]}")
    print(f"anchor cross-check: all 3 groups reproduce the published MAP@3 exactly -> {out_path}")
    return 0


# ----------------------------------------------------------------------------- controls (S-1/S-2/S-13)


def _last_state_identity(clean_csv: Path, staged_csv: Path, diagnosis_at: float) -> dict:
    """S-13's mechanistic claim: `limit_dataset_to_diagnosis_state` must be bit-identical.

    This is the *cause* of `Δ ≡ 0`, checked directly rather than inferred: the released pipeline rebuilds
    `last_state` with `filtered.groupby('node').last().reset_index()` and derives everything downstream
    from it, so an intervention that leaves this frame unchanged cannot move the prediction.
    """
    a = pd.read_csv(clean_csv)
    b = pd.read_csv(staged_csv)
    la = a[a["time_s"] <= diagnosis_at].groupby("node").last().reset_index()
    lb = b[b["time_s"] <= diagnosis_at].groupby("node").last().reset_index()
    return {
        "identical": bool(la.equals(lb)),
        "nodes_clean": int(la["node"].nunique()),
        "nodes_staged": int(lb["node"].nunique()),
        "staged_nodes_subset_of_clean": bool(set(b["node"]) <= set(a["node"])),
        "rows_clean": int(len(a)),
        "rows_staged": int(len(b)),
    }


def _live_lookup() -> dict:
    """`(run_id, node) -> is_live` from the frozen frame's T1 pair table."""
    path = paths.results_dir(create=False) / "frame_t1_pairs.csv"
    if not path.exists():
        return {}
    table = pd.read_csv(path)
    return {(r.run_id, r.node): bool(r.is_live) for r in table.itertuples()}


def _sub_relevant_nodes(group_dir: Path) -> list[str]:
    """The list the released `get_relevant_nodes_for_dataset_dir` would return (the `label` column)."""
    candidates = sorted(group_dir.glob("*_nodes.csv"))
    if not candidates:
        return []
    df = pd.read_csv(candidates[0])
    return [str(v) for v in df["label"].tolist()]


def _pick_deterministic_targets(runs: dict[str, dict], n_runs: int = 3) -> list[dict]:
    """Deterministically pick `(run, s13_target, s2_target)` triples — first-N runs, alphabetical nodes.

    Outcome-independent by construction: the choice uses only eligibility and name order, never a Δ
    (design §13.2 prohibits outcome-based selection).
    """
    picks = []
    for run_id, run in sorted(runs.items())[:n_runs]:
        csv_path = paths.REPO_ROOT / run["csv"]
        r = iv.load_run_csv(csv_path)
        dt = float(run["diagnosis_at"])
        s13_target = None
        for node in graph_mod.t1_nodes():
            last_idx = iv.last_state_index_at_or_before(r, node, dt)
            if last_idx is not None and any(i < last_idx for i in r.indices_for(node)):
                s13_target = node
                break
        observed = set(r.node)
        s2_target = next(
            (n for n in graph_mod.t2_nodes() if n in observed), None
        )
        picks.append({"run_id": run_id, "run": run, "s13_target": s13_target, "s2_target": s2_target})
    return picks


def _pick_interior_s16_pair(runs: dict[str, dict]) -> dict | None:
    """Deterministically pick the S-16 interior-window diagnostic pair (never by an outcome).

    Rule: among T1 nodes **not** proposed for the pilot, take the live pair with the largest
    `n(v,r) ≥ 2`; ties broken by `run_id` ascending.
    """
    from . import node_audit

    table = pd.read_csv(paths.results_dir(create=False) / "frame_t1_pairs.csv")
    proposed = set(node_audit.pilot_node_names())
    candidates = table[
        (table["is_live"]) & (table["n_in_interval"] >= 2) & (~table["node"].isin(proposed))
    ]
    if candidates.empty:
        return None
    best = sorted(
        ((int(r.n_in_interval), str(r.run_id), str(r.node)) for r in candidates.itertuples()),
        key=lambda t: (-t[0], t[1]),
    )[0]
    _, run_id, node = best
    if run_id not in runs:
        return None
    return {"run_id": run_id, "run": runs[run_id], "target": node}


def _control_entry_for_job(entries: list[dict], job_id: str) -> dict:
    """Find the manifest entry behind a control job id (WINDOWED / WINDOWED_seeded / TOTAL)."""
    for e in entries:
        control = e.get("control")
        if e.get("run_id") is None or e.get("target") is None:
            continue
        candidates = {
            "WINDOWED": f"WINDOWED::{e['run_id']}::{e['target']}",
            "WINDOWED_seeded": f"WINDOWED_seeded::{e['run_id']}::{e['target']}",
            "TOTAL": f"TOTAL::{e['run_id']}::{e['target']}",
        }
        if candidates.get(control) == job_id:
            return e
    return {}


def cmd_controls(args) -> int:
    """Build and evaluate the S-1 / S-2 / S-13 controls and the S-17 negative control."""
    paths.check_paths()
    runs = _load_frame_runs(Path(args.frame))
    stage = paths.stage_dir() / "controls"
    work = paths.stage_dir() / "work"

    jobs: list[dict] = []
    manifest: dict = {"controls": [], "negative_control": None, "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    # ---------------------------------------------------------------- S-17 negative control (sub mode)
    neg_run_id, neg_run = sorted(runs.items())[0]
    group_dir = paths.BENCH_ROOT / "data" / "dig_twin" / neg_run["group"]
    neg_job = _job(
        f"negctl::{neg_run_id}",
        neg_run,
        paths.REPO_ROOT / neg_run["csv"],
        label="S17_negative_control",
        mode="sub",
        on_guard_error="record",
        sub_relevant_nodes=_sub_relevant_nodes(group_dir),
    )
    jobs.append(neg_job)

    # ------------------------------------------------------------------------------------ the controls
    for pick in _pick_deterministic_targets(runs, n_runs=args.control_runs):
        run, run_id = pick["run"], pick["run_id"]
        clean_csv = paths.REPO_ROOT / run["csv"]
        clean_run = iv.load_run_csv(clean_csv)
        dt = float(run["diagnosis_at"])
        cs = float(run["cause_start_at"])
        short = run_id.replace("/", "__")

        # S-1 zero-severity no-op — must be byte-identical, and Δ must be exactly 0.
        s1_path = stage / f"{short}__S1_noop.csv"
        s1 = iv.build_s1_noop(clean_run, pick["s13_target"] or "n/a", s1_path)
        jobs.append(_job(f"S1::{run_id}", run, s1_path, label="S1_noop", clean_csv=str(clean_csv)))
        manifest["controls"].append({"control": "S-1", "run_id": run_id, **s1})

        # S-13 unchanged-input integrity — expected Δ ≡ 0 (Amendment A1, C-2).
        if pick["s13_target"]:
            s13_path = stage / f"{short}__S13_{pick['s13_target']}.csv"
            s13 = iv.build_s13(clean_run, pick["s13_target"], dt, s13_path, k=args.s13_k)
            if s13.get("applicable"):
                jobs.append(
                    _job(
                        f"S13::{run_id}::{pick['s13_target']}",
                        run,
                        s13_path,
                        label="S13_unchanged_input",
                        clean_csv=str(clean_csv),
                        target=pick["s13_target"],
                    )
                )
            manifest["controls"].append({"control": "S-13", "run_id": run_id, "target": pick["s13_target"], **s13})

        # S-2 inertness — value-only perturbation of a non-alarm node; expected Δ ≡ 0.
        if pick["s2_target"]:
            s2_path = stage / f"{short}__S2_{pick['s2_target']}.csv"
            s2 = iv.build_s2_inertness(clean_run, pick["s2_target"], s2_path)
            if s2.get("applicable"):
                jobs.append(
                    _job(
                        f"S2::{run_id}::{pick['s2_target']}",
                        run,
                        s2_path,
                        label="S2_inertness",
                        clean_csv=str(clean_csv),
                        target=pick["s2_target"],
                    )
                )
            manifest["controls"].append({"control": "S-2", "run_id": run_id, "target": pick["s2_target"], **s2})

        # A recency-targeted WINDOWED condition, so the harness's real path is exercised end to end.
        if pick["s13_target"]:
            w_path = stage / f"{short}__WINDOWED_recency_{pick['s13_target']}.csv"
            w = iv.build_windowed(
                clean_run,
                pick["s13_target"],
                cs,
                dt,
                iv.PLACEMENT_RECENCY,
                w_path,
            )
            fields = iv.realised_severity_fields(
                clean_run,
                iv.load_run_csv(w_path),
                pick["s13_target"],
                cs,
                dt,
                set(w["removed_indices"]),
            )
            w.update(fields)
            jobs.append(
                _job(
                    f"WINDOWED::{run_id}::{pick['s13_target']}",
                    run,
                    w_path,
                    label="WINDOWED_recency_targeted",
                    clean_csv=str(clean_csv),
                    target=pick["s13_target"],
                )
            )
            manifest["controls"].append({"control": "WINDOWED", "run_id": run_id, "target": pick["s13_target"], **w})

        # ---- S-16: the F1 hold-last-value twin of the SAME intervention (design §10.1/§10.3).
        # The twin is built from the window SPAN, so the two constructions are independent code paths.
        if pick["s13_target"]:
            twins: list[tuple[str, dict, str]] = []

            # (a) recency-targeted twin
            w_path = stage / f"{short}__WINDOWED_recency_{pick['s13_target']}.csv"
            w_rec = next(
                e for e in manifest["controls"]
                if e["control"] == "WINDOWED" and e["run_id"] == run_id and e["target"] == pick["s13_target"]
            )
            f1_path = stage / f"{short}__F1_recency_{pick['s13_target']}.csv"
            f1 = iv.build_f1_hold_last_value(
                clean_run,
                pick["s13_target"],
                [clean_run.time_s[i] for i in w_rec["removed_indices"]],
                f1_path,
                diagnosis_at=dt,
            )
            twins.append(("recency-targeted", f1, f"WINDOWED::{run_id}::{pick['s13_target']}"))

            # (b) seeded-random twin, seed from the §18.1 tuple policy
            seed = iv.seed_from_tuple(run_id, pick["s13_target"], iv.SEVERITY_WINDOWED, iv.PLACEMENT_RANDOM, 0)
            ws_path = stage / f"{short}__WINDOWED_seeded_{pick['s13_target']}.csv"
            ws = iv.build_windowed(
                clean_run, pick["s13_target"], cs, dt, iv.PLACEMENT_RANDOM, ws_path, seed=seed
            )
            ws_fields = iv.realised_severity_fields(
                clean_run, iv.load_run_csv(ws_path), pick["s13_target"], cs, dt, set(ws["removed_indices"])
            )
            ws.update(ws_fields)
            ws_job = f"WINDOWED_seeded::{run_id}::{pick['s13_target']}"
            jobs.append(
                _job(
                    ws_job,
                    run,
                    ws_path,
                    label="WINDOWED_seeded_random",
                    clean_csv=str(clean_csv),
                    target=pick["s13_target"],
                    seed=seed,
                )
            )
            manifest["controls"].append(
                {"control": "WINDOWED_seeded", "run_id": run_id, "target": pick["s13_target"], "seed": seed, **ws}
            )
            f1s_path = stage / f"{short}__F1_seeded_{pick['s13_target']}.csv"
            f1s = iv.build_f1_hold_last_value(
                clean_run,
                pick["s13_target"],
                [clean_run.time_s[i] for i in ws["removed_indices"]],
                f1s_path,
                diagnosis_at=dt,
            )
            twins.append(("seeded-random", f1s, ws_job))

            # (c) TOTAL twin (whole-run loss; the span covers every target event)
            tot_path = stage / f"{short}__TOTAL_{pick['s13_target']}.csv"
            tot = iv.build_total(clean_run, pick["s13_target"], dt, cs, tot_path)
            tot_fields = iv.realised_severity_fields(
                clean_run, iv.load_run_csv(tot_path), pick["s13_target"], cs, dt, set(tot["removed_indices"])
            )
            tot.update(tot_fields)
            tot_job = f"TOTAL::{run_id}::{pick['s13_target']}"
            jobs.append(
                _job(
                    tot_job,
                    run,
                    tot_path,
                    label="TOTAL_observation_loss",
                    clean_csv=str(clean_csv),
                    target=pick["s13_target"],
                )
            )
            manifest["controls"].append(
                {"control": "TOTAL", "run_id": run_id, "target": pick["s13_target"], **tot}
            )
            f1t_path = stage / f"{short}__F1_total_{pick['s13_target']}.csv"
            f1t = iv.build_f1_hold_last_value(
                clean_run,
                pick["s13_target"],
                [clean_run.time_s[i] for i in tot["removed_indices"]],
                f1t_path,
                diagnosis_at=dt,
            )
            twins.append(("TOTAL", f1t, tot_job))

            for placement, f1_rec, dropout_job in twins:
                f1_job = f"F1::{run_id}::{pick['s13_target']}::{placement}"
                jobs.append(
                    _job(
                        f1_job,
                        run,
                        Path(f1_rec["staged_path"]),
                        label="F1_hold_last_value",
                        clean_csv=str(clean_csv),
                        target=pick["s13_target"],
                    )
                )
                manifest["controls"].append(
                    {"control": "F1_hold_last_value", "placement": placement, "run_id": run_id,
                     "target": pick["s13_target"], "dropout_job": dropout_job, "f1_job": f1_job, **f1_rec}
                )
                dropout_entry = _control_entry_for_job(manifest["controls"], dropout_job)
                manifest.setdefault("s16", []).append(
                    {
                        "run_id": run_id,
                        "target": pick["s13_target"],
                        "placement": placement,
                        "dropout_job": dropout_job,
                        "f1_job": f1_job,
                        "window_is_terminal": bool(dropout_entry.get("loss_covers_last_event")),
                        "equivalence": iv.assert_s16_equivalence(dropout_entry, f1_rec, clean_run, dt),
                    }
                )

    # ---- S-16 interior-window diagnostic: the NON-terminal case, on a node that is not proposed for
    # the pilot. Selection rule (outcome-independent): the non-proposed T1 node with the largest live
    # `n(v,r)`; ties broken by `run_id` ascending. This exercises the equivalence where the window does
    # NOT cover the target's last in-interval event, so `loss_covers_last_event = False`.
    interior = _pick_interior_s16_pair(runs)
    if interior:
        run, run_id = interior["run"], interior["run_id"]
        target = interior["target"]
        clean_csv, clean_run = paths.REPO_ROOT / run["csv"], iv.load_run_csv(paths.REPO_ROOT / run["csv"])
        dt, cs = float(run["diagnosis_at"]), float(run["cause_start_at"])
        short = run_id.replace("/", "__")
        seed = iv.seed_from_tuple(run_id, target, iv.SEVERITY_WINDOWED, iv.PLACEMENT_RANDOM, 0)
        w_path = stage / f"{short}__S16interior_dropout_{target}.csv"
        w = iv.build_windowed(clean_run, target, cs, dt, iv.PLACEMENT_RANDOM, w_path, seed=seed)
        w.update(iv.realised_severity_fields(clean_run, iv.load_run_csv(w_path), target, cs, dt, set(w["removed_indices"])))
        w_job = f"S16interior_dropout::{run_id}::{target}"
        jobs.append(_job(w_job, run, w_path, label="S16_interior_dropout", clean_csv=str(clean_csv), target=target, seed=seed))
        f1_path = stage / f"{short}__S16interior_F1_{target}.csv"
        f1 = iv.build_f1_hold_last_value(
            clean_run, target, [clean_run.time_s[i] for i in w["removed_indices"]], f1_path, diagnosis_at=dt
        )
        f1_job = f"S16interior_F1::{run_id}::{target}"
        jobs.append(_job(f1_job, run, Path(f1["staged_path"]), label="S16_interior_F1", clean_csv=str(clean_csv), target=target))
        manifest["controls"].append({"control": "S16_interior_dropout", "run_id": run_id, "target": target, "seed": seed, **w})
        manifest.setdefault("s16", []).append(
            {
                "run_id": run_id,
                "target": target,
                "placement": "seeded-random (interior diagnostic)",
                "diagnostic": True,
                "selection_rule": "largest live n(v,r) among T1 nodes not proposed for the pilot; ties by run_id",
                "dropout_job": w_job,
                "f1_job": f1_job,
                "window_is_terminal": bool(w.get("loss_covers_last_event")),
                "equivalence": iv.assert_s16_equivalence(w, f1, clean_run, dt),
            }
        )

    payload = _write_json(work / "jobs_controls.json", {"graph_gml": str(_expert_graph_for_bench()), "jobs": jobs})
    out = _run_bench("per-run", payload, work / "results_controls.json", paths.BENCH_ROOT)
    records = {r["job_id"]: r for r in out["results"]}

    # ------------------------------------------------------------------------------ assert the outcomes
    assertions: list[dict] = []

    def check(name: str, ok: bool, detail) -> None:
        assertions.append({"check": name, "passed": bool(ok), "detail": detail})

    neg = records.get(f"negctl::{neg_run_id}")
    check(
        "S-17 negative control: the guard FIRES under `sub` mode",
        bool(neg and neg.get("guard_failed")),
        (neg or {}).get("guard_error", "no record"),
    )
    check(
        "S-17 negative control: the guard did not silently evaluate",
        bool(neg and neg.get("status") == "guard_failed_recorded"),
        (neg or {}).get("status"),
    )

    for entry in manifest["controls"]:
        job_id = None
        if entry["control"] == "S-1":
            job_id = f"S1::{entry['run_id']}"
        elif entry["control"] == "S-13" and entry.get("applicable"):
            job_id = f"S13::{entry['run_id']}::{entry['target']}"
        elif entry["control"] == "S-2" and entry.get("applicable"):
            job_id = f"S2::{entry['run_id']}::{entry['target']}"
        elif entry["control"] == "WINDOWED":
            job_id = f"WINDOWED::{entry['run_id']}::{entry['target']}"
        if job_id is None or job_id not in records:
            continue
        rec = records[job_id]
        if entry["control"] in {"S-1", "S-2", "S-13"}:
            check(
                f"{entry['control']} {entry['run_id']}: Δ ≡ 0",
                rec.get("delta") == 0.0,
                {"delta": rec.get("delta"), "predictions_identical": rec.get("predictions_identical")},
            )
            check(
                f"{entry['control']} {entry['run_id']}: predictions identical",
                rec.get("predictions_identical") is True,
                rec.get("n_prediction"),
            )
        if entry["control"] == "WINDOWED":
            check(
                f"WINDOWED {entry['run_id']}: Δ computable and exposure fields present",
                rec.get("status") == "ok" and "delta" in rec,
                {"delta": rec.get("delta")},
            )

    for rec in records.values():
        if rec.get("status") == "ok":
            assert_s17_record(rec)
            assert_s18_record(rec)

    # ---------------- S-16: the F1 hold-last-value twin must give bit-identical Δ on every control.
    for entry in manifest.get("s16", []):
        d_rec = records.get(entry["dropout_job"], {})
        f_rec = records.get(entry["f1_job"], {})
        eq = entry["equivalence"]
        both_ok = d_rec.get("status") == "ok" and f_rec.get("status") == "ok"
        delta_ok = (
            both_ok
            and d_rec.get("delta") is not None
            and d_rec.get("delta") == f_rec.get("delta")
        )
        entry["delta_dropout"] = d_rec.get("delta")
        entry["delta_f1"] = f_rec.get("delta")
        entry["s16_ok"] = bool(delta_ok and eq["model_visible_rows_equal"] and eq["same_removed_count"])
        check(
            f"S-16 {entry['placement']} {entry['run_id']}::{entry['target']}: Δ(F1) == Δ(dropout) exactly",
            delta_ok,
            {"delta_dropout": d_rec.get("delta"), "delta_f1": f_rec.get("delta")},
        )
        check(
            f"S-16 {entry['placement']} {entry['run_id']}::{entry['target']}: model-visible row sets identical",
            bool(eq["model_visible_rows_equal"] and eq["same_removed_count"]),
            eq,
        )

    # ---------------- S-13 mechanistic check: the model-visible `last_state` must be bit-identical.
    s13_checks = []
    for entry in manifest["controls"]:
        if entry["control"] != "S-13" or not entry.get("applicable"):
            continue
        run = runs[entry["run_id"]]
        state = _last_state_identity(
            paths.REPO_ROOT / run["csv"], Path(entry["staged_path"]), float(run["diagnosis_at"])
        )
        state.update(run_id=entry["run_id"], target=entry["target"], k=entry["k"])
        s13_checks.append(state)
        check(
            f"S-13 {entry['run_id']}: last_state bit-identical (the cause of Δ ≡ 0)",
            state["identical"],
            {"nodes_clean": state["nodes_clean"], "nodes_staged": state["nodes_staged"]},
        )
        check(
            f"S-13 {entry['run_id']}: only the target's rows were removed",
            state["staged_nodes_subset_of_clean"] and state["rows_staged"] < state["rows_clean"],
            {"rows_clean": state["rows_clean"], "rows_staged": state["rows_staged"]},
        )
    manifest["s13_last_state_identity"] = s13_checks

    # ---------------- S-15: assemble one complete §11.7 + §17.6 condition record and validate it.
    live_lookup = _live_lookup()
    condition_records: list[dict] = []
    for entry in manifest["controls"]:
        if entry["control"] != "WINDOWED":
            continue
        rec = records.get(f"WINDOWED::{entry['run_id']}::{entry['target']}", {})
        cond = {
            "run_id": entry["run_id"],
            "target": entry["target"],
            "severity": entry["severity"],
            "placement": entry["placement"],
            "k": entry["k"],
            "n_v_r": entry["n_v_r"],
            "removed_count": entry["removed_count"],
            "W": entry["W"],
            "L": entry["L"],
            "W_over_L": entry["W_over_L"],
            "E_v_r": entry["E_v_r"],
            "loss_covers_last_event": entry["loss_covers_last_event"],
            "min_event_spacing": entry["min_event_spacing"],
            "tie_exposure": entry["tie_exposure"],
            "clean_AP3": rec.get("clean_ap3"),
            "delta": rec.get("delta"),
            "floor_ceiling_status": population.floor_ceiling_status(rec.get("clean_ap3")),
            "is_live_pair": live_lookup.get((entry["run_id"], entry["target"])),
            "exclusion_reason": "",
            "foreign_inversion_count": rec.get("foreign_inversion_count"),
            "foreign_displacement_count": rec.get("foreign_displacement_count"),
            "target_rank_move": rec.get("target_rank_move"),
            "artefact_exposed": rec.get("artefact_exposed"),
        }
        missing = population.validate_condition_record(cond)
        cond["s15_missing_fields"] = missing
        cond["s15_valid"] = not missing
        condition_records.append(cond)
        check(
            f"S-15 {entry['run_id']}::{entry['target']}: condition record complete",
            cond["s15_valid"],
            missing,
        )
    manifest["condition_records"] = condition_records

    manifest["assertions"] = assertions
    manifest["records"] = list(records.values())
    manifest["all_assertions_passed"] = all(a["passed"] for a in assertions)
    out_path = Path(args.out) if args.out else paths.results_dir() / "controls.json"
    _write_json(out_path, manifest)

    for a in assertions:
        print(f"  [{'PASS' if a['passed'] else 'FAIL'}] {a['check']}")
    print(f"controls: {len(assertions)} assertions, all passed = {manifest['all_assertions_passed']} -> {out_path}")
    return 0 if manifest["all_assertions_passed"] else 1


# ------------------------------------------------------------------------------------------------ pilot


#: Generate-evaluate-discard (design §19.3, decision **D-2**). Conditions are built in **batches** so
#: the number of simultaneously staged files stays bounded and is *logged* (the design's stated check is
#: "peak temp-file count and bytes"); every staged file is deleted as soon as its batch has been
#: evaluated, except **one retained example per condition class** — an explicitly enumerated set.
PILOT_BATCH_SIZE = 200
PILOT_RETAINED_EXAMPLE_CLASSES: tuple[str, ...] = (
    "WINDOWED_seeded_random",
    "WINDOWED_recency_targeted",
    "TOTAL_observation_loss",
    "S1_noop",
    "S13_unchanged_input",
    "F1_hold_last_value",
)

#: The classes that constitute the corruption sweep (the S-1/S-13/S-16 entries are controls).
PILOT_SWEEP_CLASSES: tuple[str, ...] = (
    "WINDOWED_seeded_random",
    "WINDOWED_recency_targeted",
    "TOTAL_observation_loss",
)

#: Stage 6b main-run defaults (design §19.2). The batch size matches the pilot's; the S-13 count keeps the
#: pilot's adopted OC-1 value, which the plan preserves as a *declared* open choice (design §19.3
#: reconciliation: the literal 10-per-pair reading is costed in `open_implementation_choices`).
STAGE6B_BATCH_SIZE = 200
#: The main run has no F1 twin — design §19.1 makes hold-last-value F1 "a pilot equivalence assertion
#: (S-16), not a main-run factor" — so its retained-example set is the pilot's minus `F1_hold_last_value`.
STAGE6B_RETAINED_EXAMPLE_CLASSES: tuple[str, ...] = (
    "WINDOWED_seeded_random",
    "WINDOWED_recency_targeted",
    "TOTAL_observation_loss",
    "S1_noop",
    "S13_unchanged_input",
)
#: Pre-run disk guard (design blocker B-8): the staging volume must hold the estimated peak footprint
#: times this factor, and at least the absolute floor, even when the estimate is small.
STAGE6B_DISK_SAFETY_FACTOR = 10
STAGE6B_DISK_FLOOR_BYTES = 500 * 1024 * 1024

#: Stage 6b **smoke** mode (2026-10-14): a bounded, explicitly labelled diagnostic execution that
#: exercises the shared executor's staging/evaluation path before the main run is authorised. Its outputs
#: are isolated by construction — it writes its own file names, its own staging directory, and refuses
#: any path that collides with a canonical artefact (`_assert_smoke_isolation`). It is **not** a run of
#: the experiment and its Δ values are plumbing diagnostics, never results.
STAGE6B_SMOKE_STAGE_NAME = "stage6b_smoke"
STAGE6B_SMOKE_DIR_NAME = "smoke"
STAGE6B_SMOKE_LOG_NAME = "stage6b_smoke_log.json"
STAGE6B_SMOKE_CONDITIONS_NAME = "stage6b_smoke_conditions.csv"
#: Artefact names a smoke run must never write, wherever it is pointed (the main run's canonical names
#: and every pinned stage 6a artefact).
STAGE6B_CANONICAL_ARTEFACT_NAMES: tuple[str, ...] = (
    "frozen_frame.json",
    "frame_t1_pairs.csv",
    "frame_pre_clean.json",
    "pilot_log.json",
    "pilot_conditions.csv",
    "pilot_plan.json",
    "controls.json",
    "selfcheck_results.json",
    "stage6b_plan.json",
    "stage6b_log.json",
    "stage6b_conditions.csv",
)

#: Measured 2026-10-11 on this host (project-side timer): one invocation = interpreter start + full
#: benchmark import; one job with a `clean_csv` = two released `predict` calls. The dry-run adopts them
#: only to *size* the run; the real run replaces them with its own measurements.
PILOT_MEASURED_SPAWN_SECONDS = 6.41
PILOT_MEASURED_JOB_MS = 55.1


def _pilot_t1_pairs(node: str) -> list[dict]:
    """The node's **live** pairs from the frozen frame — the T1 half of the pilot's scope."""
    table = pd.read_csv(paths.results_dir(create=False) / "frame_t1_pairs.csv")
    rows = table[(table["node"] == node) & (table["is_live"].astype(bool))]
    return [
        {
            "run_id": str(r.run_id),
            "node": str(r.node),
            "tier": "T1",
            "is_live": True,
            "n_in_interval": int(r.n_in_interval),
            "clean_ap3": float(r.clean_ap3),
            "floor_ceiling_status": str(r.floor_ceiling_status),
        }
        for r in rows.itertuples()
    ]


def _pilot_t2_pairs(node: str, runs: dict[str, dict], cache: dict) -> list[dict]:
    """The node's pairs with `n(v,r) ≥ 1` (E-9), derived from the raw runs (T2 has no live condition)."""
    out = []
    for run_id in sorted(runs):
        if run_id not in cache:
            run = runs[run_id]
            r = iv.load_run_csv(paths.REPO_ROOT / run["csv"])
            cache[run_id] = (r, float(run["cause_start_at"]), float(run["diagnosis_at"]))
        r, cs, dt = cache[run_id]
        n = len(iv.in_interval_indices(r, node, cs, dt))
        if n >= 1:
            out.append(
                {
                    "run_id": run_id,
                    "node": node,
                    "tier": "T2",
                    "is_live": False,
                    "n_in_interval": n,
                    "clean_ap3": None,
                    "floor_ceiling_status": "unknown",
                }
            )
    return out


def _pilot_conditions_for_pair(pair: dict, s: int, s13_per_pair: int) -> list[dict]:
    """The conditions one eligible pair contributes (design §19.1/§19.2).

    An E-9-eligible pair gets `S` seeded windows, one recency window, one `TOTAL`, one S-1 no-op, the
    S-13 integrity control and the S-16 F1 twin. An E-9-**ineligible** live pair gets `TOTAL` + S-1 only
    (design §19.1: "A pair with `n = 0` … receives `TOTAL` + S-1 only").
    """
    base = {"run_id": pair["run_id"], "node": pair["node"], "tier": pair["tier"]}

    def cond(klass: str, severity: str, placement: str, seed_index: int | None = None) -> dict:
        return {**base, "class": klass, "severity": severity, "placement": placement, "seed_index": seed_index}

    out = [
        cond("TOTAL_observation_loss", iv.SEVERITY_TOTAL, iv.PLACEMENT_NA),
        cond("S1_noop", iv.SEVERITY_WINDOWED, iv.PLACEMENT_NA),
    ]
    if int(pair["n_in_interval"]) < 1:
        return out  # E-9-ineligible: TOTAL + S-1 only
    out += [
        cond("WINDOWED_seeded_random", iv.SEVERITY_WINDOWED, iv.PLACEMENT_RANDOM, k) for k in range(s)
    ]
    out.append(cond("WINDOWED_recency_targeted", iv.SEVERITY_WINDOWED, iv.PLACEMENT_RECENCY))
    out.append(cond("F1_hold_last_value", "F1_HOLD_LAST_VALUE", "derived-from-window-span"))
    out += [
        cond("S13_unchanged_input", "S13_UNCHANGED_INPUT", iv.PLACEMENT_NA, i) for i in range(s13_per_pair)
    ]
    return out


def _pilot_enumerate(
    nodes: list[tuple[str, str]], runs: dict[str, dict], s: int, s13_per_pair: int
) -> tuple[list[dict], list[dict], dict[tuple[str, str], dict]]:
    """The single enumeration both the plan and the executor use, so they cannot drift apart."""
    cache: dict = {}
    pairs_by_key: dict[tuple[str, str], dict] = {}
    per_node = []
    conditions: list[dict] = []
    for name, tier in nodes:
        pairs = _pilot_t1_pairs(name) if tier == "T1" else _pilot_t2_pairs(name, runs, cache)
        for pair in pairs:
            pairs_by_key[(pair["run_id"], pair["node"])] = pair
        node_conditions: list[dict] = []
        for pair in pairs:
            node_conditions += _pilot_conditions_for_pair(pair, s, s13_per_pair)
        conditions += node_conditions
        per_node.append(_node_entry(name, tier, pairs, node_conditions))

    return conditions, per_node, pairs_by_key


def _node_entry(name: str, tier: str, pairs: list[dict], conditions: list[dict]) -> dict:
    """One node's row in a plan's `nodes` table.

    Shared by the full enumeration (`_stage6b_enumerate`) and the bounded smoke subset
    (`_stage6b_smoke_selection`), so a smoke plan and a main-run plan describe their nodes identically.
    """
    return {
        "node": name,
        "tier": tier,
        "subsystem": graph_mod.subsystem(name),
        "pairs": len(pairs),
        "pairs_e9_eligible": sum(1 for p in pairs if int(p["n_in_interval"]) >= 1),
        "pairs_total_only": sum(1 for p in pairs if int(p["n_in_interval"]) < 1),
        "conditions": len(conditions),
        "median_n_in_interval": float(pd.Series([p["n_in_interval"] for p in pairs]).median())
        if pairs
        else None,
        "max_n_in_interval": max((p["n_in_interval"] for p in pairs), default=None),
    }


def _stage6b_conditions_for_pair(pair: dict, s: int, s13_per_pair: int) -> list[dict]:
    """The conditions one pair contributes in the **stage 6b main run** (design §19.1/§19.2).

    Same shape as the pilot's, minus the F1 hold-last-value twin: design §19.1 makes F1 "a pilot
    equivalence assertion (S-16), not a main-run factor". An E-9-eligible pair gets `S` seeded windows,
    one recency window, one `TOTAL`, one S-1 no-op and `s13_per_pair` S-13 integrity conditions; an
    E-9-ineligible live pair gets `TOTAL` + S-1 only (nothing windowed is constructible on it).
    """
    base = {"run_id": pair["run_id"], "node": pair["node"], "tier": pair["tier"]}

    def cond(klass: str, severity: str, placement: str, seed_index: int | None = None) -> dict:
        return {**base, "class": klass, "severity": severity, "placement": placement, "seed_index": seed_index}

    out = [
        cond("TOTAL_observation_loss", iv.SEVERITY_TOTAL, iv.PLACEMENT_NA),
        cond("S1_noop", iv.SEVERITY_WINDOWED, iv.PLACEMENT_NA),
    ]
    if int(pair["n_in_interval"]) < 1:
        return out  # E-9-ineligible: TOTAL + S-1 only
    out += [
        cond("WINDOWED_seeded_random", iv.SEVERITY_WINDOWED, iv.PLACEMENT_RANDOM, k) for k in range(s)
    ]
    out.append(cond("WINDOWED_recency_targeted", iv.SEVERITY_WINDOWED, iv.PLACEMENT_RECENCY))
    out += [
        cond("S13_unchanged_input", "S13_UNCHANGED_INPUT", iv.PLACEMENT_NA, i) for i in range(s13_per_pair)
    ]
    return out


def _stage6b_enumerate(
    frame: dict, runs: dict[str, dict], s: int, s13_per_pair: int
) -> tuple[list[dict], list[dict], dict[tuple[str, str], dict]]:
    """The main run's frame-wide enumeration: **every** T1 live pair + **every** E-9-eligible T2 pair.

    T1 pairs come from the frozen pair table (`frame_t1_pairs.csv`, `is_live`); T2 pairs are recomputed
    from the raw runs over the frame's own eligible-T2 node list, so the frame's `t2_node_eligible_pairs`
    is an independent cross-check of the same count (gate G25a). The plan and the executor share this
    function, so the workload the researcher approves and the run that executes cannot drift apart.
    """
    cache: dict = {}
    nodes: list[tuple[str, str]] = [(n, "T1") for n in frame["tiers"]["T1_nodes"]]
    nodes += [(n, "T2") for n, c in frame["t2_node_eligible_pairs"].items() if int(c) > 0]

    pairs_by_key: dict[tuple[str, str], dict] = {}
    per_node: list[dict] = []
    conditions: list[dict] = []
    for name, tier in nodes:
        pairs = _pilot_t1_pairs(name) if tier == "T1" else _pilot_t2_pairs(name, runs, cache)
        for pair in pairs:
            pairs_by_key[(pair["run_id"], pair["node"])] = pair
        node_conditions: list[dict] = []
        for pair in pairs:
            node_conditions += _stage6b_conditions_for_pair(pair, s, s13_per_pair)
        conditions += node_conditions
        per_node.append(_node_entry(name, tier, pairs, node_conditions))

    return conditions, per_node, pairs_by_key


def _smoke_pair_selection(
    pairs_by_key: dict[tuple[str, str], dict], n_per_tier: int
) -> tuple[list[tuple[tuple[str, str], dict]], list[tuple[tuple[str, str], dict]]]:
    """Pick a **small, deterministic, tier-spanning** pair set for a smoke run.

    `--limit-pairs` alone cannot do this: the main enumeration is T1 nodes first and T2 nodes second, so
    the first `N` pairs in enumeration order are always T1 — the T2/E-9 windowed construction would stay
    unexercised. This picks, per tier, one pair per distinct node until `n_per_tier` pairs are held (so a
    smoke of 4 covers four nodes rather than four runs of one node), then fills any shortfall in
    enumeration order. It also returns the first **E-9-ineligible** pair of each tier, which the caller
    adds so the `TOTAL` + S-1-only branch is covered too.

    `pairs_by_key` preserves the enumeration's insertion order, so the selection is reproducible from the
    frozen frame alone — the same property the plan relies on.
    """
    if int(n_per_tier) < 1:
        raise paths.HarnessContractError("a smoke run needs at least one pair per tier")

    def count_tier(sel: list, tier: str) -> int:
        return sum(1 for _, p in sel if p["tier"] == tier)

    selected: list[tuple[tuple[str, str], dict]] = []
    seen_nodes: set[tuple[str, str]] = set()
    for key, pair in pairs_by_key.items():
        if count_tier(selected, pair["tier"]) >= n_per_tier:
            continue
        if (pair["tier"], pair["node"]) in seen_nodes:
            continue
        seen_nodes.add((pair["tier"], pair["node"]))
        selected.append((key, pair))
    for key, pair in pairs_by_key.items():  # fewer distinct nodes than asked for: take the remainder in order
        if count_tier(selected, pair["tier"]) >= n_per_tier:
            continue
        if key in {k for k, _ in selected}:
            continue
        selected.append((key, pair))

    held = {k for k, _ in selected}
    branch: list[tuple[tuple[str, str], dict]] = []
    for tier in ("T1", "T2"):
        for key, pair in pairs_by_key.items():
            if pair["tier"] == tier and int(pair["n_in_interval"]) < 1:
                if key not in held:
                    branch.append((key, pair))
                break
    return selected, branch


def _stage6b_smoke_inputs(
    pairs_by_key: dict[tuple[str, str], dict], s: int, s13_per_pair: int, n_per_tier: int
) -> dict:
    """Build the smoke run's bounded inputs from the **main run's own** enumeration result.

    Returns `conditions`, `per_node`, `pairs_by_key` and a `selection` record naming every selected pair
    and why — plan-only arithmetic over the frozen frame; nothing is staged here. The caller passes the
    `pairs_by_key` it already enumerated for the main plan, so the smoke and the main run cannot read two
    different frames.
    """
    chosen, branch = _smoke_pair_selection(pairs_by_key, n_per_tier)
    keep = {k for k, _ in chosen} | {k for k, _ in branch}

    per_node: list[dict] = []
    conditions: list[dict] = []
    by_node: dict[tuple[str, str], list[dict]] = {}
    for key, pair in pairs_by_key.items():
        if key in keep:
            by_node.setdefault((pair["node"], pair["tier"]), []).append(pair)
    for (name, tier), pairs in by_node.items():
        node_conditions: list[dict] = []
        for pair in pairs:
            node_conditions += _stage6b_conditions_for_pair(pair, s, s13_per_pair)
        conditions += node_conditions
        per_node.append(_node_entry(name, tier, pairs, node_conditions))

    selection = {
        "rule": "one pair per distinct node per tier, in frozen-frame enumeration order (capped at "
                "`pairs_per_tier`), plus the first E-9-ineligible pair of each tier when one exists",
        "pairs_per_tier": int(n_per_tier),
        "pairs": [
            {
                "run_id": pair["run_id"],
                "node": pair["node"],
                "tier": pair["tier"],
                "n_in_interval": int(pair["n_in_interval"]),
                "reason": "first E-9-ineligible pair of its tier (TOTAL + S-1 branch)"
                if key in {k for k, _ in branch}
                else "one pair of a distinct node in its tier",
            }
            for key, pair in chosen + branch
        ],
        "of_total_pairs": len(pairs_by_key),
    }
    return {
        "conditions": conditions,
        "per_node": per_node,
        "pairs_by_key": pairs_by_key,
        "selection": selection,
    }


def build_pilot_plan(
    nodes: list[tuple[str, str]],
    runs: dict[str, dict],
    s: int,
    s13_per_pair: int,
    batch_size: int,
    spawn_seconds: float = PILOT_MEASURED_SPAWN_SECONDS,
    job_ms: float = PILOT_MEASURED_JOB_MS,
) -> dict:
    """Enumerate the pilot's conditions and size the run — **read-only over the frozen frame**.

    Shares its enumeration with the executor (`_pilot_enumerate`), so the plan the researcher approves and
    the run that is executed cannot describe different work; gate **G22** re-derives the plan from the
    frame independently and compares.
    """
    conditions, per_node, _pairs_by_key = _pilot_enumerate(nodes, runs, s, s13_per_pair)

    by_class: dict[str, int] = {}
    by_severity: dict[str, int] = {}
    for c in conditions:
        by_class[c["class"]] = by_class.get(c["class"], 0) + 1
        by_severity[c["severity"]] = by_severity.get(c["severity"], 0) + 1

    # staged-file sizes: measured from the clean CSVs the pilot's runs actually use
    sizes = [
        (paths.REPO_ROOT / runs[r]["csv"]).stat().st_size
        for r in sorted({c["run_id"] for c in conditions})
        if r in runs
    ]
    mean_bytes = (sum(sizes) / len(sizes)) if sizes else 0.0
    # The batch count comes from the SAME grouping the executor uses (pairs are never split), not from
    # `ceil(N / batch)`: the two differ, and the estimate must describe the run that will actually happen.
    batch_groups = _pilot_batches(conditions, batch_size)
    n_batches = max(1, len(batch_groups))
    largest_batch = max((len(b) for b in batch_groups), default=0)
    model_seconds = len(conditions) * job_ms / 1000.0
    overhead = n_batches * spawn_seconds

    return {
        "status": "PLAN ONLY — nothing was generated, staged or evaluated",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "design §19.1/§19.2/§19.3 with decisions D-2, D-3, D-11 and the 2026-10-11 approval",
        "nodes": per_node,
        "s": s,
        "s13_conditions_per_pair": s13_per_pair,
        "batch_size": batch_size,
        "totals": {
            "pairs": sum(p["pairs"] for p in per_node),
            "pairs_e9_eligible": sum(p["pairs_e9_eligible"] for p in per_node),
            "conditions": len(conditions),
            "jobs": len(conditions),
            "model_predictions": 2 * len(conditions),
            "by_class": by_class,
            "by_severity": by_severity,
            "by_node": {p["node"]: p["conditions"] for p in per_node},
        },
        "cost_model": {
            "measured_spawn_seconds_per_invocation": spawn_seconds,
            "measured_job_ms_two_predictions": job_ms,
            "batches": n_batches,
            "estimated_model_seconds": round(model_seconds, 1),
            "estimated_overhead_seconds": round(overhead, 1),
            "estimated_wall_seconds": round(model_seconds + overhead, 1),
            "clean_runs_ms_per_evaluation_measured": 24.6,
        },
        "disk_strategy": {
            "mode": "generate-evaluate-discard (D-2)",
            "peak_staged_files": largest_batch + len(PILOT_RETAINED_EXAMPLE_CLASSES),
            "largest_batch": largest_batch,
            "mean_clean_csv_bytes": round(mean_bytes, 1),
            "estimated_peak_staged_bytes": int(
                (largest_batch + len(PILOT_RETAINED_EXAMPLE_CLASSES)) * mean_bytes
            ),
            "retained_examples": list(PILOT_RETAINED_EXAMPLE_CLASSES),
            "retained_examples_cap": len(PILOT_RETAINED_EXAMPLE_CLASSES),
            "note": "every other staged file is deleted as soon as its batch has been evaluated",
        },
        "open_implementation_choices": [
            {
                "id": "OC-1",
                "question": "How many S-13 no-op integrity conditions per pair?",
                "design_text": "§19.1 counts '10 (S-13 no-op control)' per pair — which mirrors the S "
                "factor, but S-13 has no seed dimension (its parameter is how many pre-last rows it "
                "removes), and Amendment A1/D-7 removed its noise-floor role",
                "adopted_default": s13_per_pair,
                "alternative": 10,
                "effect_if_literal": "+"
                f"{(10 - s13_per_pair) * sum(p['pairs_e9_eligible'] for p in per_node)} conditions",
            },
            {
                "id": "OC-2",
                "question": "Are E-9-ineligible live T1 pairs included (TOTAL + S-1 only)?",
                "adopted_default": "yes — design §19.1's condition-count rule covers them explicitly",
                "effect": f"{sum(p['pairs_total_only'] for p in per_node)} live T1 pairs contribute "
                "2 conditions each (TOTAL + S-1)",
            },
            {
                "id": "OC-3",
                "question": "Scope of the S-2 inertness and S-17 negative-control conditions in the pilot",
                "adopted_default": "the same deterministic 3-run pick the validated control block uses "
                "(first three run_ids: eligibility and name order only, never an outcome)",
                "effect": "+4 conditions (+1 negative control)",
            },
        ],
        "assertions_planned": [
            "K-1 … K-7 on every staged condition (subset, target-only, schema, metadata, raw, eligibility, non-trivial)",
            "S-1 ≡ 0 and S-13 ≡ 0 exactly; a non-zero S-13 FAILS the run (D-7)",
            "S-2 ≡ 0 on the control block",
            "S-14 level-label integrity per condition",
            "S-15 the full §11.7 record plus the §17.6 exposure fields per condition",
            "S-16 Δ(F1) == Δ(dropout) exactly on pilot conditions (G15a)",
            "S-17 guard passes on every evaluation, and its `sub`-mode negative control fires",
            "S-18 every pilot run has ≥ 1 active alarm",
        ],
    }


def build_stage6b_plan(
    conditions: list[dict],
    per_node: list[dict],
    runs: dict[str, dict],
    *,
    s: int,
    s13_per_pair: int,
    batch_size: int,
    spawn_seconds: float = PILOT_MEASURED_SPAWN_SECONDS,
    job_ms: float = PILOT_MEASURED_JOB_MS,
) -> dict:
    """Size the stage 6b main run from its enumeration — **read-only over the frozen frame**.

    The enumeration comes from `_stage6b_enumerate`, the same function the executor uses, and gate **G25**
    re-derives the plan from the frozen frame independently and compares (the G22 lesson: the workload the
    researcher approves must be the workload that runs).
    """
    by_class: dict[str, int] = {}
    by_severity: dict[str, int] = {}
    for c in conditions:
        by_class[c["class"]] = by_class.get(c["class"], 0) + 1
        by_severity[c["severity"]] = by_severity.get(c["severity"], 0) + 1

    sizes = [
        (paths.REPO_ROOT / runs[r]["csv"]).stat().st_size
        for r in sorted({c["run_id"] for c in conditions})
        if r in runs
    ]
    mean_bytes = (sum(sizes) / len(sizes)) if sizes else 0.0
    batch_groups = _pilot_batches(conditions, batch_size)
    n_batches = max(1, len(batch_groups))
    largest_batch = max((len(b) for b in batch_groups), default=0)
    model_seconds = len(conditions) * job_ms / 1000.0
    overhead = n_batches * spawn_seconds
    t1 = [p for p in per_node if p["tier"] == "T1"]
    t2 = [p for p in per_node if p["tier"] == "T2"]
    e9 = sum(p["pairs_e9_eligible"] for p in per_node)
    total_only = sum(p["pairs_total_only"] for p in per_node)
    peak_files = largest_batch + len(STAGE6B_RETAINED_EXAMPLE_CLASSES)
    literal_extra = (10 - s13_per_pair) * e9

    return {
        "status": "PLAN ONLY — nothing was generated, staged or evaluated",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "design §19.1/§19.2/§19.3 with decisions D-1…D-11 and the frozen frame (B-2/B-6/B-8)",
        "scope": {
            "t1": "every live T1 pair of the frozen frame (the §7.4 primary-analysis set is its "
                  "live ∧ E-9-eligible ∧ non-floored 193-pair subset)",
            "t2": "every E-9-eligible T2 pair of the frame's 37 eligible nodes — the model-relevance "
                  "sensitivity stratum (H-10), never a position sample",
            "f1": "excluded: design §19.1 makes F1 a pilot equivalence assertion (S-16), not a main-run factor",
        },
        "nodes": per_node,
        "s": s,
        "s13_conditions_per_pair": s13_per_pair,
        "batch_size": batch_size,
        "totals": {
            "pairs": sum(p["pairs"] for p in per_node),
            "pairs_t1": sum(p["pairs"] for p in t1),
            "pairs_t2": sum(p["pairs"] for p in t2),
            "pairs_e9_eligible": e9,
            "pairs_total_only": total_only,
            "conditions": len(conditions),
            "jobs": len(conditions),
            "model_predictions": 2 * len(conditions),
            "by_class": by_class,
            "by_severity": by_severity,
            "by_tier": {"T1": sum(p["conditions"] for p in t1), "T2": sum(p["conditions"] for p in t2)},
        },
        "cost_model": {
            "measured_spawn_seconds_per_invocation": spawn_seconds,
            "measured_job_ms_two_predictions": job_ms,
            "measured_ms_per_evaluation_clean_runs": 24.6,
            "batches": n_batches,
            "estimated_model_seconds": round(model_seconds, 1),
            "estimated_overhead_seconds": round(overhead, 1),
            "estimated_wall_seconds": round(model_seconds + overhead, 1),
            "estimated_wall_minutes": round((model_seconds + overhead) / 60.0, 1),
            "basis": "the pilot's measured constants scaled to this enumeration; the real run replaces "
                     "them with its own per-batch measurements",
        },
        "disk_strategy": {
            "mode": "generate-evaluate-discard (D-2)",
            "peak_staged_files": peak_files,
            "largest_batch": largest_batch,
            "mean_clean_csv_bytes": round(mean_bytes, 1),
            "estimated_peak_staged_bytes": int(peak_files * mean_bytes),
            "estimated_cumulative_staged_bytes": int(len(conditions) * mean_bytes),
            "retained_examples": list(STAGE6B_RETAINED_EXAMPLE_CLASSES),
            "retained_examples_cap": len(STAGE6B_RETAINED_EXAMPLE_CLASSES),
            "note": "every other staged file is deleted as soon as its batch has been evaluated; the "
                    "cumulative figure is the total written over the run, not the footprint at any moment",
        },
        "open_implementation_choices": [
            {
                "id": "OC-1",
                "question": "How many S-13 no-op integrity conditions per pair?",
                "design_text": "§19.1 counts '10 (S-13 no-op control)' per pair — which mirrors the S "
                "factor, but S-13 has no seed dimension (its parameter is how many pre-last rows it "
                "removes), and Amendment A1/D-7 reclassified it as a no-op integrity control, not a "
                "noise floor",
                "adopted_default": s13_per_pair,
                "alternative": 10,
                "effect_if_literal": f"+{literal_extra} conditions "
                f"({len(conditions)} → {len(conditions) + literal_extra})",
                "status": "PRESERVED as a declared choice: the pilot's adopted value is kept; either value "
                "changes only control conditions, never the primary Δ set",
            },
        ],
        "inherited_defaults": [
            {
                "id": "OC-2",
                "statement": "E-9-ineligible live T1 pairs are included with TOTAL + S-1 only; the pilot "
                "adopted yes (design §19.1 covers them explicitly) and the main executor uses the same rule",
                "effect": f"{total_only} live T1 pairs contribute 2 conditions each",
            },
            {
                "id": "OC-3",
                "statement": "The S-2 inertness and S-17 negative-control block uses the same deterministic "
                "3-run pick the validated control block uses (eligibility and name order only, never an outcome)",
                "effect": "+4 conditions (+1 negative control)",
            },
        ],
        "assertions_planned": [
            "K-1 … K-7 on every staged condition (subset, target-only, schema, metadata, raw, eligibility, non-trivial)",
            "S-1 ≡ 0 and S-13 ≡ 0 exactly; a non-zero S-13 FAILS the run (D-7)",
            "S-2 ≡ 0 on the control block",
            "S-14 level-label integrity per condition",
            "S-15 the full §11.7 record plus the §17.6 exposure fields per condition",
            "S-17 guard passes on every evaluation, and its `sub`-mode negative control fires",
            "S-18 every evaluated run has ≥ 1 active alarm",
            "mid-run halt on any K-1…K-7, S-14/S-15 or S-17-mechanism failure (design §19.2)",
            "S-16 is not run here by construction: no F1 conditions exist in the main matrix (design §19.1)",
        ],
    }


def _disk_check(peak_bytes: int) -> dict:
    """B-8: verify the staging volume can hold the estimated peak footprint before anything is written."""
    stage = paths.stage_dir(create=True)
    usage = shutil.disk_usage(str(stage))
    required = max(int(peak_bytes) * STAGE6B_DISK_SAFETY_FACTOR, STAGE6B_DISK_FLOOR_BYTES)
    return {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "volume": str(stage),
        "free_bytes": usage.free,
        "free_gib": round(usage.free / 2**30, 2),
        "estimated_peak_staged_bytes": int(peak_bytes),
        "required_bytes_with_safety_factor": required,
        "safety_factor": STAGE6B_DISK_SAFETY_FACTOR,
        "floor_bytes": STAGE6B_DISK_FLOOR_BYTES,
        "ok": usage.free >= required,
    }


def _stage6b_entry_checks(frame: dict, frame_path: Path) -> list[dict]:
    """Design §19.2's stage 6b entry criteria, each checked against the artefacts rather than asserted.

    B-8 (free disk) is a run-time check (`_disk_check`), performed again immediately before the run.
    """
    log_path = paths.results_dir(create=False) / "pilot_log.json"
    pilot = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {}
    asserts = {a["check"]: a for a in (pilot.get("assertions") or [])}
    s15_name = "S-15 every pilot condition record carries the full §11.7 + §17.6 field set"
    s15 = asserts.get(s15_name)
    funnel = frame.get("funnel") or {}
    primary_total = sum(int(v) for v in (frame.get("primary_pairs_per_node") or {}).values())
    return [
        {
            "criterion": "the frozen frame exists and is dated (B-2)",
            "ok": str(frame.get("status", "")).startswith("FROZEN") and bool(frame.get("built_at_utc")),
            "evidence": {"path": str(frame_path), "status": frame.get("status"),
                         "built_at_utc": frame.get("built_at_utc")},
        },
        {
            "criterion": "stage 6a's assertions all passed and are recorded (design §19.2)",
            "ok": bool(pilot)
            and pilot.get("status") == "COMPLETE"
            and int(pilot.get("assertions_failed", 1)) == 0
            and not (pilot.get("halt") or {}).get("halted"),
            "evidence": {"log": log_path.name, "status": pilot.get("status"),
                         "assertions_passed": pilot.get("assertions_passed"),
                         "assertions_failed": pilot.get("assertions_failed")},
        },
        {
            "criterion": "§17.5's primary population is fixed (Amendment A1, C-4)",
            "ok": int(funnel.get("primary_analysis", -1)) == 193 and primary_total == 193,
            "evidence": {"funnel": funnel, "primary_pairs_per_node_total": primary_total},
        },
        {
            "criterion": "the §17.6 artefact-exposure diagnostic is implemented and asserted per condition (C-3)",
            "ok": bool(s15 and s15.get("passed")),
            "evidence": {"assertion": s15_name, "passed": bool(s15 and s15.get("passed")),
                         "records": (s15 or {}).get("detail", {}).get("records") if isinstance(s15, dict) else None},
        },
    ]


def _sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _max_mtime(root: Path) -> float:
    """Newest mtime under `root` — used to prove `data/raw/**` was not written during the run."""
    newest = 0.0
    for p in root.rglob("*"):
        if p.is_file():
            newest = max(newest, p.stat().st_mtime)
    return newest


def assert_staging_outside_repo(stage: Path) -> None:
    """Rule 1 of the entry-point contract: corrupted files never land inside the repository."""
    resolved = Path(stage).resolve()
    repo = paths.REPO_ROOT.resolve()
    bench = paths.BENCH_ROOT.resolve()
    if resolved == repo or repo in resolved.parents:
        raise paths.HarnessContractError(f"staging directory is inside the repository: {resolved}")
    if resolved == bench or bench in resolved.parents:
        raise paths.HarnessContractError(f"staging directory is inside the benchmark checkout: {resolved}")


def _pilot_batches(
    conditions: list[dict], batch_size: int
) -> list[list[dict]]:
    """Group conditions into batches **without splitting a pair** (the F1 twin needs its dropout).

    Keeping a pair's conditions together is what lets the S-16 twin be built from the dropout that was
    actually staged in the same batch, and it keeps each batch's clean file loaded once.
    """
    batches: list[list[dict]] = []
    current: list[dict] = []
    for run_node in dict.fromkeys((c["run_id"], c["node"]) for c in conditions):
        group = [c for c in conditions if (c["run_id"], c["node"]) == run_node]
        if current and len(current) + len(group) > batch_size:
            batches.append(current)
            current = []
        current += group
    if current:
        batches.append(current)
    return batches


def _build_pilot_condition(
    c: dict, runs: dict[str, dict], stage: Path, built: dict
) -> tuple[dict, dict] | None:
    """Stage one pilot condition. Returns `(job, staged_record)` or `None` when not applicable."""
    run = runs[c["run_id"]]
    clean_csv = paths.REPO_ROOT / run["csv"]
    clean_run = iv.load_run_csv(clean_csv)
    dt, cs = float(run["diagnosis_at"]), float(run["cause_start_at"])
    node = c["node"]
    suffix = f"__k{c['seed_index']}" if c["seed_index"] is not None else ""
    path = stage / f"{c['run_id'].replace('/', '__')}__{c['class']}_{node}{suffix}.csv"
    seed = None

    if c["class"] == "TOTAL_observation_loss":
        rec = iv.build_total(clean_run, node, dt, cs, path)
    elif c["class"] == "S1_noop":
        rec = iv.build_s1_noop(clean_run, node, path)
    elif c["class"] == "WINDOWED_seeded_random":
        seed = iv.seed_from_tuple(
            c["run_id"], node, iv.SEVERITY_WINDOWED, iv.PLACEMENT_RANDOM, c["seed_index"]
        )
        rec = iv.build_windowed(clean_run, node, cs, dt, iv.PLACEMENT_RANDOM, path, seed=seed)
    elif c["class"] == "WINDOWED_recency_targeted":
        rec = iv.build_windowed(clean_run, node, cs, dt, iv.PLACEMENT_RECENCY, path)
    elif c["class"] == "F1_hold_last_value":
        src = built.get(("WINDOWED_recency_targeted", c["run_id"], node))
        if src is None:
            raise iv.IntegrityError("the F1 twin requires its dropout condition in the same batch")
        times = [clean_run.time_s[i] for i in src["removed_indices"]]
        rec = iv.build_f1_hold_last_value(clean_run, node, times, path, diagnosis_at=dt)
    elif c["class"] == "S13_unchanged_input":
        rec = iv.build_s13(clean_run, node, dt, path, k=1)
        if not rec.get("applicable"):
            return None
    else:
        raise iv.IntegrityError(f"unknown pilot condition class: {c['class']!r}")

    if c["class"].startswith("WINDOWED"):
        rec.update(
            iv.realised_severity_fields(
                clean_run,
                iv.load_run_csv(Path(rec["staged_path"])),
                node,
                cs,
                dt,
                set(rec["removed_indices"]),
            )
        )
    rec["class"] = c["class"]
    rec["condition_key"] = f"{c['class']}::{c['run_id']}::{node}::{c['seed_index']}"
    job_id = f"{c['class']}::{c['run_id']}::{node}" + (f"::k{c['seed_index']}" if c["seed_index"] is not None else "")
    job = _job(job_id, run, Path(rec["staged_path"]), label=c["class"], clean_csv=str(clean_csv), target=node)
    if seed is not None:
        job["seed"] = seed
        job["seed_index"] = c["seed_index"]
    return job, rec


def _pilot_execute(args, plan, runs: dict[str, dict]) -> int:
    """Run the stage 6a pilot through the shared sweep executor, with the pilot's own parameters.

    The pilot path used to own this body; it now supplies its parameters to `_run_sweep` so the stage 6b
    main run reuses the same validated machinery (defect repairs F-6…F-9 live in one place, not two).
    """
    from . import node_audit

    nodes = list(node_audit.APPROVED_PILOT_NODES)
    return _run_sweep(
        args, plan, runs,
        run_label="pilot",
        nodes=nodes,
        enumerate_conditions=lambda: _pilot_enumerate(nodes, runs, args.s, args.s13_per_pair),
        purpose="stage 6a pilot — pipeline validation, NOT a result about the research question",
        stage_name="pilot",
        out_log=Path(args.out) if args.out else paths.results_dir() / "pilot_log.json",
        conditions_path=paths.results_dir() / "pilot_conditions.csv",
        sweep_classes=PILOT_SWEEP_CLASSES,
        retained_classes=PILOT_RETAINED_EXAMPLE_CLASSES,
        include_s16=True,
        log_meta={"approval": node_audit.PILOT_APPROVAL},
        s_revision_confirm=True,
        s_revision_note="",
    )


def _run_sweep(
    args,
    plan,
    runs: dict[str, dict],
    *,
    run_label: str,
    nodes: list[tuple[str, str]],
    enumerate_conditions,
    purpose: str,
    stage_name: str,
    out_log: Path,
    conditions_path: Path,
    sweep_classes: tuple[str, ...],
    retained_classes: tuple[str, ...],
    include_s16: bool,
    log_meta: dict,
    s_revision_confirm: bool,
    s_revision_note: str = "",
) -> int:
    """Run a corruption sweep: batch-build, evaluate, assert, **discard** (design §19.3, D-2).

    One implementation for both stages — the stage 6a pilot and the stage 6b main run — because defects
    F-6…F-9 were found and repaired *here*, and a forked copy would let the two drift apart. The caller
    supplies the enumeration, staging-directory name, output paths and log metadata; the pilot's wrapper
    passes exactly the values this code used to hard-code.
    """
    stage = paths.stage_dir() / stage_name
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)
    work = paths.stage_dir() / "work"
    work.mkdir(parents=True, exist_ok=True)

    conditions, per_node, _pairs = enumerate_conditions()
    if len(conditions) != plan["totals"]["conditions"]:
        raise AssertionError(
            f"plan/executor drift: plan says {plan['totals']['conditions']} conditions, executor {len(conditions)}"
        )
    if args.limit_pairs:
        keys = list(dict.fromkeys((c["run_id"], c["node"]) for c in conditions))[: args.limit_pairs]
        keep = set(keys)
        conditions = [c for c in conditions if (c["run_id"], c["node"]) in keep]

    # ------------------------------------------------------------------ entry / contract checks
    assert_staging_outside_repo(stage)
    bench_before = paths.benchmark_status()
    if not paths.benchmark_checkout_is_clean():
        raise paths.HarnessContractError(
            f"the benchmark checkout is not clean/unpinned before the {run_label} run: {bench_before}"
        )
    raw_mtime_before = _max_mtime(paths.DATA_RAW)
    frame_status = json.loads(Path(args.frame).read_text(encoding="utf-8")).get("status")

    assertions: list[dict] = []

    def check(name: str, ok: bool, detail) -> None:
        assertions.append({"check": name, "passed": bool(ok), "detail": detail})

    built: dict[tuple, dict] = {}
    #: Each condition's **own** realised record, keyed by job id. `built` cannot serve this: its key is
    #: `(class, run_id, node)`, so the S seed variants of a pair overwrite each other and only the last
    #: seed survives — defect F-9 (2026-10-11), which also poisoned the §18.2 measurement (F-8).
    built_by_job: dict[str, dict] = {}
    #: §18.2 step-3 evidence: for each `(run_id, node)`, the set of **realised removal tuples** across the
    #: S seeds — the honest source for "can the seed change the realised intervention?" (defect F-8).
    seeded_realisations: dict[tuple, set] = {}
    condition_rows: list[dict] = []
    records: dict[str, dict] = {}
    retained: dict[str, dict] = {}
    #: Paths actually kept on disk for inspection. Tracked explicitly because the per-batch discard
    #: loop re-visits *every* file in the staging directory on each batch, so a class-membership test
    #: alone would delete the retained example in the next batch (defect F-6, 2026-10-11).
    retained_paths: set[Path] = set()
    #: `staged_total` is a **cumulative file-observation count**, not a count of distinct files: each
    #: batch end adds the number of files present at that moment (`staged_total += files_now`), so a file
    #: that survives a batch boundary is counted again at every later batch. In run 4 that is
    #: 4,135 distinct files + the 6 retained examples re-observed at each of the 23 batch ends
    #: (6 x 22 = 132) = 4,267; `discarded_files` counts the *unlink* calls (4,129) and `peak_staged_files`
    #: is the high-water mark (205). The three counters are therefore not a partition of one another, and
    #: none of them is the local `files_now`.
    peak_files = peak_bytes = staged_total = discarded_total = 0
    skipped: list[dict] = []
    halt: dict = {"halted": False, "reason": None}
    offsets: list[float] = []
    t_run0 = time.perf_counter()
    invocations = jobs_evaluated = 0
    live_lookup = _live_lookup()
    t1_names = {n for n, t in nodes if t == "T1"}
    # Failures are collected *per class* and asserted once at the end, so the log stays readable
    # instead of carrying one entry per the ~3.9k conditions (the detail array stays auditable).
    eval_failures: list[dict] = []
    s17s18_violations: list[dict] = []
    s14_violations: list[dict] = []
    s1_violations: list[dict] = []
    s13_violations: list[dict] = []
    s16_violations: list[dict] = []
    s15_violations: list[dict] = []
    s14_checked = s1_checked = s13_checked = s16_checked = s17s18_ok = 0

    batches = _pilot_batches(conditions, args.batch)
    for bi, batch in enumerate(batches, start=1):
        jobs: list[dict] = []
        for c in batch:
            try:
                made = _build_pilot_condition(c, runs, stage, built)
            except iv.IntegrityError as exc:
                check(f"K-1…K-7 {c['class']} {c['run_id']}::{c['node']}", False, str(exc))
                halt.update(halted=True, reason=f"integrity: {exc}")
                continue
            if made is None:
                skipped.append({"condition": c, "reason": "S13_not_applicable"})
                continue
            job, rec = made
            built[(c["class"], c["run_id"], c["node"])] = rec
            built_by_job[job["job_id"]] = rec
            if c["class"] == "WINDOWED_seeded_random":
                seeded_realisations.setdefault((c["run_id"], c["node"]), set()).add(
                    tuple(sorted(rec["removed_indices"]))
                )
            jobs.append(job)

        # ---- generate-evaluate-discard accounting, measured while the batch is on disk
        live = [p for p in stage.iterdir() if p.is_file()]
        files_now = len(live)
        bytes_now = sum(p.stat().st_size for p in live)
        peak_files = max(peak_files, files_now)
        peak_bytes = max(peak_bytes, bytes_now)
        staged_total += files_now

        if not jobs:
            continue
        payload = _write_json(work / f"jobs_{stage_name}_b{bi:04d}.json", {
            "graph_gml": str(_expert_graph_for_bench()), "jobs": jobs,
        })
        out = _run_bench("per-run", payload, work / f"results_{stage_name}_b{bi:04d}.json", paths.BENCH_ROOT)
        invocations += 1
        batch_records = {r["job_id"]: r for r in out["results"]}
        records.update(batch_records)

        # ---- per-condition assertions
        clean_cache: dict[str, object] = {}
        for job in jobs:
            rec = batch_records.get(job["job_id"], {})
            # F-9: the condition's **own** build record. `built` is keyed per (class, run_id, node), so
            # the S seeds of a pair share one entry and the last seed overwrote the rest.
            staged_rec = built_by_job.get(job["job_id"], {})
            label = job["label"]
            jid = job["job_id"]
            if rec.get("status") != "ok":
                eval_failures.append({"job": jid, "error": rec.get("error") or rec.get("status")})
                halt.update(halted=True, reason=f"evaluation failed: {jid}")
                continue
            try:
                assert_s17_record(rec)
                assert_s18_record(rec)
                s17s18_ok += 1
            except AssertionError as exc:
                s17s18_violations.append({"job": jid, "error": str(exc)})
                halt.update(halted=True, reason=str(exc))
            offsets.append(float(rec["elapsed_ms"]))
            jobs_evaluated += 1

            run = runs[job["run_id"]]
            if job["run_id"] not in clean_cache:
                clean_cache[job["run_id"]] = iv.load_run_csv(paths.REPO_ROOT / run["csv"])

            # ---- S-14: the level label must match what was actually constructed
            if label == "TOTAL_observation_loss":
                n_target = len(clean_cache[job["run_id"]].indices_for(job["target"]))
                s14_checked += 1
                if int(staged_rec.get("removed_count", -1)) != n_target:
                    s14_violations.append(
                        {"job": jid, "reason": "TOTAL did not remove every target event",
                         "removed": staged_rec.get("removed_count"), "target_events": n_target}
                    )
            elif label in ("WINDOWED_seeded_random", "WINDOWED_recency_targeted"):
                expect_k = iv.k_for_windowed(int(staged_rec.get("n_v_r") or 0))
                s14_checked += 1
                if int(staged_rec.get("k", -1)) != expect_k:
                    s14_violations.append(
                        {"job": jid, "reason": "k != ceil(n/2)", "k": staged_rec.get("k"), "expected": expect_k}
                    )
            elif label == "S1_noop":
                s1_checked += 1
                if rec.get("delta") != 0.0 or rec.get("predictions_identical") is not True:
                    s1_violations.append(
                        {"job": jid, "delta": rec.get("delta"), "identical": rec.get("predictions_identical")}
                    )
            elif label == "S13_unchanged_input":
                s13_checked += 1
                if rec.get("delta") != 0.0 or rec.get("predictions_identical") is not True:
                    s13_violations.append(
                        {"job": jid, "delta": rec.get("delta"), "identical": rec.get("predictions_identical")}
                    )
            elif label == "F1_hold_last_value":
                src_rec = built.get(("WINDOWED_recency_targeted", job["run_id"], job["target"]))
                eq = iv.assert_s16_equivalence(
                    src_rec, staged_rec, clean_cache[job["run_id"]], float(run["diagnosis_at"])
                )
                d_rec = batch_records.get(
                    f"WINDOWED_recency_targeted::{job['run_id']}::{job['target']}", {}
                )
                s16_checked += 1
                ok = bool(
                    eq["model_visible_rows_equal"]
                    and eq["same_removed_count"]
                    and rec.get("delta") == d_rec.get("delta")
                )
                if not ok:
                    s16_violations.append(
                        {**eq, "job": jid, "delta_f1": rec.get("delta"), "delta_dropout": d_rec.get("delta")}
                    )
                    halt.update(halted=True, reason=f"S-16 equivalence failed: {jid}")

            # ---- the §11.7 + §17.6 condition record (S-15)
            if label in sweep_classes:
                cond = {
                    "run_id": job["run_id"], "target": job["target"], "class": label,
                    "tier": "T1" if job["target"] in t1_names else "T2",
                    "severity": staged_rec.get("severity"), "placement": staged_rec.get("placement"),
                    "k": staged_rec.get("k"), "seed_index": job.get("seed_index"),
                    # C-1 (2026-10-14): a uint64 seed written as a number is rounded by float64 above
                    # 2**53. Serialise the exact decimal string so the condition table alone carries the
                    # draw. The run-4 table predates this and is preserved byte-for-byte; its exact seeds
                    # remain recoverable from the tuple columns (gate G23) and the writer is lossless from
                    # this point on (gate G24).
                    "seed": iv.serialize_seed(job["seed"]) if job.get("seed") is not None else None,
                    "n_v_r": staged_rec.get("n_v_r"), "removed_count": staged_rec.get("removed_count"),
                    "W": staged_rec.get("W"), "L": staged_rec.get("L"), "W_over_L": staged_rec.get("W_over_L"),
                    "E_v_r": staged_rec.get("E_v_r"),
                    "loss_covers_last_event": staged_rec.get("loss_covers_last_event"),
                    "min_event_spacing": staged_rec.get("min_event_spacing"),
                    "tie_exposure": staged_rec.get("tie_exposure"),
                    "clean_AP3": rec.get("clean_ap3"), "AP3": rec.get("ap3"), "delta": rec.get("delta"),
                    "floor_ceiling_status": population.floor_ceiling_status(rec.get("clean_ap3")),
                    "is_live_pair": bool(live_lookup.get((job["run_id"], job["target"]), False)),
                    "exclusion_reason": "",
                    "foreign_inversion_count": rec.get("foreign_inversion_count"),
                    "foreign_displacement_count": rec.get("foreign_displacement_count"),
                    "target_rank_move": rec.get("target_rank_move"),
                    "artefact_exposed": rec.get("artefact_exposed"),
                    "staged_bytes": Path(job["csv"]).stat().st_size if Path(job["csv"]).exists() else None,
                }
                missing = population.validate_condition_record(cond)
                cond["s15_missing_fields"] = missing
                cond["s15_valid"] = not missing
                if missing:
                    s15_violations.append({"job": jid, "missing": missing})
                    halt.update(halted=True, reason=f"S-15 missing fields: {jid}")
                condition_rows.append(cond)

        # ---- discard: delete every staged file except the enumerated retained examples
        for p in sorted(stage.iterdir()):
            if not p.is_file():
                continue
            if p in retained_paths:
                continue
            klass = next((c for c in retained_classes if f"__{c}_" in p.name), None)
            if klass and klass not in retained:
                retained[klass] = {
                    "class": klass, "name": p.name, "bytes": p.stat().st_size, "sha256": _sha256_of(p),
                    "why": "one retained example per condition class (design §19.3)",
                }
                retained_paths.add(p)
                continue
            p.unlink()
            discarded_total += 1
        if halt["halted"]:
            break

    # ---------------------------------------------------------------- the pilot-level control block
    if not halt["halted"]:
        # OC-3: S-2 inertness and the S-17 `sub`-mode negative control, on the same deterministic
        # 3-run pick the validated control block uses (eligibility and name order only, never a Δ).
        jobs = []
        neg_run_id, neg_run = sorted(runs.items())[0]
        group_dir = paths.BENCH_ROOT / "data" / "dig_twin" / neg_run["group"]
        jobs.append(
            _job(
                f"negctl::{neg_run_id}", neg_run, paths.REPO_ROOT / neg_run["csv"],
                label="S17_negative_control", mode="sub", on_guard_error="record",
                sub_relevant_nodes=_sub_relevant_nodes(group_dir),
            )
        )
        s2_conditions = []
        for pick in _pick_deterministic_targets(runs, n_runs=3):
            if not pick["s2_target"]:
                continue
            clean_run = iv.load_run_csv(paths.REPO_ROOT / pick["run"]["csv"])
            path = stage / f"{pick['run_id'].replace('/', '__')}__S2_{pick['s2_target']}.csv"
            rec = iv.build_s2_inertness(clean_run, pick["s2_target"], path)
            if not rec.get("applicable"):
                continue
            jobs.append(
                _job(
                    f"S2::{pick['run_id']}::{pick['s2_target']}", pick["run"], path,
                    label="S2_inertness", clean_csv=str(paths.REPO_ROOT / pick["run"]["csv"]),
                    target=pick["s2_target"],
                )
            )
            s2_conditions.append(pick["run_id"])
        if jobs:
            live = [p for p in stage.iterdir() if p.is_file()]
            peak_files = max(peak_files, len(live))
            peak_bytes = max(peak_bytes, sum(p.stat().st_size for p in live))
            staged_total += len(live)
            payload = _write_json(work / f"jobs_{stage_name}_control.json", {
                "graph_gml": str(_expert_graph_for_bench()), "jobs": jobs,
            })
            out = _run_bench("per-run", payload, work / f"results_{stage_name}_control.json", paths.BENCH_ROOT)
            invocations += 1
            for rec in out["results"]:
                records[rec["job_id"]] = rec
            neg = records.get(f"negctl::{neg_run_id}")
            check(
                "S-17 negative control fires under `sub` mode",
                bool(neg and neg.get("guard_failed") and neg.get("status") == "guard_failed_recorded"),
                (neg or {}).get("guard_error", "no record"),
            )
            for rid in s2_conditions:
                rec = records.get(f"S2::{rid}")
                if not rec:
                    continue
                check(f"S-2 {rid}: Δ ≡ 0", rec.get("delta") == 0.0, rec.get("delta"))
            for p in sorted(stage.iterdir()):
                if p.is_file() and "__S2_" not in p.name and not any(
                    f"__{k}_" in p.name for k in retained_classes
                ):
                    p.unlink()
                    discarded_total += 1
        for p in sorted(stage.iterdir()):
            if p.is_file() and "__S2_" in p.name:
                p.unlink()
                discarded_total += 1

    wall = time.perf_counter() - t_run0

    # ------------------------------------------------------------------------- contract after the run
    bench_after = paths.benchmark_status()
    raw_mtime_after = _max_mtime(paths.DATA_RAW)
    check(f"the benchmark checkout is unmodified after the {run_label}", paths.benchmark_checkout_is_clean(), bench_after)
    check(
        f"data/raw/** was not written during the {run_label}",
        raw_mtime_after <= raw_mtime_before,
        {"before": raw_mtime_before, "after": raw_mtime_after},
    )
    # Batches never split a pair, so a batch may exceed `--batch` by at most one pair's condition count
    # (S + 5 at S = 10) plus the control block's retained files.
    check(
        "generate-evaluate-discard bounded the staged footprint",
        peak_files <= args.batch + args.s + 20,
        {"peak_files": peak_files, "peak_bytes": peak_bytes, "batch": args.batch},
    )
    # design §19.3: the retained examples are a **requirement**, so assert they are actually on disk,
    # by explicit path rather than by class-name membership in the file name (defect F-6, 2026-10-11:
    # the per-batch discard loop deleted them as soon as a later batch revisited the directory).
    on_disk = sorted(p.name for p in stage.iterdir() if p.is_file())
    check(
        "one retained example per condition class persists on disk (design §19.3)",
        len(retained) == len(retained_classes)
        and all(p.exists() for p in retained_paths)
        and len(on_disk) == len(retained_classes),
        {"retained_classes": sorted(retained), "retained_on_disk": on_disk},
    )

    # ---------------------------------------------------------- §18.2 seed-spread measurement (6a output)
    # §18.2 step 3 defines degeneracy on **the pair**: "the pair has no freedom in where the window goes
    # (e.g. n = k, so every seed removes the same rows on the same events)". `build_windowed` draws the
    # block onset uniformly from the `onset_options = n - k + 1` positions that fit, so a pair is
    # structurally degenerate exactly when `onset_options <= 1`. The realised intervention is compared
    # **within a pair** across its S seeds from `seeded_realisations` (filled per condition at build
    # time); pairs whose seed cannot change the draw are labelled `non-degenerate-insufficient` and
    # excluded from the decision (§18.2 step 3). Two defects were found and repaired on 2026-10-11 while
    # executing the pilot: F-7 — the measurement pooled removal sets across a node's pairs, letting an
    # `n ≡ 1` node (`HP_Pump_Ok`, where no seed can change the draw) masquerade as non-degenerate with a
    # spurious spread of 0.1667 and a "REVIEW REQUIRED"; F-8 — it then read `built`, whose key collapses
    # the S seeds to one record, making every pair look degenerate. It now reads `seeded_realisations`.
    pair_rows: dict[tuple, list[dict]] = {}
    for row in condition_rows:
        if row["class"] != "WINDOWED_seeded_random":
            continue
        pair_rows.setdefault((row["target"], row["placement"], row["run_id"]), []).append(row)

    grouped: dict[tuple, list[dict]] = {}
    for (node, placement, run_id), rows in sorted(pair_rows.items()):
        removals = seeded_realisations.get((run_id, node), set())
        deltas = [r["delta"] for r in rows if r["delta"] is not None]
        n_v_r = int(rows[0].get("n_v_r") or 0)
        kk = int(rows[0].get("k") or 0)
        onset_options = max(n_v_r - kk + 1, 1)
        degenerate = onset_options <= 1
        grouped.setdefault((node, placement), []).append(
            {
                "run_id": run_id, "n_conditions": len(rows),
                "n_v_r": n_v_r, "k": kk, "onset_options": onset_options,
                "distinct_realised_removals": len(removals),
                "degenerate": degenerate,
                "status": "non-degenerate-insufficient" if degenerate else "usable",
                "delta_min": min(deltas) if deltas else None,
                "delta_max": max(deltas) if deltas else None,
                "delta_spread": (max(deltas) - min(deltas)) if deltas else None,
            }
        )
    seed_spread = []
    for (node, placement), pairs in sorted(grouped.items()):
        live = [p for p in pairs if not p["degenerate"]]
        seed_spread.append(
            {
                "node": node, "placement": placement,
                "n_pairs": len(pairs), "n_pairs_non_degenerate": len(live),
                "n_conditions": sum(p["n_conditions"] for p in pairs),
                "all_pairs_degenerate": len(live) == 0,
                "max_delta_spread_over_non_degenerate_pairs": (
                    max((p["delta_spread"] or 0.0) for p in live) if live else 0.0
                ),
                "pairs": pairs,
            }
        )

    # ---- §18.2 seed-bookkeeping guards (added with the F-8 repair, 2026-10-11): make a future seed
    # collapse or a mis-scaled placement space fail loudly instead of silently changing the decision.
    pair_entries = [p for g in seed_spread for p in g["pairs"]]
    with_freedom = [p for p in pair_entries if p["onset_options"] >= 2]
    check(
        "§18.2 seed bookkeeping: every seeded pair carries its S conditions within its placement space",
        all(p["n_conditions"] == args.s for p in pair_entries)
        and all(1 <= p["distinct_realised_removals"] <= max(1, p["onset_options"]) for p in pair_entries),
        {
            "seeded_pairs": len(pair_entries),
            "expected_conditions_per_pair": args.s,
            "pairs_with_placement_freedom": len(with_freedom),
        },
    )
    check(
        "§18.2 sees seed-driven variation where the pair has placement freedom (F-8 guard)",
        any(p["distinct_realised_removals"] >= 2 for p in with_freedom),
        {
            "pairs_with_placement_freedom": len(with_freedom),
            "pairs_with_seed_variation": sum(1 for p in with_freedom if p["distinct_realised_removals"] >= 2),
        },
    )

    # ------------------------------------------------------------------ the aggregated assertions
    check(
        f"S-17 (mode guard) and S-18 (active alarm) hold on every {run_label} evaluation",
        s17s18_violations == [],
        {"checked_ok": s17s18_ok, "violations": s17s18_violations[:5]},
    )
    check(f"no {run_label} evaluation failed outright", eval_failures == [], eval_failures[:5])
    check(
        "S-14 level-label integrity on every sweep condition",
        s14_violations == [],
        {"checked": s14_checked, "violations": s14_violations[:5]},
    )
    check(
        f"S-1 ≡ 0 on every {run_label} S-1 condition",
        s1_violations == [],
        {"checked": s1_checked, "violations": s1_violations[:5]},
    )
    check(
        f"S-13 ≡ 0 on every {run_label} S-13 condition (D-7: a non-zero result FAILS the run)",
        s13_violations == [],
        {"checked": s13_checked, "violations": s13_violations[:5]},
    )
    if include_s16:
        check(
            "S-16 Δ(F1) == Δ(dropout) exactly on every pilot pair (G15a)",
            s16_violations == [],
            {"checked": s16_checked, "violations": s16_violations[:5]},
        )
    check(
        f"S-15 every {run_label} condition record carries the full §11.7 + §17.6 field set",
        s15_violations == [],
        {"records": len(condition_rows), "violations": s15_violations[:5]},
    )

    failed = [a for a in assertions if not a["passed"]]
    log = {
        "status": "HALTED" if halt["halted"] else "COMPLETE",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "purpose": purpose,
        "mode": paths.APPROVED_MODE,
        "k": paths.PRIMARY_K,
        "s": args.s,
        "s13_conditions_per_pair": args.s13_per_pair,
        "batch_size": args.batch,
        "limit_pairs": args.limit_pairs,
        **log_meta,
        "nodes": per_node,
        "planned_conditions": plan["totals"]["conditions"],
        "executed": {
            "sweep_condition_records": len(condition_rows),
            "jobs_with_status_ok": jobs_evaluated,
            "jobs_recorded": len(records),
            "skipped_not_applicable": len(skipped),
            "model_predictions": 2 * jobs_evaluated,
            "invocations": invocations,
        },
        "cost": {
            "total_wall_seconds": round(wall, 3),
            "mean_job_ms": round(sum(offsets) / len(offsets), 3) if offsets else None,
            "max_job_ms": round(max(offsets), 3) if offsets else None,
            "seconds_per_invocation": round(wall / invocations, 3) if invocations else None,
        },
        "disk_strategy": {
            "mode": "generate-evaluate-discard (D-2)",
            "peak_staged_files": peak_files,
            "peak_staged_bytes": peak_bytes,
            "staged_file_instances": staged_total,
            "discarded_files": discarded_total,
            "retained_examples": retained,
            "retained_examples_cap": len(retained_classes),
            "final_stage_dir_files": len([p for p in stage.iterdir() if p.is_file()]),
        },
        "integrity": {
            "staging_dir": str(stage),
            "staging_outside_repo_and_checkout": True,
            "bench_head_before": bench_before["head"],
            "bench_head_after": bench_after["head"],
            "bench_status_after": bench_after["status_short"],
            "raw_newest_mtime_before": raw_mtime_before,
            "raw_newest_mtime_after": raw_mtime_after,
            "frame": {"input": str(args.frame), "status": frame_status},
        },
        "assertions": assertions,
        "assertions_passed": len(assertions) - len(failed),
        "assertions_failed": len(failed),
        "halt": halt,
        "s_revision_measurement": {
            "unit": "the pair (node x placement x run) — §18.2 step 3; a pair with "
                    "`onset_options = n - k + 1 <= 1` has no placement freedom, is labelled "
                    "`non-degenerate-insufficient` and excluded from the decision",
            "groups": seed_spread,
            "non_degenerate_groups": [g for g in seed_spread if g["n_pairs_non_degenerate"] > 0],
            "pairs": len(pair_entries),
            "pairs_degenerate": sum(1 for p in pair_entries if p["degenerate"]),
            "pairs_with_placement_freedom": len(with_freedom),
            "pairs_with_seed_variation": sum(1 for p in with_freedom if p["distinct_realised_removals"] >= 2),
            "max_delta_spread_over_non_degenerate_pairs": max(
                (g["max_delta_spread_over_non_degenerate_pairs"] for g in seed_spread), default=0.0
            ),
            "decision": (
                "keep S = 10"
                if not any(g["max_delta_spread_over_non_degenerate_pairs"] > 0 for g in seed_spread)
                else "REVIEW REQUIRED: at least one non-degenerate pair shows a non-zero seed-to-seed spread"
            ),
            "requires_researchers_confirmation": s_revision_confirm,
            **({"note": s_revision_note} if s_revision_note else {}),
        },
    }
    _write_json(out_log, log)
    if condition_rows:
        pd.DataFrame(condition_rows).to_csv(conditions_path, index=False)

    print(f"{run_label}: {log['status']} | {len(condition_rows)} conditions | {invocations} invocations | "
          f"{round(wall, 1)}s | assertions {log['assertions_passed']}/{len(assertions)} | "
          f"peak staged {peak_files} files / {peak_bytes/1e6:.2f} MB -> {out_log}")
    for a in failed:
        print(f"  [FAIL] {a['check']}: {json.dumps(a['detail'])[:200]}")
    return 0 if (log["assertions_failed"] == 0 and not halt["halted"]) else 1


def _assert_smoke_isolation(out_dir: Path, written: list[Path], stage_name: str) -> None:
    """Refuse any smoke-run output that could collide with pinned evidence (checked before writing).

    A smoke run exists to prove the executor works; it must be *incapable* of touching the experiment's
    artefacts. Three properties are enforced: its files never carry a canonical artefact name, it uses
    its own staging directory (never the main run's), and it never writes into the stage 6a pilot
    evidence, the benchmark checkout, `data/`, `configs/` or the repository root.
    """
    collisions = sorted({p.name for p in written} & set(STAGE6B_CANONICAL_ARTEFACT_NAMES))
    if collisions:
        raise paths.HarnessContractError(
            f"a smoke run must not write a canonical artefact name: {collisions}"
        )
    if stage_name != STAGE6B_SMOKE_STAGE_NAME:
        raise paths.HarnessContractError(
            f"a smoke run must use its own staging directory ({STAGE6B_SMOKE_STAGE_NAME}), not {stage_name!r}"
        )
    resolved = Path(out_dir).resolve()
    repo = paths.REPO_ROOT.resolve()
    bench = paths.BENCH_ROOT.resolve()
    pilot_dir = paths.results_dir(create=False).resolve()
    if resolved == bench or bench in resolved.parents:
        raise paths.HarnessContractError(f"a smoke run must not write into the benchmark checkout: {resolved}")
    if resolved == pilot_dir or pilot_dir in resolved.parents:
        raise paths.HarnessContractError(
            f"a smoke run must not write into the stage 6a pilot evidence: {resolved}"
        )
    protected = (repo, (repo / "data").resolve(), (repo / "configs").resolve())
    if resolved in protected or any(p in resolved.parents for p in protected[1:]):
        raise paths.HarnessContractError(f"a smoke run must not write into a protected input tree: {resolved}")


def _stage6b_output_spec(args) -> dict:
    """Where a stage 6b execution writes and under which labels — canonical, or isolated smoke.

    The main run keeps the canonical names in `results/stage6/main`. Smoke mode writes its own file names
    into its own directory (default `results/stage6/main/smoke`, overridable with `--smoke-out-dir`) after
    passing `_assert_smoke_isolation`, so it cannot overwrite — or be mistaken for — the experiment.
    """
    if getattr(args, "smoke", False):
        out_dir = (
            Path(args.smoke_out_dir)
            if getattr(args, "smoke_out_dir", None)
            else paths.main_dir() / STAGE6B_SMOKE_DIR_NAME
        )
        spec = {
            "smoke": True,
            "out_dir": out_dir,
            "out_log": out_dir / STAGE6B_SMOKE_LOG_NAME,
            "conditions": out_dir / STAGE6B_SMOKE_CONDITIONS_NAME,
            "plan": out_dir / "stage6b_smoke_plan.json",
            "stage_name": STAGE6B_SMOKE_STAGE_NAME,
            "run_label": "stage 6b SMOKE",
            "purpose": "stage 6b SMOKE TEST — bounded diagnostic execution of the shared executor "
                       "(staging, evaluation, assertions, record writing). It is NOT the experiment and "
                       "its Δ values are plumbing diagnostics, never research results",
        }
        _assert_smoke_isolation(out_dir, [spec["out_log"], spec["conditions"], spec["plan"]], spec["stage_name"])
        out_dir.mkdir(parents=True, exist_ok=True)
        return spec
    return {
        "smoke": False,
        "out_dir": paths.main_dir(),
        "out_log": paths.main_dir() / "stage6b_log.json",
        "conditions": paths.main_dir() / "stage6b_conditions.csv",
        "plan": paths.main_dir() / "stage6b_plan.json",
        "stage_name": "main",
        "run_label": "stage 6b",
        "purpose": "stage 6b main sweep — the experiment's measurement run (design §19.2)",
    }


def _stage6b_execute(
    args, plan, runs: dict[str, dict], frame: dict, frame_path: Path, enumerate_conditions=None
) -> int:
    """Run the stage 6b sweep (main or smoke) through the shared executor.

    The B-8 free-disk guard is re-checked here, immediately before anything is written; the entry
    criteria are attached to the log so the run records what it was allowed to do and why. The smoke
    caller passes its bounded `enumerate_conditions`; the main run leaves it `None` for the frame-wide
    enumeration.
    """
    spec = _stage6b_output_spec(args)
    disk = _disk_check(int(plan["disk_strategy"]["estimated_peak_staged_bytes"]))
    if not disk["ok"]:
        print(
            f"REFUSING: the B-8 free-disk check failed ({disk['free_gib']} GiB free < "
            f"{disk['required_bytes_with_safety_factor']} bytes required) on {disk['volume']}",
            file=sys.stderr,
        )
        return 2
    if enumerate_conditions is None:
        enumerate_conditions = lambda: _stage6b_enumerate(frame, runs, args.s, args.s13_per_pair)
    nodes = [(n, "T1") for n in frame["tiers"]["T1_nodes"]]
    nodes += [(n, "T2") for n, c in frame["t2_node_eligible_pairs"].items() if int(c) > 0]
    log_meta = {
        "entry_criteria": _stage6b_entry_checks(frame, frame_path),
        "disk_check": disk,
        "frame": str(frame_path),
    }
    if spec["smoke"]:
        _write_json(
            spec["plan"],
            {
                **plan,
                "status": "SMOKE PLAN — a bounded diagnostic execution, NOT the stage 6b experiment",
                "written_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            },
        )
        log_meta["smoke_test"] = {
            "diagnostic_only": spec["purpose"],
            "pairs_per_tier": int(getattr(args, "pairs_per_tier", 0) or 0),
            "selection": plan.get("smoke_selection"),
            "outputs": {
                "dir": str(spec["out_dir"]),
                "log": spec["out_log"].name,
                "conditions": spec["conditions"].name,
                "plan": spec["plan"].name,
            },
            "staging_dir_name": spec["stage_name"],
            "canonical_names_refused": list(STAGE6B_CANONICAL_ARTEFACT_NAMES),
        }
    return _run_sweep(
        args, plan, runs,
        run_label=spec["run_label"],
        nodes=nodes,
        enumerate_conditions=enumerate_conditions,
        purpose=spec["purpose"],
        stage_name=spec["stage_name"],
        out_log=spec["out_log"],
        conditions_path=spec["conditions"],
        sweep_classes=PILOT_SWEEP_CLASSES,
        retained_classes=STAGE6B_RETAINED_EXAMPLE_CLASSES,
        include_s16=False,
        log_meta=log_meta,
        s_revision_confirm=False,
        s_revision_note="S = 10 was decided on 2026-10-11 (decision record §9); the measurement is "
                        "reported here for integrity only, not as a pending revision",
    )


def cmd_stage6b(args) -> int:
    """Stage 6b main-run driver (design §19.2): frame-wide, plan-first, entry-gated.

    `--dry-run` writes the plan, the workload recalculated from the frozen frame and the B-8 free-disk
    check — generating, staging and evaluating nothing. Execution requires `--confirm-entry` after the
    researcher's explicit go-ahead and refuses while any design §19.2 entry criterion is unmet.

    `--smoke --pairs-per-tier N` is a **separate, bounded diagnostic execution** of the same shared
    executor: it covers T1 and T2 (one pair per distinct node per tier, plus each tier's first
    E-9-ineligible pair for the `TOTAL` + S-1 branch), writes only isolated smoke artefacts, and never
    runs, or stands in for, the experiment. It also requires `--confirm-entry`, and cannot be combined
    with `--dry-run` or `--limit-pairs`.
    """
    paths.check_paths()
    frame_path = Path(args.frame)
    frame = json.loads(frame_path.read_text(encoding="utf-8"))
    if not str(frame.get("status", "")).startswith("FROZEN"):
        print(f"REFUSING: the frame at {frame_path} is not FROZEN (status={frame.get('status')!r})", file=sys.stderr)
        return 2
    smoke_mode = bool(getattr(args, "smoke", False))
    if smoke_mode and args.dry_run:
        print(
            "REFUSING: `--smoke` is an execution mode and `--dry-run` is the main run's plan-only path; "
            "a smoke plan would otherwise be written to the canonical plan path. Run `--smoke "
            "--pairs-per-tier N` for the bounded diagnostic (its plan is written beside its own log).",
            file=sys.stderr,
        )
        return 2
    if smoke_mode and args.limit_pairs:
        print(
            "REFUSING: `--smoke` selects pairs per tier (so T1 **and** T2 are exercised); `--limit-pairs` "
            "would take the first N pairs in enumeration order, which are T1 only. Use one or the other.",
            file=sys.stderr,
        )
        return 2
    if smoke_mode and int(getattr(args, "pairs_per_tier", 0) or 0) < 1:
        print(
            "REFUSING: `--smoke` needs `--pairs-per-tier N` (N >= 1) so the bounded diagnostic states "
            "its own breadth.",
            file=sys.stderr,
        )
        return 2
    if not args.dry_run and not args.confirm_entry:
        what = "the stage 6b smoke test" if smoke_mode else "stage 6b"
        print(
            f"REFUSING: {what} requires the researcher's explicit go-ahead for this run (design §19.2). "
            "Every entry criterion is checked mechanically: run `--dry-run` for the plan and the workload, "
            "and re-run with `--confirm-entry` once the go-ahead is given.",
            file=sys.stderr,
        )
        return 2
    runs = {r["run_id"]: r for r in frame["runs"] if r.get("ok")}
    entry = _stage6b_entry_checks(frame, frame_path)
    conditions, per_node, pairs_by_key = _stage6b_enumerate(frame, runs, args.s, args.s13_per_pair)
    smoke_inputs = None
    if smoke_mode:
        smoke_inputs = _stage6b_smoke_inputs(
            pairs_by_key, args.s, args.s13_per_pair, int(args.pairs_per_tier)
        )
        plan = build_stage6b_plan(
            smoke_inputs["conditions"], smoke_inputs["per_node"], runs,
            s=args.s, s13_per_pair=args.s13_per_pair, batch_size=args.batch,
            spawn_seconds=args.spawn_seconds, job_ms=args.job_ms,
        )
        plan["status"] = "SMOKE PLAN — a bounded diagnostic execution, NOT the stage 6b experiment"
        plan["smoke_selection"] = smoke_inputs["selection"]
    else:
        plan = build_stage6b_plan(
            conditions, per_node, runs,
            s=args.s, s13_per_pair=args.s13_per_pair, batch_size=args.batch,
            spawn_seconds=args.spawn_seconds, job_ms=args.job_ms,
        )
    plan["entry_criteria"] = entry
    if args.dry_run:
        # B-8: the free-disk check is performed and recorded even in plan-only mode.
        plan["disk_check"] = _disk_check(int(plan["disk_strategy"]["estimated_peak_staged_bytes"]))
        out_path = Path(args.out) if args.out else paths.main_dir() / "stage6b_plan.json"
        _write_json(out_path, plan)
        t, c, d = plan["totals"], plan["cost_model"], plan["disk_strategy"]
        print(
            f"stage 6b plan: {t['pairs']} pairs (T1 {t['pairs_t1']} / T2 {t['pairs_t2']}) | "
            f"{t['conditions']} conditions | {c['batches']} batches | "
            f"~{c['estimated_wall_minutes']} min ({c['estimated_wall_seconds']}s) | "
            f"peak staged {d['peak_staged_files']} files / {d['estimated_peak_staged_bytes'] / 1e6:.1f} MB | "
            f"free {plan['disk_check']['free_gib']} GiB (B-8 {'ok' if plan['disk_check']['ok'] else 'INSUFFICIENT'})"
        )
        for p in plan["nodes"]:
            if p["tier"] == "T1":
                print(
                    f"  {p['node']:<15} T1 pairs={p['pairs']:<4} (E-9 {p['pairs_e9_eligible']:<3} "
                    f"total-only {p['pairs_total_only']:<2}) conditions={p['conditions']}"
                )
        t2 = [p for p in plan["nodes"] if p["tier"] == "T2"]
        print(f"  T2 stratum: {len(t2)} nodes, {t['pairs_t2']} E-9-eligible pairs, {t['by_tier']['T2']} conditions")
        unmet = [c2["criterion"] for c2 in entry if not c2["ok"]]
        print(f"  entry criteria: {len(entry) - len(unmet)}/{len(entry)} met" + (f" | UNMET: {unmet}" if unmet else ""))
        print(
            "  nothing was staged or evaluated; the run itself requires `--confirm-entry` and the "
            "researcher's go-ahead"
        )
        print(f"-> {out_path}")
        return 0
    unmet = [c2["criterion"] for c2 in entry if not c2["ok"]]
    if unmet:
        label = "stage 6b smoke test" if smoke_mode else "stage 6b"
        print(f"REFUSING: {label} entry criteria unmet: {unmet}", file=sys.stderr)
        return 2
    if smoke_mode:
        try:
            _stage6b_output_spec(args)  # fail fast: a smoke that is not isolated must write nothing
        except paths.HarnessContractError as exc:
            print(f"REFUSING: {exc}", file=sys.stderr)
            return 2
        sel = smoke_inputs["selection"]
        print(
            f"stage 6b SMOKE TEST — bounded diagnostic execution (NOT the experiment, NOT a result): "
            f"{len(sel['pairs'])} pairs of {sel['of_total_pairs']} | "
            f"{plan['totals']['conditions']} conditions | T1 {plan['totals']['by_tier']['T1']} / "
            f"T2 {plan['totals']['by_tier']['T2']} conditions | outputs in an isolated smoke directory"
        )
        for p in sel["pairs"]:
            print(f"  {p['tier']} {p['node']:<15} {p['run_id']:<26} n={p['n_in_interval']:<3} {p['reason']}")
        try:
            return _stage6b_execute(
                args, plan, runs, frame, frame_path,
                enumerate_conditions=lambda: (
                    smoke_inputs["conditions"], smoke_inputs["per_node"], smoke_inputs["pairs_by_key"]
                ),
            )
        except paths.HarnessContractError as exc:
            print(f"REFUSING: {exc}", file=sys.stderr)
            return 2
    return _stage6b_execute(args, plan, runs, frame, frame_path)


def cmd_pilot(args) -> int:
    """Stage 6a pilot driver: approval gate, entry gate, plan (`--dry-run`) or the GED sweep."""
    from . import node_audit

    status = node_audit.approval_status()
    if not status["approved"]:
        print(
            "REFUSING: no pilot node list is APPROVED. The 2026-10-10 list was audited "
            "(results/stage6/pilot/pilot_node_candidates_audit.json) but "
            "`node_audit.APPROVED_PILOT_NODES` is empty.",
            file=sys.stderr,
        )
        return 2
    if args.nodes:
        given = [n.strip() for n in args.nodes.split(",") if n.strip()]
        if given != status["approved_nodes"]:
            print(
                "REFUSING: `--nodes` does not match the APPROVED list, element for element.\n"
                f"  approved: {status['approved_nodes']}\n  given:    {given}",
                file=sys.stderr,
            )
            return 2
    # `--dry-run` plans and reports only: it stages nothing and evaluates nothing, so it does not need the
    # entry confirmation. Execution does (D-1: every §21.4 confirmation before the pilot starts).
    if not args.confirm_entry and not args.dry_run:
        print(
            "REFUSING: stage 6a requires the entry confirmation. Every design §21.4 decision is recorded "
            "(D-1…D-11 in results/stage6/STAGE6_PILOT_ENTRY_DECISION_RECORD.md) and the six-node list is "
            "approved (§8 of that record), but D-1 requires each confirmation before the pilot starts. "
            "Re-run with `--confirm-entry` once you are satisfied the entry criteria are met "
            "(`--dry-run` prints the plan and workload without executing anything).",
            file=sys.stderr,
        )
        return 2

    paths.check_paths()
    frame_path = Path(args.frame)
    frame = json.loads(frame_path.read_text(encoding="utf-8"))
    if not str(frame.get("status", "")).startswith("FROZEN"):
        print(f"REFUSING: the frame at {frame_path} is not FROZEN (status={frame.get('status')!r})", file=sys.stderr)
        return 2
    runs = {r["run_id"]: r for r in frame["runs"] if r.get("ok")}

    plan = build_pilot_plan(
        list(node_audit.APPROVED_PILOT_NODES),
        runs,
        s=args.s,
        s13_per_pair=args.s13_per_pair,
        batch_size=args.batch,
        spawn_seconds=args.spawn_seconds,
        job_ms=args.job_ms,
    )
    if args.limit_pairs:
        plan["limit_pairs"] = args.limit_pairs
    if args.dry_run:
        out_path = Path(args.out) if args.out else paths.results_dir() / "pilot_plan.json"
        plan["status"] = "PLAN ONLY — nothing was generated, staged or evaluated"
        _write_json(out_path, plan)
        t = plan["totals"]
        c = plan["cost_model"]
        print(
            f"pilot plan: {t['pairs']} pairs | {t['conditions']} conditions | {c['batches']} batches | "
            f"~{c['estimated_wall_seconds']}s model+overhead | peak staged "
            f"{plan['disk_strategy']['peak_staged_files']} files / "
            f"{plan['disk_strategy']['estimated_peak_staged_bytes'] / 1e6:.1f} MB"
        )
        for p in plan["nodes"]:
            print(
                f"  {p['node']:<15} {p['tier']:<3} {p['subsystem']:<15} pairs={p['pairs']:<4} "
                f"(E-9 {p['pairs_e9_eligible']:<4} total-only {p['pairs_total_only']:<2}) "
                f"conditions={p['conditions']:<5} median n={p['median_n_in_interval']} max n={p['max_n_in_interval']}"
            )
        print(
            "  nothing was staged or evaluated; the run itself still requires `--confirm-entry` "
            "and the researcher's go-ahead"
        )
        print(f"-> {out_path}")
        return 0

    return _pilot_execute(args, plan, runs)


# -------------------------------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    # A long sweep (hours of staging + evaluation) must not lose its exit status to a console that
    # cannot encode the run summary's typography — see `paths.enable_utf8_console` (2026-10-14).
    paths.enable_utf8_console()
    parser = argparse.ArgumentParser(description="Stage 6 pilot harness (project side)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_clean = sub.add_parser("clean", help="evaluate the 100 clean runs")
    p_clean.add_argument("--frame", default=str(paths.results_dir(create=False) / "frame_pre_clean.json"))
    p_clean.add_argument("--out", default=None)
    p_clean.set_defaults(func=cmd_clean)

    p_anchor = sub.add_parser("anchor", help="cross-check against the released group evaluator")
    p_anchor.add_argument("--out", default=None)
    p_anchor.set_defaults(func=cmd_anchor)

    p_ctl = sub.add_parser("controls", help="run S-1 / S-2 / S-13 and the S-17 negative control")
    p_ctl.add_argument("--frame", default=str(paths.results_dir(create=False) / "frame_pre_clean.json"))
    p_ctl.add_argument("--out", default=None)
    p_ctl.add_argument("--control-runs", type=int, default=3)
    p_ctl.add_argument("--s13-k", type=int, default=1)
    p_ctl.set_defaults(func=cmd_controls)

    p_pilot = sub.add_parser("pilot", help="stage 6a pilot (requires the APPROVED node list)")
    p_pilot.add_argument("--nodes", default="", help="must match the approved list element for element")
    p_pilot.add_argument("--confirm-entry", action="store_true")
    p_pilot.add_argument(
        "--dry-run", action="store_true", help="write the condition plan only; nothing is staged or evaluated"
    )
    p_pilot.add_argument("--frame", default=str(paths.results_dir(create=False) / "frozen_frame.json"))
    p_pilot.add_argument("--out", default=None)
    p_pilot.add_argument("--s", type=int, default=paths.INITIAL_S)
    p_pilot.add_argument("--s13-per-pair", type=int, default=1)
    p_pilot.add_argument("--batch", type=int, default=PILOT_BATCH_SIZE)
    p_pilot.add_argument("--spawn-seconds", type=float, default=PILOT_MEASURED_SPAWN_SECONDS)
    p_pilot.add_argument("--job-ms", type=float, default=PILOT_MEASURED_JOB_MS)
    p_pilot.add_argument("--limit-pairs", type=int, default=0, help="smoke scale: first N pairs only")
    p_pilot.set_defaults(func=cmd_pilot)

    p_main = sub.add_parser(
        "stage6b", help="stage 6b main run (frame-wide; plan-only unless `--confirm-entry`)"
    )
    p_main.add_argument("--confirm-entry", action="store_true")
    p_main.add_argument(
        "--dry-run",
        action="store_true",
        help="write the plan and the B-8 disk check only; nothing is staged or evaluated",
    )
    p_main.add_argument("--frame", default=str(paths.results_dir(create=False) / "frozen_frame.json"))
    p_main.add_argument("--out", default=None, help="plan path override (dry-run only)")
    p_main.add_argument("--s", type=int, default=paths.INITIAL_S)
    p_main.add_argument("--s13-per-pair", type=int, default=1)
    p_main.add_argument("--batch", type=int, default=STAGE6B_BATCH_SIZE)
    p_main.add_argument("--spawn-seconds", type=float, default=PILOT_MEASURED_SPAWN_SECONDS)
    p_main.add_argument("--job-ms", type=float, default=PILOT_MEASURED_JOB_MS)
    p_main.add_argument("--limit-pairs", type=int, default=0, help="smoke scale: first N pairs only (execution)")
    p_main.add_argument(
        "--smoke",
        action="store_true",
        help="bounded diagnostic execution of the shared executor (isolated outputs; not the experiment)",
    )
    p_main.add_argument(
        "--pairs-per-tier",
        type=int,
        default=0,
        help="smoke breadth: pairs per tier, one per distinct node (covers T1 and T2)",
    )
    p_main.add_argument(
        "--smoke-out-dir",
        default=None,
        help="smoke output directory (default results/stage6/main/smoke; must not be pinned evidence)",
    )
    p_main.set_defaults(func=cmd_stage6b)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
