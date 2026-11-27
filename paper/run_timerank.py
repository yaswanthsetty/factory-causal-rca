"""Run released TimeRank on the frozen CausTR primary pairs as a follow-up."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/publication_readiness/research_archive/benchmark_configuration"
RELEASE_INPUTS = ROOT / "paper/evidence/inputs"
PIN = "d932ab7ad91abe889b67e4d87186d0fccec7fbc1"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def worker(bench, payload, output):
    sys.path[:0] = [str(ROOT), str(bench / "src")]
    from causrca.rca_models.unsupervised_rca_models import TimeRecency_BaselineUnsupervisedRCA
    from src.stage6.bench_runner import _load_helpers

    helper = _load_helpers(bench)
    model = TimeRecency_BaselineUnsupervisedRCA()
    clean = {}
    results = []
    for job in json.loads(payload.read_text(encoding="utf-8")):
        job_id, clean_path, stage_path, diagnosis, truth = job
        if clean_path not in clean:
            clean[clean_path] = model.predict(clean_path, diagnosis, relevant_nodes=None)
        prediction = model.predict(stage_path, diagnosis, relevant_nodes=None)
        results.append({"job_id": job_id, "clean_prediction": clean[clean_path], "prediction": prediction,
                        "clean_AP3": helper.calculate_apk(truth, clean[clean_path], 3),
                        "AP3": helper.calculate_apk(truth, prediction, 3)})
    output.write_text(json.dumps(results), encoding="utf-8")


def run(output, batch_pairs, inputs):
    sys.path.insert(0, str(ROOT))
    from src.stage6 import harness, paths

    if batch_pairs < 1 or output.exists():
        raise ValueError("Use a positive batch size and a new output file")
    if output.parent.resolve() != (ROOT / "paper/evidence").resolve():
        raise ValueError("Place comparison outputs in paper/evidence")
    if paths.bench_git("rev-parse", "HEAD").strip() != PIN or paths.bench_git("status", "--short").strip():
        raise RuntimeError("A clean benchmark checkout at the pinned revision is required")

    frame = json.loads((inputs / "pilot__frozen_frame.json").read_text(encoding="utf-8"))
    runs = {row["run_id"]: row for row in frame["runs"]}
    pairs = read_csv(inputs / "pilot__frame_primary_pairs.csv")
    conditions = {(r["run_id"], r["target"], r["class"], r["seed_index"].removesuffix(".0")): r
                  for r in read_csv(inputs / "main__stage6b_conditions.csv")}
    ref = next(r for r in read_csv(ROOT / "results/stage5/reference/unsupervised_results.csv")
               if r["model"] == "TimeRecency_BaselineUnsupervisedRCA")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    saw = []
    with TemporaryDirectory(prefix="causrca-timerank-") as temp:
        scratch = Path(temp)
        paths_to_keep = (scratch / "jobs.json", scratch / "scores.json")

        def evaluate(jobs):
            payload, scores = paths_to_keep
            payload.write_text(json.dumps(jobs), encoding="utf-8")
            subprocess.run([str(paths.BENCH_PYTHON), "-B", __file__, "--worker", str(paths.BENCH_ROOT),
                            str(payload), str(scores)], cwd=paths.BENCH_ROOT, env=env, check=True)
            return {r["job_id"]: r for r in json.loads(scores.read_text(encoding="utf-8"))}

        anchor = []
        for run_info in runs.values():
            clean = str(ROOT / run_info["csv"])
            anchor.append([run_info["run_id"], clean, clean, run_info["diagnosis_at"], run_info["manipulated_vars"]])
        clean_scores = evaluate(anchor)
        if len(clean_scores) != 100:
            raise ValueError("Expected all 100 clean runs")
        anchor_scores = {}
        for group in harness.PUBLISHED_GROUP_MAP3:
            value = statistics.fmean(r["AP3"] for key, r in clean_scores.items() if key.startswith(group + "/"))
            if not math.isclose(value, float(ref[f"{group}_MAP@3"]), rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"TimeRank did not match the released clean {group} result: {value}")
            anchor_scores[group] = value
        print("TimeRank clean anchors:", anchor_scores, flush=True)

        for offset in range(0, len(pairs), batch_pairs):
            with TemporaryDirectory(dir=scratch) as staged:
                job_list, metadata = [], {}
                for pair in pairs[offset:offset + batch_pairs]:
                    for condition in harness._stage6b_conditions_for_pair(pair, 10, 0):
                        job, built = harness._build_pilot_condition(condition, runs, Path(staged), {})
                        key = (job["run_id"], job["target"], job["label"], str(job.get("seed_index", "")))
                        if job["label"] != "S1_noop":
                            original = conditions[key]
                            if (int(original["removed_count"]) != len(built["removed_indices"])
                                    or original["seed"] != str(job.get("seed", ""))
                                    or int(original["staged_bytes"]) != Path(job["csv"]).stat().st_size):
                                raise ValueError(f"Regenerated condition differs from the frozen record: {key}")
                        job_id = job["job_id"]
                        job_list.append([job_id, job["clean_csv"], job["csv"], job["diagnosis_at"], job["true_vars"]])
                        metadata[job_id] = [key, hashlib.sha256(Path(job["csv"]).read_bytes()).hexdigest()]
                scores = evaluate(job_list)
                if scores.keys() != metadata.keys():
                    raise ValueError("TimeRank returned an incomplete batch")
                for job_id, score in scores.items():
                    (run_id, target, label, seed_index), digest = metadata[job_id]
                    if score["clean_prediction"] != clean_scores[run_id]["prediction"]:
                        raise ValueError(f"TimeRank clean prediction changed across batches: {run_id}")
                    if label == "S1_noop" and score["clean_prediction"] != score["prediction"]:
                        raise ValueError(f"TimeRank no-op changed a ranking: {job_id}")
                    saw.append(dict(score, run_id=run_id, target=target, label=label,
                                    seed_index=seed_index, staged_sha256=digest))
            print(f"TimeRank pairs complete: {min(offset + batch_pairs, len(pairs))}/{len(pairs)}", flush=True)
    if len(saw) != 2509 or len({r["job_id"] for r in saw}) != 2509:
        raise ValueError("Expected 2,316 conditions and 193 no-op controls")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"benchmark_commit": PIN, "anchor_MAP3": anchor_scores, "results": saw},
                                 separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=3, type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, default=ROOT / "paper/evidence/timerank_rankings.json")
    parser.add_argument("--batch-pairs", type=int, default=24)
    parser.add_argument("--inputs", type=Path, default=RELEASE_INPUTS if RELEASE_INPUTS.is_dir() else ARCHIVE)
    args = parser.parse_args()
    if args.worker:
        worker(*args.worker)
    else:
        run(args.out.resolve(), args.batch_pairs, args.inputs)
