"""Rescore archived rankings and summarize the matched TimeRank comparison."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/publication_readiness/research_archive"
PACKAGES = {"TOTAL_observation_loss": "TOTAL", "WINDOWED_seeded_random": "seeded",
            "WINDOWED_recency_targeted": "recency"}


def ap3(ranking, truth):
    hits = 0
    total = 0.0
    for rank, item in enumerate(ranking[:3], 1):
        if item in truth:
            hits += 1
            total += hits / rank
    return total / min(len(truth), 3)


def archived_rows(archive):
    config = archive / "benchmark_configuration"
    with (config / "pilot__frame_primary_pairs.csv").open(encoding="utf-8", newline="") as handle:
        pairs = {(r["run_id"], r["node"]) for r in csv.DictReader(handle)}
    frame = json.loads((config / "pilot__frozen_frame.json").read_text(encoding="utf-8"))
    labels = {}
    for run in frame["runs"]:
        scenario_path = run["run_id"].rsplit("/", 1)[0]
        scenario = scenario_path.rsplit("/", 1)[-1]
        source = archive / "ground_truth" / f"{scenario_path.replace('/', '__')}__{scenario}_description.json"
        description = json.loads(source.read_text(encoding="utf-8"))
        primary = set(description["manipulatedVars"])
        diagnosis = {key for item in description["diagnoses"] for key in item["variablesStates"]}
        if not diagnosis or primary != set(run["manipulated_vars"]):
            raise ValueError(f"Unexpected truth labels in {source}")
        labels[run["run_id"]] = (primary, diagnosis)

    rows = {}
    coverage = Counter()
    for path in sorted((archive / "raw_predictions").glob("results_main_b*.json")):
        for r in json.loads(path.read_text(encoding="utf-8"))["results"]:
            pair = (r["run_id"], r["target"])
            if pair not in pairs or r["label"] not in PACKAGES:
                continue
            if r["job_id"] in rows:
                raise ValueError(f"Duplicate condition: {r['job_id']}")
            primary, diagnosis = labels[r["run_id"]]
            for name, key in (("clean_prediction", "clean_ap3"), ("prediction", "ap3")):
                if not math.isclose(ap3(r[name], primary), r[key], abs_tol=1e-12, rel_tol=0):
                    raise ValueError(f"Released AP@3 differs on {r['job_id']}")
            rows[r["job_id"]] = r, primary, diagnosis
            coverage[pair, PACKAGES[r["label"]]] += 1
    expected = {(pair, name): count for pair in pairs for name, count in
                (("TOTAL", 1), ("seeded", 10), ("recency", 1))}
    if coverage != expected or len(pairs) != 193:
        raise ValueError("Archive is missing part of the frozen primary frame")
    return rows


def scored_rows(archive, timerank=None):
    archived = archived_rows(archive)
    comparison = {}
    if timerank is not None:
        comparison = {r["job_id"]: r for r in json.loads(timerank.read_text(encoding="utf-8"))["results"]
                      if r["label"] in PACKAGES}
        if comparison.keys() != archived.keys():
            raise ValueError("TimeRank and CausTR conditions differ")

    for job_id, (r, primary, diagnosis) in archived.items():
        models = [
            ("CausTR", "manipulatedVars", r, primary),
            ("CausTR", "diagnosis_union", r, diagnosis),
        ]
        if comparison:
            models.append(("TimeRank", "manipulatedVars", comparison[job_id], primary))
        for model, construct, record, truth in models:
            clean = ap3(record["clean_prediction"], truth)
            corrupt = ap3(record["prediction"], truth)
            if model == "TimeRank" and (clean, corrupt) != (record["clean_AP3"], record["AP3"]):
                raise ValueError(f"TimeRank score mismatch: {job_id}")
            yield {"model": model, "construct": construct, "job_id": job_id,
                   "run_id": r["run_id"], "target": r["target"], "package": PACKAGES[r["label"]],
                   "target_status": "cause" if r["target"] in truth else "non_cause",
                   "clean_AP3": clean, "AP3": corrupt, "delta": clean - corrupt}


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        for status in ("all", row["target_status"]):
            for package in ("all", row["package"]):
                groups[row["model"], row["construct"], status, package].append(row)
    out = []
    for (model, construct, status, package), group in sorted(groups.items()):
        nodes = defaultdict(list)
        for row in group:
            nodes[row["target"]].append(row["delta"])
        clean = {(r["run_id"], r["target"]): r["clean_AP3"] for r in group}
        out.append({"model": model, "construct": construct, "target_status": status, "package": package,
                    "pairs": len(clean), "conditions": len(group),
                    "scenarios": len({run.rsplit("/", 1)[0] for run, target in clean}),
                    "clean_floor_pairs": sum(v == 0 for v in clean.values()),
                    "clean_ceiling_pairs": sum(v == 1 for v in clean.values()),
                    "pooled_mean": fmean(r["delta"] for r in group),
                    "node_equal_mean": fmean(fmean(values) for values in nodes.values())})
    counts = {(r["construct"], r["target_status"]): r["pairs"] for r in out
              if r["model"] == "CausTR" and r["package"] == "all"}
    if (counts[("manipulatedVars", "cause")], counts[("diagnosis_union", "cause")]) != (134, 182):
        raise ValueError(f"Truth membership disagrees with the annotation audit: {counts}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--timerank", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = list(scored_rows(args.archive, args.timerank))
    summary = summarize(rows)
    for name, records in (("followup_summary.csv", summary), ("followup_conditions.csv", rows)):
        with (args.out / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    print(f"Verified {len(rows):,} model/label/condition combinations")


if __name__ == "__main__":
    main()
