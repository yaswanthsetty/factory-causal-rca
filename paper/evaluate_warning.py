"""Score a complete-channel absence warning against archived CausTR top-three dropouts."""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from analyze_followups import ARCHIVE, PACKAGES, archived_rows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))
from availability import missing_channels, reference_channels, scenario


def evaluate(archive, raw):
    config = archive / "benchmark_configuration"
    frame = json.loads((config / "pilot__frozen_frame.json").read_text(encoding="utf-8"))
    runs = {row["run_id"]: row for row in frame["runs"]}
    counts, expected = reference_channels(runs, raw)
    # Every seeded placement for a pair removes the same number before diagnosis.
    removed = {}
    with (config / "main__stage6b_conditions.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = row["run_id"], row["target"], row["class"]
            value = int(row["removed_count"])
            if removed.setdefault(key, value) != value:
                raise ValueError(f"Removal count varies within {key}")
    groups = defaultdict(Counter)
    tested = set()
    for record, truth, _ in archived_rows(archive).values():
        run, target, label = record["run_id"], record["target"], record["label"]
        tested.add(run)
        observed = set(counts[run])
        if label == "TOTAL_observation_loss" or counts[run][target] == removed[run, target, label]:
            observed.remove(target)
        elif counts[run][target] < removed[run, target, label]:
            raise ValueError(f"More window removals than observed updates: {record['job_id']}")
        alert = bool(missing_channels(expected[scenario(run)], observed))
        lost = bool((truth & set(record["clean_prediction"][:3])) - set(record["prediction"][:3]))
        cell = ("TP" if lost else "FP") if alert else ("FN" if lost else "TN")
        for group in ("all", PACKAGES[label]):
            groups[group][cell] += 1
    for run in tested:
        alert = missing_channels(expected[scenario(run)], counts[run])
        groups["unchanged recordings"]["FP" if alert else "TN"] += 1
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--raw", type=Path, required=True)
    args = parser.parse_args()
    print("group,TP,FN,FP,TN")
    for name, counts in evaluate(args.archive, args.raw).items():
        print(name, *(counts[key] for key in ("TP", "FN", "FP", "TN")), sep=",")
