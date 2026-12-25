"""Export selected CausTR replays from the private archive and official causRCA data."""

import argparse
import csv
import json
from pathlib import Path

from availability import missing_channels, reference_channels, scenario

RUNS = {
    "exp_hydraulics/exp_12/run_1",
    "exp_coolant/exp_28/run_5",
    "exp_probe/exp_7/run_2",
    "exp_coolant/exp_28/run_4",
}
LOSSES = {"TOTAL_observation_loss": "Complete", "WINDOWED_recency_targeted": "Recent window"}


def main(archive, raw):
    config = archive / "benchmark_configuration"
    with (config / "pilot__frame_primary_pairs.csv").open() as source:
        primary = {(r["run_id"], r["node"]) for r in csv.DictReader(source)}
    frame = json.loads((config / "pilot__frozen_frame.json").read_text())
    runs = {r["run_id"]: r for r in frame["runs"]}
    observations, expected = reference_channels(runs, raw)
    with (config / "main__stage6b_conditions.csv").open() as source:
        counts = {(r["run_id"], r["target"], r["class"]): int(r["removed_count"])
                  for r in csv.DictReader(source) if r["run_id"] in RUNS and r["class"] in LOSSES}
    cases = []
    for path in sorted((archive / "raw_predictions").glob("results_main_b*.json")):
        for r in json.loads(path.read_text())["results"]:
            run, target, label = r["run_id"], r["target"], r["label"]
            if run not in RUNS or label not in LOSSES:
                continue
            if (run, target) not in primary and (run, target) != ("exp_coolant/exp_28/run_4", "ExU_isOff"):
                continue
            info = runs[run]
            with next((raw / "dig_twin" / run).glob("*faultDataset*.csv")).open() as handle:
                events = [float(row["time_s"]) for row in csv.DictReader(handle) if row["node"] == target]
            start, end = info["cause_start_at"], info["diagnosis_at"]
            eligible = [i for i, t in enumerate(events) if start <= t <= end]
            if label.startswith("TOTAL"):
                removed = set(range(len(events)))
            else:
                removed = set(eligible[-((len(eligible) + 1) // 2):])
            if len(removed) != counts[run, target, label]:
                raise ValueError(f"Removal count differs for {r['job_id']}")
            observed = set(observations[run])
            if not any(t <= end and i not in removed for i, t in enumerate(events)):
                observed.discard(target)
            inventory = expected[scenario(run)]
            cases.append(dict(run=run, target=target, loss=LOSSES[label], truth=info["manipulated_vars"],
                              missing=missing_channels(inventory, observed), expectedCount=len(inventory),
                              clean=r["clean_prediction"][:4], altered=r["prediction"][:4],
                              cleanScore=r["clean_ap3"], score=r["ap3"], diagnosis=end,
                              events=[[t, i in removed] for i, t in enumerate(events) if t <= end],
                              job=r["job_id"], batch=path.name))
    cases.sort(key=lambda c: (c["run"], c["target"], c["loss"]))
    if {c["run"] for c in cases} != RUNS or len({c["job"] for c in cases}) != len(cases):
        raise ValueError("Incomplete or duplicated replay cases")
    dest = Path(__file__).with_name("cases.js")
    records = [json.dumps(case, separators=(",", ":")) for case in cases]
    dest.write_text("const cases = [\n" + ",\n".join(records) + "\n];\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--raw", required=True, type=Path)
    args = parser.parse_args()
    main(args.archive, args.raw)
