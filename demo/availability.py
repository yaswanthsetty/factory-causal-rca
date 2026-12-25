"""Channel availability at diagnosis, using other scenarios as the reference."""

import csv
from collections import Counter, defaultdict


def missing_channels(expected, observed):
    return sorted(expected.difference(observed))


def scenario(run):
    return run.rsplit("/", 1)[0]


def reference_channels(runs, raw):
    """Collect unchanged, non-alarm updates and fit one inventory per held-out scenario."""
    counts = {}
    by_scenario = defaultdict(list)
    for run, info in runs.items():
        path, = (raw / "dig_twin" / run).glob("*faultDataset*.csv")
        with path.open(encoding="utf-8", newline="") as handle:
            counts[run] = Counter(row["node"] for row in csv.DictReader(handle)
                                  if row["type"] != "Alarm" and float(row["time_s"]) <= info["diagnosis_at"])
        by_scenario[scenario(run)].append(set(counts[run]))
    common = {key: set.intersection(*sets) for key, sets in by_scenario.items()}
    expected = {key: set.intersection(*(nodes for other, nodes in common.items() if other != key))
                for key in common}
    return counts, expected
