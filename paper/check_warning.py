"""Count clean top-three causes lost after observation removal (primary CausTR frame)."""

import argparse
from collections import defaultdict
from pathlib import Path

from analyze_followups import ARCHIVE, PACKAGES, archived_rows


def summarize(archive):
    groups = defaultdict(list)
    for record, truth, _ in archived_rows(archive).values():
        clean = set(record["clean_prediction"][:3]) & truth
        altered = set(record["prediction"][:3]) & truth
        lost = bool(clean - altered)
        run = record["run_id"]
        for key in ("All", PACKAGES[record["label"]]):
            groups[key].append((run, run.rsplit("/", 1)[0], lost))
    for key in ("All", "TOTAL", "seeded", "recency"):
        rows = groups[key]
        hits = [row for row in rows if row[2]]
        yield (key, len(hits), len(rows), len({r for r, _, _ in hits}),
               len({r for r, _, _ in rows}), len({s for _, s, _ in hits}),
               len({s for _, s, _ in rows}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    print("loss,positive_conditions,conditions,positive_runs,runs,positive_scenarios,scenarios")
    for result in summarize(parser.parse_args().archive):
        print(*result, sep=",")
