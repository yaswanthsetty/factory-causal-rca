"""Stage 5 helper: compare reproduced benchmark results against released reference results.

This is reporting/evaluation infrastructure only. It contains no RCA, causal-discovery
or baseline logic: it reads two result CSVs of the same shape and emits the
Stage 5 discrepancy table required by the task (`Method | Task | Metric |
Published/reference | Reproduced | Difference | Status`).

Usage (from the repository root, project .venv):

    .venv/Scripts/python.exe -m src.evaluation.compare_results \
        --reference results/stage5/reference/supervised_results.csv \
        --reproduced results/stage5/reproduced/supervised_results.csv \
        --key model --task "Supervised RCA" \
        --out results/stage5/comparison_supervised.md

Discrepancy status is assigned from the absolute difference between the reference
and the reproduced value:

    exact reproduction    |diff| == 0
    near reproduction     |diff| <= 1e-6
    unresolved discrepancy otherwise
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

EXACT_TOL = 0.0
NEAR_TOL = 1e-6


def classify(diff: float) -> str:
    """Map an absolute difference to a discrepancy class."""
    if diff == EXACT_TOL:
        return "exact reproduction"
    if diff <= NEAR_TOL:
        return "near reproduction"
    return "unresolved discrepancy"


def build_table(reference: pd.DataFrame, reproduced: pd.DataFrame, key: str | list[str], task: str,
                exclude: tuple[str, ...] = ()) -> pd.DataFrame:
    """Return the long-format comparison table for one result file pair.

    ``exclude`` drops columns such as ``runtime`` that are not expected to match
    (wall-clock time depends on the host, not on the method).
    """
    # The released CD results file also pads its *header* names ("model        ").
    for frame in (reference, reproduced):
        frame.columns = [str(column).strip() for column in frame.columns]

    drop = [column for column in exclude if column in reference.columns]
    reference = reference.drop(columns=drop)
    reproduced = reproduced.drop(columns=drop)
    # Released CSVs are written with padded column values ("coolant  ", "pc_default ").
    for frame in (reference, reproduced):
        for column in frame.columns:
            if frame[column].dtype == object:
                frame[column] = frame[column].str.strip()
    ref = reference.set_index(key).sort_index()
    rep = reproduced.set_index(key).sort_index()
    if list(ref.columns) != list(rep.columns):
        raise ValueError("reference and reproduced files have different columns")

    missing = [item for item in ref.index if item not in rep.index]
    if missing:
        print(f"NOTE: {len(missing)} reference row(s) have no reproduced counterpart: {missing}")

    joined = isinstance(ref.index, pd.MultiIndex)
    rows = []
    for identifier in [item for item in ref.index if item in rep.index]:
        # `identifier` may be a tuple (MultiIndex); render it for display but keep
        # the exact labels for the lookup below.
        method = " | ".join(str(part) for part in identifier) if joined else identifier
        for metric in ref.columns:
            published = float(ref.loc[identifier, metric])
            observed = float(rep.loc[identifier, metric])
            diff = abs(observed - published)
            rows.append(
                {
                    "Method": method,
                    "Task": task,
                    "Metric": metric,
                    "Published/reference": published,
                    "Reproduced": observed,
                    "Difference": diff,
                    "Status": classify(diff),
                }
            )
    return pd.DataFrame(rows)


def render_markdown(table: pd.DataFrame, title: str) -> str:
    """Render the comparison table as Markdown, keeping full numeric precision."""
    lines = [f"### {title}", "", "| Method | Task | Metric | Published/reference | Reproduced | Difference | Status |",
             "|---|---|---|---:|---:|---:|---|"]
    # itertuples() renames columns that are not valid identifiers, so index the tuple
    # positionally instead of by attribute name.
    for row in table.itertuples(index=False):
        method, task, metric, published, observed, diff, status = row
        lines.append(
            f"| {method} | {task} | {metric} | {published!r} | {observed!r} | {diff!r} | {status} |"
        )
    summary = table["Status"].value_counts().to_dict()
    lines += ["", f"**Cells:** {len(table)} · **Status counts:** {summary}", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--reproduced", required=True, type=Path)
    parser.add_argument("--key", required=True, nargs="+",
                        help="one or more columns that jointly identify a result row")
    parser.add_argument("--task", required=True)
    parser.add_argument("--title", default=None)
    parser.add_argument("--exclude", nargs="*", default=[],
                        help="columns to drop before comparing (e.g. runtime)")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    reference = pd.read_csv(args.reference)
    reproduced = pd.read_csv(args.reproduced)
    table = build_table(reference, reproduced, args.key, args.task, tuple(args.exclude))
    markdown = render_markdown(table, args.title or args.task)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(markdown, encoding="utf-8")
    worst = table["Difference"].max()
    print(f"{args.out}: {len(table)} cells, max |diff| = {worst!r}, statuses = "
          f"{table['Status'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
