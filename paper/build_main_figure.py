"""Render the paper's main figure from the audited cause-only analysis table."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator


PAPER = Path(__file__).resolve().parent
SOURCE = (
    PAPER.parent / "results" / "publication_readiness" / "stage_e2_cause_only_analysis"
    / "CAUSE_NONCAUSE_COMPARISON.csv"
)
SUMMARY = PAPER / "evidence/followup_summary.csv"
CAUSE = "#155a73"
NON_CAUSE = "#a54627"
WINDOWED = "#607c8e"
INK = "#172d3a"


def draw_panel(axis, labels, values, colors, limits, tick_spacing):
    bars = axis.barh(labels, values, color=colors, height=0.48, zorder=2)
    for bar, value in zip(bars, values, strict=True):
        axis.annotate(
            f"{value:+.3f}".replace("-", "−"),
            (value, bar.get_y() + bar.get_height() / 2),
            xytext=(5 if value >= 0 else -5, 0),
            textcoords="offset points",
            ha="left" if value >= 0 else "right",
            va="center",
            color=INK,
            fontweight="bold",
        )
    axis.invert_yaxis()
    axis.set_xlim(*limits)
    axis.xaxis.set_major_locator(MultipleLocator(tick_spacing))
    axis.axvline(0, color=INK, linewidth=0.8, zorder=1)
    axis.grid(axis="x", color="#dfe7eb", linewidth=0.7)
    axis.tick_params(axis="both", length=0, pad=6)
    axis.spines[["top", "left", "right", "bottom"]].set_visible(False)
    axis.set_xlabel("Mean AP@3 difference (clean − corrupted)", labelpad=6)


def main(archive=None, out=None, summary=None):
    if archive is None and summary is None and SOURCE.is_file():
        with SOURCE.open(encoding="utf-8", newline="") as handle:
            rows = {(r["population"], r["quantity"]): r for r in csv.DictReader(handle)}
        populations = [rows[(population, "delta_pooled_mean")] for population in ("cause", "non_cause")]
        packages = [rows[("cause", f"package_{package}_pooled")] for package in ("TOTAL", "seeded", "recency")]
    else:
        if archive is not None:
            from analyze_followups import scored_rows, summarize

            source_rows = summarize(scored_rows(archive))
        else:
            with (summary or SUMMARY).open(encoding="utf-8", newline="") as handle:
                source_rows = list(csv.DictReader(handle))

        rows = {(r["target_status"], r["package"]): {"value": r["pooled_mean"],
                 "n_pairs": r["pairs"], "n_conditions": r["conditions"]}
                for r in source_rows if r["model"] == "CausTR" and r["construct"] == "manipulatedVars"}
        populations = [rows[(population, "all")] for population in ("cause", "non_cause")]
        packages = [rows[("cause", package)] for package in ("TOTAL", "seeded", "recency")]
    total_share = int(packages[0]["n_conditions"]) / int(populations[0]["n_conditions"])
    total_contribution = total_share * float(packages[0]["value"]) / float(populations[0]["value"])

    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK})
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.45))
    fig.subplots_adjust(left=0.165, right=0.985, bottom=0.29, top=0.79, wspace=0.62)
    fig.text(0.025, 0.93, "AP@3 differences by target and loss package",
             fontsize=14, fontweight="bold")
    left.set_title("A   Ground-truth membership", loc="left", fontweight="bold", pad=10)
    right.set_title("B   Cause targets by loss package", loc="left", fontweight="bold", pad=10)
    draw_panel(
        left,
        [f"{label}\n{row['n_pairs']} pairs" for label, row in zip(
            ("Cause target", "Non-cause target"), populations, strict=True
        )],
        [float(row["value"]) for row in populations], [CAUSE, NON_CAUSE], (-0.16, 0.13), 0.05,
    )
    draw_panel(
        right,
        [f"{label}\n{int(row['n_conditions']):,} conditions" for label, row in zip(
            ("Complete removal", "Seeded windowed", "Recency windowed"), packages, strict=True
        )],
        [float(row["value"]) for row in packages], [CAUSE, WINDOWED, WINDOWED], (-0.02, 0.65), 0.2,
    )
    fig.text(0.025, 0.105, "Positive differences indicate a worse ranking score after observation loss.")
    fig.text(0.025, 0.055, f"Complete removal accounts for {total_share:.1%} of cause-target conditions "
             f"and {total_contribution:.0%} of their pooled mean difference.")
    fig.savefig(out or PAPER / "observation_loss_results.png", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path, help="recalculate all plotted values from archived rankings")
    source.add_argument("--summary", type=Path, help="plot values from a follow-up summary table")
    parser.add_argument("--out", type=Path, help="output figure path")
    args = parser.parse_args()
    main(args.archive, args.out, args.summary)
