# Observation loss in industrial root cause analysis

This project audits how observation removal changes root-cause rankings on causRCA. It compares paired clean and corrupted inputs using the released CausTR ranker, then checks whether the results depend on the truth labels or the choice of ranker.

## Replay a diagnosis

Open [the fault diagnosis replay](demo/index.html) in a browser from a downloaded checkout. The offline demo includes four selected recordings, editable signal and loss selections, event timelines and archived CausTR rankings. Download the whole demo folder so the two JavaScript files are beside the HTML. For the full primary population, see the [warning feasibility analysis](paper/WARNING_FEASIBILITY.md).

Start with hydraulics scenario 12, run 1 and complete removal of `Hyd_Level_Ok`. Compare this with coolant scenario 28, run 4 and complete removal of `ExU_isOff`. The availability panel lists expected channels with zero updates by diagnosis. Compare it with the known-cause panel to see whether the top three actually changed. The fourth rank is displayed so changes below the scoring cutoff are visible.

To rebuild the displayed examples from the research archive and extracted causRCA data, run `python demo/build_cases.py --archive path/to/research_archive --raw data/raw`.

## Results

On 193 fixed run–target pairs, CausTR's pooled clean-minus-corrupted AP@3 difference was **+0.0657** for manipulated-variable cause targets and **−0.0929** for other targets. Complete removal drove about 68% of the cause-target mean. Under the broader diagnosis annotations the non-cause mean was **−0.0004** over 11 pairs. TimeRank, run on the same pairs with the primary labels, had zero AP@3 change in all 708 non-cause conditions. These are descriptive benchmark results.

[Follow-up results](paper/evidence/followup_summary.csv) · [Figure 1](paper/observation_loss_results.png)

## Reproduce Figure 1

Run from the repository root with Python 3.12. The figure uses the checked-in summary table.

```powershell
python -m pip install matplotlib==3.10.9
python paper/build_main_figure.py --summary paper/evidence/followup_summary.csv --out reproduced_figure.png
```

## Rerun the TimeRank comparison

The Windows runner uses Python 3.12 for staging and the benchmark's Python 3.10 environment for scoring. Download the ZIP from the [official causRCA release](https://zenodo.org/records/15876410), verify its published MD5 `5d57a40184697a4c2bf9eef7c385ebb5`, and extract it so `data/raw/dig_twin` exists. Use a clean checkout of the released [causRCA repository](https://github.com/causalgraph/causRCA) at commit `d932ab7ad91abe889b67e4d87186d0fccec7fbc1`. Follow its setup instructions and name its Python 3.10 virtual environment `.venv310`.

```powershell
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
$env:CAUSRCA_BENCH = (Resolve-Path '..\causrca_bench').Path
.venv/Scripts/python.exe -B paper/run_timerank.py --out paper/evidence/timerank_repeat.json
```

The script checks the released clean scores on all 100 runs before scoring 2,316 observation-loss conditions and 193 no-op controls. It takes a fresh output filename and stages inputs in temporary directories. The matched population is the frozen CausTR frame. TimeRank eligibility is not reapplied.

## Reanalyze archived rankings

The full archival evidence is available separately through the project owner. With a local copy of the archive, verify the files and rebuild the label-sensitivity tables with the commands below. The `--timerank` option also accepts a TimeRank output file from the preceding command for a combined report.

```powershell
$archive = 'results/publication_readiness/research_archive'
python results/publication_readiness/stage_e1_research_archive/archive_tool.py verify --archive-only --archive $archive
python paper/analyze_followups.py --archive $archive --out reproduced
```

## Scope

The study covers one CNC lathe benchmark. The cause versus non-cause split was exploratory. Each sensor has one graph position in this dataset, which limited the position analysis to descriptive associations.
