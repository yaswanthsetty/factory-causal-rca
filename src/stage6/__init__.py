"""Stage 6 — controlled sensor-failure interventions on observations only.

Scope of the code in this package (design `results/stage6/STAGE6_EXPERIMENTAL_DESIGN.md`):

* `frame.py`      — builds the frozen eligible frame (design §12, §13) from the immutable raw data.
* `graph.py`      — the de-duplicated expert `DiGraph` and the model-relevance tiers (design §14.1, §12.2).
* `population.py` — the one authoritative primary-analysis population and the five pair qualifiers
                    (design §7.4, §12.5; Amendment A1, C-4), plus the S-15 record check.
* `exposure.py`   — the §17.6 artefact-exposure diagnostic (Amendment A1, C-3).
* `interventions.py` — the S-1 / S-2 / S-13 controls and the Experiment-1 observation-loss
                    constructions, with the K-1 … K-7 integrity assertions (design §10.1, §11.7, §16.1).
* `bench_runner.py` — executes INSIDE the benchmark's own Python 3.10 environment and calls the
                    released model. Implements the S-17 mode invariant and the S-18 active-alarm
                    invariant. It never modifies the benchmark checkout.
* `harness.py`    — the project-side orchestrator (interpreter/entry-point contract, B-4).
* `selfcheck.py`  — the executable assertion suite and its validation report.

Cardinal rule (design §7.10, `AGENTS.md` §7 item 5): corruption affects **observations only**.
Ground-truth metadata, labels and the expert graph are read-only inputs and are never written by any
code path in this package.
"""

__all__ = [
    "bench_runner",
    "exposure",
    "frame",
    "graph",
    "harness",
    "interventions",
    "paths",
    "population",
    "selfcheck",
]
