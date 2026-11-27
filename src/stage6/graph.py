"""The expert causal graph, and the T1 / T2 model-relevance tiers (design §12.2, §14.1).

**Mandatory construction rule (design §14.1).** The graph is built as an `nx.DiGraph` from the node
table, so the two duplicated `Prog_Name_LineNo → CBC_*` edge records collapse: 104 edge records →
**102 unique directed edges**. Building a `MultiDiGraph` instead would give 104 and different degree
counts, so the choice is recorded here and asserted in `selfcheck.py`.

**T1 / T2 is MODEL RELEVANCE, never causal position (H-3).** T1 is the set of non-alarm nodes that are
a direct predecessor of at least one alarm; those are the nodes the primary baseline can read through
its causal tiers (`prio1` / `prio2`). Everything else is T2, read only through the tail tier.
"""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

import networkx as nx

from . import paths

#: The 18-node T1 pool exactly as enumerated in design §12.2 — an independent cross-check of the
#: derivation below, not the source of it.
EXPECTED_T1: tuple[str, ...] = (
    "CLF_Filter_Ok",
    "CLT_Level_lt_Min",
    "F_Filter_Ok",
    "HP_Pump_Ok",
    "Hyd_Filter_Ok",
    "Hyd_Level_Ok",
    "Hyd_Pressure",
    "Hyd_Pump_Ok",
    "Hyd_Temp_lt_70",
    "Hyd_Temp_lt_80",
    "LP_Pump_Ok",
    "LT_Level_Ok",
    "MPA_InitPos",
    "MPA_WorkPos",
    "MPA_toInitPos",
    "MPA_toWorkPos",
    "Prog_Name",
    "Prog_Name_LineNo",
)

#: The 3 structurally isolated nodes (design §12.1 E-3, §12.4 C-1).
EXPECTED_ISOLATED: tuple[str, ...] = ("M_Lifebit", "M_PowerOnDuration", "Prog_CuttingTime")

#: The 4 graph-external labels seen only in `real_op` (design §12, §12.4 C-2).
EXPECTED_NON_GRAPH_LABELS: tuple[str, ...] = (
    "WC_collet_inPos",
    "WC_finPart_inPos",
    "WC_inTendingPos",
    "WC_rawPart_inPos",
)

EXPECTED_NODE_COUNT = 92
EXPECTED_UNIQUE_EDGES = 102
EXPECTED_EDGE_RECORDS = 104
EXPECTED_ALARM_COUNT = 18


def _read_csv_rows(path: Path) -> list[dict]:
    """Read a CSV with a real CSV parser — these files contain multi-line quoted comments."""
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


@lru_cache(maxsize=1)
def load_graph(graph_dir: Path | None = None) -> nx.DiGraph:
    """Load the de-duplicated expert graph from `all_nodes.csv` + `all_edges.csv`."""
    base = Path(graph_dir) if graph_dir is not None else paths.EXPERT_GRAPH_DIR
    nodes = _read_csv_rows(base / "all_nodes.csv")
    edges = _read_csv_rows(base / "all_edges.csv")

    g = nx.DiGraph()
    for row in nodes:
        g.add_node(
            row["label"],
            node_id=int(row["id"]),
            path=row["path"],
            type=row["type"],
            io=row.get("io") or "",
            datatype=row.get("datatype") or "",
        )
    for row in edges:
        g.add_edge(row["source_label"], row["target_label"], edge_name=row.get("edge_name") or "")

    # Record the construction choice on the graph itself, so it travels with every derived table.
    g.graph["construction"] = "nx.DiGraph from all_nodes.csv/all_edges.csv (duplicate records collapse)"
    g.graph["edge_records_read"] = len(edges)
    g.graph["unique_edges"] = g.number_of_edges()
    return g


@lru_cache(maxsize=1)
def node_table() -> dict[str, dict]:
    """`label -> row` from `all_nodes.csv`."""
    return {row["label"]: row for row in _read_csv_rows(paths.EXPERT_GRAPH_DIR / "all_nodes.csv")}


def graph_members() -> set[str]:
    """E-1: the 92 expert-graph node labels."""
    return set(load_graph().nodes())


def alarm_nodes(g: nx.DiGraph | None = None) -> set[str]:
    """The 18 alarm nodes (E-2 excludes them from the candidate pool)."""
    g = g or load_graph()
    return {n for n, d in g.nodes(data=True) if d.get("type") == "Alarm"}


def t1_nodes(g: nx.DiGraph | None = None) -> list[str]:
    """T1 = sorted union of the direct predecessors of every alarm node (design §12.2)."""
    g = g or load_graph()
    pool: set[str] = set()
    for alarm in alarm_nodes(g):
        pool.update(g.predecessors(alarm))
    return sorted(pool)


def t2_nodes(g: nx.DiGraph | None = None) -> list[str]:
    """T2 = graph members that are not alarms, not in T1 and not structurally isolated.

    Design §12.2 defines T2 as "other observed non-alarm, **non-isolated** graph nodes":
    92 − 18 alarms − 18 T1 − 3 isolated = **53**. The 3 isolated nodes are the C-1 control group
    (E-3), not members of T2.
    """
    g = g or load_graph()
    return sorted(graph_members() - alarm_nodes(g) - set(t1_nodes(g)) - set(isolated_nodes(g)))


def control_c1_nodes(g: nx.DiGraph | None = None) -> list[str]:
    """C-1 control group: the structurally isolated nodes (design §12.4)."""
    return isolated_nodes(g)


def isolated_nodes(g: nx.DiGraph | None = None) -> list[str]:
    """E-3: nodes with no incident edges."""
    g = g or load_graph()
    return sorted(n for n in g.nodes() if g.degree(n) == 0)


def subsystem(label: str) -> str:
    """Subsystem = the first path segment after `Lathe/` (design §13.1 step 3)."""
    row = node_table().get(label)
    if not row:
        return "UNKNOWN"
    parts = [p for p in row["path"].split("/") if p]
    if parts and parts[0] == "Lathe":
        parts = parts[1:]
    return parts[0] if parts else "UNKNOWN"


def structural_measures(g: nx.DiGraph | None = None) -> dict[str, dict]:
    """The pre-registered structural measures (design §14.2/§14.3), per node.

    Descriptive only — no position experiment is run here (design §14).
    """
    g = g or load_graph()
    return {
        n: {
            "out_degree": g.out_degree(n),
            "in_degree": g.in_degree(n),
            "total_degree": g.degree(n),
            "ancestor_count": len(nx.ancestors(g, n)),
            "descendant_count": len(nx.descendants(g, n)),
            "is_alarm_parent": n in set(t1_nodes(g)),
            "subsystem": subsystem(n),
            "graph_type": g.nodes[n].get("type"),
            "io": g.nodes[n].get("io"),
        }
        for n in g.nodes()
    }


def graph_fingerprint() -> dict:
    """Counts that make the graph construction auditable (design §14.1)."""
    g = load_graph()
    return {
        "nodes": g.number_of_nodes(),
        "unique_edges": g.number_of_edges(),
        "edge_records_read": g.graph.get("edge_records_read"),
        "alarms": len(alarm_nodes(g)),
        "t1": len(t1_nodes(g)),
        "t2": len(t2_nodes(g)),
        "isolated": isolated_nodes(g),
        "is_dag": nx.is_directed_acyclic_graph(g),
        "weak_components": sorted((len(c) for c in nx.weakly_connected_components(g)), reverse=True),
        "construction": g.graph.get("construction"),
    }
