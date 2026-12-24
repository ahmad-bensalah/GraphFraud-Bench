"""Every model has the same two methods: `fit(train, val)` and `score(graph)`.

`fit` gets the train and validation windows, never the test window. `score` returns one
number per labelled node of the graph it gets: higher means more likely illicit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from gfb.models.gnn import GNN
from gfb.models.linear import LogReg
from gfb.models.trees import XGB

LR_GRID = [{"alpha": a} for a in (1.0, 10.0, 100.0, 1000.0)]  # L2 strength
XGB_GRID = [{"max_depth": d, "weighted": w} for d in (4, 8) for w in (False, True)]
GNN_GRID = [{"hidden": h, "lr": lr} for h in (32, 64) for lr in (0.01, 0.003)]


@dataclass(frozen=True)
class Variant:
    label: str
    cls: type
    fixed: dict[str, Any]
    grid: list[dict[str, Any]]
    group: str = "main"  # "main" is the results table, "ablation" the ablation table
    edges: bool = True
    transaction_only: bool = False


VARIANTS = {
    "logreg": Variant("Logistic regression", LogReg, {}, LR_GRID),
    "xgb": Variant("XGBoost", XGB, {"neighbours": False}, XGB_GRID),
    "xgb_graph": Variant("XGBoost + neighbours", XGB, {"neighbours": True}, XGB_GRID),
    "gcn": Variant("GCN", GNN, {"kind": "gcn"}, GNN_GRID),
    "sage": Variant("GraphSAGE", GNN, {"kind": "sage"}, GNN_GRID),
    "gat": Variant("GAT", GNN, {"kind": "gat"}, GNN_GRID),
    "gcn_noedge": Variant("GCN", GNN, {"kind": "gcn"}, GNN_GRID, "ablation", edges=False),
    "sage_noedge": Variant("GraphSAGE", GNN, {"kind": "sage"}, GNN_GRID, "ablation", edges=False),
    "gat_noedge": Variant("GAT", GNN, {"kind": "gat"}, GNN_GRID, "ablation", edges=False),
    # The same questions on the 20 features that carry no address history.
    "xgb_tx": Variant(
        "XGBoost", XGB, {"neighbours": False}, XGB_GRID, "ablation", transaction_only=True
    ),
    "xgb_graph_tx": Variant(
        "XGBoost + neighbours",
        XGB,
        {"neighbours": True},
        XGB_GRID,
        "ablation",
        transaction_only=True,
    ),
    "sage_tx": Variant("GraphSAGE", GNN, {"kind": "sage"}, GNN_GRID, "ablation", True, True),
    "sage_noedge_tx": Variant(
        "GraphSAGE", GNN, {"kind": "sage"}, GNN_GRID, "ablation", False, True
    ),
}
MAIN = [k for k, v in VARIANTS.items() if v.group == "main"]
