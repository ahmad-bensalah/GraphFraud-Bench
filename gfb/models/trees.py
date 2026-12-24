"""Models 2 and 3: XGBoost, on the node features or with neighbour aggregates added."""

from __future__ import annotations

import numpy as np
import xgboost as xgb

from gfb.data import Graph
from gfb.features import with_neighbours


class XGB:
    def __init__(self, seed: int, neighbours: bool, max_depth: int = 6, weighted: bool = False):
        self.neighbours, self.weighted = neighbours, weighted
        self.params = {
            "n_estimators": 600,
            "learning_rate": 0.1,
            "max_depth": max_depth,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "tree_method": "hist",
            "eval_metric": "aucpr",
            "early_stopping_rounds": 40,
            "random_state": seed,
        }

    def _matrix(self, graph: Graph) -> np.ndarray:
        # Aggregates use all nodes of the window; only then are labelled rows selected.
        x = with_neighbours(graph) if self.neighbours else graph.x
        return x[graph.labelled]

    def fit(self, train: Graph, val: Graph) -> XGB:
        y, y_val = train.y[train.labelled], val.y[val.labelled]
        weight = float((y == 0).sum() / (y == 1).sum()) if self.weighted else 1.0
        self.model = xgb.XGBClassifier(**self.params, scale_pos_weight=weight)
        self.model.fit(self._matrix(train), y, eval_set=[(self._matrix(val), y_val)], verbose=False)
        return self

    def score(self, graph: Graph) -> np.ndarray:
        return self.model.predict_proba(self._matrix(graph))[:, 1]
