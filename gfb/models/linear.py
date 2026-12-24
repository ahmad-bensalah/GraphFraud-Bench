"""Model 1: logistic regression on the node features."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from gfb.data import Graph


class LogReg:
    def __init__(self, seed: int, alpha: float = 1.0):
        # The solver is deterministic, so all seeds give the same result (std = 0).
        self.model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                alpha=alpha, class_weight="balanced", max_iter=2000, random_state=seed
            ),
        )

    def fit(self, train: Graph, val: Graph) -> LogReg:
        i = train.labelled
        self.model.fit(train.x[i], train.y[i])
        return self

    def score(self, graph: Graph) -> np.ndarray:
        return self.model.decision_function(graph.x[graph.labelled])
