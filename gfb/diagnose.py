"""Why do scores drop after step 43? One check, outside the benchmark.

It asks if illicit transactions can be told apart within a period when the model may learn
from that same period. It uses random folds, which the benchmark forbids, so its scores must
not be compared with the results table. They only say if there is a signal to learn.
"""

from __future__ import annotations

import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from gfb.data import Graph
from gfb.evaluate import PERIODS, mean_std


def within_period(graph: Graph, seeds: int) -> dict:
    out = {}
    for name, (first, last) in PERIODS.items():
        idx = graph.labelled
        idx = idx[(graph.time[idx] >= first) & (graph.time[idx] <= last)]
        x, y = graph.x[idx], graph.y[idx]
        scores = []
        for seed in range(seeds):
            model = xgb.XGBClassifier(
                n_estimators=200, max_depth=4, subsample=0.8, random_state=seed
            )
            folds = StratifiedKFold(5, shuffle=True, random_state=seed)
            p = cross_val_predict(model, x, y, cv=folds, method="predict_proba")[:, 1]
            scores.append(float(average_precision_score(y, p)))
        out[name] = {
            "labelled": len(y),
            "illicit": int(y.sum()),
            "random_score": float(np.mean(y)),
            "auprc": mean_std(scores),
        }
    return out
