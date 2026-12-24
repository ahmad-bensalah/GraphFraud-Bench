"""Run one model: choose its settings on validation, then fit it once per seed."""

from __future__ import annotations

import time
from pathlib import Path

from sklearn.metrics import average_precision_score

from gfb.data import Graph, check_fit_windows, set_seed, window
from gfb.evaluate import (
    METRICS,
    PERIODS,
    REVIEW_BUDGET,
    best_threshold,
    evaluate,
    mean_std,
    per_period,
    per_step,
)
from gfb.models import VARIANTS, Variant


def peak_memory_mb() -> float:
    """Peak resident memory of this process."""
    status = Path("/proc/self/status")
    if status.exists():  # Linux. Unlike ru_maxrss, this does not include the parent process.
        line = next(s for s in status.read_text().splitlines() if s.startswith("VmHWM"))
        return int(line.split()[1]) / 1024
    import resource
    import sys

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1024**2 if sys.platform == "darwin" else peak / 1024


def prepare(graph: Graph, variant: Variant) -> Graph:
    if variant.transaction_only:
        graph = graph.transaction_features()
    return graph if variant.edges else graph.without_edges()


def fit(variant: Variant, settings: dict, seed: int, train: Graph, val: Graph):
    """The only place where a model is fitted, so the guard cannot be skipped."""
    check_fit_windows(train, val)
    set_seed(seed)
    return variant.cls(seed=seed, **variant.fixed, **settings).fit(train, val)


def run_variant(name: str, graph: Graph, seeds: int) -> dict:
    variant = VARIANTS[name]
    train, val, test = (prepare(window(graph, w), variant) for w in ("train", "val", "test"))
    y_val, y_test = val.y[val.labelled], test.y[test.labelled]
    memory_before = peak_memory_mb()

    # The grid uses seed 0 and the validation window. The test window is not touched.
    start = time.perf_counter()
    grid = []
    for settings in variant.grid:
        model = fit(variant, settings, 0, train, val)
        auprc = float(average_precision_score(y_val, model.score(val)))
        grid.append({"settings": settings, "val_auprc": auprc})
    grid_seconds = time.perf_counter() - start
    settings = max(grid, key=lambda g: g["val_auprc"])["settings"]

    runs, steps = [], []
    for seed in range(seeds):
        start = time.perf_counter()
        model = fit(variant, settings, seed, train, val)
        fit_seconds = time.perf_counter() - start
        val_scores = model.score(val)
        threshold = best_threshold(y_val, val_scores)
        start = time.perf_counter()
        scores = model.score(test)
        score_seconds = time.perf_counter() - start
        runs.append(
            {
                "seed": seed,
                **evaluate(y_test, scores, threshold),
                **per_period(y_test, scores, test.time[test.labelled]),
                "val_auprc": float(average_precision_score(y_val, val_scores)),
                "threshold": threshold,
                "fit_seconds": fit_seconds,
                "score_seconds": score_seconds,
            }
        )
        rows = per_step(y_test, scores, test.time[test.labelled], threshold)
        steps += [{"seed": seed, **row} for row in rows]

    keys = [*METRICS, f"hits_at_{REVIEW_BUDGET}", *(f"auprc_{p}" for p in PERIODS)]
    keys += ["val_auprc", "fit_seconds", "score_seconds"]
    return {
        "label": variant.label,
        "group": variant.group,
        "edges": variant.edges,
        "transaction_features_only": variant.transaction_only,
        "settings": settings,
        "grid": grid,
        "grid_seconds": grid_seconds,
        "peak_memory_mb": peak_memory_mb(),
        "memory_before_fit_mb": memory_before,
        "summary": {k: mean_std([r[k] for r in runs]) for k in keys},
        "runs": runs,
        "per_step": steps,
    }
