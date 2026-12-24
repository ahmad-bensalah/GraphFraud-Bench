"""Load the graph, split it by time, and keep the test period away from training.

The split follows Weber et al. (2019): time steps 1-34 for training, 35-49 for test.
The paper describes no validation set, so the last five training steps (30-34) are held
out for early stopping, the small grid and the F1 threshold.

The leakage guard is structural. `window` cuts the graph into one separate object per
period. Models are fitted on the "train" and "val" windows only; the test window, labels
included, is a different object that `fit` never receives. `check_fit_windows` fails if
someone passes the wrong one.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

LICIT, ILLICIT, UNKNOWN = 0, 1, 2
WINDOWS = {"train": (1, 29), "val": (30, 34), "test": (35, 49)}
# Safar et al. (2026) report that only the first 21 local features describe the transaction
# itself. The others are address statistics computed after the test period. PyG drops the
# time step, so 20 columns are kept: at worst one clean column is lost, never the reverse.
N_TRANSACTION = 20


class LeakageError(RuntimeError):
    """Information from a later period is about to reach training."""


@dataclass(frozen=True)
class Graph:
    """A transaction graph, or one time window of it."""

    x: np.ndarray  # (n, d) float32
    edge_index: np.ndarray  # (2, m) int64, payment flow source -> target
    y: np.ndarray  # (n,) 0 licit, 1 illicit, 2 unknown
    time: np.ndarray  # (n,) time step, from 1

    @property
    def labelled(self) -> np.ndarray:
        """Indices of the licit and illicit nodes. Unknown nodes are never negatives."""
        return np.flatnonzero(self.y != UNKNOWN)

    def without_edges(self) -> Graph:
        """Labelled nodes only, no edges. With no edges the other nodes have no effect."""
        keep = self.labelled
        empty = np.empty((2, 0), dtype=np.int64)
        return Graph(self.x[keep], empty, self.y[keep], self.time[keep])

    def transaction_features(self) -> Graph:
        """Keep only the features that describe the transaction itself."""
        return replace(self, x=self.x[:, :N_TRANSACTION])


def load_elliptic(root: str | Path = "data/elliptic") -> Graph:
    """Elliptic through PyG. PyG drops the time step, so it is read from the raw file."""
    from torch_geometric.datasets import EllipticBitcoinDataset

    dataset = EllipticBitcoinDataset(str(root))
    data = dataset[0]
    cache = Path(dataset.processed_dir) / "time_step.npy"
    if cache.exists():
        time = np.load(cache)
    else:
        import pandas as pd

        time = pd.read_csv(dataset.raw_paths[0], header=None, usecols=[1])[1].to_numpy()
        np.save(cache, time)
    graph = Graph(
        x=data.x.numpy().astype(np.float32),
        edge_index=data.edge_index.numpy().astype(np.int64),
        y=data.y.numpy().astype(np.int64),
        time=time.astype(np.int64),
    )
    # PyG publishes its own 1-34 / 35-49 masks. They must agree with ours.
    ours = (graph.time >= WINDOWS["test"][0]) & (graph.y != UNKNOWN)
    if not np.array_equal(ours, data.test_mask.numpy()):
        raise ValueError("time steps do not match the PyG test mask")
    check_no_cross_step_edges(graph)
    return graph


def synthetic_graph(seed: int = 0, nodes_per_step: int = 60, n_features: int = 165) -> Graph:
    """A small made-up graph with the shape of Elliptic. For tests and CI only."""
    rng = np.random.default_rng(seed)
    n_steps = WINDOWS["test"][1]
    n = nodes_per_step * n_steps
    time = np.repeat(np.arange(1, n_steps + 1), nodes_per_step)
    y = rng.choice([LICIT, ILLICIT, UNKNOWN], size=n, p=[0.4, 0.15, 0.45])
    x = rng.normal(size=(n, n_features)).astype(np.float32)
    x[:, :5] += 1.2 * (y == ILLICIT)[:, None]
    offsets = (np.arange(n_steps) * nodes_per_step)[:, None]
    src = (rng.integers(0, nodes_per_step, (n_steps, nodes_per_step)) + offsets).ravel()
    dst = (rng.integers(0, nodes_per_step, (n_steps, nodes_per_step)) + offsets).ravel()
    keep = src != dst
    return Graph(x, np.stack([src[keep], dst[keep]]).astype(np.int64), y, time)


def load(source: str, root: str | Path = "data/elliptic") -> Graph:
    return load_elliptic(root) if source == "elliptic" else synthetic_graph()


def cross_step_edges(graph: Graph) -> int:
    src, dst = graph.edge_index
    return int((graph.time[src] != graph.time[dst]).sum())


def check_no_cross_step_edges(graph: Graph) -> None:
    """Weber et al. say no edge joins two time steps. Check it instead of trusting it."""
    n = cross_step_edges(graph)
    if n:
        raise LeakageError(f"{n} edges join different time steps")


def window(graph: Graph, name: str) -> Graph:
    """The nodes of one period, and only the edges with both ends in that period."""
    first, last = WINDOWS[name]
    keep = (graph.time >= first) & (graph.time <= last)
    new_id = np.full(len(keep), -1, dtype=np.int64)
    new_id[keep] = np.arange(keep.sum())
    src, dst = graph.edge_index
    inside = keep[src] & keep[dst]
    edges = np.stack([new_id[src[inside]], new_id[dst[inside]]])
    return Graph(graph.x[keep], edges, graph.y[keep], graph.time[keep])


def check_fit_windows(train: Graph, val: Graph) -> None:
    """Raise if a node outside the train or validation period reaches `fit`."""
    for name, part in (("train", train), ("val", val)):
        first, last = WINDOWS[name]
        if len(part.time) == 0 or part.time.min() < first or part.time.max() > last:
            raise LeakageError(f"{name} data must stay inside time steps {first}-{last}")


def describe(graph: Graph) -> dict:
    """Counts taken from the loaded data, never typed by hand."""

    def counts(y: np.ndarray) -> dict:
        illicit, licit = int((y == ILLICIT).sum()), int((y == LICIT).sum())
        return {
            "nodes": len(y),
            "illicit": illicit,
            "licit": licit,
            "unknown": int((y == UNKNOWN).sum()),
            "illicit_share_of_labelled": illicit / max(illicit + licit, 1),
        }

    parts = {name: window(graph, name) for name in WINDOWS}
    return {
        **counts(graph.y),
        "edges": int(graph.edge_index.shape[1]),
        "features": int(graph.x.shape[1]),
        "time_steps": int(len(np.unique(graph.time))),
        "cross_step_edges": cross_step_edges(graph),
        # Near 0 and 1 on all nodes means the publisher scaled over the whole period.
        "feature_mean_max_abs": float(np.abs(graph.x.mean(0, dtype=np.float64)).max()),
        "feature_std_min": float(graph.x.std(0, dtype=np.float64).min()),
        "feature_std_max": float(graph.x.std(0, dtype=np.float64).max()),
        "windows": {
            name: {
                "steps": list(WINDOWS[name]),
                "edges": int(p.edge_index.shape[1]),
                **counts(p.y),
            }
            for name, p in parts.items()
        },
        "per_step": [
            {"time_step": int(t), **counts(graph.y[graph.time == t])} for t in np.unique(graph.time)
        ],
    }


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
