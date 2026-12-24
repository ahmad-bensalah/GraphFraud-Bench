"""Neighbourhood features for the tree model, as in the GADBench tree baselines."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from gfb.data import Graph


def adjacency(graph: Graph) -> sp.csr_matrix:
    """Undirected 0/1 adjacency, without self loops or repeated edges."""
    n = len(graph.y)
    src, dst = graph.edge_index
    a = sp.csr_matrix((np.ones(len(src), dtype=np.float32), (src, dst)), shape=(n, n))
    a = a + a.T
    a.setdiag(0)
    a.eliminate_zeros()
    a.data[:] = 1.0
    a.sort_indices()
    return a


def neighbour_features(graph: Graph) -> np.ndarray:
    """Mean and max of the neighbours' features, in/out degree, number of 2-hop nodes.

    Call it on one time window (`data.window`), so only edges of that window count. Labels
    are not used. A node with no neighbour gets NaN for mean and max: XGBoost treats NaN
    as missing, so "no neighbour" is not confused with "neighbours at zero".
    """
    n, d = graph.x.shape
    a = adjacency(graph)
    degree = np.diff(a.indptr)
    has = degree > 0

    mean = np.full((n, d), np.nan, dtype=np.float32)
    mean[has] = (a @ graph.x)[has] / degree[has, None]

    peak = np.full((n, d), np.nan, dtype=np.float32)
    if has.any():
        starts = a.indptr[:-1][has]
        for j in range(d):  # column by column, to keep memory low
            peak[has, j] = np.maximum.reduceat(graph.x[a.indices, j], starts)

    src, dst = graph.edge_index
    out_degree = np.bincount(src, minlength=n)
    in_degree = np.bincount(dst, minlength=n)

    # Nodes at distance exactly 2: reachable in two hops, minus itself and direct neighbours.
    two = a @ a
    two.data[:] = 1.0
    two.setdiag(0)
    two = two - two.multiply(a)
    two.eliminate_zeros()
    two_hop = np.diff(two.tocsr().indptr)

    counts = np.stack([in_degree, out_degree, two_hop], axis=1).astype(np.float32)
    return np.hstack([mean, peak, counts])


def with_neighbours(graph: Graph) -> np.ndarray:
    return np.hstack([graph.x, neighbour_features(graph)])
