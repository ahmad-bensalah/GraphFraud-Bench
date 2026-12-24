import numpy as np
import pytest

from gfb.data import UNKNOWN, WINDOWS, Graph, LeakageError, check_no_cross_step_edges, window


def test_windows_follow_the_paper():
    """Weber et al.: 1-34 train, 35-49 test. Validation is the end of the train period."""
    assert WINDOWS["train"][0] == 1
    assert WINDOWS["val"][1] == 34
    assert WINDOWS["test"] == (35, 49)


def test_windows_are_ordered_and_cover_every_node_once(graph):
    parts = [window(graph, n) for n in ("train", "val", "test")]
    assert parts[0].time.max() < parts[1].time.min()
    assert parts[1].time.max() < parts[2].time.min()
    assert sum(len(p.y) for p in parts) == len(graph.y)


def test_window_edges_point_to_the_same_nodes(graph):
    part = window(graph, "val")
    first, last = WINDOWS["val"]
    ids = np.flatnonzero((graph.time >= first) & (graph.time <= last))
    kept = {tuple(e) for e in ids[part.edge_index].T}
    expected = {tuple(e) for e in graph.edge_index.T if e[0] in set(ids) and e[1] in set(ids)}
    assert kept == expected


def test_an_edge_between_windows_is_dropped():
    g = Graph(
        np.zeros((3, 1), np.float32),
        np.array([[0, 1], [1, 2]]),
        np.zeros(3, int),
        np.array([29, 29, 35]),
    )
    assert window(g, "train").edge_index.shape[1] == 1
    with pytest.raises(LeakageError):
        check_no_cross_step_edges(g)


def test_unknown_nodes_are_never_labelled(graph):
    assert (graph.y == UNKNOWN).any()
    assert not (graph.y[graph.labelled] == UNKNOWN).any()
