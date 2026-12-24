import numpy as np

from gfb.data import Graph, window
from gfb.features import neighbour_features, with_neighbours


def test_values_on_a_graph_done_by_hand():
    # 0 -> 1 -> 2, and node 3 alone.
    x = np.array([[1.0], [2.0], [6.0], [9.0]], dtype=np.float32)
    g = Graph(x, np.array([[0, 1], [1, 2]]), np.zeros(4, int), np.ones(4, int))
    f = neighbour_features(g)  # mean, max, in-degree, out-degree, 2-hop count
    np.testing.assert_allclose(f[0], [2.0, 2.0, 0, 1, 1])
    np.testing.assert_allclose(f[1], [3.5, 6.0, 1, 1, 0])
    np.testing.assert_allclose(f[2], [2.0, 2.0, 1, 0, 1])
    assert np.isnan(f[3, :2]).all()
    np.testing.assert_allclose(f[3, 2:], 0)


def test_a_direct_neighbour_is_not_a_two_hop_node():
    g = Graph(
        np.zeros((3, 1), np.float32),
        np.array([[0, 1, 2], [1, 2, 0]]),
        np.zeros(3, int),
        np.ones(3, int),
    )
    assert (neighbour_features(g)[:, -1] == 0).all()


def test_shape(graph):
    part = window(graph, "train")
    n, d = part.x.shape
    assert with_neighbours(part).shape == (n, 3 * d + 3)
