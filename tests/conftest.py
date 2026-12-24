import pytest

from gfb.data import synthetic_graph


@pytest.fixture(scope="session")
def graph():
    return synthetic_graph(seed=1)
