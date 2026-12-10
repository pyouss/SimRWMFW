import numpy as np
import pytest

from simrwmfw.graphs import build_graph, graph_name, metropolis_transition_matrix


@pytest.mark.parametrize("kind, params, degrees", [
    ("complete", [5], {5}),
    ("line", [5], {2, 3}),
    ("cycle", [6], {3}),
    ("grid", [3, 4], {3, 4, 5}),  # corners, borders, interior (self-loop included)
])
def test_graphs_are_symmetric_with_self_loops(kind, params, degrees):
    adj = build_graph(kind, params)
    assert np.array_equal(adj, adj.T)
    assert np.all(np.diag(adj) == 1)
    assert set(adj.sum(axis=1).astype(int)) == degrees


def test_grid_layout():
    adj = build_graph("grid", [2, 3])  # 0 1 2 / 3 4 5
    neighbours = {i: set(np.flatnonzero(adj[i])) - {i} for i in range(6)}
    assert neighbours[0] == {1, 3}
    assert neighbours[2] == {1, 5}
    assert neighbours[4] == {1, 3, 5}


@pytest.mark.parametrize("kind, params", [("complete", [4]), ("line", [5]), ("cycle", [5]), ("grid", [3, 4])])
def test_metropolis_matrix_is_symmetric_and_doubly_stochastic(kind, params):
    adj = build_graph(kind, params)
    P = metropolis_transition_matrix(adj)
    assert np.allclose(P, P.T)
    assert np.allclose(P.sum(axis=1), 1)
    assert np.all(P >= 0)
    assert np.all((P > 0) <= (adj > 0))


def test_graph_names():
    assert graph_name("complete", [10]) == "complete10"
    assert graph_name("grid", [10, 5]) == "grid5_10"


def test_wrong_parameters_are_rejected():
    with pytest.raises(ValueError):
        build_graph("grid", [3])
    with pytest.raises(ValueError):
        build_graph("star", [3])
