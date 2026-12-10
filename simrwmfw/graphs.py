"""Communication graphs and the random-walk transition matrix used by RWMFW.

Every adjacency matrix includes self-loops (ones on the diagonal).
"""

import numpy as np


def complete_graph(n):
    return np.ones((n, n))


def line_graph(n):
    adj = np.eye(n)
    idx = np.arange(n - 1)
    adj[idx, idx + 1] = adj[idx + 1, idx] = 1
    return adj


def cycle_graph(n):
    adj = line_graph(n)
    if n > 2:
        adj[0, n - 1] = adj[n - 1, 0] = 1
    return adj


def grid_graph(rows, cols):
    """`rows` x `cols` grid; node i sits at row i // cols, column i % cols."""
    n = rows * cols
    adj = np.eye(n)
    for i in range(n):
        if i % cols != cols - 1:  # right neighbour
            adj[i, i + 1] = adj[i + 1, i] = 1
        if i + cols < n:  # neighbour below
            adj[i, i + cols] = adj[i + cols, i] = 1
    return adj


GRAPHS = {
    "complete": (complete_graph, 1),
    "line": (line_graph, 1),
    "cycle": (cycle_graph, 1),
    "grid": (grid_graph, 2),
}


def build_graph(kind, params):
    """Adjacency matrix of a `kind` graph ("complete", "line", "cycle", "grid")."""
    kind = kind.lower()
    if kind not in GRAPHS:
        raise ValueError(f"Unknown graph type {kind!r}; expected one of {sorted(GRAPHS)}")
    builder, num_params = GRAPHS[kind]
    if len(params) != num_params:
        raise ValueError(f"A {kind} graph takes {num_params} parameter(s), got {list(params)}")
    return builder(*(int(p) for p in params))


def graph_name(kind, params):
    """Short name used in result files, e.g. complete10 or grid5_10."""
    return kind.lower() + "_".join(str(p) for p in sorted(int(p) for p in params))


def metropolis_transition_matrix(adj):
    """Metropolis-Hastings weights: a symmetric, doubly stochastic random walk on `adj`.

    P[i, j] = min(1 / deg(i), 1 / deg(j)) for neighbours i != j (degrees count the
    self-loop), and the remaining mass stays on the self-loop P[i, i].
    """
    deg = adj.sum(axis=1)
    P = np.where(adj > 0, np.minimum.outer(1 / deg, 1 / deg), 0.0)
    np.fill_diagonal(P, 0.0)
    np.fill_diagonal(P, 1 - P.sum(axis=1))
    return P
