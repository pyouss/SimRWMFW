"""Numerical checks of the lemmas proved in docs/proofs.rst."""

import numpy as np
import pytest

from simrwmfw.graphs import build_graph, metropolis_transition_matrix
from simrwmfw.logistic_regression import lmo

GRAPHS = [("complete", [10]), ("cycle", [10]), ("cycle", [11]), ("line", [12]), ("grid", [5, 10])]


@pytest.mark.parametrize("kind,params", GRAPHS)
def test_metropolis_matrix_properties(kind, params):
    """Lemma 1: symmetric, doubly stochastic, positive diagonal, lambda_* < 1."""
    P = metropolis_transition_matrix(build_graph(kind, params))
    assert np.allclose(P, P.T)
    assert np.allclose(P.sum(axis=1), 1)
    assert (np.diag(P) > 0).all()
    eig = np.sort(np.linalg.eigvalsh(P))
    assert max(abs(eig[0]), abs(eig[-2])) < 1


@pytest.mark.parametrize("kind,params", GRAPHS)
def test_mixing_bound(kind, params):
    """Lemma 2: max_i sum_j |P^tau_ij - 1/n| <= sqrt(n - 1) * lambda_*^tau."""
    P = metropolis_transition_matrix(build_graph(kind, params))
    n = len(P)
    eig = np.sort(np.linalg.eigvalsh(P))
    lam = max(abs(eig[0]), abs(eig[-2]))
    Pt = np.eye(n)
    for tau in range(1, 150):
        Pt = Pt @ P
        delta = np.abs(Pt - 1 / n).sum(axis=1).max()
        assert delta <= np.sqrt(n - 1) * lam**tau + 1e-12


@pytest.mark.parametrize("seed", range(20))
def test_one_round_inequality(seed):
    """Lemma 3 holds pathwise: for any node sequence, any oracle outputs v_k in the
    constraint set and any comparator u,

        K (F(x_{K+1}) - F(u)) <= sum_k <g_k, v_k - u> + sum_k e_k + beta D^2 / 2 * H_K

    with g_k = grad f_{i_k}(x_k), e_k = <grad F(x_k) - g_k, v_k - u> and eta_k = 1 / k.
    Checked on random convex quadratics over the per-column L1 ball used by the code.
    """
    rng = np.random.RandomState(seed)
    f, c, n, K, r = 6, 3, 5, 40, 2.0
    d = f * c
    A = []
    for _ in range(n):
        M = rng.randn(d, d)
        A.append(M @ M.T / d)
    b = [rng.randn(d) for _ in range(n)]

    def grad_i(i, x):
        return (A[i] @ x.ravel() + b[i]).reshape(f, c)

    def F(x):
        z = x.ravel()
        return np.mean([0.5 * z @ A[i] @ z + b[i] @ z for i in range(n)])

    def grad_F(x):
        return np.mean([grad_i(i, x) for i in range(n)], axis=0)

    beta = np.linalg.eigvalsh(np.mean(A, axis=0)).max()
    D = 2 * r * np.sqrt(c)  # Frobenius diameter of the per-column L1 ball

    u = lmo(rng.randn(f, c), r) * rng.rand()  # an arbitrary point of the set
    x = np.zeros((f, c))
    rhs = 0.0
    for k in range(1, K + 1):
        i = rng.randint(n)  # any node sequence: the lemma is deterministic
        v = lmo(rng.randn(f, c), r)
        g = grad_i(i, x)
        rhs += np.sum(g * (v - u)) + np.sum((grad_F(x) - g) * (v - u)) + beta * D**2 / (2 * k)
        x = x + (v - x) / k
    assert K * (F(x) - F(u)) <= rhs + 1e-9
