import dataclasses

import numpy as np
import pytest

from simrwmfw.algorithms import (cumulative_regret, frank_wolfe, meta_frank_wolfe, next_agent,
                                 random_walk_meta_frank_wolfe)
from simrwmfw.graphs import build_graph, metropolis_transition_matrix
from simrwmfw.problem import OnlineProblem


@pytest.fixture
def problem(settings, data):
    return OnlineProblem(*data, settings.batch_size, settings.classes)


def test_next_agent_follows_the_transition_probabilities():
    # Corner node 0 of a grid has an uneven row: stay 1/2, right 1/4, down 1/4.
    # (The original sampler shifted these and never moved down.)
    P = metropolis_transition_matrix(build_graph("grid", [3, 3]))
    rng = np.random.RandomState(0)
    counts = np.bincount([next_agent(P, 0, rng) for _ in range(20000)], minlength=9)
    assert np.allclose(counts / counts.sum(), P[0], atol=0.015)


def in_constraint_set(x, r):
    return np.all(np.abs(x).sum(axis=0) <= r + 1e-9)


def test_frank_wolfe_decreases_the_loss_and_stays_feasible(problem, settings):
    t = settings.T - 1
    x = frank_wolfe(problem, t, settings)
    assert in_constraint_set(x, settings.radius)
    zero = np.zeros(problem.shape)
    full = slice(0, (t + 1) * settings.batch_size)
    from simrwmfw.logistic_regression import loss
    assert loss(x, problem.x_data[:, full], problem.y_data[full]) < loss(zero, problem.x_data[:, full], problem.y_data[full])


@pytest.mark.parametrize("algo", ["mfw", "mfw-stochastic", "rwmfw", "rwmfw-vr"])
def test_online_algorithms_are_feasible_and_reproducible(problem, settings, algo):
    cfg = dataclasses.replace(settings, sub_batch_size=8 if algo == "mfw-stochastic" else settings.batch_size,
                              variance_reduction=algo == "rwmfw-vr")
    P = metropolis_transition_matrix(build_graph("cycle", [4]))

    def run(seed):
        rng = np.random.RandomState(seed)
        if algo.startswith("rwmfw"):
            return random_walk_meta_frank_wolfe(problem, P, cfg, rng)
        return meta_frank_wolfe(problem, cfg, rng)

    outputs = run(0)
    assert len(outputs) == cfg.T
    assert all(in_constraint_set(x, cfg.radius) for x in outputs)
    assert all(np.array_equal(a, b) for a, b in zip(outputs, run(0)))
    assert not all(np.array_equal(a, b) for a, b in zip(outputs, run(1)))


def test_regret_of_the_comparator_against_itself_is_zero(problem, settings):
    x = frank_wolfe(problem, settings.T - 1, settings)
    assert np.allclose(cumulative_regret(problem, [x] * settings.T, x), 0)
