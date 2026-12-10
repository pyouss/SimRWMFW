"""Frank-Wolfe (offline), Meta Frank-Wolfe (centralized online) and RWMFW (decentralized online).

Every function takes a `numpy.random.RandomState` so runs are reproducible from a seed.
"""

import numpy as np

from .logistic_regression import lmo


def next_agent(P, i, rng):
    """Sample the walk's next node from row `i` of the transition matrix `P`."""
    neighbours = P[i, :].nonzero()[0]
    probs = P[i, neighbours]
    return neighbours[rng.choice(len(neighbours), p=probs / probs.sum())]


def step_size(coef, exponent, l):
    """min(coef / (l + 1) ** exponent, 1), the decaying schedule used for eta and rho."""
    return min(coef / pow(l + 1, exponent), 1.0)


def frank_wolfe(problem, t, cfg):
    """Offline Frank-Wolfe on all data revealed up to round t: the comparator for the regret."""
    x = np.zeros(problem.shape)
    for l in range(cfg.fw_iterations):
        v = lmo(problem.prefix_gradient(x, t), cfg.radius)
        eta = min(pow(cfg.fw_eta / (l + 1), cfg.fw_eta_exp), 1.0)
        x = x + eta * (v - x)
    return x


def meta_frank_wolfe(problem, cfg, rng):
    """Centralized online Meta Frank-Wolfe with one online linear oracle per level.

    Each level l keeps a follow-the-perturbed-leader oracle: it plays the LMO of its
    accumulated gradients o[l] (scaled by `reg`) plus fresh uniform noise.
    """
    if cfg.sub_batch_size == problem.batch_size:
        gradient = problem.round_gradient
    else:
        def gradient(x, t):
            return problem.round_stochastic_gradient(x, t, cfg.sub_batch_size, rng)

    shape = problem.shape
    o = [np.zeros(shape) for _ in range(cfg.L + 1)]
    g = np.zeros(shape)
    outputs = []
    for t in range(cfg.T):
        x = np.zeros(shape)
        for l in range(cfg.L + 1):
            eta_l = step_size(cfg.eta, cfg.eta_exp, l)
            rho_l = step_size(cfg.rho, cfg.rho_exp, l)
            noise = rng.rand(*shape) - 0.5
            v = lmo(o[l] * cfg.reg + noise, cfg.radius)
            g = (1 - rho_l) * g + rho_l * gradient(x, t)  # averaged (variance-reduced) gradient
            o[l] = o[l] + g
            x = x + eta_l * (v - x)
        outputs.append(x)
    return outputs


def random_walk_meta_frank_wolfe(problem, P, cfg, rng):
    """Decentralized RWMFW: at each level the walk visits one node, which uses only its own
    share of the round's batch, then hands the state to a neighbour drawn from `P`.

    With `cfg.variance_reduction` the gradient is averaged across levels as in MFW;
    otherwise (the original experiments) the current node's gradient is used directly.
    """
    shape = problem.shape
    n = P.shape[0]
    o = [np.zeros(shape) for _ in range(cfg.L + 1)]
    g = np.zeros(shape)
    outputs = []
    for t in range(cfg.T):
        i = next_agent(np.full((1, n), 1 / n), 0, rng)  # uniform starting node
        x = np.zeros(shape)
        for l in range(cfg.L + 1):
            eta_l = step_size(cfg.eta, cfg.eta_exp, l)
            noise = rng.rand(*shape) - 0.5
            v = lmo(o[l] * cfg.reg + noise, cfg.radius)
            local = problem.partition_gradient(x, t, n, i)
            if cfg.variance_reduction:
                rho_l = step_size(cfg.rho, cfg.rho_exp, l)
                g = (1 - rho_l) * g + rho_l * local
            else:
                g = local
            o[l] = o[l] + g
            x = x + eta_l * (v - x)
            i = next_agent(P, i, rng)
        outputs.append(x)
    return outputs


def cumulative_regret(problem, outputs, comparator):
    """Regret_T = sum over rounds t <= T of loss_t(x_t) - loss_t(comparator)."""
    return np.cumsum([problem.round_loss(x, t) - problem.round_loss(comparator, t)
                      for t, x in enumerate(outputs)])
