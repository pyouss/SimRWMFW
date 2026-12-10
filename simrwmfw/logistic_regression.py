"""Multiclass logistic regression: loss, gradient and the Frank-Wolfe linear oracle.

Shapes used throughout:
    x       (f, c)  model weights, one column per class
    x_data  (f, n)  one sample per column
    y_data  (n,)    integer labels in [0, c)
"""

import numpy as np


def _softmax(z):
    """Column-wise softmax, shifted by the column max to avoid overflow."""
    e = np.exp(z - np.max(z, axis=0))
    return e / np.sum(e, axis=0)


def compute_gradient(x, x_data, y_data):
    """Gradient of the mean cross-entropy loss with respect to `x`."""
    data_size = x_data.shape[1]
    probs = _softmax(x.T @ x_data)
    probs[y_data, np.arange(data_size)] -= 1
    return (x_data / data_size) @ probs.T


def loss(x, x_data, y_data):
    """Mean cross-entropy loss of `x` on the given samples."""
    data_size = x_data.shape[1]
    z = x.T @ x_data
    z = z - np.max(z, axis=0)
    # log-softmax: stays finite even when a class probability underflows to 0
    log_probs = z[y_data, np.arange(data_size)] - np.log(np.sum(np.exp(z), axis=0))
    return -np.mean(log_probs)


def lmo(o, r):
    """Linear minimization oracle over {x : ||x[:, j]||_1 <= r for every column j}.

    Returns argmin_v <o, v>: a vertex of each column's L1 ball, i.e. -r * sign(o) at
    the entry where ``|o|`` is largest, and zeros elsewhere.
    """
    res = np.zeros(o.shape)
    cols = np.arange(o.shape[1])
    max_rows = np.argmax(np.abs(o), axis=0)
    res[max_rows, cols] = -r * np.sign(o[max_rows, cols])
    return res
