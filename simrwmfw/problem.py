"""The online learning problem: a labelled dataset revealed one batch per round."""

import numpy as np
import pandas as pd

from . import logistic_regression as log_r


def load_dataset(path):
    """Load a `label, feature_1, ..., feature_f` CSV.

    Returns (x_data, y_data) with x_data of shape (f, n), one sample per column. The
    array is made contiguous: BLAS is ~30x slower on a transposed view.
    """
    data = pd.read_csv(path, header=None).to_numpy()
    x_data = np.ascontiguousarray(data[:, 1:].T)
    y_data = data[:, 0].astype(np.int64)
    return x_data, y_data


class OnlineProblem:
    """Round t reveals samples [t * batch_size, (t + 1) * batch_size)."""

    def __init__(self, x_data, y_data, batch_size, num_classes):
        self.x_data = x_data
        self.y_data = y_data
        self.batch_size = batch_size
        self.shape = (x_data.shape[0], num_classes)

    def _window(self, start, stop):
        return self.x_data[:, start:stop], self.y_data[start:stop]

    def round_loss(self, x, t):
        """Loss of `x` on the batch of round t."""
        k = t * self.batch_size
        return log_r.loss(x, *self._window(k, k + self.batch_size))

    def round_gradient(self, x, t):
        """Exact gradient on the batch of round t."""
        k = t * self.batch_size
        return log_r.compute_gradient(x, *self._window(k, k + self.batch_size))

    def round_stochastic_gradient(self, x, t, sub_batch_size, rng):
        """Gradient on `sub_batch_size` samples drawn with replacement from round t's batch."""
        k = t * self.batch_size
        idx = np.floor(rng.rand(sub_batch_size) * self.batch_size).astype(int) + k
        return log_r.compute_gradient(x, self.x_data[:, idx], self.y_data[idx])

    def partition_gradient(self, x, t, num_nodes, node):
        """Gradient on node `node`'s share of round t's batch (split into equal parts)."""
        part = self.batch_size // num_nodes
        k = t * self.batch_size + node * part
        return log_r.compute_gradient(x, *self._window(k, k + part))

    def prefix_gradient(self, x, t):
        """Gradient on every sample revealed up to and including round t."""
        return log_r.compute_gradient(x, *self._window(0, (t + 1) * self.batch_size))
