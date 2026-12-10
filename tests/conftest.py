import dataclasses
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from simrwmfw.config import load_settings  # noqa: E402


@pytest.fixture
def settings():
    """The committed configuration, shrunk to a tiny synthetic problem."""
    base = load_settings(os.path.join(ROOT, "config", "param.conf"), os.path.join(ROOT, "config", "graph.conf"))
    return dataclasses.replace(base, features=6, classes=3, batch_size=40, sub_batch_size=40,
                               L=4, T=5, radius=2.0, fw_iterations=10, num_trials=2, seed=0,
                               num_nodes=4, graph_type="cycle", graph_params=(4,))


@pytest.fixture
def data(settings):
    rng = np.random.RandomState(1)
    n = settings.T * settings.batch_size
    return rng.rand(settings.features, n), np.sort(rng.randint(0, settings.classes, n))
