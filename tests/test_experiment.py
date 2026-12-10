import dataclasses
import os

import numpy as np

from simrwmfw.experiment import run


def test_run_writes_results(tmp_path, settings, data):
    cfg = dataclasses.replace(settings, algo="rwmfw")
    regrets = run(cfg, results_dir=str(tmp_path), data=data)
    assert regrets.shape == (cfg.num_trials, cfg.T)
    stem = f"average_{cfg.run_name}_trials{cfg.num_trials}"
    assert os.path.exists(tmp_path / f"{cfg.run_name}.csv")
    assert os.path.exists(tmp_path / f"{stem}.png")
    assert np.allclose(np.loadtxt(tmp_path / f"{stem}.csv", delimiter=","), regrets.mean(axis=0))
