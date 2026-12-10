import shutil
from configparser import ConfigParser

import pytest

from conftest import ROOT
from simrwmfw.config import load_settings
from simrwmfw.configure import main


@pytest.fixture
def paths(tmp_path):
    param, graph = tmp_path / "param.conf", tmp_path / "graph.conf"
    shutil.copy(f"{ROOT}/config/param.conf", param)
    shutil.copy(f"{ROOT}/config/graph.conf", graph)
    return str(param), str(graph)


def configure(paths, *args):
    main(list(args), *paths)
    return load_settings(*paths)


def test_presets_and_settings(paths):
    cfg = configure(paths, "cifar10")
    assert (cfg.dataset, cfg.features, cfg.radius, cfg.sub_batch_size) == ("sorted_cifar10.csv", 3072, 32, 4)
    cfg = configure(paths, "mnist")
    assert (cfg.dataset, cfg.features, cfg.batch_size) == ("sorted_mnist.csv", 784, 600)
    assert configure(paths, "t", "25").T == 25
    assert configure(paths, "seed", "7").seed == 7
    assert configure(paths, "vr", "on").variance_reduction is True


def test_algorithm_switch(paths):
    cfg = configure(paths, "algo", "mfw")
    assert (cfg.algo, cfg.num_nodes, cfg.num_trials, cfg.graph_name) == ("mfw", 1, 1, "centralized")
    cfg = configure(paths, "algo", "rwmfw")
    assert (cfg.algo, cfg.num_trials) == ("rwmfw", 50)


def test_graphs(paths):
    cfg = configure(paths, "g", "grid", "50", "10", "5")
    assert (cfg.graph_type, cfg.graph_params, cfg.num_nodes) == ("grid", (5, 10), 50)
    cfg = configure(paths, "g", "line", "40")
    assert (cfg.graph_type, cfg.graph_params, cfg.num_nodes) == ("line", (40,), 40)


@pytest.mark.parametrize("args", [["g", "grid", "50", "5", "5"], ["t", "ten"], ["algo", "dmfw"], ["nope"], []])
def test_bad_commands_exit_without_writing(paths, args):
    before = open(paths[0]).read()
    with pytest.raises(SystemExit):
        main(args, *paths)
    assert open(paths[0]).read() == before
