"""Experiment settings, read from config/param.conf and config/graph.conf."""

from configparser import ConfigParser
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .graphs import graph_name

PARAM_PATH = "config/param.conf"
GRAPH_PATH = "config/graph.conf"


@dataclass(frozen=True)
class Settings:
    # data
    dataset: str
    features: int
    classes: int
    # online algorithm (MFW / RWMFW)
    algo: str
    num_nodes: int
    batch_size: int
    sub_batch_size: int
    L: int
    T: int
    radius: float
    eta: float
    eta_exp: float
    rho: float
    rho_exp: float
    reg: float
    variance_reduction: bool
    # offline Frank-Wolfe comparator
    fw_eta: float
    fw_eta_exp: float
    fw_iterations: int
    # experiment
    num_trials: int
    seed: Optional[int]
    # graph
    graph_type: str
    graph_params: Tuple[int, ...]

    @property
    def dataname(self):
        return self.dataset.split(".", 1)[0]

    @property
    def graph_name(self):
        if self.algo.upper() == "MFW":
            return "centralized"
        return graph_name(self.graph_type, self.graph_params)

    @property
    def run_name(self):
        """Prefix shared by every result file of this configuration."""
        return (f"{self.algo.lower()}-{self.graph_name}-{self.dataname}-batch_size{self.batch_size}"
                f"-N{self.num_nodes}-T{self.T}-L{self.L}")


def load_settings(param_path=PARAM_PATH, graph_path=GRAPH_PATH):
    param = ConfigParser()
    if not param.read(param_path):
        raise FileNotFoundError(param_path)
    graph = ConfigParser()
    if not graph.read(graph_path):
        raise FileNotFoundError(graph_path)

    data, algo, fw, exp = param["DATAINFO"], param["ALGOCONFIG"], param["FWCONFIG"], param["EXPERIMENTCONFIG"]
    graph_type = graph["GRAPHTYPE"]["type"].upper()
    graph_section = graph[graph_type + "PARAM"]
    graph_params = tuple(int(graph_section[k]) for k in sorted(graph_section) if k[0] == "n" and k[1:].isdigit())
    seed = exp.get("seed", "").strip()

    return Settings(
        dataset=data["dataset"],
        features=int(data["f"]),
        classes=int(data["c"]),
        algo=algo["algo"],
        num_nodes=int(algo["num_nodes"]),
        batch_size=int(algo["batch_size"]),
        sub_batch_size=int(algo["sub_batch_size"]),
        L=int(algo["l"]),
        T=int(algo["t"]),
        radius=float(algo["r"]),
        eta=float(algo["eta"]),
        eta_exp=float(algo["eta_exp"]),
        rho=float(algo["rho"]),
        rho_exp=float(algo["rho_exp"]),
        # `reg` is stored scaled by 10 (= sqrt(100)) in param.conf, as in the original experiments
        reg=float(algo["reg"]) / np.sqrt(100),
        variance_reduction=algo.getboolean("variance_reduction", fallback=False),
        fw_eta=float(fw["eta"]),
        fw_eta_exp=float(fw["eta_exp"]),
        fw_iterations=int(fw["l"]),
        num_trials=int(exp["num_trials"]),
        seed=int(seed) if seed else None,
        graph_type=graph_type.lower(),
        graph_params=graph_params,
    )
