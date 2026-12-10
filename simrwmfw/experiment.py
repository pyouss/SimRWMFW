"""Run an experiment: compute the regret of MFW or RWMFW over several trials and save it."""

import os
import time

import numpy as np
import pandas as pd

from .algorithms import cumulative_regret, frank_wolfe, meta_frank_wolfe, random_walk_meta_frank_wolfe
from .config import load_settings
from .graphs import build_graph, metropolis_transition_matrix
from .plotting import plot_regret
from .problem import OnlineProblem, load_dataset

ALGORITHMS = ("mfw", "rwmfw")


def describe(cfg):
    lines = [
        "Experiment Parameters:",
        f"\tNumber of trials: {cfg.num_trials}",
        f"\tSeed: {cfg.seed if cfg.seed is not None else 'random'}",
        f"\tDataset: {cfg.dataset}",
        f"\tNumber of features: {cfg.features}",
        f"\tNumber of classes: {cfg.classes}",
        f"\tBatch size: {cfg.batch_size}",
        f"\tNumber of rounds: {cfg.T}",
        f"\tLearning rate: {cfg.eta}",
        f"\tLearning rate decay exponent: {cfg.eta_exp}",
        f"\tRegularization parameter: {cfg.reg}",
        f"\tChosen algorithm: {cfg.algo.upper()}",
    ]
    if cfg.algo.lower() == "mfw":
        lines += [f"\tSub batch size: {cfg.sub_batch_size}", "\tCentralized settings."]
    else:
        lines += ["\tDecentralized settings:", f"\tGraph : {cfg.graph_name}",
                  f"\tVariance reduction: {'on' if cfg.variance_reduction else 'off'}"]
    return "\n".join(lines)


def run(cfg, dataset_dir="dataset", results_dir="regrets", data=None):
    """Run `cfg.num_trials` trials and write the per-trial and average regrets.

    Returns the array of per-trial regrets, shape (num_trials, T). `data` may pass an
    already loaded (x_data, y_data) pair instead of reading `dataset_dir/cfg.dataset`.
    """
    algo = cfg.algo.lower()
    if algo not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm {cfg.algo!r}; expected one of {ALGORITHMS}")
    start = time.time()
    print(describe(cfg) + "\n")

    x_data, y_data = data if data is not None else load_dataset(os.path.join(dataset_dir, cfg.dataset))
    needed = cfg.T * cfg.batch_size
    if x_data.shape[1] < needed:
        raise ValueError(f"{cfg.dataset} has {x_data.shape[1]} samples, but T * batch_size = {needed}")
    problem = OnlineProblem(x_data, y_data, cfg.batch_size, cfg.classes)
    rng = np.random.RandomState(cfg.seed)

    print("Computing offline optimal solution...")
    comparator = frank_wolfe(problem, cfg.T - 1, cfg)

    P = None
    if algo == "rwmfw":
        P = metropolis_transition_matrix(build_graph(cfg.graph_type, cfg.graph_params))

    regrets = []
    for trial in range(cfg.num_trials):
        print(f"Running trial {trial + 1}/{cfg.num_trials} with {algo.upper()} algorithm...")
        if algo == "rwmfw":
            outputs = random_walk_meta_frank_wolfe(problem, P, cfg, rng)
        else:
            outputs = meta_frank_wolfe(problem, cfg, rng)
        regrets.append(cumulative_regret(problem, outputs, comparator))
    regrets = np.array(regrets)

    os.makedirs(results_dir, exist_ok=True)
    trials_path = os.path.join(results_dir, cfg.run_name + ".csv")
    average_stem = os.path.join(results_dir, f"average_{cfg.run_name}_trials{cfg.num_trials}")
    pd.DataFrame(regrets).to_csv(trials_path, index=False, header=False)
    average = regrets.mean(axis=0)
    pd.DataFrame(average).T.to_csv(average_stem + ".csv", index=False, header=False)
    plot_regret(average, average_stem + ".png",
                title=f"{algo.upper()} on {cfg.graph_name}, {cfg.dataname} (mean of {cfg.num_trials})")

    print(f"\nPer-trial regrets: {trials_path}")
    print(f"Average regret:    {average_stem}.csv / .png")
    print(f"Total time taken: {time.time() - start:.1f}s")
    return regrets


def main():
    run(load_settings())
