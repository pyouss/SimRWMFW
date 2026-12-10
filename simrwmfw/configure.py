"""Edit config/param.conf and config/graph.conf from the command line.

Usage (through ./modify_config.py):
    mnist | cifar10                 load the dataset's preset parameters
    algo mfw | rwmfw                switch algorithm (mfw: centralized, 1 node, 1 trial;
                                    rwmfw: 50 trials on the configured graph)
    g <type> <size> [params...]     graph: complete|line|cycle <n>, or grid <n> <rows> <cols>
    t | l | trials | seed <int>     rounds, Frank-Wolfe levels, trials, random seed
    bs | sbs <int>                  batch size, sub batch size (MFW stochastic gradients)
    vr on | off                     variance reduction in RWMFW
"""

import sys
from configparser import ConfigParser

from .config import GRAPH_PATH, PARAM_PATH
from .graphs import GRAPHS

PRESETS = {
    "mnist": {
        "DATAINFO": {"dataset": "sorted_mnist.csv", "f": 784, "c": 10},
        "ALGOCONFIG": {"r": 8, "batch_size": 600, "sub_batch_size": 600, "l": 10, "t": 100,
                       "eta": 1, "eta_exp": 1, "rho": 4, "rho_exp": 0.5, "reg": 20},
        "FWCONFIG": {"eta": 1.5, "eta_exp": 1.5, "l": 50},
    },
    "cifar10": {
        "DATAINFO": {"dataset": "sorted_cifar10.csv", "f": 3072, "c": 10},
        "ALGOCONFIG": {"r": 32, "batch_size": 500, "sub_batch_size": 4, "l": 50, "t": 100,
                       "eta": 0.1, "eta_exp": 1, "rho": 1, "rho_exp": 0.5, "reg": 100},
        "FWCONFIG": {"eta": 0.25, "eta_exp": 1, "l": 50},
    },
}

# command -> (section, key) for plain integer settings
INT_SETTINGS = {
    "t": ("ALGOCONFIG", "t"),
    "l": ("ALGOCONFIG", "l"),
    "bs": ("ALGOCONFIG", "batch_size"),
    "batch_size": ("ALGOCONFIG", "batch_size"),
    "sbs": ("ALGOCONFIG", "sub_batch_size"),
    "sub_batch_size": ("ALGOCONFIG", "sub_batch_size"),
    "trials": ("EXPERIMENTCONFIG", "num_trials"),
    "seed": ("EXPERIMENTCONFIG", "seed"),
}


class ConfigError(ValueError):
    pass


def as_int(value, what):
    try:
        return int(value)
    except ValueError:
        raise ConfigError(f"{what} should be an integer, got {value!r}") from None


def set_values(param, section, values):
    for key, value in values.items():
        param.set(section, key, str(value))


def set_graph(param, graph, kind, size, params):
    kind = kind.lower()
    if kind not in GRAPHS:
        raise ConfigError(f"unknown graph type {kind!r}; expected one of {sorted(GRAPHS)}")
    size = as_int(size, "graph size")
    params = sorted(as_int(p, "graph parameter") for p in params) or [size]
    num_params = GRAPHS[kind][1]
    if len(params) != num_params:
        raise ConfigError(f"a {kind} graph takes {num_params} parameter(s), got {params}")
    nodes = params[0] * params[1] if kind == "grid" else params[0]
    if nodes != size:
        raise ConfigError(f"size {size} does not match the parameters {params}")
    graph.set("GRAPHTYPE", "type", kind.upper())
    section = kind.upper() + "PARAM"
    if not graph.has_section(section):
        graph.add_section(section)
        graph.set(section, "name", kind)
    for i, p in enumerate(params):
        graph.set(section, f"n{i}", str(p))
    param.set("ALGOCONFIG", "num_nodes", str(size))


def apply(args, param, graph):
    """Apply one command (a list of CLI words) to the two config objects; return a message."""
    if not args:
        raise ConfigError("not enough arguments (see `./modify_config.py --help`)")
    cmd, rest = args[0].lower(), args[1:]

    if cmd in PRESETS and not rest:
        for section, values in PRESETS[cmd].items():
            set_values(param, section, values)
        return f"Loaded the {cmd} preset into {PARAM_PATH}."

    if cmd == "algo" and len(rest) == 1:
        algo = rest[0].lower()
        if algo == "mfw":
            param.set("ALGOCONFIG", "algo", "mfw")
            set_graph(param, graph, "complete", 1, [1])
            param.set("EXPERIMENTCONFIG", "num_trials", "1")
        elif algo == "rwmfw":
            param.set("ALGOCONFIG", "algo", "rwmfw")
            param.set("EXPERIMENTCONFIG", "num_trials", "50")
        else:
            raise ConfigError(f"unknown algorithm {rest[0]!r}; expected mfw or rwmfw")
        return f"Algorithm set to {algo}."

    if cmd == "g" and len(rest) >= 2:
        set_graph(param, graph, rest[0], rest[1], rest[2:])
        return f"Graph set to {rest[0].lower()} with {rest[1]} nodes."

    if cmd == "vr" and len(rest) == 1 and rest[0].lower() in ("on", "off"):
        param.set("ALGOCONFIG", "variance_reduction", "true" if rest[0].lower() == "on" else "false")
        return f"Variance reduction in RWMFW turned {rest[0].lower()}."

    if cmd in INT_SETTINGS and len(rest) == 1:
        section, key = INT_SETTINGS[cmd]
        param.set(section, key, str(as_int(rest[0], key)))
        return f"{key} set to {rest[0]}."

    raise ConfigError(f"incorrect arguments: {' '.join(args)}")


def main(argv=None, param_path=PARAM_PATH, graph_path=GRAPH_PATH):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("-h", "--help"):
        print(__doc__)
        return
    param, graph = ConfigParser(), ConfigParser()
    param.read(param_path)
    graph.read(graph_path)
    try:
        message = apply(argv, param, graph)
    except ConfigError as err:
        sys.exit(f"Error: {err}")
    with open(param_path, "w") as fh:
        param.write(fh)
    with open(graph_path, "w") as fh:
        graph.write(fh)
    print(message)
