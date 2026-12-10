# RWMFW: decentralized online multiclass logistic regression

[![tests](https://github.com/pyouss/SimRWMFW/actions/workflows/tests.yml/badge.svg)](https://github.com/pyouss/SimRWMFW/actions/workflows/tests.yml)

This project simulates **Random Walk Meta Frank-Wolfe (RWMFW)**, a decentralized online
optimization algorithm, on multiclass logistic regression over MNIST and CIFAR-10. It
compares RWMFW with its centralized counterpart, **Meta Frank-Wolfe (MFW)**, by measuring
the regret against the best fixed model in hindsight.

## How it works

The data arrives online: round *t* reveals one batch of `batch_size` samples. The model is
a weight matrix *x* (features × classes) constrained to a per-class L1 ball of radius *r*.
Projection-free Frank-Wolfe steps keep it inside the ball.

- **MFW (centralized):** each round runs *L* + 1 Frank-Wolfe levels. Each level keeps an
  online linear oracle (follow-the-perturbed-leader on its accumulated gradients) and uses
  the gradient on the full round batch.
- **RWMFW (decentralized):** the round batch is split evenly across the nodes of a
  communication graph. A single token walks the graph: at each level the visited node
  computes the gradient on its own share of the data only, then passes the state to a
  neighbour drawn from a Metropolis-Hastings transition matrix. Only one node is active
  at a time, so each step costs one message.
- **Regret:** cumulative online loss minus the loss of an offline Frank-Wolfe solution
  computed on all T batches.

The datasets are **sorted by label**, so the stream is non-i.i.d.: the class changes about
every 10 rounds, which shows up as jumps in the regret curves.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
./init.py                       # creates dataset/ and regrets/
./download_dataset.py mnist     # builds dataset/sorted_mnist.csv (~150 MB)
./launch_experiment.py          # runs the experiment in config/
```

On Windows, run the scripts with `python <script>.py ...`.

Results go to `regrets/`:

| File | Content |
|---|---|
| `<run>.csv` | one row per trial, the cumulative regret after each round |
| `average_<run>_trials<n>.csv` / `.png` | the mean over trials, and its plot |

where `<run>` is `<algo>-<graph>-<dataset>-batch_size<b>-N<nodes>-T<T>-L<L>`. To overlay
several runs in one figure:

```bash
./compare_regrets.py -o regrets/comparison.png regrets/average_*.csv
```

## Configuration

`config/param.conf` holds the dataset and algorithm parameters, and `config/graph.conf`
the communication graph. Edit them by hand or with `./modify_config.py`:

| Command | Effect |
|---|---|
| `mnist`, `cifar10` | load the dataset's preset parameters (below) |
| `algo mfw` | centralized MFW: 1 node, 1 trial |
| `algo rwmfw` | decentralized RWMFW on the configured graph, 50 trials |
| `g complete\|line\|cycle <n>` | graph with *n* nodes |
| `g grid <n> <rows> <cols>` | *rows* × *cols* grid (*n* = *rows* · *cols*) |
| `t <int>` / `l <int>` | number of rounds T / Frank-Wolfe levels L |
| `bs <int>` / `sbs <int>` | batch size / sub batch size (MFW uses stochastic gradients when it is smaller than the batch) |
| `trials <int>` | number of independent trials |
| `seed <int>` | random seed (leave `seed =` empty in `param.conf` for a random one) |
| `vr on\|off` | variance reduction (gradient averaging across levels) in RWMFW, off by default |

For example, RWMFW on a 5 × 10 grid:

```bash
./modify_config.py algo rwmfw
./modify_config.py g grid 50 5 10
./launch_experiment.py
```

Presets:

| | MNIST | CIFAR-10 |
|---|---|---|
| features *f* / classes *c* | 784 / 10 | 3072 / 10 |
| radius *r* | 8 | 32 |
| batch size / sub batch size | 600 / 600 | 500 / 4 |
| T / L | 100 / 10 | 100 / 50 |
| eta, eta_exp | 1, 1 | 0.1, 1 |
| rho, rho_exp | 4, 0.5 | 1, 0.5 |
| reg (stored ×10) | 20 | 100 |
| offline FW: eta, eta_exp, iterations | 1.5, 1.5, 50 | 0.25, 1, 50 |

## Datasets

The original preprocessed files are no longer hosted, so `download_dataset.py` rebuilds
them from the raw training sets: MNIST from Google's mirror of the original files, CIFAR-10
(binary version) from the University of Toronto. Each row of `dataset/sorted_<name>.csv` is
`label, pixel_1, …, pixel_f` with pixels scaled to [0, 1], and the rows are sorted by
label.

## Results

MNIST, T = 100, L = 10, seed 0, RWMFW averaged over 50 trials:

![Regret of MFW and RWMFW on MNIST](docs/regret_mnist.png)

| Algorithm | Graph | Regret at T = 25 / 50 / 100 |
|---|---|---|
| MFW | centralized | −4.3 / −15.8 / −22.3 |
| RWMFW | complete, 10 nodes | −3.2 / −13.5 / −12.8 |
| RWMFW | grid 5 × 10 | −1.8 / −11.1 / −9.1 |

The centralized MFW has the lowest regret. RWMFW follows the same pattern but loses ground
as the graph gets larger and sparser: on the 50-node grid each node holds 12 samples per
round and the walk mixes more slowly. Regret is negative because the online learner adapts
to the current class, while the fixed comparator has to fit all ten; each jump marks a new
class arriving.

On a busy machine, multithreaded BLAS can make runs several times slower; setting
`OPENBLAS_NUM_THREADS=1` (or `OMP_NUM_THREADS=1`) before launching usually helps.

## Project structure

```
├── config/
│   ├── param.conf            dataset, algorithm and experiment parameters
│   └── graph.conf            communication graph
├── simrwmfw/                 the library
│   ├── algorithms.py         Frank-Wolfe, MFW, RWMFW, random-walk sampling, regret
│   ├── logistic_regression.py  loss, gradient, linear minimization oracle
│   ├── graphs.py             complete/line/cycle/grid graphs, Metropolis-Hastings matrix
│   ├── problem.py            dataset loading and the per-round online problem
│   ├── config.py             typed settings read from config/
│   ├── configure.py          the modify_config commands
│   ├── datasets.py           dataset download and preprocessing
│   ├── experiment.py         runs trials and writes results
│   └── plotting.py           regret plots
├── tests/                    pytest suite on small synthetic problems
├── launch_experiment.py      run the configured experiment
├── modify_config.py          edit the configuration
├── download_dataset.py       build a dataset
├── compare_regrets.py        overlay regret curves
└── init.py                   check dependencies, create folders
```

## Development

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

The tests check the gradient against finite differences, the LMO's optimality, the graphs
and transition matrices, the random-walk sampling, feasibility and reproducibility of the
algorithms, and the configuration commands. GitHub Actions runs them on every push and
pull request.
