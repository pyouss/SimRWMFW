Algorithms
==========

Notation: rounds :math:`t = 1, \dots, T`; Frank-Wolfe steps (or *levels*)
:math:`k = 1, \dots, K`. The code counts levels from 0, so its parameter ``L`` is
:math:`K - 1` and its loop index ``l`` is :math:`k - 1`.

The step size is :math:`\eta_k = \min(\texttt{eta} / k^{\texttt{eta\_exp}}, 1)`. The analysis
uses the default ``eta = eta_exp = 1``, i.e. :math:`\eta_k = 1/k`. With this choice
:math:`x_{k+1} = \frac{k-1}{k} x_k + \frac1k v_k`, so the played point
:math:`x_{K+1} = \frac1K \sum_{k=1}^K v_k` is the plain average of the oracle outputs.

Meta Frank-Wolfe (centralized)
------------------------------

MFW [CHHK18]_ keeps one online linear oracle :math:`O_k` per level. Within a round it runs
:math:`K` Frank-Wolfe steps, where step :math:`k` moves towards the output of :math:`O_k`.
Once the round's loss is revealed, :math:`O_k` receives the linear loss
:math:`\ip{\nabla F^t(x_k^t)}{\cdot}`.

.. code-block:: text

   for t = 1..T:
       x_1 = 0
       for k = 1..K:
           v_k = output of O_k
           x_{k+1} = x_k + eta_k (v_k - x_k)
       play x^t = x_{K+1};  observe F^t
       for k = 1..K: feed <grad F^t(x_k), .> to O_k

The code (:func:`simrwmfw.algorithms.meta_frank_wolfe`) can also replace
:math:`\nabla F^t(x_k)` by a mini-batch gradient averaged across levels with weights
:math:`\rho_k`, the variance reduction of [CHHK18]_.

Random Walk Meta Frank-Wolfe (decentralized)
--------------------------------------------

RWMFW has the same structure, but the gradient at level :math:`k` is computed by **one**
node: the node :math:`i_k^t` that a random walk on :math:`\mathcal{G}` visits at step
:math:`k`. That node uses only its local loss :math:`f_{i_k^t}^t`, then sends the iterate
(and the oracle states) to the next node of the walk.

.. code-block:: text

   for t = 1..T:
       x_1 = 0;  i_1 ~ uniform on V
       for k = 1..K:
           v_k = output of O_k
           g_k = grad f_{i_k}^t (x_k)            # computed at node i_k, on its own data
           x_{k+1} = x_k + eta_k (v_k - x_k)
           i_{k+1} ~ P[i_k, :]                     # hand the token to a neighbour
       play x^t = x_{K+1}
       for k = 1..K: feed <g_k, .> to O_k

This is :func:`simrwmfw.algorithms.random_walk_meta_frank_wolfe` with
``variance_reduction = false``, the setting covered by the analysis.

The walk uses the **Metropolis-Hastings** transition matrix [Has70]_
(:func:`simrwmfw.graphs.metropolis_transition_matrix`):

.. math::
   :label: metropolis

   P_{ij} =
   \begin{cases}
     \dfrac{1}{1 + \max(d_i, d_j)} & \text{if } (i, j) \in \mathcal{E}, \\[2mm]
     1 - \sum_{l \in \mathcal{N}(i)} P_{il} & \text{if } i = j, \\[1mm]
     0 & \text{otherwise.}
   \end{cases}

:math:`P` is symmetric and doubly stochastic, so the uniform distribution is stationary:
in the long run every node is visited equally often, and the local gradients average out
to :math:`\nabla F^t`. How fast this happens is governed by

.. math::

   \lambda_*(P) = \max\bigl(|\lambda_2(P)|, |\lambda_n(P)|\bigr) < 1,

where :math:`1 = \lambda_1 > \lambda_2 \ge \dots \ge \lambda_n > -1` are the eigenvalues of
:math:`P`. The **spectral gap** :math:`1 - \lambda_*` is large for well-connected graphs.

.. list-table:: Spectral gap of the Metropolis-Hastings walk on the graphs in ``config/graph.conf``
   :header-rows: 1

   * - Graph
     - :math:`n`
     - :math:`\lambda_*`
     - :math:`1 - \lambda_*`
   * - complete
     - 10
     - 0
     - 1
   * - cycle
     - 10
     - 0.873
     - 0.127
   * - grid :math:`5 \times 10`
     - 50
     - 0.979
     - 0.021
   * - line
     - 40
     - 0.998
     - 0.002

On the complete graph :math:`P` is exactly the uniform matrix :math:`\frac1n \mathbf{1}\mathbf{1}^\top`,
so the walk samples nodes i.i.d. uniformly.

Shared oracles
--------------

All nodes need access to the same oracles, so the oracle states travel with the token (or
live in shared memory). The walk is restarted at a uniform node in every round; Remark 2 on
:doc:`theory` covers a walk that continues from one round to the next.
