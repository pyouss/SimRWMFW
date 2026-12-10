Regret guarantee
================

This page states the results; :doc:`proofs` proves them. Throughout, the assumptions
(A1)–(A4) of :ref:`assumptions` hold, RWMFW runs as in :doc:`algorithms` with
:math:`\eta_k = 1/k`, and

.. math::

   \delta(\tau) = \max_{i \in \mathcal{V}} \sum_{j=1}^n \Bigl| (P^\tau)_{ij} - \frac1n \Bigr|

is the largest :math:`\ell_1` distance after :math:`\tau` steps between the walk and the uniform
distribution. Let :math:`H_K = \sum_{k=1}^K 1/k \le 1 + \ln K`.

Lemmas
------

.. admonition:: Lemma 1 (Metropolis-Hastings walk)

   Under (A3), the matrix :math:`P` of :eq:`metropolis` is symmetric, doubly stochastic and
   has a positive diagonal. Its eigenvalue 1 is simple and every other eigenvalue lies in
   :math:`(-1, 1)`; in particular :math:`\lambda_* < 1`.

.. admonition:: Lemma 2 (Mixing)

   For every :math:`\tau \ge 0`, :math:`\;\delta(\tau) \le \sqrt{n - 1}\; \lambda_*^\tau`.

.. admonition:: Lemma 3 (One round, deterministic)

   Fix a round, drop the index :math:`t`, and let :math:`F` be convex and :math:`\beta`-smooth
   on :math:`\cK`. Let :math:`v_1, \dots, v_K \in \cK`, :math:`x_1 \in \cK`,
   :math:`x_{k+1} = x_k + \frac1k (v_k - x_k)`, and let :math:`g_1, \dots, g_K` be arbitrary
   vectors. Then for every :math:`u \in \cK`,

   .. math::
      :label: one-round

      F(x_{K+1}) - F(u) \le \frac1K \sum_{k=1}^K \ip{g_k}{v_k - u}
      + \frac1K \sum_{k=1}^K \ip{\nabla F(x_k) - g_k}{v_k - u}
      + \frac{\beta D^2 H_K}{2K}.

Lemma 3 is the whole Frank-Wolfe part of the argument. The first sum is what the oracles
control; the second is the error from using one node's gradient instead of
:math:`\nabla F`, which Lemma 4 controls with the mixing of the walk.

.. admonition:: Lemma 4 (Gradient error of the walk)

   For one round of RWMFW, with :math:`g_k = \nabla f_{i_k}(x_k)`, any :math:`u \in \cK`
   and any integer :math:`\tau \ge 1`,

   .. math::
      :label: walk-error

      \sum_{k=1}^K \E\,\ip{\nabla F(x_k) - g_k}{v_k - u}
      \le 2GD(\tau - 1) + 2\beta D^2 (\tau - 1) H_K + K\, G D\, \delta(\tau).

Main result
-----------

.. admonition:: Theorem 1 (Regret of RWMFW)

   For every integer :math:`\tau \ge 1`,

   .. math::
      :label: main

      \mathrm{Regret}_T \le \mathcal{R}_T
      + \frac{T}{K} \Bigl[ \frac{\beta D^2}{2} H_K \bigl(1 + 4(\tau - 1)\bigr) + 2 G D (\tau - 1) \Bigr]
      + T\, G D\, \delta(\tau).

The three terms are the oracles' regret, the Frank-Wolfe error made with :math:`K` steps per
round, and the bias of a walk that has not fully mixed after :math:`\tau` steps. Choosing
:math:`\tau` balances the last two.

.. admonition:: Corollary 1 (Explicit dependence on the graph)

   * If :math:`\lambda_* = 0` (complete graph, i.i.d. uniform sampling), take
     :math:`\tau = 1`:

     .. math::

        \mathrm{Regret}_T \le \mathcal{R}_T + \frac{\beta D^2\, T\, (1 + \ln K)}{2K}.

   * Otherwise take :math:`\tau = 1 + \lceil \ln(\sqrt{n-1}\,K) / \ln(1/\lambda_*) \rceil`. Then
     :math:`T G D \delta(\tau) \le T G D / K`, and since :math:`\ln(1/\lambda_*) \ge 1 - \lambda_*`,

     .. math::

        \mathrm{Regret}_T = O\!\left( \mathcal{R}_T
        + \frac{(\beta D^2 + G D)\, T \,(1 + \ln K)\, \ln(nK)}{(1 - \lambda_*)\, K} \right).

.. admonition:: Corollary 2 (Sublinear regret)

   With an oracle such that :math:`\mathcal{R}_T = O(\sqrt{T})` (follow-the-perturbed-leader)
   and :math:`K = \lceil \sqrt{T}\, \rceil` steps per round,

   .. math::

      \mathrm{Regret}_T = O\!\left( \frac{\sqrt{T}\, \ln T\, \ln(nT)}{1 - \lambda_*} \right).

.. admonition:: Corollary 3 (Centralized MFW)

   MFW is the case :math:`g_k = \nabla F(x_k)`, where the second sum of :eq:`one-round`
   vanishes:

   .. math::

      \mathrm{Regret}_T \le \mathcal{R}_T + \frac{\beta D^2\, T\,(1 + \ln K)}{2K}.

   Up to the :math:`\ln K` factor, which comes from the step size :math:`1/k`, this is the
   :math:`O(\mathcal{R}_T + \beta D^2 T / K)` behaviour of Meta Frank-Wolfe with exact
   gradients [CHHK18]_.

Remarks
-------

**1. Price of decentralization.** Compared with MFW, RWMFW pays a factor of order
:math:`\ln(nK) / (1 - \lambda_*)` on the Frank-Wolfe term: roughly the number of steps the
walk needs to forget where it started. With the same :math:`K`, a well-connected graph
(complete, expander) behaves like i.i.d. sampling, while on a cycle or a line of :math:`n`
nodes :math:`1 - \lambda_* = \Theta(1/n^2)` and :math:`K` must grow accordingly. This matches
the experiments of [You23]_, Chapter 4, where the regret degrades with the diameter of the
graph.

**2. Walk continued across rounds.** If the walk is not restarted at a uniform node in each
round (Algorithm 5 of [You23]_), Theorem 1 holds with :math:`2GD(\tau - 1)` replaced by
:math:`2GD\tau`: the first step of each round no longer starts from the uniform distribution,
so one more step is bounded crudely (see the proof of Lemma 4).

**3. What the analysis does not cover.** The ``variance_reduction`` option (gradients
averaged across levels) and step sizes other than :math:`1/k`. Other schedules can be
analysed the same way: unrolling the recursion of Lemma 3 gives level weights that do not
depend on :math:`t`, so the oracle term is still at most :math:`\mathcal{R}_T` times the sum
of the weights.

**4. Checked numerically.** ``tests/test_theory.py`` checks Lemma 1 and Lemma 2 on the
repository's graphs, and Lemma 3 on random convex quadratics over the :math:`\ell_1`-ball
decision set used in the experiments.
