Problem setting
===============

Decentralized online convex optimization
----------------------------------------

A network of :math:`n` nodes is described by a connected undirected graph
:math:`\mathcal{G} = (\mathcal{V}, \mathcal{E})` with :math:`\mathcal{V} = \{1, \dots, n\}`.
Node :math:`i` can only exchange messages with its neighbours
:math:`\mathcal{N}(i) = \{j : (i, j) \in \mathcal{E}\}`, and :math:`d_i = |\mathcal{N}(i)|`
is its degree.

The game lasts :math:`T` rounds. In every round :math:`t`:

1. the network commits to a decision :math:`x^t` in a convex compact set :math:`\cK \subset \R^d`;
2. every node :math:`i` then observes a local convex loss :math:`f_i^t : \cK \to \R`;
3. the network suffers the global loss

   .. math::

      F^t(x) = \frac{1}{n} \sum_{i=1}^n f_i^t(x).

The losses are chosen in advance by an oblivious adversary (in the experiments: a fixed,
non-i.i.d. data stream). Performance is measured by the **regret** against the best fixed
decision in hindsight:

.. math::
   :label: regret

   \mathrm{Regret}_T = \sum_{t=1}^T \E\bigl[F^t(x^t)\bigr] - \min_{u \in \cK} \sum_{t=1}^T F^t(u),

where the expectation is over the randomness of the algorithm (the random walk and the
oracles). An algorithm is *no-regret* when :math:`\mathrm{Regret}_T = o(T)`.

Projection-free methods
-----------------------

Online gradient descent needs a Euclidean projection onto :math:`\cK` at every step, which is
expensive for many structured sets (trace-norm balls, polytopes, ...). Frank-Wolfe methods
[FW56]_ [Jag13]_ replace the projection by a **linear minimization oracle** (LMO)

.. math::

   \mathrm{LMO}(g) \in \arg\min_{v \in \cK} \ip{g}{v},

which is often much cheaper. Online versions [HK12]_ [CHHK18]_ combine Frank-Wolfe steps with
*online linear optimization oracles*: no-regret algorithms for linear losses
:math:`v \mapsto \ip{g^t}{v}` that only call the LMO. Follow-the-perturbed-leader
[KV05]_ is such an oracle.

.. _assumptions:

Assumptions
-----------

The analysis in :doc:`theory` uses the Euclidean (Frobenius, for matrices) norm and the
following assumptions, for every round :math:`t` and node :math:`i`.

**(A1)** :math:`\cK` is convex and compact with diameter :math:`D = \max_{x, y \in \cK} \norm{x - y}`.

**(A2)** :math:`f_i^t` is convex and :math:`\beta`-smooth, i.e. :math:`\nabla f_i^t` is
:math:`\beta`-Lipschitz, and :math:`\norm{\nabla f_i^t(x)} \le G` for every :math:`x \in \cK`.
Then :math:`F^t` is convex, :math:`\beta`-smooth and has gradients bounded by :math:`G`.

**(A3)** :math:`\mathcal{G}` is connected.

**(A4)** Each online linear oracle, fed with linear losses :math:`\ip{g^t}{\cdot}` where
:math:`\norm{g^t} \le G`, has expected regret at most :math:`\mathcal{R}_T` against every fixed
:math:`u \in \cK`, even when :math:`g^t` depends on the oracle's outputs before round :math:`t`.
Its randomness is independent of the random walk.

Follow-the-perturbed-leader with fresh perturbations in every round satisfies (A4) with
:math:`\mathcal{R}_T = O(\sqrt{T})`, the constant depending on :math:`D`, :math:`G` and the
dimension [KV05]_. Fresh perturbations are what make the bound hold against losses that
react to past outputs [CBL06]_.

The instance in this repository
-------------------------------

The experiments learn a multiclass logistic regression model.

* **Decision set.** :math:`x \in \R^{f \times c}` (features :math:`\times` classes), with every
  column in an :math:`\ell_1` ball:
  :math:`\cK = \{x : \norm{x_{:,j}}_1 \le r \text{ for } j = 1, \dots, c\}`.
  The LMO returns, for each column, :math:`-r\,\mathrm{sign}(g_{pj})\, e_p` at the entry
  :math:`p` where :math:`|g_{pj}|` is largest (:func:`simrwmfw.logistic_regression.lmo`).
  Each column has Euclidean diameter at most :math:`2r`, so :math:`D \le 2r\sqrt{c}`.

* **Losses.** Round :math:`t` reveals a batch of labelled samples :math:`(a_s, y_s)`, split
  evenly across the nodes. Node :math:`i` holds the samples :math:`S_i^t` and its loss is the
  mean cross-entropy

  .. math::

     f_i^t(x) = \frac{1}{|S_i^t|} \sum_{s \in S_i^t}
     \Bigl( \log \sum_{j=1}^c e^{\ip{x_{:,j}}{a_s}} - \ip{x_{:,y_s}}{a_s} \Bigr).

  Each term is convex. Its gradient is :math:`a_s (p_s - e_{y_s})^\top` with
  :math:`p_s` the softmax probabilities, so :math:`\norm{\nabla f_i^t} \le \sqrt{2}\, \max_s \norm{a_s}`.
  Its Hessian is :math:`(\mathrm{diag}(p_s) - p_s p_s^\top) \otimes a_s a_s^\top`, whose
  spectral norm is at most :math:`\tfrac12 \norm{a_s}^2`, so :math:`\beta \le \tfrac12 \max_s \norm{a_s}^2`.
  (For a unit vector :math:`z`, :math:`z^\top(\mathrm{diag}(p) - pp^\top) z` is the variance of
  :math:`z` under :math:`p`, at most :math:`(z_{\max} - z_{\min})^2 / 4 \le 1/2`.)

* **Comparator.** The minimum in :eq:`regret` is approximated by offline Frank-Wolfe on all
  :math:`T` batches (:func:`simrwmfw.algorithms.frank_wolfe`), so the reported curves
  slightly under-estimate the regret when that solution is not exactly optimal.
