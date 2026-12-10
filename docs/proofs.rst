Proofs
======

The statements are on :doc:`theory`. Norms are Euclidean (Frobenius for matrices), and
:math:`u \in \cK` is an arbitrary fixed comparator. Each line of a derivation gives, on the
right, the reason it holds.

Proof of Lemma 1
----------------

**Step 1 (symmetry).** For :math:`(i, j) \in \mathcal{E}`, the entry
:math:`P_{ij} = 1/(1 + \max(d_i, d_j))` does not change when :math:`i` and :math:`j` are swapped,
and :math:`P_{ij} = P_{ji} = 0` for non-adjacent :math:`i \ne j`. Hence :math:`P = P^\top`.

**Step 2 (doubly stochastic).** By the definition of the diagonal,

.. math::
   :nowrap:

   \begin{align*}
   \sum_{j=1}^n P_{ij}
     &= P_{ii} + \sum_{l \in \mathcal{N}(i)} P_{il}
     && \text{($P_{ij} = 0$ for non-neighbours)} \\
     &= 1 - \sum_{l \in \mathcal{N}(i)} P_{il} + \sum_{l \in \mathcal{N}(i)} P_{il}
     && \text{(definition of $P_{ii}$)} \\
     &= 1 .
   \end{align*}

Rows sum to 1, and by Step 1 so do columns.

**Step 3 (positive diagonal).**

.. math::
   :nowrap:

   \begin{align*}
   P_{ii}
     &= 1 - \sum_{l \in \mathcal{N}(i)} \frac{1}{1 + \max(d_i, d_l)}
     && \text{(definition of $P_{ii}$)} \\
     &\ge 1 - \sum_{l \in \mathcal{N}(i)} \frac{1}{1 + d_i}
     && \text{($\max(d_i, d_l) \ge d_i$)} \\
     &= 1 - \frac{d_i}{1 + d_i}
     && \text{($|\mathcal{N}(i)| = d_i$)} \\
     &= \frac{1}{1 + d_i} > 0 .
   \end{align*}

So all entries of :math:`P` are non-negative and it is a stochastic matrix.

**Step 4 (spectrum).** The chain is irreducible because :math:`\mathcal{G}` is connected
(A3), and aperiodic because every state has a self-loop (Step 3). An irreducible aperiodic
stochastic matrix is primitive, so by the Perron-Frobenius theorem the eigenvalue 1 is
simple and every other eigenvalue has modulus strictly less than 1 [LP17]_. By Step 1 the
eigenvalues are real, so they lie in :math:`(-1, 1)` and :math:`\lambda_* < 1`. :math:`\square`

Proof of Lemma 2
----------------

**Step 1 (spectral decomposition).** :math:`P` is symmetric (Lemma 1), so it has an
orthonormal eigenbasis :math:`u_1, \dots, u_n` with :math:`P u_m = \lambda_m u_m`. Since
:math:`P\mathbf{1} = \mathbf{1}` (Lemma 1) and the eigenvalue 1 is simple,
:math:`u_1 = \mathbf{1}/\sqrt n`. Therefore

.. math::
   :nowrap:

   \begin{align*}
   P^\tau
     &= \sum_{m=1}^n \lambda_m^\tau\, u_m u_m^\top
     && \text{(spectral theorem)} \\
     &= \frac1n \mathbf{1}\mathbf{1}^\top + \sum_{m=2}^n \lambda_m^\tau\, u_m u_m^\top
     && \text{($\lambda_1 = 1$, $u_1 = \mathbf{1}/\sqrt n$)} .
   \end{align*}

**Step 2 (one row in** :math:`\ell_2` **).** Fix a node :math:`i` and let
:math:`w = (P^\tau - \frac1n \mathbf{1}\mathbf{1}^\top) e_i`, the :math:`i`-th column, which is
also the :math:`i`-th row by symmetry.

.. math::
   :nowrap:

   \begin{align*}
   \norm{w}_2^2
     &= \Bigl\lVert \sum_{m=2}^n \lambda_m^\tau \ip{u_m}{e_i}\, u_m \Bigr\rVert_2^2
     && \text{(Step 1)} \\
     &= \sum_{m=2}^n \lambda_m^{2\tau} \ip{u_m}{e_i}^2
     && \text{($u_m$ orthonormal)} \\
     &\le \lambda_*^{2\tau} \sum_{m=2}^n \ip{u_m}{e_i}^2
     && \text{($|\lambda_m| \le \lambda_*$ for $m \ge 2$)} \\
     &= \lambda_*^{2\tau} \Bigl( \norm{e_i}_2^2 - \ip{u_1}{e_i}^2 \Bigr)
     && \text{(Parseval)} \\
     &= \lambda_*^{2\tau} \Bigl(1 - \frac1n\Bigr)
     && \text{($\ip{u_1}{e_i} = 1/\sqrt n$)} .
   \end{align*}

**Step 3 (from** :math:`\ell_2` **to** :math:`\ell_1` **).**

.. math::
   :nowrap:

   \begin{align*}
   \sum_{j=1}^n \Bigl| (P^\tau)_{ij} - \frac1n \Bigr|
     &= \norm{w}_1
     && \text{(definition of $w$)} \\
     &\le \sqrt n\, \norm{w}_2
     && \text{(Cauchy-Schwarz)} \\
     &\le \sqrt n \sqrt{1 - \tfrac1n}\; \lambda_*^\tau
     && \text{(Step 2)} \\
     &= \sqrt{n - 1}\; \lambda_*^\tau .
   \end{align*}

Taking the maximum over :math:`i` gives :math:`\delta(\tau) \le \sqrt{n-1}\,\lambda_*^\tau`. :math:`\square`

Proof of Lemma 3
----------------

Write :math:`\eta_k = 1/k`, :math:`h_k = F(x_k) - F(u)`, :math:`a_k = \ip{g_k}{v_k - u}` and
:math:`e_k = \ip{\nabla F(x_k) - g_k}{v_k - u}`.

**Claim A.** :math:`x_k \in \cK` and :math:`\norm{v_k - x_k} \le D` for every :math:`k`.

*Proof.* By induction: :math:`x_1 \in \cK`, and if :math:`x_k \in \cK` then
:math:`x_{k+1} = (1 - \eta_k) x_k + \eta_k v_k` is a convex combination of two points of the
convex set :math:`\cK` (:math:`\eta_k \in (0, 1]`). Both :math:`v_k` and :math:`x_k` lie in
:math:`\cK`, whose diameter is :math:`D`. :math:`\square`

**Step 1 (one Frank-Wolfe step).**

.. math::
   :nowrap:

   \begin{align*}
   h_{k+1}
     &= F\bigl(x_k + \eta_k (v_k - x_k)\bigr) - F(u)
     && \text{(update of $x_{k+1}$)} \\
     &\le F(x_k) - F(u) + \eta_k \ip{\nabla F(x_k)}{v_k - x_k}
        + \frac{\beta}{2} \eta_k^2 \norm{v_k - x_k}^2
     && \text{($\beta$-smoothness)} \\
     &\le h_k + \eta_k \ip{\nabla F(x_k)}{v_k - x_k} + \frac{\beta D^2}{2} \eta_k^2
     && \text{(Claim A)} .
   \end{align*}

**Step 2 (split the linear term).**

.. math::
   :nowrap:

   \begin{align*}
   \ip{\nabla F(x_k)}{v_k - x_k}
     &= \ip{\nabla F(x_k)}{u - x_k} + \ip{\nabla F(x_k)}{v_k - u}
     && \text{(add and subtract $u$)} \\
     &= \ip{\nabla F(x_k)}{u - x_k} + \ip{g_k}{v_k - u} + \ip{\nabla F(x_k) - g_k}{v_k - u}
     && \text{(add and subtract $g_k$)} \\
     &\le F(u) - F(x_k) + a_k + e_k
     && \text{(convexity of $F$)} \\
     &= -h_k + a_k + e_k .
   \end{align*}

**Step 3 (recursion).** Plugging Step 2 into Step 1:

.. math::
   :label: recursion

   h_{k+1} \le (1 - \eta_k)\, h_k + \eta_k (a_k + e_k) + \frac{\beta D^2}{2} \eta_k^2 .

No sign condition on :math:`h_k` is needed.

**Step 4 (unroll with** :math:`\eta_k = 1/k` **).** Multiplying :eq:`recursion` by :math:`k > 0`,

.. math::
   :nowrap:

   \begin{align*}
   k\, h_{k+1}
     &\le k \Bigl(1 - \frac1k\Bigr) h_k + a_k + e_k + \frac{\beta D^2}{2k}
     && \text{($\eta_k = 1/k$)} \\
     &= (k - 1)\, h_k + a_k + e_k + \frac{\beta D^2}{2k} .
   \end{align*}

Summing over :math:`k = 1, \dots, K`,

.. math::
   :nowrap:

   \begin{align*}
   K h_{K+1}
     &= \sum_{k=1}^K \bigl( k\, h_{k+1} - (k-1)\, h_k \bigr)
     && \text{(telescoping; the $k = 1$ term has $(k-1) h_1 = 0$)} \\
     &\le \sum_{k=1}^K (a_k + e_k) + \frac{\beta D^2}{2} \sum_{k=1}^K \frac1k
     && \text{(previous display)} \\
     &= \sum_{k=1}^K (a_k + e_k) + \frac{\beta D^2}{2} H_K
     && \text{(definition of $H_K$)} .
   \end{align*}

Dividing by :math:`K` gives :eq:`one-round`. :math:`\square`

Proof of Lemma 4
----------------

Fix the round and drop :math:`t`. Let :math:`\cF_m` be the information available after
:math:`m` steps of the walk in this round: everything from earlier rounds, all the oracles'
randomness for this round, and :math:`i_1, \dots, i_m`.

**Step 0 (what is known when).**

* (F1) :math:`v_k` and :math:`u` are :math:`\cF_0`-measurable: the oracles' outputs depend on
  past rounds and on their own randomness only.
* (F2) :math:`x_k` is :math:`\cF_{k-1}`-measurable: it depends on :math:`i_1, \dots, i_{k-1}`.
* (F3) Given :math:`\cF_m`, the node :math:`i_{m+s}` has distribution :math:`(P^s)_{i_m, \cdot}`
  (Markov property; the walk is independent of the oracles' randomness).
* (F4) :math:`i_1` is uniform and :math:`\frac1n \mathbf{1}^\top P = \frac1n \mathbf{1}^\top`
  (Lemma 1), so given :math:`\cF_0` every :math:`i_k` is uniform.

Write :math:`e_k = \ip{\nabla F(x_k) - \nabla f_{i_k}(x_k)}{v_k - u}` and split
:math:`\sum_{k=1}^K e_k = \sum_{k < \tau} e_k + \sum_{k \ge \tau} e_k`.

**Step 1 (first steps,** :math:`k < \tau` **).**

.. math::
   :nowrap:

   \begin{align*}
   e_k
     &\le \norm{\nabla F(x_k) - \nabla f_{i_k}(x_k)}\, \norm{v_k - u}
     && \text{(Cauchy-Schwarz)} \\
     &\le \bigl( \norm{\nabla F(x_k)} + \norm{\nabla f_{i_k}(x_k)} \bigr)\, D
     && \text{(triangle inequality, diameter)} \\
     &\le 2GD
     && \text{(A2)} .
   \end{align*}

There are :math:`\tau - 1` such steps, so :math:`\sum_{k < \tau} e_k \le 2GD(\tau - 1)`.

**Step 2 (decomposition,** :math:`k \ge \tau` **).** Let :math:`y = x_{k-\tau+1}`, which is
:math:`\cF_{k-\tau}`-measurable by (F2). Adding and subtracting :math:`\nabla F(y)` and
:math:`\nabla f_{i_k}(y)`,

.. math::

   e_k = \underbrace{\ip{\nabla F(x_k) - \nabla F(y)}{v_k - u}
         + \ip{\nabla f_{i_k}(y) - \nabla f_{i_k}(x_k)}{v_k - u}}_{\text{drift}_k}
       + \underbrace{\ip{\nabla F(y) - \nabla f_{i_k}(y)}{v_k - u}}_{\text{bias}_k} .

**Step 3 (drift).**

.. math::
   :nowrap:

   \begin{align*}
   \text{drift}_k
     &\le \bigl( \norm{\nabla F(x_k) - \nabla F(y)} + \norm{\nabla f_{i_k}(y) - \nabla f_{i_k}(x_k)} \bigr) \norm{v_k - u}
     && \text{(Cauchy-Schwarz)} \\
     &\le 2 \beta D\, \norm{x_k - y}
     && \text{($\beta$-smoothness, diameter)} ,
   \end{align*}

and

.. math::
   :nowrap:

   \begin{align*}
   \norm{x_k - y}
     &= \Bigl\lVert \sum_{l = k-\tau+1}^{k-1} (x_{l+1} - x_l) \Bigr\rVert
     && \text{(telescoping, $y = x_{k-\tau+1}$)} \\
     &\le \sum_{l = k-\tau+1}^{k-1} \norm{x_{l+1} - x_l}
     && \text{(triangle inequality)} \\
     &= \sum_{l = k-\tau+1}^{k-1} \eta_l \norm{v_l - x_l}
     && \text{(update of $x_{l+1}$)} \\
     &\le D \sum_{l = k-\tau+1}^{k-1} \frac1l
     && \text{(Claim A, $\eta_l = 1/l$)} .
   \end{align*}

Summing over :math:`k`, each :math:`l \in \{1, \dots, K-1\}` appears for at most
:math:`\tau - 1` values of :math:`k` (those with :math:`l + 1 \le k \le l + \tau - 1`), so

.. math::
   :nowrap:

   \begin{align*}
   \sum_{k \ge \tau} \text{drift}_k
     &\le 2 \beta D^2 \sum_{k=\tau}^K \sum_{l = k-\tau+1}^{k-1} \frac1l
     && \text{(previous two displays)} \\
     &\le 2 \beta D^2 (\tau - 1) \sum_{l=1}^{K-1} \frac1l
     && \text{(each $l$ counted at most $\tau - 1$ times)} \\
     &\le 2 \beta D^2 (\tau - 1) H_K .
   \end{align*}

**Step 4 (bias).** Condition on :math:`\cF_{k-\tau}`. For :math:`k > \tau`, write
:math:`p_j = (P^\tau)_{i_{k-\tau}, j}`:

.. math::
   :nowrap:

   \begin{align*}
   \E\bigl[\text{bias}_k \mid \cF_{k-\tau}\bigr]
     &= \Bigl\langle \nabla F(y) - \E\bigl[\nabla f_{i_k}(y) \mid \cF_{k-\tau}\bigr],\; v_k - u \Bigr\rangle
     && \text{($y$, $v_k$, $u$ are $\cF_{k-\tau}$-measurable: F1, F2)} \\
     &= \Bigl\langle \sum_{j=1}^n \frac1n \nabla f_j(y) - \sum_{j=1}^n p_j \nabla f_j(y),\; v_k - u \Bigr\rangle
     && \text{(definition of $F$, and F3 with $s = \tau$)} \\
     &= \sum_{j=1}^n \Bigl( \frac1n - p_j \Bigr) \ip{\nabla f_j(y)}{v_k - u}
     && \text{(linearity)} \\
     &\le \sum_{j=1}^n \Bigl| p_j - \frac1n \Bigr|\, \norm{\nabla f_j(y)}\, \norm{v_k - u}
     && \text{(Cauchy-Schwarz)} \\
     &\le G D \sum_{j=1}^n \Bigl| (P^\tau)_{i_{k-\tau}, j} - \frac1n \Bigr|
     && \text{(A2, diameter)} \\
     &\le G D\, \delta(\tau)
     && \text{(definition of $\delta$)} .
   \end{align*}

For :math:`k = \tau`, the same computation with :math:`p_j = 1/n` (F4) gives 0. Taking
expectations, :math:`\sum_{k \ge \tau} \E\,\text{bias}_k \le K G D\, \delta(\tau)`.

**Step 5 (sum).** Adding Steps 1, 3 and 4 and taking expectations,

.. math::

   \sum_{k=1}^K \E\, e_k \le 2GD(\tau - 1) + 2\beta D^2 (\tau - 1) H_K + K G D\, \delta(\tau),

which is :eq:`walk-error`.

*Walk continued across rounds (Remark 2).* Then (F4) fails: :math:`i_1` is not uniform given
:math:`\cF_0`. Bounding the step :math:`k = \tau` as in Step 1 instead of Step 4 replaces
:math:`2GD(\tau-1)` by :math:`2GD\tau`. :math:`\square`

Proof of Theorem 1
------------------

Let :math:`u \in \arg\min_{u \in \cK} \sum_t F^t(u)`. It exists because :math:`\cK` is compact
and the losses are continuous, and it is fixed because the losses are chosen in advance.
Write :math:`g_k^t = \nabla f^t_{i_k^t}(x_k^t)`, :math:`a_k^t = \ip{g_k^t}{v_k^t - u}` and
:math:`e_k^t = \ip{\nabla F^t(x_k^t) - g_k^t}{v_k^t - u}`.

**Step 1 (apply Lemma 3 in every round).**

.. math::
   :nowrap:

   \begin{align*}
   \mathrm{Regret}_T
     &= \sum_{t=1}^T \E\bigl[ F^t(x^t_{K+1}) - F^t(u) \bigr]
     && \text{(definition, $x^t = x^t_{K+1}$)} \\
     &\le \sum_{t=1}^T \E\Bigl[ \frac1K \sum_{k=1}^K a_k^t + \frac1K \sum_{k=1}^K e_k^t
        + \frac{\beta D^2 H_K}{2K} \Bigr]
     && \text{(Lemma 3 with $F = F^t$, $g_k = g_k^t$)} \\
     &= \frac1K \sum_{k=1}^K \E\Bigl[\sum_{t=1}^T a_k^t\Bigr]
        + \frac1K \sum_{t=1}^T \sum_{k=1}^K \E\, e_k^t
        + \frac{T \beta D^2 H_K}{2K}
     && \text{(linearity, exchange the sums)} .
   \end{align*}

**Step 2 (oracle term).** Oracle :math:`O_k` receives the linear losses
:math:`\ip{g_k^t}{\cdot}`, with :math:`\norm{g_k^t} \le G` (A2). The vector :math:`g_k^t` depends on
:math:`x_k^t`, hence on the outputs of :math:`O_1, \dots, O_{k-1}` in round :math:`t`, on the walk
and on earlier rounds, but not on the output of :math:`O_k` in round :math:`t`. So

.. math::
   :nowrap:

   \begin{align*}
   \frac1K \sum_{k=1}^K \E\Bigl[\sum_{t=1}^T \ip{g_k^t}{v_k^t - u}\Bigr]
     &\le \frac1K \sum_{k=1}^K \mathcal{R}_T
     && \text{(A4, for each oracle $O_k$)} \\
     &= \mathcal{R}_T .
   \end{align*}

Every level has the same weight :math:`1/K` in every round, so the levels' regrets add up
without loss.

**Step 3 (walk term).**

.. math::
   :nowrap:

   \begin{align*}
   \frac1K \sum_{t=1}^T \sum_{k=1}^K \E\, e_k^t
     &\le \frac1K \sum_{t=1}^T \Bigl[ 2GD(\tau - 1) + 2\beta D^2 (\tau - 1) H_K + K G D\, \delta(\tau) \Bigr]
     && \text{(Lemma 4 in each round)} \\
     &= \frac{T}{K} \bigl[ 2GD(\tau - 1) + 2\beta D^2 (\tau - 1) H_K \bigr] + T G D\, \delta(\tau) .
   \end{align*}

**Step 4 (combine).**

.. math::
   :nowrap:

   \begin{align*}
   \mathrm{Regret}_T
     &\le \mathcal{R}_T + \frac{T}{K} \Bigl[ 2GD(\tau - 1) + 2\beta D^2 (\tau - 1) H_K + \frac{\beta D^2 H_K}{2} \Bigr]
        + T G D\, \delta(\tau)
     && \text{(Steps 1 to 3)} \\
     &= \mathcal{R}_T + \frac{T}{K} \Bigl[ \frac{\beta D^2}{2} H_K \bigl(1 + 4(\tau - 1)\bigr) + 2GD(\tau - 1) \Bigr]
        + T G D\, \delta(\tau)
     && \text{(group the $\beta D^2 H_K$ terms)} ,
   \end{align*}

which is :eq:`main`. :math:`\square`

Proofs of the corollaries
-------------------------

**Corollary 1, complete graph.** If :math:`\lambda_* = 0`:

.. math::
   :nowrap:

   \begin{align*}
   \delta(1) &\le \sqrt{n-1}\, \lambda_* = 0
     && \text{(Lemma 2)} , \\
   \mathrm{Regret}_T
     &\le \mathcal{R}_T + \frac{T}{K} \cdot \frac{\beta D^2}{2} H_K
     && \text{(Theorem 1 with $\tau = 1$)} \\
     &\le \mathcal{R}_T + \frac{\beta D^2\, T\, (1 + \ln K)}{2K}
     && \text{($H_K \le 1 + \ln K$)} .
   \end{align*}

**Corollary 1, general graph.** If :math:`0 < \lambda_* < 1` (so :math:`n \ge 2`), take
:math:`\tau = 1 + \lceil \ln(\sqrt{n-1} K) / \ln(1/\lambda_*) \rceil`. Then

.. math::
   :nowrap:

   \begin{align*}
   \delta(\tau)
     &\le \sqrt{n-1}\, \lambda_*^{\tau}
     && \text{(Lemma 2)} \\
     &\le \sqrt{n-1}\, \lambda_*^{\ln(\sqrt{n-1} K) / \ln(1/\lambda_*)}
     && \text{($\tau \ge \ln(\sqrt{n-1} K)/\ln(1/\lambda_*)$, $\lambda_* < 1$)} \\
     &= \sqrt{n-1}\, e^{-\ln(\sqrt{n-1} K)} = \frac1K ,
   \end{align*}

so :math:`T G D \delta(\tau) \le TGD/K`, and

.. math::
   :nowrap:

   \begin{align*}
   \tau - 1
     &\le 1 + \frac{\ln(\sqrt{n-1}\, K)}{\ln(1/\lambda_*)}
     && \text{($\lceil z \rceil \le 1 + z$)} \\
     &\le 1 + \frac{\ln(\sqrt{n-1}\, K)}{1 - \lambda_*}
     && \text{($\ln(1/\lambda) \ge 1 - \lambda$)} \\
     &= O\!\left( \frac{\ln(nK)}{1 - \lambda_*} \right) .
   \end{align*}

Substituting both bounds and :math:`H_K \le 1 + \ln K` in :eq:`main` gives the
:math:`O(\cdot)` bound. :math:`\square`

**Corollary 2.** Take :math:`\mathcal{R}_T = O(\sqrt T)` and :math:`K = \lceil \sqrt T\, \rceil`
in Corollary 1:

.. math::
   :nowrap:

   \begin{align*}
   \frac{T}{K} &\le \sqrt T
     && \text{($K \ge \sqrt T$)} , \\
   (1 + \ln K)\, \ln(nK) &= O\bigl(\ln T\, \ln(nT)\bigr)
     && \text{($K \le 2\sqrt T$)} ,
   \end{align*}

so :math:`\mathrm{Regret}_T = O\bigl(\sqrt T + \sqrt T \ln T \ln(nT) / (1 - \lambda_*)\bigr)`, which is the
stated bound. :math:`\square`

**Corollary 3.** With :math:`g_k = \nabla F^t(x_k)`, every :math:`e_k^t = 0`. Steps 1 and 2 of the
proof of Theorem 1 then give
:math:`\mathrm{Regret}_T \le \mathcal{R}_T + T \beta D^2 H_K / (2K)`, and
:math:`H_K \le 1 + \ln K`. :math:`\square`
