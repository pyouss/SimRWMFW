SimRWMFW
========

SimRWMFW simulates **Random Walk Meta Frank-Wolfe (RWMFW)**, a projection-free algorithm
for *decentralized online* convex optimization, and compares it with its centralized
counterpart, **Meta Frank-Wolfe (MFW)** [CHHK18]_, on multiclass logistic regression.

A single token walks a communication graph. At each step the node holding the token
uses only its own data to move the model, then passes the token to a random neighbour.
No node ever sees the whole dataset, and only one message is in flight at a time.

The algorithm and its analysis come from Chapter 3 of the thesis *Online learning at the
edge* [You23]_. These pages state the problem and the algorithm as implemented in this
repository, then give its regret bound with a complete proof.

.. figure:: regret_mnist.png
   :width: 90%
   :alt: Cumulative regret of MFW and RWMFW on sorted MNIST

   Cumulative regret on MNIST sorted by label (T = 100 rounds). The sawtooth comes from
   the non-i.i.d. stream: the class changes about every 10 rounds.

.. toctree::
   :maxdepth: 2
   :caption: Theory

   setting
   algorithms
   theory
   proofs
   references

.. toctree::
   :maxdepth: 2
   :caption: Code

   usage
   api
