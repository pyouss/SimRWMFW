Running the experiments
=======================

.. code-block:: bash

   python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
   python -m pip install -r requirements.txt
   ./init.py                       # creates dataset/ and regrets/
   ./download_dataset.py mnist     # builds dataset/sorted_mnist.csv
   ./launch_experiment.py          # runs the experiment in config/

The configuration lives in ``config/param.conf`` (data and algorithm) and
``config/graph.conf`` (communication graph); ``./modify_config.py`` edits both. The
parameters map to the notation of these pages as follows.

.. list-table::
   :header-rows: 1

   * - ``param.conf``
     - Meaning
   * - ``t``
     - number of rounds :math:`T`
   * - ``l``
     - :math:`K - 1`, the number of Frank-Wolfe steps per round minus one
   * - ``num_nodes``
     - number of nodes :math:`n`
   * - ``r``
     - radius of the per-class :math:`\ell_1` ball
   * - ``eta``, ``eta_exp``
     - step size :math:`\eta_k = \min(\texttt{eta}/k^{\texttt{eta\_exp}}, 1)`; the analysis uses 1, 1
   * - ``reg``
     - inverse scale of the follow-the-perturbed-leader noise (stored multiplied by 10)
   * - ``rho``, ``rho_exp``, ``variance_reduction``
     - gradient averaging across levels (not covered by the analysis)

Building this documentation
---------------------------

.. code-block:: bash

   python -m pip install -r requirements-docs.txt
   python -m sphinx -W -b html docs docs/_build/html
