References
==========

.. [You23] P. Youssef. *Online learning at the edge* (Apprentissage en ligne pour le edge
   computing). PhD thesis, Université Grenoble Alpes, 2023. Supervised by D. Trystram and
   Nguyen Kim Thang. `theses.fr/2023GRALM007 <https://theses.fr/2023GRALM007>`_,
   `HAL tel-04144552 <https://theses.hal.science/tel-04144552>`_.

.. [CHHK18] L. Chen, C. Harshaw, H. Hassani and A. Karbasi. Projection-free online
   optimization with stochastic gradient: from convexity to submodularity. In *Proceedings
   of the 35th International Conference on Machine Learning (ICML)*, pp. 814–823, 2018.

.. [SSY18] T. Sun, Y. Sun and W. Yin. On Markov chain gradient descent. In *Advances in
   Neural Information Processing Systems 31 (NeurIPS)*, pp. 9918–9927, 2018.

.. [FW56] M. Frank and P. Wolfe. An algorithm for quadratic programming. *Naval Research
   Logistics Quarterly*, 3(1–2):95–110, 1956.

.. [Jag13] M. Jaggi. Revisiting Frank-Wolfe: projection-free sparse convex optimization. In
   *Proceedings of the 30th International Conference on Machine Learning (ICML)*,
   PMLR 28(1):427–435, 2013.

.. [HK12] E. Hazan and S. Kale. Projection-free online learning. In *Proceedings of the 29th
   International Conference on Machine Learning (ICML)*, pp. 1843–1850, 2012.

.. [KV05] A. Kalai and S. Vempala. Efficient algorithms for online decision problems.
   *Journal of Computer and System Sciences*, 71(3):291–307, 2005.

.. [CBL06] N. Cesa-Bianchi and G. Lugosi. *Prediction, Learning, and Games*. Cambridge
   University Press, 2006.

.. [Haz16] E. Hazan. Introduction to online convex optimization. *Foundations and Trends in
   Optimization*, 2(3–4):157–325, 2016.

.. [Has70] W. K. Hastings. Monte Carlo sampling methods using Markov chains and their
   applications. *Biometrika*, 57(1):97–109, 1970.

.. [LP17] D. A. Levin and Y. Peres, with contributions by E. L. Wilmer. *Markov Chains and
   Mixing Times*, 2nd edition. American Mathematical Society, 2017.

.. [Wai+17] H.-T. Wai, J. Lafond, A. Scaglione and E. Moulines. Decentralized Frank-Wolfe
   algorithm for convex and nonconvex problems. *IEEE Transactions on Automatic Control*,
   62(11):5522–5537, 2017.

.. [Zha+17] W. Zhang, P. Zhao, W. Zhu, S. C. H. Hoi and T. Zhang. Projection-free distributed
   online learning in networks. In *Proceedings of the 34th International Conference on
   Machine Learning (ICML)*, pp. 4054–4062, 2017.

.. [Xie+20] J. Xie, Z. Shen, C. Zhang, B. Wang and H. Qian. Efficient projection-free online
   methods with stochastic recursive gradient. In *Proceedings of the AAAI Conference on
   Artificial Intelligence*, pp. 6446–6453, 2020.

.. [AR21] G. Ayache and S. El Rouayheb. Private weighted random walk stochastic gradient
   descent. *IEEE Journal on Selected Areas in Information Theory*, 2(1):452–463, 2021.

.. [Mit+22] A. Mitra, Nguyen Kim Thang, T.-A. Nguyen, D. Trystram and P. Youssef. Online
   decentralized Frank-Wolfe: from theoretical bound to applications in smart-building. In
   *Global IoT Summit (GIoTS)*, Dublin, 2022.

Related work
------------

RWMFW adapts the analysis of Markov chain gradient descent [SSY18]_ and random-walk SGD
[AR21]_ to the online, projection-free setting of Meta Frank-Wolfe [CHHK18]_. Other
decentralized Frank-Wolfe methods gossip with all neighbours at every step instead of
moving a single token: offline [Wai+17]_ and online [Zha+17]_, [Mit+22]_. The experiments of [You23]_ compare with the stochastic online method of [Xie+20]_. The textbook
background on online convex optimization is [Haz16]_.
