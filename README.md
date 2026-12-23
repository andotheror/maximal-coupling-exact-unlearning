# Maximal Coupling for Exact Unlearning with Adaptive Gaussian Queries

After deleting a training example, how much of a randomized optimization run can be reused while matching the distribution of retraining from scratch? For adaptive Gaussian queries, we construct a maximal coupling that retains the entire transcript as often as its distribution permits. The method accommodates sensitivity that depends on past answers. We apply it to exact machine unlearning for nonsmooth convex optimization and characterize the optimal empirical and population excess risks under a stability budget.

[Read the paper](main.pdf) · [Abstract](https://andotheror.github.io/p/maximal-coupling-for-exact-unlearning-with-adaptive-gaussian-queries.html) · [DOI: 10.5281/zenodo.25517004](https://doi.org/10.5281/zenodo.25517004)

[Verification script](check_replay.py) for the two-step residual sampler. Run with Python and NumPy.

Topics: exact machine unlearning, adaptive Gaussian mechanisms, maximal coupling, transcript reuse.
