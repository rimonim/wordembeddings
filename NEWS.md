# wordembeddings 0.2.0

This version makes the path from tokens to PPMI-SVD embeddings ready for use:
`fcm()`, `fcm_subsample()`, `fcm_pmi()`, `train_svd()`. The regression-based
functions (`train_lm()`, `train_mlm()`, `dynamic_embeddings()`) are still
experimental and have no tests.

## New

* `fcm_subsample()` down-weights frequent words without randomness. With linear
  distance weights, this gives the SVD-wPPMI method of Hellrich et al. (2019). Rows
  and columns can be different things, such as communities and authors.
* `fcm_pmi()` needs much less memory for large sparse matrices.
* `count_types()` counts how often each word occurs.
* `context_spec()` has a `vocab` argument that sets the exact vocabulary, so that
  matrices from different corpora line up and can be added.

## Fixed

* The package installs on Linux. The repository contained compiled macOS files, and
  `NAMESPACE` required RcppParallel, which `DESCRIPTION` did not list.
* The package is no longer compiled for one specific processor
  (`-march=native`) or with `-ffast-math`. `train_sgns()` was about 50% slower in a
  short test as a result.
* `train_svd_context()` ignored `eig`.
* `train_svd()` failed or gave wrong scaling with `n_dims = 1` and `eig` above 0.
* `train_svd()` stops if the SVD does not converge, or if `output` is misspelled.
* `fcm()` gives identical results from run to run with the same number of threads.
* `fcm()` and `train_sgns()` accept quanteda's external-pointer tokens.
* `fcm()` warns that it ignores `clean_distance = FALSE`.
