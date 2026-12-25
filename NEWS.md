# wordembeddings (development version)

The package is in early development. The README lists which parts are usable and which
are experimental.

All `train_` functions now return the same kind of object, an `embedding_model`. It is
still a list, so `$word_embeddings` works as before. A model can have several layers,
such as time periods, and it records how it was trained. See `?embedding_model`.

## Moved

* `train_lm()`, `train_mlm()`, `dynamic_embeddings()`, `dynamic_embeddings_control()` and
  the multilevel vignette are now only in the branch `regression-embeddings`. They are
  unfinished: for example, `train_mlm()` fails if it is given weights.

## New

* `stack_embeddings()` combines separately trained models, from a list or from files, in
  one model whose embeddings are a 3D array: word x dimension x layer.
* Models can be used directly in embedplyr's `emb()`, `get_sims()`, `find_nearest()`,
  `sim_matrix()`, `normalize_rows()`, `align_embeddings()`, `total_dist()`, `average_sim()`
  and `as.embeddings()`. This requires embedplyr 0.4.0. See `?"embedplyr-methods"`.
* `fcm()` and the `fcm_` functions record their settings in the matrix, from where they
  are passed on to the model.
* `train_svd()` accepts a 3D stack of co-occurrence matrices and returns the singular
  values.

## Changed

* `fcm_pmi()` and `fcm_smooth()` return a quanteda `fcm` if they are given one.
* `train_sgns()` refuses a co-occurrence matrix whose rows and columns are not the same
  words. Before, the context embeddings were wrong, and R could crash.

## Fixed

* `train_sgns()` accepts plain matrices and 3D stacks, as documented.
* `train_glove()`, `train_sgns()` and `fcm_smooth()` used only half of the counts in some
  symmetric matrices: those that the Matrix package stores as one half and, when
  training, plain matrices.
* `fcm_smooth()` with Good-Turing smoothing gave too much weight to zeros in plain
  matrices. For 3D input, it ignored `smoothing`.
* `fcm_match()` failed.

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
