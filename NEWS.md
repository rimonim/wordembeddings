# wordembeddings 0.3.0

All `train_` functions now return the same kind of object, an `embedding_model`. It is
still a list, so `$word_embeddings` works as before. A model can have several layers,
such as time periods, and it records how it was trained. See `?embedding_model`.

## New

* `stack_embeddings()` combines separately trained models, from a list or from files, in
  one model whose embeddings are a 3D array: word x dimension x layer.
* Models can be used directly in embedplyr's `emb()`, `get_sims()`, `find_nearest()`,
  `sim_matrix()`, `normalize_rows()`, `align_embeddings()`, `total_dist()`, `average_sim()`
  and `as.embeddings()`. This requires embedplyr 0.4.0. See `?"embedplyr-methods"`.
* `fcm()` and the `fcm_` functions record their settings in the matrix, from where they
  are passed on to the model.
* `train_svd()` accepts a 3D stack of co-occurrence matrices, like `train_sgns()` and
  `train_glove()`, and returns the singular values.

## Changed

* `dynamic_embeddings` is now a kind of `embedding_model`. Its `predict()` method is
  replaced by `embedplyr::emb()`, and its argument `train_method` by `training`.
* `fcm_pmi()` and `fcm_smooth()` return a quanteda `fcm` if they are given one.

## Fixed

* `train_mlm()` mixed up communities and dimensions in its 3D output, so the vectors
  it returned were wrong. It also failed with the default `context_embeddings`.
* `train_lm()` failed for 3D input.
* `train_lm()` and `train_mlm()` ignored `fcm_weight` if `dynamic = TRUE`.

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
