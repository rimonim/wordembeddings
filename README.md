# wordembeddings

An R package for training word embeddings, in which the choices behind algorithms such as
PPMI-SVD, GloVe and word2vec are explicit parameters that can be combined.

**This package is in early development.** It is research software, not a finished product.
Interfaces may change without notice, and some features are experimental.

## Status

| Part | Functions | Status |
|---|---|---|
| Co-occurrence counts | `context_spec()`, `fcm()`, `count_types()`, `fcm_subsample()` | Usable |
| PPMI and SVD | `fcm_pmi()`, `train_svd()` | Usable |
| Other changes to co-occurrence matrices | `fcm_smooth()`, `fcm_log()`, `fcm_positive()`, `fcm_match()`, `fcm_reduce()` | Lightly tested |
| GloVe | `train_glove()` | Experimental |
| Skip-gram with negative sampling | `train_sgns()` | Experimental |
| Models with several layers, and use with embedplyr | `stack_embeddings()`, `?embedding_model` | Experimental |

Embeddings from regression and multilevel models (`train_lm()`, `train_mlm()`) are
unfinished. They are developed in the branch `regression-embeddings`.

## Installation

```r
# install.packages("remotes")
remotes::install_github("rimonim/wordembeddings")
```

The package contains C++ code, so a compiler is required.

## Example

```r
library(wordembeddings)

texts <- c("the cat sat on the mat", "the dog sat on the rug", "the cat saw the dog")
tokens <- quanteda::tokens(texts)

model <- wordembeddings::fcm(tokens, context_spec(window = 5)) |>
  fcm_pmi() |>
  train_svd(n_dims = 2)

model$word_embeddings
```
