# The path from tokens to PPMI-SVD embeddings, checked against a plain
# word-by-word implementation of the formulas in Hellrich et al. (2019).

set.seed(1)
words <- c("the", "of", "tax", "Tax", "gun", "vote", "law", "wall", "health", "care")
docs <- lapply(1:60, function(i) {
  sample(words, sample(1:25, 1), replace = TRUE, prob = 1 / seq_along(words))
})
toks <- quanteda::as.tokens(docs)

plain_counts <- function(docs, vocab, window) {
  m <- matrix(0, length(vocab), length(vocab), dimnames = list(vocab, vocab))
  for (d in docs) for (i in seq_along(d)) for (j in seq_along(d)) {
    dist <- abs(i - j)
    if (dist > 0 && dist <= window && d[i] %in% vocab && d[j] %in% vocab) {
      m[d[i], d[j]] <- m[d[i], d[j]] + (window + 1 - dist) / window
    }
  }
  m
}

test_that("fcm uses exactly the words in `vocab`, in order", {
  vocab <- c("vote", "absent", "gun", "the")
  counts <- fcm(toks, context_spec(window = 5, vocab = vocab))
  expect_equal(dimnames(counts), list(features = vocab, features = vocab))
  expect_equal(as.matrix(counts), plain_counts(docs, vocab, 5), ignore_attr = TRUE)
  expect_equal(sum(counts["absent", ]), 0)
})

test_that("fcm keeps capitalized and lowercase types apart", {
  counts <- fcm(toks, context_spec(window = 5))
  vocab <- rownames(counts)
  expect_setequal(vocab, words)
  expect_equal(as.matrix(counts), plain_counts(docs, vocab, 5), ignore_attr = TRUE)
})

test_that("`vocab` is validated", {
  expect_error(context_spec(vocab = c("a", "a")), "unique")
  expect_error(context_spec(vocab = character()), "unique")
  expect_error(context_spec(vocab = 1:3), "unique")
})

test_that("counts and frequencies of parts add up to the whole", {
  ctx <- context_spec(window = 5, vocab = words)
  parts <- list(toks[1:20], toks[21:35], toks[36:60])
  expect_equal(
    as.matrix(Reduce(`+`, lapply(parts, fcm, context = ctx))),
    as.matrix(fcm(toks, ctx))
  )
  expect_equal(
    Reduce(`+`, lapply(parts, count_types, vocab = words)),
    count_types(toks, vocab = words)
  )
})

test_that("fcm is the same from run to run and for any number of threads", {
  ctx <- context_spec(window = 5)
  first <- fcm(toks, ctx, threads = 2)
  expect_identical(first@x, fcm(toks, ctx, threads = 2)@x)
  expect_equal(first@x, fcm(toks, ctx, threads = 1)@x)
})

test_that("fcm and count_types accept external-pointer tokens", {
  ctx <- context_spec(window = 5)
  xptr <- quanteda::as.tokens_xptr(toks)
  expect_equal(as.matrix(fcm(xptr, ctx)), as.matrix(fcm(toks, ctx)))
  expect_equal(count_types(xptr), count_types(toks))
})

test_that("fcm warns when it cannot honour clean_distance = FALSE", {
  expect_warning(fcm(toks, context_spec(clean_distance = FALSE)), "clean")
})

test_that("count_types counts types, ignoring padding", {
  expect_equal(count_types(toks)[words], c(table(unlist(docs))[words]), ignore_attr = TRUE)
  padded <- quanteda::tokens_remove(toks, "the", padding = TRUE)
  expect_false("" %in% names(count_types(padded)))
  expect_equal(sum(count_types(padded)), sum(unlist(docs) != "the"))
  expect_equal(count_types(toks, vocab = c("nope", "gun"))[["nope"]], 0)
})

test_that("fcm_subsample multiplies by both words' keep probabilities", {
  counts <- fcm(toks, context_spec(window = 5, vocab = c(words, "absent")))
  freqs <- count_types(toks)
  r <- freqs[words] / sum(freqs)
  keep <- c(pmin(1, sqrt(0.1 / r)), 1)
  expected <- as.matrix(counts) * outer(keep, keep)

  expect_equal(as.matrix(fcm_subsample(counts, freqs, 0.1)), expected, ignore_attr = TRUE)
  expect_equal(fcm_subsample(as.matrix(counts), freqs, 0.1), expected, ignore_attr = TRUE)
  sparse <- methods::as(as.matrix(counts), "CsparseMatrix")
  expect_equal(as.matrix(fcm_subsample(sparse, freqs, 0.1)), expected, ignore_attr = TRUE)
  # symmetric storage keeps only one triangle
  symmetric <- Matrix::forceSymmetric(sparse)
  expect_equal(as.matrix(fcm_subsample(symmetric, freqs, 0.1)), expected, ignore_attr = TRUE)
  expect_true(quanteda::is.fcm(fcm_subsample(counts, freqs, 0.1)))
})

test_that("fcm_subsample leaves counts alone when nothing is frequent", {
  counts <- fcm(toks, context_spec(window = 5))
  expect_equal(as.matrix(fcm_subsample(counts, count_types(toks), 1)), as.matrix(counts))
})

test_that("fcm_subsample refuses incomplete frequencies", {
  counts <- fcm(toks, context_spec(window = 5))
  expect_error(fcm_subsample(counts, count_types(toks)[-1]), "no frequency")
  expect_error(fcm_subsample(counts, unname(count_types(toks))), "named")
})

test_that("weighted PPMI-SVD matches the formulas", {
  vocab <- words
  counts <- plain_counts(docs, vocab, 5)
  freqs <- c(table(factor(unlist(docs), vocab)))
  keep <- pmin(1, sqrt(0.1 / (freqs / sum(freqs))))
  weighted <- counts * outer(keep, keep)
  context <- colSums(weighted)^0.75
  ppmi <- log(weighted * sum(context) / outer(rowSums(weighted), context))
  ppmi <- pmax(ppmi, 0)
  s <- svd(ppmi, nu = 4, nv = 4)

  result <- fcm(toks, context_spec(window = 5, vocab = vocab)) |>
    fcm_subsample(count_types(toks), threshold = 0.1) |>
    fcm_pmi(context_smoothing = 0.75, base = exp(1))
  expect_equal(as.matrix(result), ppmi, ignore_attr = TRUE)

  # singular vectors are defined up to sign, so compare similarities
  similarity <- function(m) tcrossprod(m / sqrt(rowSums(m^2)))
  expect_equal(similarity(train_svd(result, n_dims = 4)$word_embeddings),
               similarity(s$u), ignore_attr = TRUE, tolerance = 1e-6)
  expect_equal(similarity(train_svd(result, n_dims = 4, eig = 0.5)$word_embeddings),
               similarity(s$u %*% diag(sqrt(s$d[1:4]))), ignore_attr = TRUE, tolerance = 1e-6)
})

# Rows and columns can be different things, e.g. communities and their authors
rect <- matrix(rpois(30 * 200, 0.4), 30, 200,
               dimnames = list(paste0("community", 1:30), paste0("author", 1:200)))

test_that("PPMI and SVD work on a rectangular matrix without column names", {
  context <- colSums(rect)^0.75
  ppmi <- pmax(log(rect * sum(context) / outer(rowSums(rect), context)), 0)
  sparse <- methods::as(rect, "CsparseMatrix")
  colnames(sparse) <- NULL
  result <- fcm_pmi(sparse, context_smoothing = 0.75, base = exp(1))
  expect_equal(as.matrix(result), ppmi, ignore_attr = TRUE)
  expect_true(all(result@x > 0))
  expect_true(methods::validObject(result))

  s <- svd(ppmi, 5)
  vectors <- train_svd(result, n_dims = 5, eig = 0.5)$word_embeddings
  expect_equal(rownames(vectors), rownames(rect))
  expect_equal(tcrossprod(vectors), tcrossprod(s$u %*% diag(sqrt(s$d[1:5]))),
               ignore_attr = TRUE, tolerance = 1e-6)
})

test_that("fcm_subsample treats rows and columns separately", {
  row_freqs <- rowSums(rect)
  col_freqs <- colSums(rect)
  keep <- function(f) pmin(1, sqrt(0.02 * sum(f) / f))
  sparse <- methods::as(rect, "CsparseMatrix")
  both <- rect * outer(keep(row_freqs), keep(col_freqs))
  expect_equal(as.matrix(fcm_subsample(sparse, row_freqs, 0.02, context_freqs = col_freqs)), both)
  expect_equal(fcm_subsample(rect, row_freqs, 0.02, context_freqs = col_freqs), both)

  colnames(sparse) <- NULL
  rows <- fcm_subsample(sparse, row_freqs, 0.02, context_freqs = NULL)
  expect_equal(as.matrix(rows), rect * keep(row_freqs), ignore_attr = TRUE)
})

test_that("sparse and dense PPMI agree, also with shift and stored symmetry", {
  m <- matrix(rpois(400, 1), 20, 20)
  m <- m + t(m)
  dense <- fcm_pmi(m, shift = -0.5, context_smoothing = 0.75, target_smoothing = 0.9)
  sparse <- methods::as(m, "CsparseMatrix")
  for (x in list(sparse, Matrix::forceSymmetric(sparse), methods::as(sparse, "TsparseMatrix"))) {
    result <- fcm_pmi(x, shift = -0.5, context_smoothing = 0.75, target_smoothing = 0.9)
    expect_equal(as.matrix(result), dense, ignore_attr = TRUE)
  }
})
