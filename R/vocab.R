# Count how often each type occurs, in the order of `types(x)`. Padding (token 0)
# is not counted.
.type_freqs <- function(x) {
  types <- quanteda::types(x)
  freqs <- count_types_cpp(unclass(x), length(types))
  names(freqs) <- types
  freqs
}

# Apply the vocabulary settings of a context_spec. Shared by fcm() and
# train_sgns() so that both always use the same vocabulary. Returns a logical
# vector in the order of `freqs`.
.select_types <- function(freqs, context) {
  types <- names(freqs)
  if (!is.null(context$vocab)) return(types %in% context$vocab)

  keep_types <- rep(TRUE, length(types))
  sorted <- sort(freqs, decreasing = TRUE)

  # Filters: vocab_size -> vocab_coverage -> min_count -> vocab_keep
  if (!is.null(context$vocab_size)) {
    keep_types <- keep_types & (types %in% utils::head(names(sorted), context$vocab_size))
  }
  if (!is.null(context$vocab_coverage)) {
    cutoff_idx <- which(cumsum(sorted) / sum(sorted) >= context$vocab_coverage)[1]
    if (is.na(cutoff_idx)) cutoff_idx <- length(sorted)
    keep_types <- keep_types & (types %in% utils::head(names(sorted), cutoff_idx))
  }
  if (!is.null(context$min_count) && context$min_count > 1) {
    keep_types <- keep_types & (unname(freqs) >= context$min_count)
  }
  if (!is.null(context$vocab_keep)) {
    keep_types <- keep_types | (types %in% context$vocab_keep)
  }
  keep_types
}

# quanteda's external-pointer tokens are not a list, which the C++ code needs
.as_tokens_list <- function(x) {
  if (inherits(x, "tokens_xptr")) quanteda::as.tokens(x) else x
}

#' Count how often each word occurs
#'
#' Word frequencies for [fcm_subsample()], and for choosing a vocabulary.
#'
#' @param x a quanteda [`tokens`][quanteda::tokens] object
#' @param vocab optional character vector. If given, the output has exactly these
#'   words, in this order, with `0` for words that do not occur. Frequencies from
#'   different corpora can then be added up.
#'
#' @return A named numeric vector. Case is preserved and padding is not counted.
#' @export
count_types <- function(x, vocab = NULL) {
  if (!inherits(x, "tokens")) stop("x must be a quanteda tokens object")
  freqs <- .type_freqs(.as_tokens_list(x))
  if (is.null(vocab)) return(freqs)
  out <- freqs[match(vocab, names(freqs))]
  out[is.na(out)] <- 0
  names(out) <- vocab
  out
}
