#' Down-weight frequent words in a feature co-occurrence matrix
#'
#' word2vec randomly drops occurrences of frequent words before training.
#' `fcm_subsample()` has the same purpose without the randomness: each count is
#' multiplied by the probability that both of its words would have been kept.
#' Together with linear distance weights in [fcm()], this is the "SVD-wPPMI"
#' method of Hellrich et al. (2019).
#'
#' @param fcm a [Quanteda fcm][quanteda::fcm], sparse matrix or matrix, with row
#'	and column names
#' @param freqs named numeric vector. How often each word occurs in the corpus that
#'	`fcm` was made from. See [count_types()].
#' @param threshold numeric. Words with a relative frequency above `threshold` are
#'	down-weighted by `sqrt(threshold / relative frequency)`.
#' @param total numeric. Corpus size for computing relative frequencies. The default
#'	is the total frequency of the words in `fcm`, leaving out other words.
#'
#' @details
#' The weights depend on the frequencies in the whole corpus. When a corpus is
#' counted in parts, first add up the matrices and the frequencies of the parts,
#' and then call `fcm_subsample()` once.
#'
#' @return An object of the same kind as `fcm`.
#'
#' @references
#' Hellrich, J., Kampe, B., & Hahn, U. (2019). The Influence of Down-Sampling
#' Strategies on SVD Word Embedding Stability. https://arxiv.org/abs/1808.06810
#'
#' @examples
#' toks <- quanteda::tokens(c("the cat sat on the mat", "the dog sat on the cat"))
#' counts <- wordembeddings::fcm(toks, context_spec(window = 5, weights = "linear"))
#' weighted <- fcm_subsample(counts, count_types(toks), threshold = 0.1)
#' ppmi <- fcm_pmi(weighted, context_smoothing = 0.75)
#' train_svd(ppmi, n_dims = 2)$word_embeddings
#' @export
fcm_subsample <- function(fcm, freqs, threshold = 1e-4, total = NULL) {
	stopifnot(
		"`fcm` must be a Quanteda fcm, sparseMatrix, or matrix" = inherits(fcm, "sparseMatrix") || is.matrix(fcm),
		"`fcm` must have row and column names" = !is.null(rownames(fcm)) && !is.null(colnames(fcm)),
		"`freqs` must be a named numeric vector without missing values" = is.numeric(freqs) && !is.null(names(freqs)) && !anyNA(freqs),
		"`freqs` must have unique names" = !anyDuplicated(names(freqs)),
		"`threshold` must be a positive number" = is.numeric(threshold) && length(threshold) == 1 && threshold > 0
	)

	# a word may be missing from `freqs` only if it never co-occurs with anything
	lookup <- function(words, sums) {
		out <- unname(freqs[match(words, names(freqs))])
		out[is.na(out)] <- 0
		bad <- out <= 0 & sums != 0
		if (any(bad)) {
			stop(sum(bad), " word(s) in `fcm` have no frequency in `freqs`, e.g. \"", words[bad][1], "\"")
		}
		out
	}
	row_freqs <- lookup(rownames(fcm), Matrix::rowSums(fcm))
	col_freqs <- lookup(colnames(fcm), Matrix::colSums(fcm))

	if (is.null(total)) {
		total <- sum(freqs[names(freqs) %in% c(rownames(fcm), colnames(fcm))])
	}
	keep_weight <- function(f) ifelse(f > threshold * total, sqrt(threshold * total / f), 1)
	row_weights <- keep_weight(row_freqs)
	col_weights <- keep_weight(col_freqs)

	if (is.matrix(fcm)) return(fcm * outer(row_weights, col_weights))
	if (!quanteda::is.fcm(fcm)) {
		fcm <- methods::as(methods::as(fcm, "generalMatrix"), "CsparseMatrix")
	}
	# column-compressed storage: the column of each entry follows from the pointers
	fcm@x <- fcm@x * row_weights[fcm@i + 1L] * rep(col_weights, diff(fcm@p))
	fcm
}
