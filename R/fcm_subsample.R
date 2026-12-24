#' Down-weight frequent words in a feature co-occurrence matrix
#'
#' word2vec randomly drops occurrences of frequent words before training.
#' `fcm_subsample()` has the same purpose without the randomness: each count is
#' multiplied by the probability that both of its words would have been kept.
#' Together with linear distance weights in [fcm()], this is the "SVD-wPPMI"
#' method of Hellrich et al. (2019).
#'
#' @param fcm a [Quanteda fcm][quanteda::fcm], sparse matrix or matrix, with names
#'	for each dimension that is down-weighted
#' @param freqs named numeric vector. How often each word (row) occurs in the corpus
#'	that `fcm` was made from. See [count_types()]. `NULL` leaves the rows as they are.
#' @param context_freqs the same for the contexts (columns). The default is right when
#'	rows and columns are both words. If the columns are something else, such as
#'	documents or authors, give their frequencies, or `NULL` to leave them as they are.
#' @param threshold numeric. Words with a relative frequency above `threshold` are
#'	down-weighted by `sqrt(threshold / relative frequency)`.
#' @param total numeric. Corpus size for computing relative frequencies. The default
#'	is the total frequency of the words in `fcm`, leaving out other words. It is
#'	computed separately for rows and columns.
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
fcm_subsample <- function(fcm, freqs, threshold = 1e-4, total = NULL, context_freqs = freqs) {
	stopifnot(
		"`fcm` must be a Quanteda fcm, sparseMatrix, or matrix" = inherits(fcm, "sparseMatrix") || is.matrix(fcm),
		"`threshold` must be a positive number" = is.numeric(threshold) && length(threshold) == 1 && threshold > 0
	)

	keep_weights <- function(words, freqs, sums) {
		if (is.null(freqs)) return(NULL)
		stopifnot(
			"`fcm` must have row and column names" = !is.null(words),
			"`freqs` must be a named numeric vector without missing values" = is.numeric(freqs) && !is.null(names(freqs)) && !anyNA(freqs),
			"`freqs` must have unique names" = !anyDuplicated(names(freqs))
		)
		f <- unname(freqs[match(words, names(freqs))])
		f[is.na(f)] <- 0
		# a word may be missing from `freqs` only if it never co-occurs with anything
		bad <- f <= 0 & sums != 0
		if (any(bad)) {
			stop(sum(bad), " word(s) in `fcm` have no frequency in `freqs`, e.g. \"", words[bad][1], "\"")
		}
		if (is.null(total)) total <- sum(f)
		ifelse(f > threshold * total, sqrt(threshold * total / f), 1)
	}
	input <- fcm
	row_weights <- keep_weights(rownames(fcm), freqs, Matrix::rowSums(fcm))
	col_weights <- keep_weights(colnames(fcm), context_freqs, Matrix::colSums(fcm))

	if (is.matrix(fcm)) {
		if (!is.null(row_weights)) fcm <- fcm * row_weights
		if (!is.null(col_weights)) fcm <- sweep(fcm, 2, col_weights, `*`)
		return(fcm)
	}
	if (!quanteda::is.fcm(fcm)) {
		fcm <- methods::as(methods::as(fcm, "generalMatrix"), "CsparseMatrix")
	}
	if (!is.null(row_weights)) fcm@x <- fcm@x * row_weights[fcm@i + 1L]
	# column-compressed storage: the column of each entry follows from the pointers
	if (!is.null(col_weights)) fcm@x <- fcm@x * rep.int(col_weights, diff(fcm@p))
	add_fcm_step(fcm, input, "fcm_subsample", threshold = threshold, total = total,
		rows = !is.null(row_weights), columns = !is.null(col_weights))
}
