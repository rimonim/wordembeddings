#' Combine models in one
#'
#' `stack_embeddings()` combines models of the same words, such as one model for each
#' time period or community, in one [embedding_model] with several layers. Its
#' `word_embeddings` are a 3D array: word x dimension x layer.
#'
#' @param x a list of models: the output of a `train_` function, matrices with one row
#'	per word, or lists with an element `word_embeddings`. If `f` is given, `x` can be
#'	anything that `f` turns into one of these, such as a vector of file paths.
#' @param f (optional) a function to apply to each item of `x`. Items are
#'	processed one at a time, so that only one of them is in memory in addition to
#'	the output.
#' @param n_dims integer. How many dimensions to keep, counting from the first. By
#'	default, all of them.
#' @param layers character vector. Names for the layers. By default, the names of
#'	`x`, or `x` itself if it is a character vector without names.
#' @param training a list describing how the models were trained, for models that do not
#'	come with such a record. It overrides the record of the models. See
#'	[embedding_model].
#'
#' @details
#' **Experimental:** this may still change, or give wrong results in untested cases.
#'
#' All models must have the same words, though not necessarily in the same order.
#' The output follows the order of the first model. To get the same words from
#' different corpora, use the `vocab` argument of [context_spec()].
#'
#' Context embeddings and singular values are included if all models have them. Other
#' elements, such as the biases of [train_glove()], are not.
#'
#' Settings that all models share are stored once in `training`. Those that differ are in
#' `training$layers`.
#'
#' The dimensions of separately trained models do not correspond to each other. To
#' compare vectors across layers directly, use `embedplyr::align_embeddings()` first
#' (see [embedplyr-methods]).
#'
#' R uses 8 bytes per number: 20,000 words x 200 dimensions x 121 layers take 3.9 GB.
#'
#' @return An [embedding_model] with one layer for each item of `x`.
#'
#' @examples
#' new_model <- function() matrix(rnorm(12), 4, 3, dimnames = list(letters[1:4]))
#' model <- stack_embeddings(list(before = new_model(), after = new_model()))
#' model
#' model$word_embeddings["b", , ]
#' model$word_embeddings[, , "after"]
#'
#' \dontrun{
#' # From files, one at a time
#' files <- c("2013-01" = "2013-01.rds", "2013-02" = "2013-02.rds")
#' model <- stack_embeddings(files, readRDS, n_dims = 200)
#' }

#' @export
stack_embeddings <- function(x, f = NULL, n_dims = NULL, layers = NULL, training = NULL) {
	if (is.data.frame(x) || inherits(x, "embedding_model") || (!is.list(x) && is.null(f))) {
		stop("x must be a list of models, unless `f` is given.")
	}
	if (length(x) == 0) stop("x is empty.")
	layers <- layers %||% names(x) %||% if (is.character(x)) x
	if (!is.null(layers)) {
		if (length(layers) != length(x)) stop("`layers` must have one name for each item of x.")
		if (anyNA(layers) || !all(nzchar(layers)) || anyDuplicated(layers)) {
			stop("The names of the layers must be unique and not empty.")
		}
	}

	out <- list()
	records <- vector("list", length(x))
	for (k in seq_along(x)) {
		label <- if (is.null(layers)) k else layers[k]
		model <- x[[k]]
		if (!is.null(f)) model <- f(model)
		if (!is.list(model) || is.data.frame(model)) model <- list(word_embeddings = model)
		if (is.null(model$word_embeddings) && is.null(model$context_embeddings)) {
			stop("Model ", label, " has no word embeddings or context embeddings.")
		}
		records[[k]] <- as.list(model$training)
		for (type in c("word_embeddings", "context_embeddings")) {
			if (k > 1 && is.null(out[[type]])) next
			if (is.null(model[[type]])) {
				if (type == "word_embeddings" && k > 1) stop("Model ", label, " has no word embeddings.")
				out[[type]] <- NULL
				next
			}
			m <- check_layer(model[[type]], n_dims, label)
			if (k == 1) {
				if (anyDuplicated(rownames(m))) stop("Model ", label, " has duplicated row names.")
				out[[type]] <- array(
					NA_real_, c(dim(m), length(x)),
					dimnames = list(rownames(m), colnames(m), layers)
				)
			}
			out[[type]][, , k] <- match_layer(m, out[[type]], label)
		}
		d <- model$singular_values
		if (!is.null(n_dims)) d <- utils::head(d, n_dims)
		size <- ncol(out$word_embeddings %||% out$context_embeddings)
		if (k == 1 && length(d) == size) {
			out$singular_values <- matrix(NA_real_, size, length(x), dimnames = if (!is.null(layers)) list(NULL, layers))
		}
		if (!is.null(out$singular_values)) {
			if (length(d) == size) out$singular_values[, k] <- d else out$singular_values <- NULL
		}
	}
	record <- merge_training(records, layers %||% as.character(seq_along(x)))
	if (!is.null(n_dims) && length(record) > 0) record$settings$dims_kept <- n_dims
	record[names(training)] <- training
	model <- new_embedding_model(out$word_embeddings, out$context_embeddings, training = record)
	if (!is.null(out$singular_values)) model$singular_values <- out$singular_values
	model
}

#' @noRd
check_layer <- function(m, n_dims, label) {
	if (length(dim(m)) == 3 && dim(m)[3] == 1) m <- layer_matrix(m, 1)
	if (length(dim(m)) != 2) stop("Model ", label, " is not a matrix.")
	m <- as.matrix(m)
	if (!is.numeric(m)) stop("Model ", label, " is not numeric.")
	if (!is.null(n_dims)) {
		if (ncol(m) < n_dims) stop("Model ", label, " has only ", ncol(m), " dimensions.")
		m <- m[, seq_len(n_dims), drop = FALSE]
	}
	m
}

# Put the rows of m in the order of the array
#' @noRd
match_layer <- function(m, array, label) {
	if (!identical(dim(m), dim(array)[1:2])) {
		stop("Model ", label, " is ", paste(dim(m), collapse = " x "),
			", but the first model is ", paste(dim(array)[1:2], collapse = " x "), ".")
	}
	words <- rownames(array)
	if (identical(rownames(m), words)) return(m)
	order <- if (!is.null(words) && !is.null(rownames(m))) match(words, rownames(m))
	if (is.null(order) || anyNA(order)) {
		stop("Model ", label, " does not have the same row names as the first model.")
	}
	m[order, , drop = FALSE]
}

#' A 2D FCM as a list of its nonzero cells
#'
#' Symmetric matrices are often stored as one half. Both halves are included here.
#' @noRd
as_triplets <- function(fcm) {
	if (!inherits(fcm, c("Matrix", "SparseArray"))) fcm <- methods::as(as.matrix(fcm), "CsparseMatrix")
	if (inherits(fcm, "SparseArray")) fcm <- methods::as(fcm, "dgCMatrix")
	methods::as(methods::as(fcm, "generalMatrix"), "TsparseMatrix")
}

#' One layer of a 3D FCM, in a format that svds() accepts
#' @noRd
fcm_layer <- function(fcm, k) {
	if (nrow(fcm) == 1 || ncol(fcm) == 1) {
		# Otherwise these dimensions would be dropped
		return(layer_matrix(as.array(fcm[, , k, drop = FALSE]), 1))
	}
	layer <- fcm[, , k]
	if (inherits(layer, "SparseArray")) layer <- as(layer, "dgCMatrix")
	layer
}
