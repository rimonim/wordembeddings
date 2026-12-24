#' Use models with embedplyr
#'
#' With the embedplyr package (version 0.4.0 or later), an [embedding_model] can be
#' used directly in the functions below. Load embedplyr to call them.
#'
#' @param x,object an [embedding_model]
#' @param layer the names or numbers of the layers to use. By default, all of them.
#' @param newdata a character vector of words. For `find_nearest()`, also a numeric
#'	vector or matrix of embeddings.
#' @param y for `get_sims()`, a named list. Each item is a word, whose embedding is
#'	looked up in each layer, or a numeric vector that is the same for all layers. For
#'	`method = "anchored"`, it is a list of two of these, `pos` and `neg`.
#'
#'	For `align_embeddings()`, what to align the layers to: the name or number of a layer,
#'	a matrix of embeddings, or another model. If the other model has several layers,
#'	their average is used. By default, the layers are aligned to their common average.
#'
#'	For `total_dist()` and `average_sim()`, another model or a matrix of embeddings. By
#'	default, each layer is compared with the one before it.
#' @param matching (optional) a named character vector specifying a one-to-one matching
#'	between words of `x` (names) and `y` (values)
#' @param drop logical. If `TRUE` (the default), a single word gives a vector, or a
#'	matrix with one row per layer if there are several layers.
#' @param .keep_missing logical. Should words that are not in the model be returned as
#'	`NA`? By default, they are ignored.
#' @param top_n,method,each,include_self,decreasing,tidy_output,average,se see the
#'	function of the same name in embedplyr
#' @param get_sims logical. Output similarity scores instead of embeddings? By default,
#'	`TRUE` for several layers and `FALSE` for one.
#' @param max_iter integer. The maximum number of rounds for finding the common average.
#' @param tol numeric. The search for the common average stops when the fit improves
#'	by less than this proportion.
#' @param ... passed to the embedplyr function
#'
#' @details
#' If a model has only one layer, or `layer` picks only one, the result is the same as for
#' an embeddings object in embedplyr. `align_embeddings()` and `normalize_rows()` always
#' return a model.
#'
#' `embed_docs()` and `embed_tokens()` do not accept models. Use
#' `as.embeddings(model, layer)` for these.
#'
#' ## Alignment
#'
#' Each layer is aligned by orthogonal Procrustes (Schönemann, 1966). The common average is
#' found by generalized Procrustes analysis (Gower, 1975): the layers are aligned to their
#' average, a new average is computed, and so on until it is stable. Only rotations and
#' reflections are used, so similarities and distances within a layer do not change.
#' Context embeddings are rotated along with the word embeddings.
#'
#' Long vectors count for more. If the dimensions are to be weighted (see `eig` in
#' [train_svd()]), do this before aligning. Afterwards the original dimensions are mixed,
#' so `singular_values` are removed. Words with missing values in any layer, and words that
#' are not in `y`, are left out when computing the rotations.
#'
#' Aligning needs memory for about three times the size of the model.
#'
#' `total_dist()` and `average_sim()` compare vectors directly, so they are only
#' meaningful between layers that are aligned.
#'
#' @return For several layers:
#' * `as.embeddings()`: an embeddings object. `layer` must pick one layer.
#' * `emb()`: for one word, an embeddings object with one row per layer. For several, a 3D
#'   array: word x dimension x layer.
#' * `get_sims()`: a tibble with the columns `layer`, `doc_id`, and one for each item of `y`
#' * `find_nearest()`: a tibble with the columns `layer`, `doc_id` and the similarity, or
#'   a list with one for each word if `each = TRUE`. With `get_sims = FALSE`, a list with the
#'   result for each layer.
#' * `sim_matrix()`: a list with the result for each layer. With `tidy_output = TRUE`, one
#'   tibble with the column `layer`.
#' * `normalize_rows()` and `align_embeddings()`: a model
#' * `total_dist()` and `average_sim()`: a tibble with the columns `layer`, `compared_to`,
#'   `value`, and `se` if requested
#'
#' @references
#' Gower, J. C. (1975). Generalized Procrustes analysis. Psychometrika, 40(1), 33–51.
#' https://doi.org/10.1007/BF02291478
#'
#' Schönemann, P. H. (1966). A generalized solution of the orthogonal Procrustes
#' problem. Psychometrika, 31(1), 1–10. https://doi.org/10.1007/BF02289451
#'
#' @examplesIf utils::packageVersion("embedplyr") >= "0.4.0"
#' library(embedplyr)
#' new_model <- function() matrix(rnorm(12), 4, 3, dimnames = list(letters[1:4]))
#' left <- stack_embeddings(list(before = new_model(), after = new_model()))
#' right <- stack_embeddings(list(before = new_model(), after = new_model()))
#'
#' left <- align_embeddings(left)
#' right <- align_embeddings(right, left)
#'
#' emb(left, "a")
#' get_sims(left, list(b = "b"))
#' total_dist(left, right)
#' total_dist(left)
#' @name embedplyr-methods
NULL

# Calls to embedplyr's generics. These are functions so that embedplyr is only needed
# once a method runs.
as_emb <- function(m) embedplyr::as.embeddings(m, rowname_repair = FALSE)

# Apply f(matrix, position) to each layer. If there is only one, return its result.
# Otherwise combine the resulting tibbles, or return a named list.
by_layer <- function(x, layer, f, bind = TRUE) {
	layers <- find_layers(x, layer)
	if (length(layers) == 1) return(f(as_emb(layer_matrix(x$word_embeddings, layers)), layers))
	out <- lapply(layers, function(k) f(as_emb(layer_matrix(x$word_embeddings, k)), k))
	names(out) <- layer_names(x)[layers]
	if (bind) bind_layers(out) else out
}

bind_layers <- function(tables) {
	columns <- names(tables[[1]])
	out <- lapply(columns, function(column) unlist(lapply(tables, `[[`, column), use.names = FALSE))
	names(out) <- columns
	layer <- rep(names(tables), vapply(tables, nrow, 1L))
	tibble::as_tibble(c(list(layer = layer), out))
}

# Replace words by their embeddings in one layer
look_up <- function(item, m) {
	if (is.list(item)) return(lapply(item, look_up, m))
	if (!is.character(item)) return(item)
	if (length(item) != 1) stop("Each item of `y` must be one word or a numeric vector.")
	row <- last_match(item, rownames(m))
	if (is.na(row)) stop("\"", item, "\" is not in the model.")
	unclass(m)[row, ]
}

# As in embedplyr, the last match counts if row names are duplicated
last_match <- function(words, rows) length(rows) + 1L - match(words, rev(rows))

#' @rdname embedplyr-methods
#' @exportS3Method embedplyr::as.embeddings
as.embeddings.embedding_model <- function(x, layer = NULL, ...) {
	layers <- find_layers(x, layer)
	if (length(layers) != 1) stop("The model has ", n_layers(x), " layers. Pick one with `layer`.")
	x <- with_word_embeddings(x)
	embedplyr::as.embeddings(layer_matrix(x$word_embeddings, layers), ...)
}

#' @rdname embedplyr-methods
#' @exportS3Method embedplyr::emb
emb.embedding_model <- function(x, newdata, drop = TRUE, .keep_missing = FALSE, layer = NULL, ...) {
	rlang::check_dots_empty()
	layers <- find_layers(x, layer)
	if (is.null(x$word_embeddings) && inherits(x, "dynamic_embeddings")) {
		found <- unique(newdata[newdata %in% rownames(x$fcm)])
		if (length(found) == 0) found <- rownames(x$fcm)[1]
		x <- with_word_embeddings(x, found)
	}
	x <- with_word_embeddings(x)
	if (length(layers) == 1) {
		return(embedplyr::emb(as_emb(layer_matrix(x$word_embeddings, layers)), newdata, drop = drop, .keep_missing = .keep_missing))
	}
	if (any(zchars <- !nzchar(newdata))) {
		warning(sprintf('Replacing %d empty strings with " ".', sum(zchars)))
		newdata[zchars] <- " "
	}
	rows <- last_match(newdata, rownames(x$word_embeddings))
	if (anyNA(rows)) {
		warning(sprintf("%d items in `newdata` are not present in the model.", sum(is.na(rows))))
	}
	if (!.keep_missing) {
		newdata <- newdata[!is.na(rows)]
		rows <- rows[!is.na(rows)]
	}
	out <- x$word_embeddings[rows, , layers, drop = FALSE]
	dimnames(out) <- list(newdata, colnames(x$word_embeddings), layer_names(x)[layers])
	if (!drop) return(out)
	if (length(rows) == 0) return(numeric())
	if (length(rows) == 1) return(as_emb(t(matrix(out, ncol(out), length(layers), dimnames = dimnames(out)[2:3]))))
	out
}

#' @rdname embedplyr-methods
#' @exportS3Method embedplyr::get_sims
get_sims.embedding_model <- function(x, y, method = c("cosine", "cosine_squished", "euclidean", "minkowski", "dot_prod", "anchored"), ..., layer = NULL) {
	x <- with_word_embeddings(x)
	by_layer(x, layer, function(m, k) embedplyr::get_sims(m, look_up(y, m), method = method, ...))
}

#' @rdname embedplyr-methods
#' @exportS3Method embedplyr::sim_matrix
sim_matrix.embedding_model <- function(x, method = c("cosine", "cosine_squished", "euclidean", "minkowski", "dot_prod", "anchored"), ..., tidy_output = FALSE, layer = NULL) {
	x <- with_word_embeddings(x)
	by_layer(x, layer, function(m, k) embedplyr::sim_matrix(m, method = method, ..., tidy_output = tidy_output), bind = tidy_output)
}

#' @rdname embedplyr-methods
#' @exportS3Method embedplyr::find_nearest
find_nearest.embedding_model <- function(
	object, newdata, top_n = 10L,
	method = c("cosine", "euclidean", "minkowski", "dot_prod", "anchored"),
	..., each = FALSE, include_self = TRUE, decreasing = NULL, get_sims = NULL, layer = NULL
) {
	object <- with_word_embeddings(object)
	several <- length(find_layers(object, layer)) > 1
	get_sims <- get_sims %||% several
	out <- by_layer(object, layer, function(m, k) {
		embedplyr::find_nearest(m, newdata, top_n = top_n, method = method, ..., each = each,
			include_self = include_self, decreasing = decreasing, get_sims = get_sims)
	}, bind = FALSE)
	if (!several || !get_sims) return(out)
	if (!each) return(bind_tables(out))
	words <- names(out[[1]])
	tables <- lapply(seq_along(words), function(i) bind_tables(lapply(out, `[[`, i)))
	names(tables) <- words
	tables
}

# embedplyr returns NA where no word was found
bind_tables <- function(tables) {
	tables <- tables[vapply(tables, is.data.frame, NA)]
	if (length(tables) == 0) return(NA)
	bind_layers(tables)
}

#' @rdname embedplyr-methods
#' @exportS3Method embedplyr::normalize_rows
normalize_rows.embedding_model <- function(x, ..., layer = NULL) {
	x <- keep_layers(with_word_embeddings(x), layer)
	for (k in seq_len(n_layers(x))) {
		m <- embedplyr::normalize_rows(layer_matrix(x$word_embeddings, k), ...)
		if (length(dim(x$word_embeddings)) == 3) x$word_embeddings[, , k] <- m else x$word_embeddings[] <- m
	}
	x
}

#' @rdname embedplyr-methods
#' @exportS3Method embedplyr::align_embeddings
align_embeddings.embedding_model <- function(x, y = NULL, matching = NULL, max_iter = 100, tol = 1e-6, layer = NULL, ...) {
	rlang::check_dots_empty()
	x <- with_word_embeddings(x)
	# Before layers are dropped, so that `y` can be any layer
	to <- alignment_target(x, y)
	x <- keep_layers(x, layer)
	if (is.null(y) && n_layers(x) == 1) stop("The model has only one layer. Give `y` to align it to.")
	if (!is.null(matching)) {
		if (is.null(names(matching)) || is.null(y) || is.null(rownames(to))) {
			stop("`matching` must be a named character vector, and requires `y` with row names.")
		}
		to <- to[matching[matching %in% rownames(to)], , drop = FALSE]
		rownames(to) <- names(matching)[match(rownames(to), matching)]
	}
	rotations <- find_rotations(x$word_embeddings, to, max_iter = max_iter, tol = tol)
	for (type in c("word_embeddings", "context_embeddings")) {
		if (is.null(x[[type]])) next
		for (k in seq_along(rotations)) {
			m <- layer_matrix(x[[type]], k) %*% rotations[[k]]
			if (length(dim(x[[type]])) == 3) x[[type]][, , k] <- m else x[[type]][] <- m
		}
	}
	x$singular_values <- NULL
	x$training$alignment <- if (is.null(y)) {
		"common average"
	} else if (length(y) == 1 && is.null(dim(y)) && !is.list(y)) {
		paste("layer", y)
	} else if (inherits(y, "embedding_model") && n_layers(y) > 1) {
		"average of another model"
	} else {
		"other embeddings"
	}
	x
}

# What to align to, as a matrix. NULL stands for the common average.
alignment_target <- function(x, y) {
	if (is.null(y)) return(NULL)
	if (inherits(y, "embedding_model")) {
		w <- with_word_embeddings(y)$word_embeddings
		return(if (length(dim(w)) == 3) rowMeans(w, dims = 2) else w)
	}
	if (length(dim(y)) == 2) return(as.matrix(y))
	if (length(y) != 1 || !is.null(dim(y))) {
		stop("`y` must be a model, a matrix, or the name or number of one layer.")
	}
	layer_matrix(x$word_embeddings, find_layers(x, y))
}

# The rotation for each layer of w
find_rotations <- function(w, to = NULL, max_iter = 100, tol = 1e-6) {
	layers <- seq_len(if (length(dim(w)) == 3) dim(w)[3] else 1L)
	rows <- which(!is.na(rowSums(w)))
	if (!is.null(to)) {
		if (ncol(to) != ncol(w)) stop("`y` must have as many dimensions as the model: ", ncol(w), ".")
		if (!is.null(rownames(w)) && !is.null(rownames(to))) {
			to <- to[match(rownames(w), rownames(to)), , drop = FALSE]
		} else if (nrow(to) != nrow(w)) {
			stop("`y` must have as many rows as the model, or both must have row names.")
		}
		rows <- rows[!is.na(rowSums(to))[rows]]
		to <- to[rows, , drop = FALSE]
	}
	if (length(rows) == 0) stop("There are no words without missing values to align on.")
	all_rows <- length(rows) == nrow(w)
	get_layer <- function(k) {
		m <- layer_matrix(w, k)
		dimnames(m) <- NULL
		if (all_rows) m else m[rows, , drop = FALSE]
	}

	if (is.null(to)) {
		to <- get_layer(1)
		fit <- 0
		converged <- FALSE
		for (i in seq_len(max_iter)) {
			total <- 0
			for (k in layers) {
				m <- get_layer(k)
				total <- total + m %*% procrustes(m, to)
			}
			to <- total / length(layers)
			previous <- fit
			fit <- sum(to^2)
			if (fit - previous <= tol * fit) {
				converged <- TRUE
				break
			}
		}
		if (!converged) {
			warning("The common average was not stable after ", max_iter, " rounds. Try a higher `max_iter`.")
		}
	}
	lapply(layers, function(k) procrustes(get_layer(k), to))
}

#' The rotation of x that brings it closest to y
#' @noRd
procrustes <- function(x, y) {
	s <- svd(crossprod(x, y))
	tcrossprod(s$u, s$v)
}

# A model with only some of its layers
keep_layers <- function(x, layer) {
	if (is.null(layer)) return(x)
	layers <- find_layers(x, layer)
	names <- layer_names(x)[layers]
	for (type in c("word_embeddings", "context_embeddings")) {
		if (length(dim(x[[type]])) == 3) x[[type]] <- x[[type]][, , layers, drop = FALSE]
	}
	for (type in c("singular_values", "bias_i", "bias_j")) {
		if (is.matrix(x[[type]])) x[[type]] <- x[[type]][, layers, drop = FALSE]
	}
	if (!is.null(x$training$layers)) x$training$layers <- x$training$layers[names]
	x
}

#' @rdname embedplyr-methods
#' @exportS3Method embedplyr::total_dist
total_dist.embedding_model <- function(
	x, y, matching = NULL,
	method = c("euclidean", "minkowski", "cosine", "cosine_squished", "dot_prod"),
	average = FALSE, se = FALSE, ..., layer = NULL
) {
	x <- with_word_embeddings(x)
	layers <- find_layers(x, layer)
	x_layers <- layer_names(x)[layers]
	get_x <- function(k) as_emb(layer_matrix(x$word_embeddings, k))
	if (missing(y)) {
		if (length(layers) < 2) stop("The model has only one layer. Give `y` to compare it with.")
		if (is.null(x$training$alignment) && !isTRUE(x$training$method %in% c("lm", "mlm"))) {
			warning("The layers may not be aligned. If so, use align_embeddings() first.")
		}
		pairs <- data.frame(x = layers[-1], y = layers[-length(layers)])
		layer <- x_layers[-1]
		compared_to <- x_layers[-length(x_layers)]
		get_y <- get_x
	} else {
		if (!inherits(y, "embedding_model")) {
			y <- new_embedding_model(as.matrix(y))
		}
		y <- with_word_embeddings(y)
		get_y <- function(k) as_emb(layer_matrix(y$word_embeddings, k))
		if (n_layers(y) == 1) {
			pairs <- data.frame(x = layers, y = 1L)
		} else {
			pairs <- data.frame(x = layers, y = match(x_layers, layer_names(y)))
			if (all(is.na(pairs$y))) stop("x and y have no layers with the same name.")
			if (anyNA(pairs$y)) message("Comparing the ", sum(!is.na(pairs$y)), " layers that are in both models.")
			pairs <- pairs[!is.na(pairs$y), ]
		}
		layer <- layer_names(x)[pairs$x]
		compared_to <- layer_names(y)[pairs$y]
	}
	values <- lapply(seq_len(nrow(pairs)), function(i) {
		embedplyr::total_dist(get_x(pairs$x[i]), get_y(pairs$y[i]), matching = matching,
			method = method, average = average, se = se, ...)
	})
	if (length(layers) == 1) return(values[[1]])
	out <- list(layer = layer, compared_to = compared_to, value = vapply(values, as.numeric, 1))
	if (se) out$se <- vapply(values, attr, 1, "se")
	tibble::as_tibble(out)
}
