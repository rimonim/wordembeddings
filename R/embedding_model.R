#' Trained Models
#'
#' Every `train_` function returns an `embedding_model`: a list with the embeddings
#' and a record of how they were trained. A model can have several layers, such as
#' time periods or communities, that share the same words.
#'
#' @details
#' A model is a list with these elements:
#'
#' * `word_embeddings`: a matrix (word x dimension), or a 3D array (word x dimension x
#'   layer) if the model has several layers. `NULL` if not requested.
#' * `context_embeddings`: the same for context words.
#' * `training`: how the model was trained. A list with the elements `method`,
#'   `settings` (arguments of the `train_` function), `context` (the [context_spec()]),
#'   `preprocessing` (steps applied to the co-occurrence matrix, in order), `version` (of
#'   wordembeddings) and, after aligning, `alignment`. Whatever is not known is left out.
#' * Further elements that depend on the method, such as `singular_values` from
#'   [train_svd()] and `bias_i` from [train_glove()].
#'
#' `context` and `preprocessing` are known if the co-occurrence matrix comes from
#' [fcm()] and was changed only with the functions [fcm_subsample()], [fcm_pmi()],
#' [fcm_smooth()], [fcm_log()] and [fcm_positive()]. Other operations, such as adding two
#' matrices, may drop the record.
#'
#' With the embedplyr package, models can be used directly in functions such as
#' `emb()`, `get_sims()` and `align_embeddings()`. See [embedplyr-methods].
#'
#' @seealso [stack_embeddings()] to combine separately trained models
#' @name embedding_model
NULL

new_embedding_model <- function(word_embeddings = NULL, context_embeddings = NULL, ..., training = list(), class = NULL) {
	structure(
		c(
			list(word_embeddings = word_embeddings, context_embeddings = context_embeddings),
			list(...),
			list(training = training)
		),
		class = c(class, "embedding_model")
	)
}

#' @method print embedding_model
#' @export
print.embedding_model <- function(x, ...) {
	on_request <- is.null(x$word_embeddings) && !is.null(x$fcm)
	w <- x$word_embeddings %||% x$context_embeddings
	size <- paste0(
		format(nrow(if (on_request) x$fcm else w), big.mark = ","),
		if (is.null(x$word_embeddings) && !on_request) " context words" else " words",
		" x ", ncol(w), " dimensions", if (on_request) ", computed on request"
	)
	cat("<embedding_model> ", size, "\n", sep = "")
	layers <- layer_names(x)
	if (length(layers) > 1) {
		shown <- if (length(layers) > 6) c(layers[1:3], "...", layers[length(layers)]) else layers
		cat("Layers (", length(layers), "): ", paste(shown, collapse = ", "), "\n", sep = "")
	}
	brief <- function(settings) {
		settings <- Filter(function(s) is.atomic(s) && length(s) %in% 1:2, unclass(settings))
		paste(names(settings), vapply(settings, paste, "", collapse = "/"), sep = " = ", collapse = ", ")
	}
	training <- x$training
	if (!is.null(training$method)) cat("Method: ", training$method, "\n", sep = "")
	if (length(training$settings)) cat("Settings: ", brief(training$settings), "\n", sep = "")
	if (!is.null(training$context)) cat("Context: ", brief(training$context), "\n", sep = "")
	for (step in training$preprocessing) {
		cat("Preprocessing: ", step$step, "(", brief(step[names(step) != "step"]), ")\n", sep = "")
	}
	if (is.null(training$preprocessing) && !is.null(training$method)) cat("Preprocessing: unknown\n")
	if (!is.null(training$alignment)) cat("Aligned to: ", training$alignment, "\n", sep = "")
	if (!is.null(training$layers)) cat("Some settings differ between layers: see x$training$layers\n")
	invisible(x)
}

# Layers -----------------------------------------------------------------------

# What determines the layers. A dynamic model can use the same context embeddings for
# all layers of its FCM.
layer_source <- function(x) x$word_embeddings %||% x$fcm %||% x$context_embeddings

n_layers <- function(x) {
	size <- dim(layer_source(x))
	if (length(size) == 3) size[3] else 1L
}

layer_names <- function(x) {
	w <- layer_source(x)
	(if (length(dim(w)) == 3) dimnames(w)[[3]]) %||% as.character(seq_len(n_layers(x)))
}

# Positions of the requested layers
find_layers <- function(x, layer = NULL) {
	if (is.null(layer)) return(seq_len(n_layers(x)))
	k <- if (is.numeric(layer)) match(layer, seq_len(n_layers(x))) else match(layer, layer_names(x))
	if (length(layer) == 0) stop("`layer` is empty.")
	if (anyNA(k)) stop("The model has no layer ", paste(layer[is.na(k)], collapse = ", "), ".")
	k
}

# One layer as a matrix, also if there is only one word or dimension
layer_matrix <- function(w, k) {
	if (length(dim(w)) == 2) return(w)
	matrix(w[, , k], nrow(w), ncol(w), dimnames = if (!is.null(dimnames(w))) dimnames(w)[1:2])
}

# Compute the word embeddings of a dynamic model, if that has not been done yet
with_word_embeddings <- function(x, words = NULL) {
	if (!is.null(x$word_embeddings)) return(x)
	if (!inherits(x, "dynamic_embeddings")) {
		stop("The model has no word embeddings. Train it with output = \"word_embeddings\" or \"all\".")
	}
	fcm <- x$fcm
	if (!is.null(words)) {
		fcm <- if (length(dim(fcm)) == 3) fcm[words, , , drop = FALSE] else fcm[words, , drop = FALSE]
	}
	weight <- x$fcm_weight
	if (!is.null(weight) && !is.null(words)) {
		rows <- match(words, rownames(x$fcm))
		weight <- if (length(dim(weight)) == 3) weight[rows, , , drop = FALSE] else weight[rows, , drop = FALSE]
	}
	fit <- if (identical(x$training$method, "mlm")) fit_word_embeddings_mlm else fit_word_embeddings_lm
	x$word_embeddings <- fit(fcm = fcm, fcm_weight = weight, context_embeddings = x$context_embeddings, control = x$control)
	x
}

# Training record ----------------------------------------------------------------

# fcm() and the fcm_ functions keep a record in the metadata of quanteda's fcm class
get_fcm_record <- function(fcm) {
	if (quanteda::is.fcm(fcm)) fcm@meta$user$wordembeddings
}

set_fcm_record <- function(fcm, record) {
	if (!is.null(record) && quanteda::is.fcm(fcm)) fcm@meta$user$wordembeddings <- record
	fcm
}

# Add a step to the record of `from`, if it has one, and store it in `fcm`
add_fcm_step <- function(fcm, from, step, ...) {
	record <- get_fcm_record(from)
	if (is.null(record)) return(fcm)
	record$preprocessing <- c(record$preprocessing, list(c(list(step = step), list(...))))
	set_fcm_record(fcm, record)
}

training_record <- function(method, settings = list(), fcm = NULL, context = NULL, preprocessing = NULL) {
	record <- if (!is.null(fcm)) get_fcm_record(fcm)
	out <- list(
		method = method,
		settings = Filter(Negate(is.null), settings),
		context = context %||% record$context,
		preprocessing = preprocessing %||% record$preprocessing,
		version = as.character(utils::packageVersion("wordembeddings"))
	)
	Filter(Negate(is.null), out)
}

# Combine the records of several models. What they share is stored once, and the rest
# in the element `layers`.
merge_training <- function(records, models) {
	if (all(lengths(records) == 0)) return(list())
	same <- function(items) all(vapply(items[-1], identical, NA, items[[1]]))
	shared <- list()
	differing <- rep(list(list()), length(records))
	for (part in unique(unlist(lapply(records, names)))) {
		values <- lapply(records, `[[`, part)
		if (same(values)) {
			shared[[part]] <- values[[1]]
		} else if (part == "settings") {
			for (setting in unique(unlist(lapply(values, names)))) {
				v <- lapply(values, `[[`, setting)
				if (same(v)) {
					shared$settings[[setting]] <- v[[1]]
				} else {
					for (k in seq_along(records)) differing[[k]]$settings[[setting]] <- v[[k]]
				}
			}
		} else {
			for (k in seq_along(records)) differing[[k]][[part]] <- values[[k]]
		}
	}
	if (any(lengths(differing) > 0)) {
		names(differing) <- models
		shared$layers <- differing
	}
	shared
}
