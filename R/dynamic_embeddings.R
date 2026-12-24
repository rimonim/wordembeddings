#' Models that compute embeddings on request
#'
#' `dynamic_embeddings` is a kind of [embedding_model] that contains what is needed to
#' compute word embeddings when they are requested, for example with `embedplyr::emb()`.
#' This avoids maintaining too bulky a model object. These objects are generally
#' produced by [train_lm()] and [train_mlm()] rather than being constructed directly.
#'
#' @param fcm a [Quanteda fcm][quanteda::fcm] or similar 2D matrix-like or 3D
#'	array-like object
#' @param context_embeddings a matrix or array with the same number of rows as `fcm`
#'	has columns
#' @param word_embeddings a matrix or array with the same number of rows as `fcm`. If
#'	`NULL`, word embeddings are computed on request.
#' @param control a list of control parameters created by `dynamic_embeddings_control()`
#' @param fcm_weight (optional) weights for the regression, of the same dimensions as `fcm`
#' @param training a record of how the model was trained. See [embedding_model].
#'
#' @export
dynamic_embeddings <- function(fcm = array(), context_embeddings = array(), word_embeddings = NULL, control = dynamic_embeddings_control(), fcm_weight = NULL, training = list()) {
	if (!is.null(word_embeddings)) {
		word_embeddings <- as.array(word_embeddings)
	}
	if (!is.null(context_embeddings)) {
		if (length(dim(context_embeddings)) == 2) {
			context_embeddings <- as.matrix(context_embeddings)
		}else{
			context_embeddings <- as.array(context_embeddings)
		}
	}

	stopifnot(
		"Unsupported fcm type: must be Quanteda fcm, sparseMatrix, matrix, 2D/3D array, or 2D/3D SparseArray" = (inherits(fcm, "sparseMatrix") || inherits(fcm, "fcm") || inherits(fcm, "SparseArray") || is.array(fcm)) && (length(dim(fcm)) %in% c(2,3)),
		"context_embeddings must have as many rows as fcm has columns" = ncol(fcm) == nrow(context_embeddings),
		"context_embeddings rownames must match fcm colnames" = is.null(colnames(fcm)) || is.null(rownames(context_embeddings)) || all(colnames(fcm) == rownames(context_embeddings))
	)

	new_embedding_model(
		word_embeddings, context_embeddings,
		fcm = fcm, fcm_weight = fcm_weight, control = control,
		training = training, class = "dynamic_embeddings"
	)
}
