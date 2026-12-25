#' Match the feature set of an feature co-occurence matrix to given feature names
#'
#' Match the feature set of a [Quanteda fcm][quanteda::fcm] (or similar matrix-like
#' object) to a specified vector of feature names. For existing features in x for
#' which there is an exact match for an element of features, these will be included.
#' Any features in x not features will be discarded, and any feature names specified
#' in features but not found in x will be added with all zero counts.
#'
#' @param fcm a [Quanteda fcm][quanteda::fcm] or matrix-like object with row and column names
#' @param features a character vector of feature names
#' @param ... additional arguments (not used)
#'
#' @return A matrix-like object with row and column names matching the given feature names

#' @export
fcm_match <- function(fcm, features, ...) {
	UseMethod("fcm_match")
}

#' @export
fcm_match.default <- function(fcm, features, ...) {
	stopifnot(
		"fcm must have row and column names" = !(is.null(rownames(fcm)) | is.null(colnames(fcm))),
		"fcm must be a matrix or array object" = is.array(fcm) || inherits(fcm, c("SparseArray", "Matrix"))
	)

	fcm <- as(fcm, "SVT_SparseArray")

	# Add empty rows, then empty columns, for features that are missing
	for (side in 1:2) {
		missing <- setdiff(features, dimnames(fcm)[[side]])
		if (length(missing) == 0) next
		size <- dim(fcm)
		size[side] <- length(missing)
		names <- dimnames(fcm)
		names[[side]] <- missing
		empty <- SparseArray::SVT_SparseArray(dim = size, dimnames = names, type = "double")
		fcm <- S4Arrays::abind(fcm, empty, along = side)
	}

	if (length(dim(fcm)) == 3) {
		fcm[features, features, , drop = FALSE]
	} else {
		fcm[features, features, drop = FALSE]
	}
}

#' @export
fcm_match.fcm <- function(fcm, features, ...) {
	attrs <- attributes(fcm)
	fcm <- fcm_match.default(fcm, features, ...)
	fcm <- quanteda::as.fcm(as(fcm, "dgCMatrix"))
	fcm@meta <- attrs[["meta"]]
	fcm
}

#' @export
fcm_match.matrix <- function(fcm, features, ...) {
	fcm <- fcm_match.default(fcm, features, ...)
	as.matrix(fcm)
}
