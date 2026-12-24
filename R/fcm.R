#' Create a Feature Co-occurrence Matrix
#'
#' @param x A quanteda `tokens` object.
#' @param context A [context_spec] object specifying the context window configuration.
#' @param tri Logical. If TRUE, return only the upper triangle (if symmetric).
#' @param verbose Logical.
#' @param threads Integer. Number of threads to use for parallel processing. If NULL (default), uses all available cores.
#'
#' @details
#' `fcm()` returns distance-weighted counts. It does not apply the `subsample`,
#' `context_smoothing` or `target_smoothing` settings of `context`. For the same
#' effects on counts, use [fcm_subsample()] and the arguments of [fcm_pmi()].
#'
#' Counts from separate sets of documents add up to the counts of the whole, so
#' matrices made with the same `vocab` (see [context_spec()]) can be summed with `+`.
#'
#' quanteda also exports a function called `fcm()`. If both packages are attached,
#' call `wordembeddings::fcm()`.
#' @export
fcm <- function(x, 
                context,
                tri = FALSE,
                verbose = FALSE,
                threads = NULL) {
    
    # Validate and extract from context_spec
    if (!inherits(context, "context_spec")) {
      stop("context must be a context_spec object. Use context_spec() to create one.")
    }
    
    window <- context$window
    weights <- context$weights
    weights_args <- context$weights_args
    distance_metric <- context$distance_metric
    direction <- context$direction
    include_target <- context$include_target
    
    if (!inherits(x, "tokens")) stop("x must be a quanteda tokens object")
    if (isFALSE(context$clean_distance)) {
        warning("fcm() always uses clean distances; ignoring `clean_distance = FALSE`.")
    }
    
    # Handle threads
    n_threads <- -1L
    if (!is.null(threads)) {
        n_threads <- as.integer(threads)
        if (n_threads < 1) stop("threads must be a positive integer")
    }
    
    if (verbose) {
        cat("Constructing FCM...\n")
        cat(sprintf("  Window size: %d\n", window))
        cat(sprintf("  Weighting: %s\n", if(is.character(weights)) weights else "custom"))
        cat(sprintf("  Threads: %s\n", if(n_threads > 0) n_threads else "auto"))
    }
    
    # Handle weights
    weights_vec <- numeric(0)
    weights_mode <- 0L # 0: decay, 1: 1..W, 2: 0..W, 3: -W..-1,1..W, 4: -W..W
    decay_type <- "none"
    
    if (is.numeric(weights)) {
        L <- length(weights)
        if (include_target) {
             if (L == window + 1) {
                 weights_mode <- 2L
             } else if (L == 2 * window + 1) {
                 weights_mode <- 4L
             } else {
                 stop("Length of weights vector must be window+1 or 2*window+1 when include_target is TRUE")
             }
        } else {
             if (L == window) {
                 weights_mode <- 1L
             } else if (L == 2 * window) {
                 weights_mode <- 3L
             } else {
                 stop("Length of weights vector must be window or 2*window when include_target is FALSE")
             }
        }
        weights_vec <- weights
        if (distance_metric != "words") {
            warning("Custom weight vector provided; ignoring distance_metric and using token distance.")
            distance_metric <- "words"
        }
    } else if (is.character(weights)) {
        decay_type <- match.arg(weights, c("linear", "harmonic", "exponential", "power", "none"))
    } else {
        stop("weights must be a numeric vector or a decay function name")
    }
    
    # Handle direction
    forward_weight <- 1.0
    backward_weight <- 1.0
    ordered <- FALSE
    
    if (is.numeric(direction)) {
        if (direction == 1) {
            ordered <- FALSE
        } else {
            forward_weight <- direction
            ordered <- TRUE
        }
    } else {
        if (direction == "symmetric") {
            ordered <- FALSE
        } else if (direction == "forward") {
            backward_weight <- 0.0
            ordered <- TRUE
        } else if (direction == "backward") {
            forward_weight <- 0.0
            ordered <- TRUE
        } else {
            stop('direction must be "symmetric", "forward", "backward", or a numeric ratio')
        }
    }
    
    x <- .as_tokens_list(x)
    types <- quanteda::types(x)
    n_types <- length(types)
    freqs <- .type_freqs(x)
    
    # 1. Determine Vocabulary to Keep
    keep_types <- .select_types(freqs, context)
    
    # 2. Determine Widths
    type_widths <- rep(1.0, n_types)
    if (distance_metric == "characters") {
        type_widths <- nchar(types)
        # set average width to 1
        type_widths <- type_widths/weighted.mean(type_widths,w=freqs)
    } else if (distance_metric == "surprisal") {
        # Weight = -log(probability)
        total_tokens <- sum(freqs)
        probs <- unname(freqs) / total_tokens
        probs[is.na(probs) | probs == 0] <- 1.0 / total_tokens 
        type_widths <- -log(probs)
        # set average width to 1
        type_widths <- type_widths/weighted.mean(type_widths,w=probs)
    }
    
    # 3. Call C++
    # Use unclass() to get the underlying list of integer vectors
    tokens_list <- unclass(x)
    
    decay_param <- if (!is.null(weights_args$alpha)) weights_args$alpha else 1.0
    
    result <- fcm_cpp(tokens_list, type_widths, keep_types, window, weights_vec, weights_mode, include_target,
                      decay_type, decay_param, 
                      ordered, 
                      forward_weight, backward_weight, verbose, n_threads)
    
    # 4. Construct Matrix, with exactly the words in `context$vocab` if given
    out_types <- if (is.null(context$vocab)) types[keep_types] else context$vocab
    position <- match(types, out_types)
    mat <- Matrix::sparseMatrix(i = position[result$i + 1L], j = position[result$j + 1L],
                                x = result$x,
                                dims = rep(length(out_types), 2),
                                dimnames = list(out_types, out_types))
    
    # 5. Post-process
    if (!ordered) {
        # Symmetrize if not ordered
        if (tri) {
            mat <- Matrix::triu(mat)
        }
    }
    
    fcm <- quanteda::as.fcm(mat)
    fcm@meta$object$count <- "weighted"
    # Only what was used here. The rest of `context` is for train_sgns().
    context[c("subsample", "context_smoothing", "target_smoothing", "clean_distance")] <- NULL
    set_fcm_record(fcm, list(context = context, preprocessing = list()))
}
