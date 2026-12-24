words <- paste0("w", 1:30)

random_model <- function(n_dims = 4) {
	matrix(rnorm(length(words) * n_dims), ncol = n_dims, dimnames = list(words, NULL))
}
skip_without_embedplyr <- function() {
	skip_if_not_installed("embedplyr", "0.4.0")
	skip_if_not_installed("tibble")
}
random_rotation <- function(n_dims = 4) qr.Q(qr(matrix(rnorm(n_dims^2), n_dims)))

# Copies of one model, rotated at random, with noise
rotated_copies <- function(noise = 0, n = 5, base = random_model()) {
	copies <- lapply(seq_len(n), function(k) {
		m <- (base + noise * random_model()) %*% random_rotation()
		rownames(m) <- words
		m
	})
	names(copies) <- paste0("m", seq_len(n))
	stack_embeddings(copies)
}

test_fcm_stack <- function() {
	array(
		as.numeric(rpois(12 * 12 * 3, 3)), c(12, 12, 3),
		dimnames = list(words[1:12], words[1:12], c("a", "b", "c"))
	)
}

test_that("stack_embeddings() puts each model in its layer", {
	set.seed(1)
	models <- list(before = random_model(), after = random_model())
	x <- stack_embeddings(models)
	expect_s3_class(x, "embedding_model")
	expect_identical(dim(x$word_embeddings), c(30L, 4L, 2L))
	expect_identical(dimnames(x$word_embeddings), list(words, NULL, c("before", "after")))
	expect_identical(x$word_embeddings[, , "before"], models$before)
	expect_identical(x$word_embeddings[, , "after"], models$after)
	expect_null(x$context_embeddings)
})

test_that("stack_embeddings() orders words by name and keeps the first dimensions", {
	set.seed(1)
	a <- random_model()
	b <- random_model()
	x <- stack_embeddings(list(a, b[sample(30), ]), n_dims = 2, layers = c("a", "b"))
	expect_identical(x$word_embeddings[, , "b"], b[, 1:2])
	expect_identical(dim(stack_embeddings(list(a, b), n_dims = 1)$word_embeddings), c(30L, 1L, 2L))
})

test_that("stack_embeddings() accepts files and lists", {
	set.seed(1)
	models <- list(a = random_model(), b = random_model())
	files <- c(a = tempfile(), b = tempfile())
	on.exit(unlink(files))
	for (k in names(files)) saveRDS(list(vectors = models[[k]]), files[[k]])
	expect_identical(stack_embeddings(files, function(path) readRDS(path)$vectors), stack_embeddings(models))
	expect_identical(stack_embeddings(lapply(models, function(m) list(word_embeddings = m))), stack_embeddings(models))
})

test_that("stack_embeddings() refuses models that do not match", {
	a <- random_model()
	b <- random_model()
	rownames(b)[1] <- "other"
	expect_error(stack_embeddings(list(a, b)), "Model 2 does not have the same row names")
	expect_error(stack_embeddings(list(a, unname(a))), "row names")
	expect_error(stack_embeddings(list(x = a, y = a[, 1:3])), "Model y is 30 x 3")
	expect_error(stack_embeddings(list(a), n_dims = 5), "only 4 dimensions")
	expect_error(stack_embeddings(list(k = a, k = a)), "unique")
	expect_error(stack_embeddings("file.rds"), "must be a list")
	expect_error(stack_embeddings(list(a, list(other = 1))), "no word embeddings")
})

test_that("stacking trained models gives the same as training on a 3D FCM", {
	set.seed(1)
	fcm <- test_fcm_stack()
	models <- lapply(c(a = "a", b = "b", c = "c"), function(k) train_svd(fcm[, , k], n_dims = 3, output = "all"))
	x <- stack_embeddings(models)
	direct <- train_svd(fcm, n_dims = 3, output = "all")
	expect_equal(x, direct)
	expect_equal(dim(x$singular_values), c(3, 3))
	expect_equal(x$training$method, "svd")
	expect_null(x$training$layers)
	expect_equal(dim(stack_embeddings(models, n_dims = 2)$singular_values), c(2, 3))
	expect_equal(stack_embeddings(models, n_dims = 2)$training$settings$dims_kept, 2)
})

test_that("stack_embeddings() stores settings that differ per layer", {
	fcm <- test_fcm_stack()[, , 1]
	x <- stack_embeddings(list(p = train_svd(fcm, 3, eig = 0), q = train_svd(fcm, 3, eig = 1)))
	expect_equal(x$training$settings, list(n_dims = 3))
	expect_equal(x$training$layers$q$settings, list(eig = 1))
	expect_equal(stack_embeddings(list(random_model()), training = list(method = "other"))$training, list(method = "other"))
	expect_output(print(x), "Layers \\(2\\): p, q")
})

test_that("models record how they were trained", {
	toks <- quanteda::tokens(rep(c("the cat sat on the mat", "a dog ran to the big mat"), 5))
	counts <- wordembeddings::fcm(toks, context_spec(window = 3, weights = "linear"))
	x <- fcm_subsample(counts, count_types(toks), threshold = 0.1) |>
		fcm_pmi(context_smoothing = 0.75) |>
		train_svd(n_dims = 3, eig = 0.5)
	expect_equal(x$training$method, "svd")
	expect_equal(x$training$settings, list(n_dims = 3, eig = 0.5))
	expect_equal(x$training$context$window, 3L)
	expect_null(x$training$context$subsample)
	steps <- x$training$preprocessing
	expect_equal(vapply(steps, `[[`, "", "step"), c("fcm_subsample", "fcm_pmi"))
	expect_equal(steps[[1]]$threshold, 0.1)
	expect_equal(steps[[2]]$context_smoothing, 0.75)
	expect_output(print(x), "fcm_pmi")

	# Not known, as opposed to none
	expect_identical(train_svd(counts, 3)$training$preprocessing, list())
	expect_null(train_svd(as.matrix(counts), 3)$training$preprocessing)

	sgns <- train_sgns(toks, context_spec(window = 2), n_dims = 3, epochs = 1, verbose = FALSE, threads = 1)
	expect_s3_class(sgns, "embedding_model")
	expect_equal(sgns$training$context$window, 2L)
	expect_equal(sgns$training$settings$neg, 5)
	glove <- train_glove(counts, n_dims = 3, epochs = 1, verbose = FALSE, threads = 1)
	expect_s3_class(glove, "embedding_model")
	expect_equal(glove$training$context$window, 3L)
})

test_that("align_embeddings() recovers one model from rotated copies", {
	skip_without_embedplyr()
	set.seed(2)
	x <- rotated_copies()
	aligned <- embedplyr::align_embeddings(x)
	expect_s3_class(aligned, "embedding_model")
	expect_equal(aligned$training$alignment, "common average")
	w <- aligned$word_embeddings
	expect_gt(max(abs(x$word_embeddings[, , 1] - x$word_embeddings[, , 2])), 0.1)
	for (k in 2:5) expect_equal(w[, , k], w[, , 1])
	expect_identical(dimnames(w), dimnames(x$word_embeddings))
})

test_that("align_embeddings() keeps similarities and brings noisy layers closer", {
	skip_without_embedplyr()
	set.seed(3)
	x <- rotated_copies(noise = 0.3)
	aligned <- embedplyr::align_embeddings(x)
	for (k in 1:5) expect_equal(tcrossprod(aligned$word_embeddings[, , k]), tcrossprod(x$word_embeddings[, , k]))
	spread <- function(x) sum((x$word_embeddings - as.vector(rowMeans(x$word_embeddings, dims = 2)))^2)
	expect_lt(spread(aligned), spread(embedplyr::align_embeddings(x, 1)))
})

test_that("align_embeddings() aligns to a layer, a matrix or a model", {
	skip_without_embedplyr()
	align <- embedplyr::align_embeddings
	set.seed(4)
	x <- rotated_copies(noise = 0.1)
	w <- x$word_embeddings
	by_name <- align(x, "m2")$word_embeddings
	expect_equal(by_name[, , "m2"], w[, , "m2"])
	expect_equal(align(x, 2)$word_embeddings, by_name)
	expect_equal(align(x, w[sample(30), , "m2"])$word_embeddings, by_name)
	expect_equal(align(x, stack_embeddings(list(w[, , "m2"])))$word_embeddings, by_name)
	expect_equal(align(x, x)$word_embeddings, align(x, rowMeans(w, dims = 2))$word_embeddings)
	expect_equal(align(x, "m2", layer = "m3")$word_embeddings[, , 1], by_name[, , "m3"])
	renamed <- w[, , "m2"]
	rownames(renamed) <- paste0("other", 1:30)
	expect_equal(align(x, renamed, matching = setNames(rownames(renamed), words))$word_embeddings, by_name)
	expect_error(align(x, "m9"), "no layer m9")
	expect_error(align(x, random_model(3)), "as many dimensions")
	expect_error(align(stack_embeddings(list(random_model()))), "only one layer")
	# The same rotation as for two embeddings objects
	expected <- align(embedplyr::as.embeddings(w[, , 3]), embedplyr::as.embeddings(w[, , 2]))
	expect_equal(unname(by_name[, , 3]), unname(as.matrix(expected)))
})

test_that("align_embeddings() rotates context embeddings too", {
	skip_without_embedplyr()
	set.seed(5)
	x <- train_svd(test_fcm_stack(), n_dims = 3, eig = 0.5, output = "all")
	aligned <- embedplyr::align_embeddings(x)
	for (k in 1:3) {
		expect_equal(
			tcrossprod(aligned$word_embeddings[, , k], aligned$context_embeddings[, , k]),
			tcrossprod(x$word_embeddings[, , k], x$context_embeddings[, , k])
		)
	}
	expect_null(aligned$singular_values)
})

test_that("align_embeddings() handles missing words, words of zeros and one dimension", {
	skip_without_embedplyr()
	set.seed(6)
	x <- rotated_copies()
	x$word_embeddings["w1", , 2] <- NA
	x$word_embeddings["w2", , ] <- 0
	w <- embedplyr::align_embeddings(x)$word_embeddings
	expect_equal(w[-1, , 2], w[-1, , 1])
	expect_true(all(is.na(w["w1", , 2])))
	expect_false(anyNA(w["w1", , 1]))
	one <- stack_embeddings(list(random_model(1), random_model(1)))
	expect_identical(dim(embedplyr::align_embeddings(one)$word_embeddings), c(30L, 1L, 2L))
})

test_that("a model with one layer behaves like an embeddings object", {
	skip_without_embedplyr()
	set.seed(7)
	m <- random_model()
	other <- random_model()
	e <- embedplyr::as.embeddings(m)
	two <- stack_embeddings(list(a = m, b = other))
	y <- list(sim = m["w3", ])
	for (x in list(stack_embeddings(list(m)), new_embedding_model(m))) {
		expect_equal(as.matrix(embedplyr::as.embeddings(x)), as.matrix(e))
		expect_equal(embedplyr::emb(x, "w1"), embedplyr::emb(e, "w1"))
		expect_equal(as.matrix(embedplyr::emb(x, c("w1", "w2"))), as.matrix(embedplyr::emb(e, c("w1", "w2"))))
		expect_equal(embedplyr::get_sims(x, y), embedplyr::get_sims(e, y))
		expect_equal(embedplyr::sim_matrix(x), embedplyr::sim_matrix(e), ignore_attr = TRUE)
		expect_equal(as.matrix(embedplyr::find_nearest(x, "w1", 3)), as.matrix(embedplyr::find_nearest(e, "w1", 3)))
		expect_equal(embedplyr::total_dist(x, other), embedplyr::total_dist(e, embedplyr::as.embeddings(other)))
		expect_equal(embedplyr::average_sim(x, other), embedplyr::average_sim(e, embedplyr::as.embeddings(other)))
	}
	expect_equal(embedplyr::emb(two, "w1", layer = "a"), embedplyr::emb(e, "w1"))
	expect_equal(embedplyr::get_sims(two, y, layer = "a"), embedplyr::get_sims(e, y))
	expect_error(embedplyr::as.embeddings(two), "2 layers")
	expect_equal(as.matrix(embedplyr::as.embeddings(two, "b")), other, ignore_attr = TRUE)
})

test_that("emb() looks words up in several layers", {
	skip_without_embedplyr()
	set.seed(8)
	x <- rotated_copies(noise = 0.2)
	w <- x$word_embeddings
	one <- embedplyr::emb(x, "w3")
	expect_equal(unname(as.matrix(one)), unname(t(w["w3", , ])))
	expect_equal(rownames(one), paste0("m", 1:5))
	expect_equal(embedplyr::emb(x, c("w3", "w1"), layer = c("m2", "m4")), w[c("w3", "w1"), , c("m2", "m4")])
	expect_warning(kept <- embedplyr::emb(x, c("w3", "zz"), .keep_missing = TRUE), "not present")
	expect_true(all(is.na(kept["zz", , ])))
	expect_equal(kept["w3", , ], w["w3", , ])
	expect_warning(found <- embedplyr::emb(x, c("w3", "zz"), drop = FALSE), "not present")
	expect_equal(dim(found), c(1, 4, 5))
	expect_warning(none <- embedplyr::emb(x, "zz"), "not present")
	expect_equal(none, numeric())
	expect_error(embedplyr::emb(x, "w3", typo = 1))
})

test_that("similarities are computed in each layer", {
	skip_without_embedplyr()
	set.seed(9)
	x <- rotated_copies(noise = 0.2)
	in_layer <- function(k) embedplyr::as.embeddings(x, k)
	fixed <- rnorm(4)
	sims <- embedplyr::get_sims(x, list(word = "w3", fixed = fixed))
	expect_equal(names(sims), c("layer", "doc_id", "word", "fixed"))
	expect_equal(nrow(sims), 150)
	m2 <- embedplyr::get_sims(in_layer("m2"), list(word = x$word_embeddings["w3", , "m2"], fixed = fixed))
	expect_equal(sims[sims$layer == "m2", -1], m2)
	anchored <- embedplyr::get_sims(x, list(a = list(pos = "w1", neg = "w2")), method = "anchored")
	expect_equal(anchored$a[anchored$layer == "m1" & anchored$doc_id %in% c("w1", "w2")], c(1, 0))
	expect_error(embedplyr::get_sims(x, list(a = "zz")), "not in the model")

	nearest <- embedplyr::find_nearest(x, "w3", 4)
	expect_equal(names(nearest), c("layer", "doc_id", "cosine"))
	expect_equal(nearest$doc_id[nearest$layer == "m2"], rownames(embedplyr::find_nearest(in_layer("m2"), "w3", 4)))
	each <- embedplyr::find_nearest(x, c("w3", "w4"), 4, each = TRUE)
	expect_equal(names(each), c("w3", "w4"))
	expect_equal(each$w3, nearest)
	expect_equal(names(embedplyr::find_nearest(x, "w3", 4, get_sims = FALSE)), paste0("m", 1:5))

	tidy <- embedplyr::sim_matrix(x, tidy_output = TRUE)
	expect_equal(nrow(tidy), 5 * 30 * 29 / 2)
	expect_equal(names(tidy)[1], "layer")
	expect_equal(embedplyr::sim_matrix(x)$m2, embedplyr::sim_matrix(in_layer("m2")))
	expect_equal(rowSums(embedplyr::normalize_rows(x)$word_embeddings^2, dims = 1), rep(5, 30), ignore_attr = TRUE)
})

test_that("total_dist() compares models and consecutive layers", {
	skip_without_embedplyr()
	set.seed(10)
	x <- embedplyr::align_embeddings(rotated_copies(noise = 0.2))
	y <- embedplyr::align_embeddings(rotated_copies(noise = 0.2), x)
	in_layer <- embedplyr::as.embeddings
	d <- embedplyr::total_dist(x, y)
	expect_equal(names(d), c("layer", "compared_to", "value"))
	expect_equal(d$value[3], embedplyr::total_dist(in_layer(x, 3), in_layer(y, 3)))
	over_time <- embedplyr::total_dist(x)
	expect_equal(over_time$layer, paste0("m", 2:5))
	expect_equal(over_time$compared_to, paste0("m", 1:4))
	expect_equal(over_time$value[2], embedplyr::total_dist(in_layer(x, 3), in_layer(x, 2)))
	sims <- embedplyr::average_sim(x, se = TRUE)
	expect_equal(sims$value[1], as.numeric(embedplyr::average_sim(in_layer(x, 2), in_layer(x, 1))))
	expect_false(anyNA(sims$se))
	expect_equal(nrow(embedplyr::average_sim(x, y, layer = c("m1", "m4"))), 2)
	expect_warning(embedplyr::total_dist(rotated_copies()), "may not be aligned")
	expect_message(some <- embedplyr::total_dist(x, keep_layers(y, c("m5", "m2"))), "2 layers")
	expect_equal(some, d[c(2, 5), ])
})

test_that("train_svd() trains one model per layer of a 3D FCM", {
	set.seed(7)
	dense <- test_fcm_stack()
	x <- train_svd(dense, n_dims = 3, eig = 0.5, output = "all")
	expect_identical(dim(x$word_embeddings), c(12L, 3L, 3L))
	expect_identical(dimnames(x$word_embeddings), list(words[1:12], NULL, c("a", "b", "c")))
	one <- train_svd(dense[, , "b"], n_dims = 3, eig = 0.5, output = "all")
	expect_equal(abs(x$word_embeddings[, , "b"]), abs(one$word_embeddings))
	expect_equal(abs(x$context_embeddings[, , "b"]), abs(one$context_embeddings))
	expect_null(train_svd(dense, n_dims = 3)$context_embeddings)

	sparse <- as(dense, "SVT_SparseArray")
	expect_equal(abs(train_svd(sparse, n_dims = 3)$word_embeddings), abs(train_svd(dense, n_dims = 3)$word_embeddings))
	expect_identical(dim(train_svd(fcm_pmi(sparse), n_dims = 3)$word_embeddings), c(12L, 3L, 3L))
	expect_identical(dim(train_svd_context(dense, n_dims = 3)), c(12L, 3L, 3L))
})

test_that("train_lm() fits each layer of a 3D FCM", {
	set.seed(8)
	fcm <- test_fcm_stack()
	context <- matrix(rnorm(24), 12, dimnames = list(words[1:12], c("d1", "d2")))
	capture.output({
		x <- train_lm(fcm, context_embeddings = context, dynamic = FALSE)
		one <- train_lm(fcm[, , "b"], context_embeddings = context, dynamic = FALSE)
		dynamic <- train_lm(fcm, context_embeddings = context)
	})
	expect_equal(x$word_embeddings[, , "b"], one$word_embeddings)
	expect_output(print(dynamic), "computed on request")
	expect_equal(x$training$method, "lm")

	weight <- array(runif(length(fcm)), dim(fcm))
	capture.output({
		weighted <- train_lm(fcm, weight, context_embeddings = context, dynamic = FALSE)
		dynamic_weighted <- train_lm(fcm, weight, context_embeddings = context)
	})
	skip_without_embedplyr()
	expect_equal(embedplyr::emb(dynamic, c("w5", "w2")), x$word_embeddings[c("w5", "w2"), , ])
	expect_equal(embedplyr::emb(dynamic, "w2", layer = "b"), x$word_embeddings["w2", , "b"])
	expect_equal(embedplyr::emb(dynamic_weighted, c("w5", "w2")), weighted$word_embeddings[c("w5", "w2"), , ])
	expect_equal(embedplyr::get_sims(dynamic, list(w1 = "w1")), embedplyr::get_sims(x, list(w1 = "w1")))
})

test_that("train_mlm() keeps communities and dimensions apart", {
	skip_if_not_installed("mgcv")
	skip_if_not_installed("stringr")
	skip_on_os("windows")
	set.seed(9)
	# Counts that follow exactly from known vectors, plus a little noise
	context <- matrix(rnorm(80), 40, dimnames = list(paste0("c", 1:40), c("d1", "d2")))
	truth <- array(rnorm(3 * 2 * 4), c(3, 2, 4), dimnames = list(words[1:3], c("d1", "d2"), letters[1:4]))
	fcm <- array(0, c(3, 40, 4), dimnames = list(words[1:3], rownames(context), letters[1:4]))
	for (k in 1:4) fcm[, , k] <- truth[, , k] %*% t(context) + rnorm(120, sd = 0.01)
	capture.output(x <- fit_word_embeddings_mlm(fcm, context_embeddings = context))
	expect_identical(dimnames(x), dimnames(truth))
	expect_equal(x, truth, tolerance = 0.05)
})
