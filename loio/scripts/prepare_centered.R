#!/usr/bin/env Rscript

# Source-only per-run median centering followed by the original DDA outlier
# function. Query runs are transformed independently with a frozen source panel
# and source reference; query labels are never read.

args <- commandArgs(trailingOnly = TRUE)

get_option <- function(name, default = NULL, required = FALSE) {
  positions <- which(args == name)
  if (length(positions) == 0L) {
    if (required) stop("Missing required option ", name)
    return(default)
  }
  if (length(positions) != 1L) stop("Option must occur once: ", name)
  position <- positions[[1]]
  if (position == length(args) || startsWith(args[position + 1L], "--")) {
    stop("Missing value for ", name)
  }
  args[position + 1L]
}

get_query_inputs <- function() {
  positions <- which(args == "--query-input")
  if (length(positions) < 1L || length(positions) > 2L) {
    stop("Expected one or two --query-input arguments")
  }
  values <- vapply(positions, function(position) {
    if (position == length(args) || startsWith(args[position + 1L], "--")) {
      stop("Missing value for --query-input")
    }
    args[position + 1L]
  }, character(1))
  paths <- vapply(values, normalizePath, character(1), mustWork = TRUE)
  if (anyDuplicated(paths)) stop("Duplicate query input paths")
  unname(paths)
}

input_dir <- normalizePath(
  get_option("--input-dir", required = TRUE), mustWork = TRUE
)
output_dir <- normalizePath(
  get_option("--output-dir", required = TRUE), mustWork = FALSE
)
n_source_text <- get_option("--n-source", required = TRUE)
n_source <- suppressWarnings(as.integer(n_source_text))
if (is.na(n_source) || !(n_source %in% c(480L, 600L)) ||
    as.character(n_source) != n_source_text) {
  stop("--n-source must be exactly 480 or 600")
}
query_inputs <- get_query_inputs()

source_raw_path <- normalizePath(
  file.path(input_dir, "source_peptide_auc.csv"), mustWork = TRUE
)
source_good_path <- normalizePath(
  file.path(input_dir, "source_good_samples.csv"), mustWork = TRUE
)
abundance_inputs <- list.files(
  input_dir, pattern = "_peptide_auc\\.csv$", full.names = TRUE
)
if (length(abundance_inputs) != 1L ||
    !identical(normalizePath(abundance_inputs), source_raw_path)) {
  stop("input directory must contain only source_peptide_auc.csv as abundance input")
}
if (source_raw_path %in% query_inputs) stop("Query cannot be pooled source input")

query_instruments <- sub(
  "_peptide_auc\\.csv$", "", basename(query_inputs)
)
if (any(query_instruments == basename(query_inputs)) ||
    any(!nzchar(query_instruments)) || anyDuplicated(query_instruments)) {
  stop("Query paths must end in unique <instrument>_peptide_auc.csv names")
}

# Frozen from scripts/preprocess_dda.R at publication preparation time.
mark_row_outliers <- function(matrix, multiplier = 1.5) {
  cleaned <- t(apply(matrix, 1, function(values) {
    first_quartile <- quantile(values, 0.25, na.rm = TRUE)
    third_quartile <- quantile(values, 0.75, na.rm = TRUE)
    interval <- third_quartile - first_quartile
    lower <- first_quartile - multiplier * interval
    upper <- third_quartile + multiplier * interval
    values[values < lower | values > upper] <- NA
    values
  }))
  as.data.frame(cleaned, check.names = FALSE)
}

read_log_abundance <- function(path) {
  abundance <- read.csv(path, row.names = 1, check.names = FALSE)
  if (nrow(abundance) == 0L || ncol(abundance) == 0L ||
      anyDuplicated(rownames(abundance)) || anyDuplicated(colnames(abundance))) {
    stop("Invalid peptide/sample identifiers in ", path)
  }
  valid_column <- vapply(abundance, function(column) {
    is.numeric(column) || (is.logical(column) && all(is.na(column)))
  }, logical(1))
  if (!all(valid_column)) {
    stop("Non-numeric abundance column in ", path)
  }
  values <- as.matrix(abundance)
  storage.mode(values) <- "double"
  if (any(!is.na(values) & (!is.finite(values) | values < 0))) {
    stop("Raw abundance must be non-negative finite or NA in ", path)
  }
  colnames(values) <- gsub("_1_AUC", "", colnames(values), fixed = TRUE)
  if (anyDuplicated(colnames(values))) {
    stop("Sample IDs collide after removing _1_AUC in ", path)
  }
  log_values <- log2(values + 1)
  rownames(log_values) <- rownames(values)
  log_values
}

align_anchors <- function(log_values, anchors) {
  aligned <- matrix(
    NA_real_, nrow = length(anchors), ncol = ncol(log_values),
    dimnames = list(anchors, colnames(log_values))
  )
  positions <- match(anchors, rownames(log_values))
  present <- !is.na(positions)
  if (any(present)) {
    aligned[present, ] <- log_values[positions[present], , drop = FALSE]
  }
  aligned
}

center_runs <- function(anchor_log_values) {
  observed_counts <- colSums(!is.na(anchor_log_values))
  centers <- vapply(seq_len(ncol(anchor_log_values)), function(index) {
    values <- anchor_log_values[, index]
    if (all(is.na(values))) NA_real_ else median(values, na.rm = TRUE)
  }, numeric(1))
  applied_centers <- ifelse(is.na(centers), 0, centers)
  normalized <- sweep(anchor_log_values, 2, applied_centers, FUN = "-")
  list(
    normalized = normalized,
    centers = unname(centers),
    applied_centers = unname(applied_centers),
    observed_counts = unname(as.integer(observed_counts))
  )
}

fit_fences <- function(normalized_panel) {
  quartiles <- t(vapply(seq_len(nrow(normalized_panel)), function(index) {
    quantile(
      normalized_panel[index, ], probs = c(0.25, 0.75),
      na.rm = TRUE, type = 7, names = FALSE
    )
  }, numeric(2)))
  interval <- quartiles[, 2] - quartiles[, 1]
  list(
    lower = unname(quartiles[, 1] - 1.5 * interval),
    upper = unname(quartiles[, 2] + 1.5 * interval),
    counts = unname(as.integer(rowSums(!is.na(normalized_panel))))
  )
}

transform_normalized <- function(normalized_anchors, reference) {
  positions <- match(reference$panel, rownames(normalized_anchors))
  if (anyNA(positions)) stop("Frozen panel is absent from aligned anchors")
  values <- normalized_anchors[positions, , drop = FALSE]
  raw_missing <- is.na(values)
  clean_missing <- raw_missing |
    sweep(values, 1, reference$lower, FUN = "<") |
    sweep(values, 1, reference$upper, FUN = ">")
  features <- cbind(t(clean_missing), t(raw_missing)) * 1L
  rownames(features) <- colnames(normalized_anchors)
  colnames(features) <- reference$feature_columns
  features
}

transform_batch <- function(log_values, reference) {
  aligned <- align_anchors(log_values, reference$anchors)
  centered <- center_runs(aligned)
  list(
    features = transform_normalized(centered$normalized, reference),
    centers = centered,
    missing_anchor_count = sum(
      is.na(match(reference$anchors, rownames(log_values)))
    ),
    missing_panel_count = sum(
      is.na(match(reference$panel, rownames(log_values)))
    )
  )
}

source_log <- read_log_abundance(source_raw_path)
if (ncol(source_log) != n_source) stop("Unexpected number of source runs")
anchors <- rownames(source_log)
if (length(anchors) == 0L || anyDuplicated(anchors)) stop("Invalid source anchors")

# Source labels are first read after anchors and per-run normalization are
# source-defined. They are used only for panel filtering and output labels.
source_centered <- center_runs(source_log)
cleaned_normalized <- as.matrix(
  mark_row_outliers(source_centered$normalized, multiplier = 1.5)
)
storage.mode(cleaned_normalized) <- "double"
dimnames(cleaned_normalized) <- dimnames(source_centered$normalized)

good_samples <- read.csv(source_good_path, check.names = FALSE)[[1]]
good_samples <- gsub("_iFOT", "", as.character(good_samples), fixed = TRUE)
if (anyDuplicated(good_samples) ||
    length(setdiff(good_samples, colnames(source_log))) > 0L) {
  stop("Invalid source good-sample list")
}
good_indices <- colnames(source_log) %in% good_samples
if (!any(good_indices) || all(good_indices)) {
  stop("Source must contain both good and bad runs")
}

good_cleaned <- cleaned_normalized[, good_indices, drop = FALSE]
good_original_log <- source_log[, good_indices, drop = FALSE]
good_original_log[is.na(good_cleaned)] <- NA_real_
retained <- rowMeans(!is.na(good_cleaned)) > 0.90 &
  rowSums(good_original_log, na.rm = TRUE) != 0
if (!any(retained)) stop("No peptide passed the centered source-good filter")
panel <- anchors[retained]
panel_normalized <- source_centered$normalized[retained, , drop = FALSE]
fences <- fit_fences(panel_normalized)
if (any(fences$counts == 0L) || any(!is.finite(fences$lower)) ||
    any(!is.finite(fences$upper)) || any(fences$lower > fences$upper)) {
  stop("Invalid frozen source fence")
}
feature_columns <- c(
  paste0("clean_missing__", panel),
  paste0("raw_missing__", panel)
)
reference <- list(
  anchors = anchors,
  panel = panel,
  feature_columns = feature_columns,
  lower = fences$lower,
  upper = fences$upper,
  counts = fences$counts,
  normalization = list(
    method = "per-run median of finite log2(x+1) anchor values",
    anchors_source_only = TRUE,
    zeros_are_observed_and_included = TRUE,
    all_na_center_diagnostic = "NA",
    all_na_applied_center = 0,
    query_batch_statistics_used = FALSE
  )
)

dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
source_dir <- file.path(output_dir, "source")
query_dir <- file.path(output_dir, "queries")
dir.create(source_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(query_dir, recursive = TRUE, showWarnings = FALSE)

reference_path <- file.path(output_dir, "reference.rds")
saveRDS(reference, reference_path, version = 3)
reference <- readRDS(reference_path)
required_reference_names <- c(
  "anchors", "panel", "feature_columns", "lower", "upper", "counts",
  "normalization"
)
if (!identical(names(reference), required_reference_names)) {
  stop("Reloaded reference schema mismatch")
}

source_reconstructed <- transform_normalized(
  source_centered$normalized, reference
)
source_expected <- cbind(
  t(is.na(cleaned_normalized[retained, , drop = FALSE])),
  t(is.na(source_log[retained, , drop = FALSE]))
) * 1L
rownames(source_expected) <- colnames(source_log)
colnames(source_expected) <- feature_columns
source_reconstruction_equal <- identical(
  source_reconstructed, source_expected
)
if (!source_reconstruction_equal) {
  stop("Frozen centered reference does not reconstruct source features")
}

write.csv(
  source_reconstructed,
  file.path(source_dir, "missingness_features.csv"), quote = TRUE
)
source_labels <- data.frame(
  sample_id = colnames(source_log),
  instrument = "source",
  quantification = "DDA",
  quality_label = ifelse(good_indices, "good", "bad")
)
write.csv(
  source_labels, file.path(source_dir, "sample_labels.csv"),
  row.names = FALSE, quote = TRUE
)

old_options <- options(digits = 17)
on.exit(options(old_options), add = TRUE)
write.csv(
  data.frame(
    peptide = reference$panel, lower = reference$lower,
    upper = reference$upper, n_observed = reference$counts,
    check.names = FALSE
  ),
  file.path(output_dir, "reference.csv"), row.names = FALSE, quote = TRUE
)
write.csv(
  data.frame(
    sample_id = colnames(source_log),
    center_log2 = source_centered$centers,
    applied_center_log2 = source_centered$applied_centers,
    n_observed_anchors = source_centered$observed_counts,
    all_anchors_na = is.na(source_centered$centers),
    check.names = FALSE
  ),
  file.path(output_dir, "source_centers.csv"), row.names = FALSE, quote = TRUE
)

checks <- list(data.frame(
  role = "source", instrument = "source", n_runs = n_source,
  n_anchors = length(anchors), n_peptides = length(panel),
  missing_anchor_count = 0L, missing_panel_count = 0L,
  source_reconstruction_equal = source_reconstruction_equal,
  single_sample_transform_equal = NA,
  source_query_ids_disjoint = NA,
  check.names = FALSE
))
query_centers <- list()
all_query_ids <- character(0)

# Query files enter memory only after source fitting, reference save/reload, and
# exact source reconstruction. No query label file is accepted or read.
for (index in seq_along(query_inputs)) {
  instrument <- query_instruments[[index]]
  query_log <- read_log_abundance(query_inputs[[index]])
  if (ncol(query_log) != 120L) stop(instrument, ": expected 120 query runs")
  ids_disjoint <- length(intersect(colnames(source_log), colnames(query_log))) == 0L
  if (!ids_disjoint ||
      length(intersect(all_query_ids, colnames(query_log))) > 0L) {
    stop(instrument, ": source/query or query/query sample ID overlap")
  }
  all_query_ids <- c(all_query_ids, colnames(query_log))

  batch <- transform_batch(query_log, reference)
  single_features <- t(vapply(seq_len(ncol(query_log)), function(column) {
    one <- query_log[, column, drop = FALSE]
    as.integer(transform_batch(one, reference)$features[1, ])
  }, integer(length(reference$feature_columns))))
  rownames(single_features) <- colnames(query_log)
  colnames(single_features) <- reference$feature_columns
  single_equal <- identical(single_features, batch$features)
  if (!single_equal) stop(instrument, ": single and batch transforms differ")

  write.csv(
    batch$features, file.path(query_dir, paste0(instrument, ".csv")),
    quote = TRUE
  )
  query_centers[[index]] <- data.frame(
    instrument = instrument,
    sample_id = colnames(query_log),
    center_log2 = batch$centers$centers,
    applied_center_log2 = batch$centers$applied_centers,
    n_observed_anchors = batch$centers$observed_counts,
    all_anchors_na = is.na(batch$centers$centers),
    check.names = FALSE
  )
  checks[[length(checks) + 1L]] <- data.frame(
    role = "query", instrument = instrument, n_runs = ncol(query_log),
    n_anchors = length(reference$anchors), n_peptides = length(reference$panel),
    missing_anchor_count = batch$missing_anchor_count,
    missing_panel_count = batch$missing_panel_count,
    source_reconstruction_equal = NA,
    single_sample_transform_equal = single_equal,
    source_query_ids_disjoint = ids_disjoint,
    check.names = FALSE
  )
}

write.csv(
  do.call(rbind, query_centers), file.path(output_dir, "query_centers.csv"),
  row.names = FALSE, quote = TRUE
)
write.csv(
  do.call(rbind, checks), file.path(output_dir, "checks.csv"),
  row.names = FALSE, quote = TRUE
)

message(
  "Prepared centered source reference: source=", n_source,
  ", anchors=", length(reference$anchors),
  ", panel=", length(reference$panel),
  ", queries=", length(query_inputs)
)
