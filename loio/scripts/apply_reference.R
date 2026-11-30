#!/usr/bin/env Rscript

# Apply a frozen centered reference to raw runs. This script evaluates only
# pure transformation function definitions from prepare_centered.R; it never
# executes source fitting or reads source abundance/label files.

args <- commandArgs(trailingOnly = TRUE)

get_option <- function(name, required = TRUE) {
  positions <- which(args == name)
  if (length(positions) == 0L) {
    if (required) stop("Missing required option ", name)
    return(NULL)
  }
  if (length(positions) != 1L) stop("Option must occur once: ", name)
  position <- positions[[1]]
  if (position == length(args) || startsWith(args[position + 1L], "--")) {
    stop("Missing value for ", name)
  }
  args[position + 1L]
}

script_dir <- dirname(normalizePath(sub("^--file=", "", commandArgs(FALSE)[grepl("^--file=", commandArgs(FALSE))][1])))
definition_file <- normalizePath(
  file.path(script_dir, "prepare_centered.R"), mustWork = TRUE
)
reference_path <- normalizePath(get_option("--reference"), mustWork = TRUE)
input_path <- normalizePath(get_option("--input"), mustWork = TRUE)
output_path <- normalizePath(get_option("--output"), mustWork = FALSE)

required_functions <- c(
  "read_log_abundance",
  "align_anchors",
  "center_runs",
  "transform_normalized",
  "transform_batch"
)
expressions <- parse(definition_file, keep.source = FALSE)
definition_environment <- new.env(parent = globalenv())

for (function_name in required_functions) {
  matches <- vapply(expressions, function(expression) {
    is.call(expression) && length(expression) >= 3L &&
      identical(expression[[1]], as.name("<-")) &&
      identical(expression[[2]], as.name(function_name)) &&
      is.call(expression[[3]]) &&
      identical(expression[[3]][[1]], as.name("function"))
  }, logical(1))
  if (sum(matches) != 1L) {
    stop("Could not uniquely extract pure function ", function_name)
  }
  eval(expressions[[which(matches)]], envir = definition_environment)
}
if (!all(vapply(required_functions, function(name) {
  is.function(get(name, envir = definition_environment, inherits = FALSE))
}, logical(1)))) {
  stop("A required transformation function was not loaded")
}

reference <- readRDS(reference_path)
required_reference_names <- c(
  "anchors", "panel", "feature_columns", "lower", "upper", "counts",
  "normalization"
)
if (!identical(names(reference), required_reference_names)) {
  stop("Frozen reference schema mismatch")
}
if (length(reference$anchors) == 0L || anyDuplicated(reference$anchors) ||
    length(reference$panel) == 0L || anyDuplicated(reference$panel) ||
    anyNA(match(reference$panel, reference$anchors)) ||
    length(reference$lower) != length(reference$panel) ||
    length(reference$upper) != length(reference$panel) ||
    length(reference$counts) != length(reference$panel) ||
    any(!is.finite(reference$lower)) || any(!is.finite(reference$upper)) ||
    any(reference$lower > reference$upper)) {
  stop("Frozen reference contents are invalid")
}
expected_columns <- c(
  paste0("clean_missing__", reference$panel),
  paste0("raw_missing__", reference$panel)
)
if (!identical(reference$feature_columns, expected_columns)) {
  stop("Frozen reference feature columns do not match its panel")
}
normalization <- reference$normalization
if (!is.list(normalization) ||
    !identical(normalization$method,
               "per-run median of finite log2(x+1) anchor values") ||
    !isTRUE(normalization$anchors_source_only) ||
    !isTRUE(normalization$zeros_are_observed_and_included) ||
    !identical(normalization$all_na_applied_center, 0) ||
    !identical(normalization$query_batch_statistics_used, FALSE)) {
  stop("Frozen reference does not declare the centered single-run transform")
}

read_log_abundance <- get(
  "read_log_abundance", envir = definition_environment, inherits = FALSE
)
transform_batch <- get(
  "transform_batch", envir = definition_environment, inherits = FALSE
)
log_values <- read_log_abundance(input_path)
if (ncol(log_values) < 1L) stop("Input must contain at least one run")
transformed <- transform_batch(log_values, reference)
features <- transformed$features
if (nrow(features) != ncol(log_values) ||
    !identical(rownames(features), colnames(log_values)) ||
    !identical(colnames(features), reference$feature_columns) ||
    any(!features %in% c(0L, 1L))) {
  stop("Frozen transformation produced an invalid feature matrix")
}

dir.create(dirname(output_path), recursive = TRUE, showWarnings = FALSE)
write.csv(features, output_path, quote = TRUE)
