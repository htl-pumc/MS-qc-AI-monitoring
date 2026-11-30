#!/usr/bin/env python3
"""Add diagnostic classification metrics and exploratory paired AUC inference.

The primary estimates remain the predeclared fold-mean AUC/AP results. F1 and
related classification metrics use only each fold's outer-training Youden
threshold and are labelled ``DIAGNOSTIC_TRAIN_YOUDEN_REFERENCE``. Ordinary
paired DeLong tests use pooled OOF scores and are diagnostic only: they do not
test the reported mean-fold/DDA-macro estimand and do not account for overlap
among training folds or date/technical clusters.

For the six DDA instruments, paired date-cluster bootstrap intervals preserve
the fixed fold assignment and resample the same cluster multiplicities for all
methods. These intervals and macro p values are conditional on the already
fitted OOF models; they omit model retraining, GPU trajectory, split selection,
and upstream fixed-feature uncertainty. M3 has only nine date clusters and is
reported without cluster-bootstrap p values or intervals.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.metrics import roc_curve

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
INSTRUMENTS = ["fusion2", "fusion3", "lumos1", "qe_hf3", "qe_hf4", "qe_plus", "m3"]
DDA = INSTRUMENTS[:-1]
FULL = "dual_vae_mlp"
REQUIRED = [FULL, "dual_mlp", "logistic_regression_default",
            "random_forest_default", "raw_missingness_rate",
            "logistic_regression_tuned", "random_forest_tuned"]
PRIMARY_FAMILY = ["dual_mlp", "logistic_regression_default",
                  "random_forest_default", "raw_missingness_rate",
                  "logistic_regression_tuned", "random_forest_tuned"]
CHANNEL = ["raw_vae_mlp", "clean_vae_mlp"]
CLASS_STATUS = "DIAGNOSTIC_TRAIN_YOUDEN_REFERENCE"
DELONG_STATUS = "DIAGNOSTIC_POOLED_OOF_DELONG_NONCONFIRMATORY"
BOOT_STATUS = "EXPLORATORY_CONDITIONAL_DATE_CLUSTER_BOOTSTRAP"
BOOTSTRAPS = 10_000
BOOT_SEED = 20_261_129


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def date_cluster(sample_id: str) -> str:
    match = re.search(r"(20\d{6})", str(sample_id))
    if match is None:
        raise ValueError(f"No YYYYMMDD date proxy in sample ID: {sample_id}")
    return match.group(1)


def load_work_cache(work_dir: Path) -> pd.DataFrame:
    rows = []
    for instrument in INSTRUMENTS:
        files = sorted(work_dir.glob(f"{instrument}__*.npz"))
        if not files:
            raise FileNotFoundError(f"No cache files for {instrument} in {work_dir}")
        for path in files:
            method = path.stem.split("__", 1)[1]
            with np.load(path, allow_pickle=False) as data:
                required = {"y", "sample_id", "fold", "score",
                            "train_score_by_fold", "threshold_train_youden",
                            "pred_train_youden", "classification_status", "records"}
                if missing := required.difference(data.files):
                    raise ValueError(f"{path} missing arrays: {sorted(missing)}")
                y = np.asarray(data["y"], dtype=np.int64)
                sample = np.asarray(data["sample_id"]).astype(str)
                fold = np.asarray(data["fold"], dtype=np.int64)
                score = np.asarray(data["score"], dtype=np.float64)
                thresholds = np.asarray(data["threshold_train_youden"], dtype=np.float64).reshape(-1)
                predicted = np.asarray(data["pred_train_youden"], dtype=np.int64)
                train_score_by_fold = np.asarray(data["train_score_by_fold"], dtype=np.float64)
                classification_status = str(data["classification_status"])
                # Force JSON decoding now so corrupted cache metadata cannot pass silently.
                json.loads(str(data["records"]))
            if (thresholds.shape != (5,) or train_score_by_fold.shape != (5, len(y))
                    or set(fold) != {1, 2, 3, 4, 5}):
                raise ValueError(f"{path}: expected five ordered fold thresholds")
            if classification_status != CLASS_STATUS:
                raise ValueError(f"{path}: unexpected classification status")
            for outer_fold in range(1, 6):
                train_mask = fold != outer_fold
                test_mask = ~train_mask
                train_scores = train_score_by_fold[outer_fold - 1]
                if not np.isfinite(train_scores[train_mask]).all() \
                        or not np.isnan(train_scores[test_mask]).all():
                    raise ValueError(f"{path}: invalid train_score_by_fold mask {outer_fold}")
                fpr, tpr, candidate = roc_curve(
                    y[train_mask], train_scores[train_mask], drop_intermediate=False)
                j = tpr - fpr
                recomputed = float(np.max(candidate[j == np.max(j)]))
                observed = float(thresholds[outer_fold - 1])
                if not ((np.isposinf(observed) and np.isposinf(recomputed))
                        or abs(observed - recomputed) <= 1e-12):
                    raise ValueError(f"{path}: training threshold mismatch {outer_fold}")
            threshold_per_sample = thresholds[fold - 1]
            if not np.array_equal(predicted, (score >= threshold_per_sample).astype(np.int64)):
                raise ValueError(f"{path}: cached predictions disagree with fold thresholds")
            rows.append(pd.DataFrame({
                "method": method, "instrument": instrument, "sample_id": sample,
                "y_true": y, "fold": fold, "score": score,
                "threshold_train_youden": threshold_per_sample,
                "pred_train_youden": predicted, "threshold_status": classification_status,
            }))
    return pd.concat(rows, ignore_index=True)


def load_predictions(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, float_precision="round_trip")
    required = {"method", "instrument", "sample_id", "y_true", "fold", "score",
                "threshold_train_youden", "pred_train_youden", "threshold_status"}
    if missing := required.difference(frame.columns):
        raise ValueError(f"Predictions table missing columns: {sorted(missing)}")
    return frame.loc[:, list(required)].copy()


def validate_predictions(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for column in ["y_true", "fold", "pred_train_youden"]:
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(int)
    for column in ["score", "threshold_train_youden"]:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    threshold = frame.threshold_train_youden.to_numpy(float)
    if (not np.isfinite(frame.score).all() or np.isnan(threshold).any()
            or np.isneginf(threshold).any()):
        raise ValueError("Scores must be finite; threshold may be finite or +inf only")
    if set(frame.threshold_status.astype(str)) != {CLASS_STATUS}:
        raise ValueError("Classification status is not the training-Youden diagnostic")
    if frame.duplicated(["method", "instrument", "sample_id"]).any():
        raise ValueError("Duplicate method/instrument/sample prediction")
    expected_methods = set(REQUIRED + CHANNEL)
    if set(frame.method) != expected_methods or set(frame.instrument) != set(INSTRUMENTS):
        raise ValueError("Required methods or instruments are missing")
    if not set(frame.y_true).issubset({0, 1}):
        raise ValueError("Expected binary good=0, bad=1 labels")
    for (instrument, method), group in frame.groupby(["instrument", "method"]):
        if set(group.fold) != {1, 2, 3, 4, 5}:
            raise ValueError(f"Expected all five outer folds for {instrument}/{method}")
        for fold, part in group.groupby("fold"):
            if set(part.y_true) != {0, 1} or part.threshold_train_youden.nunique() != 1:
                raise ValueError(f"Invalid class coverage or threshold for {instrument}/{method}/{fold}")
    expected = None
    for method, group in frame.groupby("method", sort=False):
        keys = group[["instrument", "sample_id", "y_true", "fold"]].sort_values(
            ["instrument", "sample_id"]).reset_index(drop=True)
        if expected is None:
            expected = keys
        elif not keys.equals(expected):
            raise ValueError(f"Samples, labels, or folds differ for {method}")
    if not np.array_equal(frame.pred_train_youden.to_numpy(int),
                          (frame.score >= frame.threshold_train_youden).astype(int).to_numpy()):
        raise ValueError("Predicted labels disagree with score >= training threshold")
    frame["date_cluster"] = frame.sample_id.map(date_cluster)
    return frame.sort_values(["instrument", "method", "sample_id"]).reset_index(drop=True)


def classification_metrics(y: np.ndarray, score: np.ndarray,
                           prediction: np.ndarray) -> dict[str, float | int]:
    tn, fp, fn, tp = map(int, confusion_matrix(y, prediction, labels=[0, 1]).ravel())
    return {
        "auc": float(roc_auc_score(y, score)),
        "accuracy": float(accuracy_score(y, prediction)),
        "precision_bad": float(precision_score(y, prediction, zero_division=0)),
        "recall_bad": float(recall_score(y, prediction, zero_division=0)),
        "specificity_good": float(tn / (tn + fp)),
        "f1_bad": float(f1_score(y, prediction, zero_division=0)),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def evaluation_table(predictions: pd.DataFrame) -> pd.DataFrame:
    metrics = ["auc", "accuracy", "precision_bad", "recall_bad",
               "specificity_good", "f1_bad"]
    rows = []
    for (instrument, method), group in predictions.groupby(["instrument", "method"], sort=False):
        fold_rows = []
        for fold, part in group.groupby("fold", sort=True):
            fold_rows.append(classification_metrics(part.y_true.to_numpy(int),
                                                    part.score.to_numpy(float),
                                                    part.pred_train_youden.to_numpy(int)))
        fold_frame = pd.DataFrame(fold_rows)
        pooled = classification_metrics(group.y_true.to_numpy(int), group.score.to_numpy(float),
                                        group.pred_train_youden.to_numpy(int))
        row = {
            "aggregation_scope": "instrument", "instrument": instrument,
            "quantification": "DIA" if instrument == "m3" else "DDA", "method": method,
            "n_samples": len(group), "n_good": int((group.y_true == 0).sum()),
            "n_bad": int((group.y_true == 1).sum()), "n_folds": 5,
            "threshold_status": CLASS_STATUS,
            "threshold_rule": "fold-specific outer-training Youden; diagnostic, not external v2 final",
            "fold_dependence_note": "folds share overlapping training data and are not independent experiments",
        }
        for metric in metrics:
            row[f"{metric}_fold_mean"] = float(fold_frame[metric].mean())
            row[f"{metric}_fold_sd_ddof1"] = float(fold_frame[metric].std(ddof=1))
            row[f"{metric}_pooled_oof"] = float(pooled[metric])
        for count in ["tn", "fp", "fn", "tp"]:
            row[f"{count}_oof_count_sum"] = int(pooled[count])
        rows.append(row)
    instrument = pd.DataFrame(rows)
    macros = []
    for method, group in instrument[instrument.instrument.isin(DDA)].groupby("method", sort=False):
        if set(group.instrument) != set(DDA):
            raise ValueError(f"Incomplete DDA macro for {method}")
        row = {
            "aggregation_scope": "six_DDA_instruments_equal_weight",
            "instrument": "DDA_equal_weight", "quantification": "DDA", "method": method,
            "n_samples": int(group.n_samples.sum()), "n_good": int(group.n_good.sum()),
            "n_bad": int(group.n_bad.sum()), "n_folds": 30,
            "threshold_status": CLASS_STATUS,
            "threshold_rule": "instrument/fold-specific outer-training Youden; diagnostic",
            "fold_dependence_note": "equal mean of six instrument summaries; not 30 independent folds",
        }
        for metric in metrics:
            row[f"{metric}_fold_mean"] = float(group[f"{metric}_fold_mean"].mean())
            row[f"{metric}_fold_sd_ddof1"] = np.nan
            row[f"{metric}_mean_within_instrument_fold_sd"] = float(
                group[f"{metric}_fold_sd_ddof1"].mean())
            row[f"{metric}_pooled_oof"] = float(group[f"{metric}_pooled_oof"].mean())
        for count in ["tn", "fp", "fn", "tp"]:
            row[f"{count}_oof_count_sum"] = int(group[f"{count}_oof_count_sum"].sum())
        macros.append(row)
    return pd.concat([instrument, pd.DataFrame(macros)], ignore_index=True)


def phi_matrix(positive_scores: np.ndarray, negative_scores: np.ndarray) -> np.ndarray:
    return ((positive_scores[:, None] > negative_scores[None, :]).astype(float)
            + 0.5 * (positive_scores[:, None] == negative_scores[None, :]))


def paired_delong(y: np.ndarray, first: np.ndarray,
                  second: np.ndarray) -> tuple[float, float, float, str]:
    positive, negative = y == 1, y == 0
    if positive.sum() < 2 or negative.sum() < 2:
        raise ValueError("DeLong requires at least two samples in both classes")
    aucs, v10, v01 = [], [], []
    for score in [first, second]:
        kernel = phi_matrix(score[positive], score[negative])
        aucs.append(float(kernel.mean()))
        v10.append(kernel.mean(axis=1)); v01.append(kernel.mean(axis=0))
    covariance = np.cov(np.vstack(v10), ddof=1) / positive.sum() \
        + np.cov(np.vstack(v01), ddof=1) / negative.sum()
    delta = aucs[0] - aucs[1]
    variance = float(covariance[0, 0] + covariance[1, 1] - 2 * covariance[0, 1])
    if variance <= 0:
        if abs(delta) < 1e-15:
            p_value, status = 1.0, "zero_variance_zero_difference"
        else:
            p_value, status = np.nan, "zero_variance_nonzero_difference_p_undefined"
    else:
        z = abs(delta) / math.sqrt(variance)
        p_value = math.erfc(z / math.sqrt(2.0))
        status = "regular"
    return delta, variance, p_value, status


def weighted_auc(kernel: np.ndarray, positive_weight: np.ndarray,
                 negative_weight: np.ndarray) -> np.ndarray:
    numerator = np.einsum("bi,ij,bj->b", positive_weight, kernel,
                          negative_weight, optimize=True)
    denominator = positive_weight.sum(axis=1) * negative_weight.sum(axis=1)
    result = np.full(len(denominator), np.nan)
    valid = denominator > 0
    result[valid] = numerator[valid] / denominator[valid]
    return result


def bootstrap_instrument(group: pd.DataFrame, methods: list[str],
                         rng: np.random.Generator,
                         replicates: int = BOOTSTRAPS) -> tuple[dict[str, np.ndarray], int, int]:
    reference = group[group.method == FULL].sort_values("sample_id")
    y = reference.y_true.to_numpy(int)
    folds = reference.fold.to_numpy(int)
    clusters = reference.date_cluster.to_numpy(str)
    unique_clusters = np.unique(clusters)
    cluster_labels = {}
    for cluster in unique_clusters:
        labels = set(y[clusters == cluster])
        if len(labels) != 1:
            raise ValueError(f"DDA date cluster has mixed labels: {cluster}")
        cluster_labels[cluster] = labels.pop()
    by_class = {label: [cluster for cluster in unique_clusters
                        if cluster_labels[cluster] == label] for label in [0, 1]}
    position = {cluster: index for index, cluster in enumerate(unique_clusters)}
    score_by_method = {
        method: group[group.method == method].set_index("sample_id").loc[
            reference.sample_id].score.to_numpy(float) for method in methods
    }
    accepted = {method: [] for method in methods}
    total_attempts = 0
    total_valid = 0
    # Continue drawing batches until B valid replicates exist; do not rely on a
    # single arbitrary 1.25*B oversample.
    while total_valid < replicates:
        batch = max(1000, min(replicates, 2 * (replicates - total_valid)))
        total_attempts += batch
        if total_attempts > 1_000_000:
            raise RuntimeError("Unable to obtain enough valid date-cluster replicates")
        cluster_counts = np.zeros((batch, len(unique_clusters)), dtype=float)
        for label in [0, 1]:
            members = by_class[label]
            draws = rng.multinomial(len(members),
                                    np.repeat(1 / len(members), len(members)), size=batch)
            for column, cluster in enumerate(members):
                cluster_counts[:, position[cluster]] = draws[:, column]
        sample_weight = cluster_counts[:, [position[cluster] for cluster in clusters]]
        fold_mean_by_method = {}
        valid = np.ones(batch, dtype=bool)
        for method in methods:
            score = score_by_method[method]
            fold_values = []
            for fold in range(1, 6):
                mask = folds == fold
                positive_indices = np.flatnonzero(mask & (y == 1))
                negative_indices = np.flatnonzero(mask & (y == 0))
                kernel = phi_matrix(score[positive_indices], score[negative_indices])
                fold_values.append(weighted_auc(kernel, sample_weight[:, positive_indices],
                                                sample_weight[:, negative_indices]))
            matrix = np.vstack(fold_values)
            method_valid = np.all(np.isfinite(matrix), axis=0)
            valid &= method_valid
            fold_mean_by_method[method] = np.sum(np.where(np.isfinite(matrix), matrix, 0),
                                                         axis=0) / 5
        indices = np.flatnonzero(valid)
        total_valid += len(indices)
        for method in methods:
            accepted[method].append(fold_mean_by_method[method][indices])
    output = {method: np.concatenate(values)[:replicates]
              for method, values in accepted.items()}
    return output, total_attempts, total_attempts - total_valid


def centered_bootstrap_p(replicates: np.ndarray, observed: float) -> float:
    centered = replicates - observed
    return float((1 + np.sum(np.abs(centered) >= abs(observed))) / (len(replicates) + 1))


def holm_adjust(p_values: dict[str, float], family_size: int | None = None) -> dict[str, float]:
    ordered = sorted(p_values, key=p_values.get)
    adjusted, running = {}, 0.0
    count = len(ordered) if family_size is None else family_size
    if count < len(ordered):
        raise ValueError("Holm family size is smaller than the finite p-value set")
    for rank, name in enumerate(ordered):
        value = min(1.0, (count - rank) * p_values[name])
        running = max(running, value)
        adjusted[name] = running
    return adjusted


def comparison_table(predictions: pd.DataFrame, evaluation: pd.DataFrame) -> pd.DataFrame:
    methods = sorted(set(predictions.method))
    comparators = [method for method in methods if method != FULL]
    cluster_counts = {}
    for instrument in INSTRUMENTS:
        reference = predictions[(predictions.instrument == instrument)
                                & (predictions.method == FULL)]
        labels_by_date = reference.groupby("date_cluster").y_true.agg(
            lambda values: frozenset(map(int, values)))
        cluster_counts[instrument] = {
            "n_date_clusters": int(len(labels_by_date)),
            "n_good_date_clusters": int(sum(labels == {0} for labels in labels_by_date)),
            "n_bad_date_clusters": int(sum(labels == {1} for labels in labels_by_date)),
            "n_mixed_date_clusters": int(sum(labels == {0, 1} for labels in labels_by_date)),
        }
    if cluster_counts["m3"]["n_date_clusters"] != 9:
        raise ValueError(f"Expected 9 observed M3 date clusters, found {cluster_counts['m3']}")
    rng = np.random.default_rng(BOOT_SEED)
    bootstrap = {}; attempts = {}; invalid_counts = {}; valid_available = {}
    for instrument in DDA:
        values, used, invalid = bootstrap_instrument(
            predictions[predictions.instrument == instrument], methods, rng)
        bootstrap[instrument] = values; attempts[instrument] = used
        invalid_counts[instrument] = invalid; valid_available[instrument] = used - invalid
    rows = []
    instrument_eval = evaluation[evaluation.aggregation_scope == "instrument"]
    for instrument in INSTRUMENTS:
        data = predictions[predictions.instrument == instrument]
        full = data[data.method == FULL].sort_values("sample_id")
        full_metrics = instrument_eval[(instrument_eval.instrument == instrument)
                                       & (instrument_eval.method == FULL)].iloc[0]
        for comparator in comparators:
            other = data[data.method == comparator].set_index("sample_id").loc[
                full.sample_id]
            other_metrics = instrument_eval[(instrument_eval.instrument == instrument)
                                            & (instrument_eval.method == comparator)].iloc[0]
            delong_delta, delong_variance, delong_p, delong_degenerate = paired_delong(
                full.y_true.to_numpy(int), full.score.to_numpy(float),
                other.score.to_numpy(float))
            row = {
                "aggregation_scope": "instrument", "instrument": instrument,
                "quantification": "DIA" if instrument == "m3" else "DDA",
                "full_method": FULL, "comparator": comparator,
                "comparison_family": ("primary_simple_and_direct"
                                      if comparator in PRIMARY_FAMILY else "channel_ablation"),
                "effect_direction": "full_minus_comparator",
                **cluster_counts[instrument],
                "delta_foldmean_auc": float(full_metrics.auc_fold_mean
                                            - other_metrics.auc_fold_mean),
                "delta_pooled_oof_auc": float(full_metrics.auc_pooled_oof
                                              - other_metrics.auc_pooled_oof),
                "delong_delta_pooled_oof_auc": delong_delta,
                "delong_variance": delong_variance, "delong_p_raw": delong_p,
                "delong_p_holm_diagnostic": np.nan,
                "delong_status": DELONG_STATUS,
                "delong_degenerate_status": delong_degenerate,
                "delong_multiple_testing_family": "56 instrument-comparator diagnostic tests",
                "delong_limitation": "ordinary independent-case covariance; ignores date clusters and cross-fit training dependence; does not test fold-mean AUC",
                "bootstrap_status": (BOOT_STATUS if instrument in DDA else
                                     f"NOT_COMPUTED_M3_ONLY_{cluster_counts[instrument]['n_date_clusters']}_DATE_CLUSTERS"),
                "bootstrap_replicates": BOOTSTRAPS if instrument in DDA else 0,
                "bootstrap_attempts": attempts.get(instrument, 0),
                "bootstrap_valid_available": valid_available.get(instrument, 0),
                "bootstrap_invalid_count": invalid_counts.get(instrument, 0),
                "cluster_ci_low": np.nan, "cluster_ci_high": np.nan,
                "cluster_p_raw": np.nan, "cluster_p_holm": np.nan,
            }
            if instrument in DDA:
                difference = bootstrap[instrument][FULL] - bootstrap[instrument][comparator]
                row["cluster_ci_low"], row["cluster_ci_high"] = np.quantile(
                    difference, [0.025, 0.975])
            rows.append(row)
    if len(rows) != 7 * 8:
        raise AssertionError(f"Expected 56 instrument-level DeLong diagnostics, found {len(rows)}")
    finite_delong = {
        f"{row['instrument']}|{row['comparator']}": float(row["delong_p_raw"])
        for row in rows if np.isfinite(row["delong_p_raw"])
    }
    delong_adjusted = holm_adjust(finite_delong, family_size=56)
    for row in rows:
        key = f"{row['instrument']}|{row['comparator']}"
        if key in delong_adjusted:
            row["delong_p_holm_diagnostic"] = delong_adjusted[key]
    # Macro replicates use the same replicate index across independently sampled instruments.
    macro_eval = evaluation[evaluation.instrument == "DDA_equal_weight"].set_index("method")
    macro_p = {}
    macro_rows = []
    for comparator in comparators:
        difference = np.mean(np.vstack([
            bootstrap[instrument][FULL] - bootstrap[instrument][comparator]
            for instrument in DDA]), axis=0)
        observed = float(macro_eval.loc[FULL, "auc_fold_mean"]
                         - macro_eval.loc[comparator, "auc_fold_mean"])
        raw_p = centered_bootstrap_p(difference, observed)
        if comparator in PRIMARY_FAMILY:
            macro_p[comparator] = raw_p
        low, high = np.quantile(difference, [0.025, 0.975])
        macro_rows.append({
            "aggregation_scope": "six_DDA_instruments_equal_weight",
            "instrument": "DDA_equal_weight", "quantification": "DDA",
            "full_method": FULL, "comparator": comparator,
            "comparison_family": ("primary_simple_and_direct"
                                  if comparator in PRIMARY_FAMILY else "channel_ablation"),
            "effect_direction": "full_minus_comparator",
            "n_date_clusters": int(sum(cluster_counts[i]["n_date_clusters"] for i in DDA)),
            "n_good_date_clusters": int(sum(cluster_counts[i]["n_good_date_clusters"] for i in DDA)),
            "n_bad_date_clusters": int(sum(cluster_counts[i]["n_bad_date_clusters"] for i in DDA)),
            "n_mixed_date_clusters": int(sum(cluster_counts[i]["n_mixed_date_clusters"] for i in DDA)),
            "delta_foldmean_auc": observed,
            "delta_pooled_oof_auc": float(macro_eval.loc[FULL, "auc_pooled_oof"]
                                          - macro_eval.loc[comparator, "auc_pooled_oof"]),
            "delong_delta_pooled_oof_auc": np.nan, "delong_variance": np.nan,
            "delong_p_raw": np.nan,
            "delong_p_holm_diagnostic": np.nan,
            "delong_status": "NOT_APPLICABLE_TO_EQUAL_INSTRUMENT_MEAN",
            "delong_degenerate_status": "not_applicable",
            "delong_multiple_testing_family": "not_applicable_to_macro",
            "delong_limitation": "DeLong does not test the equal-instrument mean of fold AUCs",
            "bootstrap_status": BOOT_STATUS, "bootstrap_replicates": BOOTSTRAPS,
            "bootstrap_attempts": int(sum(attempts.values())),
            "bootstrap_valid_available": int(sum(valid_available.values())),
            "bootstrap_invalid_count": int(sum(invalid_counts.values())),
            "cluster_ci_low": float(low), "cluster_ci_high": float(high),
            "cluster_p_raw": raw_p if comparator in PRIMARY_FAMILY else np.nan,
            "cluster_p_holm": np.nan,
        })
    adjusted = holm_adjust(macro_p)
    for row in macro_rows:
        if row["comparator"] in adjusted:
            row["cluster_p_holm"] = adjusted[row["comparator"]]
    return pd.concat([pd.DataFrame(rows), pd.DataFrame(macro_rows)], ignore_index=True)


def self_test() -> None:
    y = np.array([0, 0, 0, 1, 1])
    first = np.array([0.1, 0.4, 0.4, 0.4, 0.8])
    second = np.array([0.2, 0.3, 0.7, 0.35, 0.6])
    weights = np.array([1.0, 2.0, 1.0, 3.0, 2.0])
    kernel = phi_matrix(first[y == 1], first[y == 0])
    weighted = weighted_auc(kernel, weights[y == 1][None, :],
                            weights[y == 0][None, :])[0]
    assert abs(weighted - roc_auc_score(y, first, sample_weight=weights)) < 1e-15
    delta, variance, p_value, status = paired_delong(y, first, first.copy())
    assert delta == 0 and abs(variance) < 1e-15 and p_value == 1 \
        and status == "zero_variance_zero_difference"
    delta2, _, _, _ = paired_delong(y, first, second)
    assert abs(delta2 - (roc_auc_score(y, first) - roc_auc_score(y, second))) < 1e-15
    adjusted = holm_adjust({"a": 0.01, "b": 0.03, "c": 0.2})
    assert adjusted["a"] <= adjusted["b"] <= adjusted["c"] <= 1
    assert date_cluster("X0841_5008_20160109") == "20160109"
    print("evaluate.py self-test passed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path,
                        help="External run.py cache containing instrument__method.npz files")
    parser.add_argument("--predictions", type=Path,
                        help="Previously exported compact OOF predictions table")
    parser.add_argument("--results-dir", type=Path,
                        default=REPO / "results" / "figures" / "revision")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test(); return
    if args.work_dir is not None and args.predictions is not None:
        parser.error("Use either --work-dir or --predictions, not both")
    predictions_path = (args.predictions if args.predictions is not None else
                        args.results_dir / "Supplementary_Table_S11_predictions.csv")
    predictions = (load_work_cache(args.work_dir.resolve()) if args.work_dir is not None
                   else load_predictions(predictions_path))
    predictions = validate_predictions(predictions)
    evaluation = evaluation_table(predictions)
    comparisons = comparison_table(predictions, evaluation)
    compact = predictions[["method", "instrument", "sample_id", "y_true", "fold", "score",
                           "threshold_train_youden", "pred_train_youden",
                           "threshold_status"]].copy()
    atomic_csv(compact, args.results_dir / "Supplementary_Table_S11_predictions.csv")
    atomic_csv(evaluation, args.results_dir / "Supplementary_Table_S11_evaluation.csv")
    atomic_csv(comparisons, args.results_dir / "Supplementary_Table_S11_comparisons.csv")
    print(f"Wrote compact predictions, diagnostic F1 metrics, and exploratory AUC comparisons to {args.results_dir}")


if __name__ == "__main__":
    main()
