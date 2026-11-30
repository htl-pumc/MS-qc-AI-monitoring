#!/usr/bin/env python3
"""Recompute fixed-threshold LOIO metrics from saved predictions."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score


PREDICTION_COLUMNS = (
    "target", "seed", "sample_id", "logit", "y_true", "y_pred",
    "evaluation_group", "standardized_score", "threshold_native_logit",
)
CLASSIFICATION_METRICS = (
    "accuracy", "precision_bad", "recall_bad", "specificity_good", "f1_bad",
    "balanced_accuracy",
)
AUROC_COLUMNS = ("auroc_full_instrument", "auroc_mean_reporting_groups")
SEEDS = {42, 100, 2026}
OUTPUT_FILES = (
    "metrics_by_seed.csv", "metrics_by_instrument.csv", "macro_metrics.csv",
    "confusion_seed100.csv",
)


def classification(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int | float]:
    tn, fp, fn, tp = map(int, confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel())
    n_good, n_bad = tn + fp, fn + tp
    if not n_good or not n_bad:
        raise ValueError("Each instrument must contain good=0 and bad=1 samples")
    recall, specificity = tp / n_bad, tn / n_good
    return {
        "TN": tn, "FP": fp, "FN": fn, "TP": tp, "n": len(y_true),
        "n_good": n_good, "n_bad": n_bad,
        "accuracy": (tn + tp) / len(y_true),
        "precision_bad": tp / (tp + fp) if tp + fp else 0.0,
        "recall_bad": recall, "specificity_good": specificity,
        "f1_bad": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "balanced_accuracy": (recall + specificity) / 2,
    }


def load_predictions(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, float_precision="round_trip")
    missing = set(PREDICTION_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"Predictions lack columns: {sorted(missing)}")
    frame = frame.loc[:, PREDICTION_COLUMNS].copy()
    if len(frame) != 2160:
        raise ValueError(f"Expected 2160 prediction rows, found {len(frame)}")
    if frame.duplicated(["target", "seed", "sample_id"]).any():
        raise ValueError("Duplicate target/seed/sample_id row")
    if frame.target.nunique() != 6 or set(frame.seed) != SEEDS:
        raise ValueError("Expected six instruments and seeds 42, 100, and 2026")
    numeric = ["seed", "logit", "y_true", "y_pred", "evaluation_group",
               "standardized_score", "threshold_native_logit"]
    if not np.isfinite(frame[numeric].to_numpy(np.float64)).all():
        raise ValueError("Predictions contain non-finite numeric values")
    for column in ("y_true", "y_pred"):
        if not np.isin(frame[column], (0, 1)).all():
            raise ValueError(f"{column} must use good=0 and bad=1")
        frame[column] = frame[column].astype(np.int64)
    if not np.isin(frame.evaluation_group, (1, 2, 3, 4, 5)).all():
        raise ValueError("evaluation_group must be in 1..5")
    # y_pred is the frozen decision. Reconstructing it from a transformed native
    # threshold is not an exact invariant at IEEE floating-point boundaries.
    identity_columns = ["y_true", "evaluation_group"]
    for target, group in frame.groupby("target", sort=False):
        reference = (group.loc[group.seed == 42, ["sample_id", *identity_columns]]
                     .set_index("sample_id").sort_index())
        for seed in (100, 2026):
            candidate = (group.loc[group.seed == seed, ["sample_id", *identity_columns]]
                         .set_index("sample_id").sort_index())
            if not reference.equals(candidate):
                raise ValueError(
                    f"{target}: sample_id, y_true, or evaluation_group differs across seeds"
                )
    return frame


def compute_tables(frame: pd.DataFrame) -> tuple[pd.DataFrame, ...]:
    rows: list[dict[str, object]] = []
    for (target, seed), group in frame.groupby(["target", "seed"], sort=False):
        if len(group) != 120 or not group.sample_id.is_unique:
            raise ValueError(f"{target}/seed{seed} is not a complete 120-sample target")
        if group.threshold_native_logit.nunique() != 1:
            raise ValueError(f"{target}/seed{seed} does not have one fixed threshold")
        if group.groupby("evaluation_group").size().to_dict() != {i: 24 for i in range(1, 6)}:
            raise ValueError(f"{target}/seed{seed} reporting groups are incomplete")
        y_true = group.y_true.to_numpy(np.int64)
        scores = group.logit.to_numpy(np.float64)
        group_aurocs = [
            roc_auc_score(group.loc[group.evaluation_group == i, "y_true"],
                            group.loc[group.evaluation_group == i, "logit"])
            for i in range(1, 6)
        ]
        rows.append({
            "target": target, "seed": int(seed), "policy": "fixed",
            "actual_rule": "fixed",
            "threshold_native_logit": float(group.threshold_native_logit.iloc[0]),
            "target_unlabeled_distribution_used": False,
            "auroc_full_instrument": float(roc_auc_score(y_true, scores)),
            "auroc_mean_reporting_groups": float(np.mean(group_aurocs)),
            **classification(y_true, group.y_pred.to_numpy(np.int64)),
        })
    by_seed = pd.DataFrame(rows)
    if len(by_seed) != 18:
        raise ValueError(f"Expected 18 instrument/seed rows, found {len(by_seed)}")

    averaged = [*CLASSIFICATION_METRICS, "TN", "FP", "FN", "TP", *AUROC_COLUMNS]
    aggregate_rows: list[dict[str, object]] = []
    for target, group in by_seed.groupby("target", sort=False):
        if len(group) != 3 or set(group.seed) != SEEDS:
            raise ValueError(f"{target} does not contain all three seeds")
        record: dict[str, object] = {
            "policy": "fixed", "target": target, "actual_rule": "fixed",
            "n_seeds": 3, "n_unique_samples": 120,
            "n_good": int(group.n_good.iloc[0]), "n_bad": int(group.n_bad.iloc[0]),
        }
        for column in averaged:
            record[column] = float(group[column].mean())
            record[f"{column}_seed_sd"] = float(group[column].std(ddof=1))
        aggregate_rows.append(record)
    by_instrument = pd.DataFrame(aggregate_rows)
    macro_columns = [*CLASSIFICATION_METRICS, *AUROC_COLUMNS]
    macro = pd.DataFrame([{"policy": "fixed", **{
        column: float(by_instrument[column].mean()) for column in macro_columns
    }}])
    confusion = by_seed.loc[by_seed.seed == 100].copy()
    if len(by_instrument) != 6 or len(confusion) != 6:
        raise ValueError("Expected six instruments in aggregate tables")
    return by_seed, by_instrument, macro, confusion


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data/results/predictions.csv")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / "data/reproduced_metrics")
    args = parser.parse_args()
    existing = [name for name in OUTPUT_FILES if (args.output_dir / name).exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing output file(s): " + ", ".join(existing)
        )
    predictions = load_predictions(args.predictions)
    tables = compute_tables(predictions)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in zip(
        ("metrics_by_seed.csv", "metrics_by_instrument.csv", "macro_metrics.csv",
         "confusion_seed100.csv"), tables,
    ):
        table.to_csv(args.output_dir / name, index=False)


if __name__ == "__main__":
    main()
