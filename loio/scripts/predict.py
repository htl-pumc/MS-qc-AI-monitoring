"""Predict QC labels from raw peptide abundances with a fixed source threshold.

Only a frozen model, its reference, its calibration and the query abundance
table are read. Each query run is transformed independently. Scores are logits,
not calibrated probabilities; bad is the positive class.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd
import torch

import model
from thresholds import classify

HERE = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def predict(args: argparse.Namespace) -> None:
    inputs = [args.model, args.reference, args.calibration, args.input]
    inputs = [p.resolve(strict=True) for p in inputs]
    model_path, reference_path, calibration_path, raw_path = inputs
    output = args.output.resolve()
    if output in inputs:
        raise ValueError("Output cannot overwrite an input")
    if output.exists():
        raise FileExistsError("Choose new output paths; predictions are not overwritten")
    calibration = json.loads(calibration_path.read_text())
    if calibration.get("format") != "loio_fixed_threshold_v1":
        raise ValueError("Expected a fixed-source LOIO calibration")
    model_hash, reference_hash = sha256(model_path), sha256(reference_path)
    if model_hash != calibration["model_sha256"]:
        raise ValueError("Model does not match calibration")
    if reference_hash != calibration["reference_sha256"]:
        raise ValueError("Reference does not match calibration")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; use --device cpu if needed")
    rscript = shutil.which(args.rscript)
    if rscript is None:
        raise FileNotFoundError(f"Rscript not found: {args.rscript}")
    vae, mlp, metadata = model.load_checkpoint(model_path, args.device)
    artifact = metadata["artifact_metadata"]
    if artifact.get("candidate") != "centered" or artifact.get("input_channel") != "both":
        raise ValueError("Expected the centered dual-missingness model")
    if artifact.get("normalization") != "per_run_log2_median_centered":
        raise ValueError("Unexpected normalization")
    if artifact["panel_reference_sha256"] != reference_hash:
        raise ValueError("Checkpoint and reference are not paired")
    if artifact.get("sources") != calibration["source_instruments"]:
        raise ValueError("Checkpoint and calibration have different source instruments")
    if (artifact.get("context_key") != calibration["target"]
            or int(metadata["training_metadata"]["config"]["seed"]) != calibration["seed"]):
        raise ValueError("Checkpoint and calibration identities differ")
    columns = artifact["feature_columns"]
    with tempfile.TemporaryDirectory(prefix="loio_predict_") as temporary:
        features_path = Path(temporary) / "features.csv"
        command = [rscript, str(HERE / "apply_reference.R"),
                   "--reference", str(reference_path), "--input", str(raw_path),
                   "--output", str(features_path)]
        process = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, check=False,
                                 env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        if process.returncode:
            raise RuntimeError("Frozen abundance transformation failed:\n" + process.stdout)
        features = pd.read_csv(features_path, index_col=0)
    values = features.to_numpy(np.float32)
    if (len(features) == 0 or not features.index.is_unique
            or features.columns.tolist() != columns
            or not np.isin(values, (0, 1)).all()):
        raise ValueError("Input features do not match checkpoint schema")
    logits = model.predict_logits(vae, mlp, values, args.device)
    threshold, predictions, _ = classify(logits, calibration)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"sample_id": features.index.astype(str), "anomaly_score": logits,
                  "predicted_label": np.where(predictions == 1, "bad", "good"),
                  "threshold_native_logit": threshold}).to_csv(output, index=False)
    print(f"Wrote {len(features)} predictions to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True,
                        help="Peptide-by-run CSV; first column contains peptide IDs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--rscript", default="Rscript")
    predict(parser.parse_args())


if __name__ == "__main__":
    main()
