"""Numerically stable classifier training for the clean T4 experiment.

The VAE, classifier layers, initialization order, and training schedule come
directly from ``job-github/scripts/model.py``.  The only model-side change is
that the classifier returns its final linear logit and is trained with
``BCEWithLogitsLoss`` instead of Sigmoid followed by ``BCELoss``.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset


import base_model as ORIGINAL

CHECKPOINT_FORMAT = "clean_t4_stable_logit_v1"


def _logit_classifier(latent_dim: int, device: torch.device) -> nn.Module:
    """Create the original classifier, then expose its pre-Sigmoid logit.

    Constructing the full public classifier first preserves its parameter
    initialization and RNG consumption.  Replacing Sigmoid with Identity adds
    no parameters and consumes no randomness.
    """

    classifier = ORIGINAL.ClassifierMLP(latent_dim).to(device)
    if not isinstance(classifier.net[-1], nn.Sigmoid):
        raise AssertionError("The protected public classifier no longer ends in Sigmoid")
    classifier.net[-1] = nn.Identity()
    return classifier


def train_model(
    x: np.ndarray,
    y: np.ndarray,
    seed: int,
    device: str | torch.device = "cuda",
    mlp_epochs: int = 200,
    vae_epochs: int = 200,
) -> tuple[nn.Module, nn.Module, dict[str, Any]]:
    """Train the original VAE and a stable logit-output classifier.

    ``x`` and ``y`` contain source data only.  The function has no target-data
    argument, which keeps target fitting outside this model API.
    """

    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    if x.ndim != 2 or y.ndim != 1 or len(x) != len(y):
        raise ValueError("x must be 2D and y must be a matching 1D array")
    if not np.isfinite(x).all():
        raise ValueError("x contains non-finite values")
    if not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("y must contain only good=0 and bad=1")
    if not np.any(y == 0):
        raise ValueError("At least one good source sample is required")

    resolved_device = torch.device(device)
    if resolved_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    config = ORIGINAL.TrainConfig(
        latent_dim=8,
        vae_epochs=int(vae_epochs),
        mlp_epochs=int(mlp_epochs),
        batch_size=16,
        vae_learning_rate=1e-3,
        mlp_learning_rate=1e-3,
        seed=int(seed),
    )
    ORIGINAL.set_seed(config.seed)

    good_x = torch.tensor(x[y == 0], dtype=torch.float32, device=resolved_device)
    vae = ORIGINAL.VAE(input_dim=x.shape[1], latent_dim=config.latent_dim).to(resolved_device)
    vae_optimizer = optim.Adam(vae.parameters(), lr=config.vae_learning_rate)
    final_vae_loss = float("nan")
    for _ in range(config.vae_epochs):
        vae.train()
        vae_optimizer.zero_grad()
        reconstruction, mean, log_variance = vae(good_x)
        loss = ORIGINAL.vae_loss(reconstruction, good_x, mean, log_variance)
        loss.backward()
        vae_optimizer.step()
        final_vae_loss = float(loss.detach().cpu())

    # Preserve the public training order: one full-source VAE forward occurs
    # before classifier construction.  Only the latent mean is retained.
    vae.eval()
    with torch.no_grad():
        x_tensor = torch.tensor(x, dtype=torch.float32, device=resolved_device)
        _, latent_mean, _ = vae(x_tensor)
    latent = latent_mean.detach()

    y_tensor = torch.tensor(y.astype(np.float32), device=resolved_device).reshape(-1, 1)
    loader = DataLoader(
        TensorDataset(latent, y_tensor),
        batch_size=config.batch_size,
        shuffle=True,
    )
    mlp = _logit_classifier(config.latent_dim, resolved_device)
    mlp_optimizer = optim.Adam(mlp.parameters(), lr=config.mlp_learning_rate)
    criterion = nn.BCEWithLogitsLoss()
    final_mlp_loss = float("nan")
    for _ in range(config.mlp_epochs):
        mlp.train()
        total_loss = 0.0
        for batch_x, batch_y in loader:
            mlp_optimizer.zero_grad()
            logits = mlp(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            mlp_optimizer.step()
            total_loss += float(loss.detach()) * len(batch_x)
        final_mlp_loss = total_loss / len(y)

    vae.eval()
    mlp.eval()
    metadata = {
        "format": CHECKPOINT_FORMAT,
        "config": asdict(config),
        "input_dim": int(x.shape[1]),
        "n_source": int(len(y)),
        "n_source_good": int((y == 0).sum()),
        "n_source_bad": int((y == 1).sum()),
        "classifier_output": "pre_sigmoid_logit",
        "classification_loss": "BCEWithLogitsLoss",
        "vae_class": "protected scripts/model.py::VAE",
        "classifier_class": "protected scripts/model.py::ClassifierMLP with final Sigmoid replaced by Identity",
        "final_vae_loss": final_vae_loss,
        "final_mlp_loss": final_mlp_loss,
    }
    return vae, mlp, metadata


def predict_logits(
    vae: nn.Module,
    mlp: nn.Module,
    x: np.ndarray,
    device: str | torch.device = "cuda",
) -> np.ndarray:
    """Return finite pre-Sigmoid logits without sampling the VAE decoder."""

    values = np.asarray(x, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("x must be a finite 2D array")
    resolved_device = torch.device(device)
    vae.eval()
    mlp.eval()
    with torch.no_grad():
        tensor = torch.tensor(values, dtype=torch.float32, device=resolved_device)
        encoded = vae.encoder(tensor)
        latent_mean = vae.z_mean(encoded)
        logits = mlp(latent_mean).cpu().numpy().ravel()
    if not np.isfinite(logits).all():
        raise FloatingPointError("Non-finite classifier logit")
    return logits


def save_checkpoint(
    path: str | Path,
    vae: nn.Module,
    mlp: nn.Module,
    training_metadata: dict[str, Any],
    artifact_metadata: dict[str, Any],
) -> None:
    """Save model state plus caller-supplied channel/panel provenance."""

    required = {"input_channel", "feature_columns"}
    missing = required.difference(artifact_metadata)
    if missing:
        raise ValueError(f"artifact_metadata lacks {sorted(missing)}")
    feature_columns = [str(value) for value in artifact_metadata["feature_columns"]]
    if len(feature_columns) != int(training_metadata["input_dim"]):
        raise ValueError("feature_columns length differs from model input_dim")
    payload = {
        "format": CHECKPOINT_FORMAT,
        "training_metadata": dict(training_metadata),
        "artifact_metadata": {**artifact_metadata, "feature_columns": feature_columns},
        "vae_state_dict": {name: value.detach().cpu() for name, value in vae.state_dict().items()},
        "mlp_state_dict": {name: value.detach().cpu() for name, value in mlp.state_dict().items()},
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, destination)


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cuda",
) -> tuple[nn.Module, nn.Module, dict[str, Any]]:
    """Load a stable-logit checkpoint and return both modules plus metadata."""

    resolved_device = torch.device(device)
    payload = torch.load(Path(path), map_location=resolved_device, weights_only=False)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError("Unsupported checkpoint format")
    training_metadata = payload["training_metadata"]
    config = training_metadata["config"]
    vae = ORIGINAL.VAE(
        input_dim=int(training_metadata["input_dim"]),
        latent_dim=int(config["latent_dim"]),
    ).to(resolved_device)
    mlp = _logit_classifier(int(config["latent_dim"]), resolved_device)
    vae.load_state_dict(payload["vae_state_dict"])
    mlp.load_state_dict(payload["mlp_state_dict"])
    vae.eval()
    mlp.eval()
    metadata = {
        "training_metadata": training_metadata,
        "artifact_metadata": payload["artifact_metadata"],
    }
    return vae, mlp, metadata
