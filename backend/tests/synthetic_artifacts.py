"""Deterministic synthetic ML artifacts for the backend test suite.

The production artifact lives at ``ml/models/rf_baseline.pkl`` and is roughly
400 MB, so it is deliberately excluded from version control. Most tests only need
an artifact that satisfies the same contract -- canonical feature order, the
trainable class vocabulary and a probability matrix that sums to 1.0 -- not the
real trained estimator.

The helpers below build a tiny joblib artifact that does exactly that. The model
path is exercised end to end through the same ``load_active_artifact`` code as
production, so the assertions stay meaningful. A separate integration test loads
the real artifact when, and only when, it is present on disk.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from app.core.config import Settings, get_settings
from app.schemas.prediction import AttackType
from app.services.prediction_service import DetectionInput, DetectionRecord
from src.feature_engineering import feature_names
from src.inference import ArtifactMetadata, ModelArtifact
from src.model_export import save_artifact
from src.preprocessing import TRAINABLE_ATTACK_TYPES

#: File name of the synthetic artifact. It matches the production artifact name so
#: response assertions about ``model_artifact`` remain representative.
SYNTHETIC_ARTIFACT_NAME: str = "rf_baseline.pkl"
SYNTHETIC_MODEL_NAME: str = "SyntheticForest"
SYNTHETIC_MODEL_VERSION: str = "0.0.0-test"
SYNTHETIC_DOMINANT_PROBABILITY: float = 0.86
SYNTHETIC_OTHER_PROBABILITY: float = 0.02


class FixedEstimator:
    """A deterministic estimator that favours one class for every row."""

    def __init__(self, target: int, columns: int | None = None) -> None:
        """Record the class index the estimator should favour.

        Args:
            target: Index into ``classes_`` that receives the dominant weight.
            columns: Number of probability columns to emit, defaulting to the
                full trainable class count.
        """
        self.classes_ = TRAINABLE_ATTACK_TYPES
        self.target = target
        self.columns = columns or len(TRAINABLE_ATTACK_TYPES)

    def predict_proba(self, features: Any) -> list[tuple[float, ...]]:
        """Return the same dominant-class row for every input record.

        Args:
            features: Feature matrix; only its row count is used.

        Returns:
            list[tuple[float, ...]]: One probability row per input record.
        """
        row = tuple(
            SYNTHETIC_DOMINANT_PROBABILITY
            if index == self.target
            else SYNTHETIC_OTHER_PROBABILITY
            for index in range(self.columns)
        )
        return [row for _ in features]


def make_artifact(target: AttackType, *, columns: int | None = None) -> ModelArtifact:
    """Build a synthetic artifact that predicts ``target``.

    Args:
        target: Attack type the estimator should favour.
        columns: Number of probability columns, for testing malformed shapes.

    Returns:
        ModelArtifact: An artifact carrying canonical metadata and the estimator.
    """
    index = TRAINABLE_ATTACK_TYPES.index(target)
    estimator = FixedEstimator(index, columns=columns)
    metadata = ArtifactMetadata(
        model_name=SYNTHETIC_MODEL_NAME,
        version=SYNTHETIC_MODEL_VERSION,
        feature_order=feature_names(),
        classes=TRAINABLE_ATTACK_TYPES,
    )
    return ModelArtifact(estimator=estimator, metadata=metadata)


def write_synthetic_artifact(
    directory: Path, target: AttackType = AttackType.DOS
) -> tuple[Path, str]:
    """Serialize a synthetic artifact and return its path and SHA-256 digest.

    Args:
        directory: Directory to write the artifact into. It is created if needed.
        target: Attack type the estimator should favour.

    Returns:
        tuple[Path, str]: The written artifact path and its digest.
    """
    path = directory / SYNTHETIC_ARTIFACT_NAME
    save_artifact(make_artifact(target), path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return path, digest


def make_detection_input(label: str | None = None) -> DetectionInput:
    """Build a one-record detection input with every canonical feature.

    Args:
        label: Optional ground-truth label to attach to the record.

    Returns:
        DetectionInput: A complete, deterministic detection input.
    """
    features = {
        "flow_duration": 12000.0,
        "total_bytes": 1100.0,
        "total_packets": 5.0,
        "avg_packet_size": 220.0,
        "packet_rate": 400.0,
    }
    return DetectionInput(
        records=(DetectionRecord(features=features, label=label),),
        mapped_columns={},
    )


def synthetic_settings(directory: Path, **updates: Any) -> Settings:
    """Build settings that point at a freshly written synthetic artifact.

    Args:
        directory: Directory to write the synthetic artifact into.
        **updates: Additional ``Settings`` fields to override.

    Returns:
        Settings: A copy of the cached settings with the model fields replaced.
    """
    path, digest = write_synthetic_artifact(directory)
    values: dict[str, Any] = {
        "ACTIVE_MODEL_PATH": path,
        "ACTIVE_MODEL_SHA256": digest,
    }
    values.update(updates)
    return get_settings().model_copy(update=values)


__all__ = [
    "FixedEstimator",
    "SYNTHETIC_ARTIFACT_NAME",
    "SYNTHETIC_DOMINANT_PROBABILITY",
    "SYNTHETIC_MODEL_NAME",
    "SYNTHETIC_MODEL_VERSION",
    "SYNTHETIC_OTHER_PROBABILITY",
    "make_artifact",
    "make_detection_input",
    "synthetic_settings",
    "write_synthetic_artifact",
]
