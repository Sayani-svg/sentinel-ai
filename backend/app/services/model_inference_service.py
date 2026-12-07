"""Serve validated ML artifacts from the prediction endpoint."""

from __future__ import annotations

import hashlib
import math
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.core.config import Settings
from app.schemas.prediction import AttackType
from app.services.prediction_service import (
    AttackDetection,
    DetectionInput,
    ModelRunDetails,
    detect_attack,
    determine_severity,
)

_ML_DIR = Path(__file__).resolve().parents[3] / "ml"
if str(_ML_DIR) not in sys.path:
    sys.path.insert(0, str(_ML_DIR))

CONFIDENCE_CAVEAT = "Model confidence is not calibrated; treat it as a ranking signal."


class ModelInferenceError(RuntimeError):
    """Base class for failures serving an ML artifact."""


class ModelArtifactError(ModelInferenceError):
    """Raised when an artifact is absent, unreadable, or outside the contract."""


class ModelUnavailableError(ModelInferenceError):
    """Raised when the model is required but cannot be served."""


class ModelFeatureError(ModelInferenceError):
    """Raised when a log cannot provide every feature the model expects."""


class ModelPredictionError(ModelInferenceError):
    """Raised when an estimator returns an unusable probability matrix."""


@dataclass(frozen=True, slots=True)
class LoadedArtifact:
    """A validated artifact with its source identity."""

    artifact: Any
    path: Path
    sha256: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=4)
def _load_artifact_cached(path_text: str, expected_sha256: str) -> LoadedArtifact:
    path = Path(path_text)
    try:
        from src.inference import InferenceError, load_artifact
    except Exception as exc:
        raise ModelArtifactError(f"ML serving dependencies are unavailable: {exc}") from exc

    try:
        artifact = load_artifact(path)
    except InferenceError as exc:
        raise ModelArtifactError(str(exc)) from exc
    except Exception as exc:
        raise ModelArtifactError(
            f"The model artifact at {path} could not be loaded: {exc}"
        ) from exc

    digest = _sha256(path)
    if expected_sha256 and digest.lower() != expected_sha256.lower():
        raise ModelArtifactError(
            f"The model artifact at {path} has sha256 {digest}, expected "
            f"{expected_sha256}."
        )
    return LoadedArtifact(artifact=artifact, path=path, sha256=digest)


def load_active_artifact(settings: Settings) -> LoadedArtifact:
    """Load and verify the configured active artifact."""
    return _load_artifact_cached(
        str(settings.ACTIVE_MODEL_PATH),
        (settings.ACTIVE_MODEL_SHA256 or "").strip().lower(),
    )


def _feature_matrix(detection_input: DetectionInput) -> tuple[tuple[float, ...], ...]:
    try:
        from src.feature_engineering import MissingFeatureError, to_feature_matrix
    except Exception as exc:
        raise ModelArtifactError(f"Feature extraction is unavailable: {exc}") from exc

    try:
        matrix = to_feature_matrix(detection_input.records)
    except MissingFeatureError as exc:
        raise ModelFeatureError(str(exc)) from exc

    if not matrix:
        raise ModelFeatureError("There are no feature rows to score.")
    for row in matrix:
        if any(not math.isfinite(float(value)) for value in row):
            raise ModelFeatureError("A feature row contains a non-finite value.")
    return matrix


def predict_from_artifact(
    detection_input: DetectionInput,
    artifact: Any,
    *,
    path: Path | None = None,
    sha256: str | None = None,
) -> tuple[AttackDetection, ModelRunDetails]:
    """Classify a file with one validated artifact and return its provenance."""
    try:
        from src.feature_engineering import assert_feature_order
    except Exception as exc:
        raise ModelArtifactError(f"Feature validation is unavailable: {exc}") from exc

    try:
        assert_feature_order(artifact.metadata.feature_order)
    except Exception as exc:
        raise ModelArtifactError(str(exc)) from exc

    matrix = _feature_matrix(detection_input)
    classes = tuple(artifact.metadata.classes)
    try:
        raw_probabilities = artifact.estimator.predict_proba(matrix)
    except Exception as exc:
        raise ModelPredictionError(f"The model could not score this log: {exc}") from exc

    probabilities = [tuple(row) for row in raw_probabilities]
    if len(probabilities) != len(matrix):
        raise ModelPredictionError(
            f"The model returned {len(probabilities)} rows for {len(matrix)} records."
        )

    validated: list[tuple[float, ...]] = []
    for row in probabilities:
        if len(row) != len(classes):
            raise ModelPredictionError(
                f"The model returned {len(row)} probabilities for {len(classes)} classes."
            )
        try:
            values = tuple(float(value) for value in row)
        except (TypeError, ValueError) as exc:
            raise ModelPredictionError("A model probability is not numeric.") from exc
        if any(not math.isfinite(value) or value < 0.0 or value > 1.0 for value in values):
            raise ModelPredictionError("A model probability is outside 0.0..1.0.")
        if not math.isclose(sum(values), 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ModelPredictionError("A model probability row does not sum to 1.0.")
        validated.append(values)

    mass: dict[AttackType, float] = {}
    for row in validated:
        best = max(range(len(row)), key=lambda index: (row[index], -index))
        winner = classes[best]
        mass[winner] = mass.get(winner, 0.0) + row[best]

    attack_type = min(mass, key=lambda item: (-mass[item], classes.index(item)))
    confidence = round(min(1.0, max(0.0, mass[attack_type] / len(validated))), 4)
    class_probabilities = {
        attack.value: round(sum(row[index] for row in validated) / len(validated), 6)
        for index, attack in enumerate(classes)
    }

    detection = AttackDetection(
        attack_type=attack_type,
        confidence=confidence,
        severity=determine_severity(attack_type, confidence),
    )
    details = ModelRunDetails(
        prediction_source="model",
        model_status="loaded",
        model_name=str(artifact.metadata.model_name),
        model_version=str(artifact.metadata.version),
        model_artifact=path.name if path is not None else None,
        model_sha256=sha256,
        class_probabilities=class_probabilities,
        confidence_caveat=CONFIDENCE_CAVEAT,
    )
    return detection, details


def _rules(
    detection_input: DetectionInput, reason: str, settings: Settings
) -> tuple[AttackDetection, ModelRunDetails]:
    if not settings.ALLOW_RULES_FALLBACK:
        raise ModelUnavailableError(reason)

    detection = detect_attack(detection_input)
    return detection, ModelRunDetails(
        prediction_source="rules_fallback",
        model_status="unavailable",
        fallback_reason=reason,
        matched_rules=detection.matched_rules,
    )


def classify_file(
    detection_input: DetectionInput, settings: Settings
) -> tuple[AttackDetection, ModelRunDetails]:
    """Classify a file with the active artifact, or explicitly fall back."""
    try:
        loaded = load_active_artifact(settings)
    except ModelArtifactError as exc:
        return _rules(detection_input, str(exc), settings)

    try:
        return predict_from_artifact(
            detection_input,
            loaded.artifact,
            path=loaded.path,
            sha256=loaded.sha256,
        )
    except (ModelArtifactError, ModelPredictionError) as exc:
        return _rules(detection_input, str(exc), settings)


__all__ = [
    "CONFIDENCE_CAVEAT",
    "ModelArtifactError",
    "ModelFeatureError",
    "ModelInferenceError",
    "ModelPredictionError",
    "ModelUnavailableError",
    "classify_file",
    "load_active_artifact",
    "predict_from_artifact",
]
