"""The classifier contract, and the boundary a trained model will cross.

:func:`app.services.prediction_service.detect_attack` decides a classification
from a file, not from a row: it aggregates the numeric features into a
:class:`~app.services.prediction_service.FeatureSummary` and applies thresholds
to that. A trained classifier scores each row and aggregates afterwards. The
contract below is deliberately at *file* level so both fit behind it unchanged,
because a boundary drawn at row level would force the rule-based detector to be
rewritten in order to be swappable -- which is the opposite of swappable.

:class:`RuleBasedClassifier` is the current detector behind this contract. It is
not a stub or a placeholder: it is the behaviour the application has today, and
it stays the fallback in :mod:`src.inference` for as long as no artifact exists.

:class:`TrainingRequest` and :class:`TrainingRun` describe what a training run is
and what it must leave behind. :func:`train_classifier` fits a deterministic
scikit-learn RandomForest against a supplied validated dataset. It never
fabricates rows: an empty dataset is refused, and a caller asking for a model
this build does not implement is told so with a typed error.
"""

from __future__ import annotations

import platform
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Final

import numpy as np
from app.schemas.prediction import AttackType
from app.services.prediction_service import (
    AttackDetection,
    DetectionInput,
    detect_attack,
)

from src.config import MODEL_VERSION, RANDOM_FOREST_MODEL, RANDOM_STATE
from src.dataset_validation import TrainingDataset, require_complete_dataset
from src.feature_engineering import feature_names
from src.preprocessing import CLASS_COUNT, TRAINABLE_ATTACK_TYPES, label_to_index

#: Confidence below which a trained model is not trusted to answer alone, and the
#: rule-based detector decides instead. Stated once so the threshold can be tuned
#: without hunting through the selection logic.
MODEL_CONFIDENCE_FLOOR: Final[float] = 0.5

#: Fixed forest size. Deliberately not tuned: this milestone establishes the
#: training path, not a model-selection result.
RANDOM_FOREST_TREES: Final[int] = 200

MetadataValue = str | int | float | bool | None


class ClassifierSource(StrEnum):
    """Which classifier produced a result.

    Recorded on every classification so a later review can tell a learned answer
    from a heuristic one. Without it, a report that says ``BruteForce`` gives no
    indication of whether a model or a threshold produced it, which is the first
    question anyone asks of a detection they intend to act on.
    """

    #: A trained artifact decided.
    MODEL = "model"

    #: The rule-based detector decided.
    RULES = "rules"


class TrainingError(RuntimeError):
    """Base class for failures around producing a trained model."""


class TrainingDataUnavailableError(TrainingError):
    """Raised when a training run is attempted with no real dataset.

    Refused rather than satisfied with generated rows. A model trained on
    synthetic data reports a real accuracy figure that describes the synthetic
    data, and that figure then circulates as though it described the threat
    traffic the model will actually see.
    """


class EstimatorUnavailableError(TrainingError):
    """Raised when the requested estimator is not implemented here."""


def _class_code(value: object) -> int:
    """Map a fitted estimator's class label to a Sentinel class code."""
    if isinstance(value, (int, np.integer)):
        code = int(value)
    elif isinstance(value, AttackType):
        code = label_to_index(value)
    elif isinstance(value, str):
        code = label_to_index(value)
    else:
        raise TrainingError(f"An estimator returned an unknown class {value!r}.")
    if not 0 <= code < CLASS_COUNT:
        raise TrainingError(f"Class code {code} is outside the trainable vocabulary.")
    return code


def _runtime_versions() -> dict[str, str]:
    """Return runtime versions needed to reproduce a fitted artifact."""
    import sklearn

    return {
        "python": platform.python_version(),
        "numpy": str(np.__version__),
        "scikit_learn": str(sklearn.__version__),
    }


def _model_configuration(
    estimator: object, *, random_state: int
) -> dict[str, MetadataValue]:
    """Return the estimator configuration actually used for a fit."""
    return {
        "estimator": type(estimator).__name__,
        "n_estimators": getattr(estimator, "n_estimators", RANDOM_FOREST_TREES),
        "random_state": getattr(estimator, "random_state", random_state),
        "class_weight": getattr(estimator, "class_weight", "balanced"),
        "n_jobs": getattr(estimator, "n_jobs", 1),
    }


class _AlignedEstimator:
    """Expose one probability column per trainable class, in code order.

    A forest fitted on a dataset that lacks some classes reports only the
    classes it saw. Artifact metadata, however, promises a column per trainable
    class. This adapter keeps that promise by placing each returned column at
    its code position and zero-filling absent classes.
    """

    def __init__(
        self, estimator: object, present_codes: Sequence[int]
    ) -> None:
        self._estimator = estimator
        self.classes_ = TRAINABLE_ATTACK_TYPES
        declared = getattr(estimator, "classes_", None)
        self._source_codes = (
            tuple(present_codes) if declared is None else tuple(_class_code(v) for v in declared)
        )

    def predict_proba(self, features: Sequence[Sequence[float]]) -> np.ndarray:
        """Return full-width probabilities in trainable-class code order."""
        probabilities = np.asarray(self._estimator.predict_proba(features), dtype=float)
        if probabilities.ndim != 2:
            raise TrainingError("An estimator returned a non-matrix probability array.")
        if probabilities.shape[1] != len(self._source_codes):
            raise TrainingError(
                f"An estimator returned {probabilities.shape[1]} probability "
                f"column(s) for {len(self._source_codes)} declared class(es)."
            )
        aligned = np.zeros((probabilities.shape[0], CLASS_COUNT), dtype=float)
        for column, code in enumerate(self._source_codes):
            aligned[:, code] = probabilities[:, column]
        return aligned


@dataclass(frozen=True, slots=True)
class ClassifiedResult:
    """One file's classification, with its provenance.

    Attributes:
        attack_type: The class decided.
        confidence: Strength of the decision, in ``0.0..1.0``.
        source: Which classifier decided.
        detail: Free-form note for logs, such as the rules that fired. Never
            returned to a client.
    """

    attack_type: AttackType
    confidence: float
    source: ClassifierSource
    detail: str = ""


@dataclass(frozen=True, slots=True)
class TrainingRequest:
    """Everything a training run needs stated up front.

    Args are validated by :meth:`validate` rather than at construction, so an
    incomplete request can be built and inspected.

    Attributes:
        dataset: The validated rows to learn from.
        model_name: Identifier of the estimator to fit, matching
            ``Settings.DEFAULT_MODEL``.
        feature_order: Canonical feature order the run trains against. Defaults to
            this build's order.
        random_state: Seed for the split and the estimator, matching
            ``Settings.RANDOM_STATE``.
        version: Version label for the resulting artifact.
        allow_incomplete_dataset: Explicit opt-in for a dataset that was only
            partially loaded from its sources.
        split_seed: Seed used by the deterministic splitter, when known.
        split_proportions: Requested split proportions, when known.
        source_file_sha256: Dataset source-file name to SHA-256 digest.
    """

    dataset: TrainingDataset
    model_name: str
    feature_order: tuple[str, ...] = field(default_factory=feature_names)
    random_state: int = RANDOM_STATE
    version: str = MODEL_VERSION
    allow_incomplete_dataset: bool = False
    split_seed: int | None = None
    split_proportions: Mapping[str, float] = field(default_factory=dict)
    source_file_sha256: tuple[tuple[str, str], ...] = ()

    def validate(self) -> None:
        """Check the request can produce a model.

        Raises:
            TrainingError: If the dataset is empty, names no usable feature, or
                the feature order disagrees with the dataset's own.
            src.dataset_validation.IncompleteDatasetError: If the dataset was
                partially loaded without the explicit opt-in.
        """
        require_complete_dataset(
            self.dataset, allow_incomplete=self.allow_incomplete_dataset
        )
        if not len(self.dataset):
            raise TrainingDataUnavailableError("The training request holds no rows.")
        if self.dataset.feature_order != self.feature_order:
            raise TrainingError(
                f"The request trains against {list(self.feature_order)} but the "
                f"dataset was validated against "
                f"{list(self.dataset.feature_order)}. They must agree, or the "
                "artifact would be served against vectors it never saw."
            )


@dataclass(frozen=True, slots=True)
class TrainingRun:
    """What a completed training run left behind.

    This is the metadata an artifact has to carry, not a performance claim. The
    ``model_versions`` table holds accuracy and friends, and nothing here is
    written to the database: the models are not this package's to persist.

    Attributes:
        model_name: Estimator that was fitted.
        version: Version label for the artifact.
        feature_order: Feature order the artifact expects, positionally.
        classes: Classes the artifact can predict, in code order.
        rows_trained: Rows the run consumed.
        class_counts: Rows per class at training time.
        trained_at: When the run finished.
        dataset_complete: Whether the source load was complete.
        incomplete_reasons: Explanations retained when the load was incomplete.
        random_state: Seed used by the fitted estimator.
        model_config: Estimator hyperparameters used for the fit.
        split_seed: Seed used by the deterministic splitter.
        split_proportions: Requested split proportions.
        source_file_sha256: Dataset source-file name to SHA-256 digest.
        versions: Runtime library versions recorded at fit time.
    """

    model_name: str
    version: str
    feature_order: tuple[str, ...]
    classes: tuple[AttackType, ...]
    rows_trained: int
    class_counts: dict[AttackType, int]
    trained_at: datetime
    dataset_complete: bool = True
    incomplete_reasons: tuple[str, ...] = ()
    random_state: int | None = None
    model_config: Mapping[str, MetadataValue] = field(default_factory=dict)
    split_seed: int | None = None
    split_proportions: Mapping[str, float] = field(default_factory=dict)
    source_file_sha256: tuple[tuple[str, str], ...] = ()
    versions: Mapping[str, str] = field(default_factory=dict)


class Classifier(ABC):
    """What anything that classifies a log file must be able to do.

    Implementations are interchangeable behind this contract. The application
    depends on the contract, never on a concrete classifier, which is what makes
    the rule-based detector a genuine fallback rather than a branch that has to
    be remembered at every call site.
    """

    #: Feature order this classifier's vectors are positional against.
    @property
    @abstractmethod
    def feature_order(self) -> tuple[str, ...]:
        """Return the feature names, in the order vectors must supply them.

        Returns:
            tuple[str, ...]: One name per position.
        """

    @property
    @abstractmethod
    def source(self) -> ClassifierSource:
        """Return which source this classifier reports.

        Returns:
            ClassifierSource: The value stamped on its results.
        """

    @abstractmethod
    def classify(self, detection_input: DetectionInput) -> ClassifiedResult:
        """Classify one prepared log file.

        Args:
            detection_input: The file's records in the canonical feature space.

        Returns:
            ClassifiedResult: The class, the confidence behind it, and which
            classifier decided.
        """


class RuleBasedClassifier(Classifier):
    """The detector that exists today, behind the shared contract.

    Wraps :func:`~app.services.prediction_service.detect_attack` without
    reinterpreting it. Its thresholds and corroboration counting are unchanged;
    the only thing added is the provenance stamp, so a result produced by this
    path is distinguishable from a learned one.
    """

    @property
    def feature_order(self) -> tuple[str, ...]:
        """Return the canonical feature order the rules read.

        Returns:
            tuple[str, ...]: One name per position.
        """
        return feature_names()

    @property
    def source(self) -> ClassifierSource:
        """Return that this classifier reports rule-based results.

        Returns:
            ClassifierSource: :attr:`ClassifierSource.RULES`.
        """
        return ClassifierSource.RULES

    def classify(self, detection_input: DetectionInput) -> ClassifiedResult:
        """Classify a file with the existing heuristics.

        Args:
            detection_input: The file's records in the canonical feature space.

        Returns:
            ClassifiedResult: The heuristic verdict, stamped as
            :attr:`ClassifierSource.RULES`.
        """
        detection: AttackDetection = detect_attack(detection_input)
        return ClassifiedResult(
            attack_type=detection.attack_type,
            confidence=detection.confidence,
            source=ClassifierSource.RULES,
            detail="; ".join(detection.matched_rules),
        )


def build_training_run(
    request: TrainingRequest,
    *,
    trained_at: datetime,
    model_config: Mapping[str, MetadataValue] | None = None,
    versions: Mapping[str, str] | None = None,
) -> TrainingRun:
    """Describe the artifact a completed run leaves behind.

    Separated from fitting so the shape of a run's metadata is settled and
    testable independently of the estimator.

    Args:
        request: The validated request describing the run.
        trained_at: When the run finished.
        model_config: Estimator configuration to record on the run.
        versions: Runtime versions to record on the run.

    Returns:
        TrainingRun: Metadata for the resulting artifact.

    Raises:
        TrainingError: If the request does not validate.
    """
    request.validate()
    return TrainingRun(
        model_name=request.model_name,
        version=request.version,
        feature_order=request.feature_order,
        classes=_declared_classes(request.dataset),
        rows_trained=len(request.dataset),
        class_counts=dict(request.dataset.class_counts),
        trained_at=trained_at,
        dataset_complete=request.dataset.completeness.complete,
        incomplete_reasons=request.dataset.completeness.reasons,
        random_state=request.random_state,
        model_config=dict(model_config or {}),
        split_seed=request.split_seed,
        split_proportions=dict(request.split_proportions),
        source_file_sha256=request.source_file_sha256,
        versions=dict(versions or {}),
    )


def _declared_classes(dataset: TrainingDataset) -> tuple[AttackType, ...]:
    """Return the classes present, in integer-code order.

    Args:
        dataset: The validated dataset.

    Returns:
        tuple[AttackType, ...]: Classes ordered by their label code, which is
        what a probabilistic estimator's column order is built from.
    """
    from src.preprocessing import label_to_index

    return tuple(sorted(dataset.labels, key=label_to_index))


def train_classifier(
    request: TrainingRequest, estimator: object | None = None
) -> tuple[Classifier, TrainingRun]:
    """Fit a deterministic classifier from a validated dataset.

    Args:
        request: The run to perform.
        estimator: Optional fittable estimator, mainly for tests. When omitted,
            a fixed-scikit-learn RandomForest is created.

    Returns:
        tuple[Classifier, TrainingRun]: The fitted classifier and its metadata.

    Raises:
        TrainingError: If the request does not validate or fitting fails.
        TrainingDataUnavailableError: If the dataset holds no rows.
        EstimatorUnavailableError: If the requested model is not implemented.
    """
    request.validate()

    if not len(request.dataset):
        raise TrainingDataUnavailableError(
            "The dataset holds no rows. Training needs a real benchmark in the "
            "dataset directory; this package will not generate one."
        )
    if request.model_name != RANDOM_FOREST_MODEL:
        raise EstimatorUnavailableError(
            f"No estimator is wired up for {request.model_name!r}. This build "
            f"trains {RANDOM_FOREST_MODEL!r}; the rule-based detector remains "
            "the fallback for every other model name."
        )

    if estimator is None:
        try:
            from sklearn.ensemble import RandomForestClassifier
        except ImportError as exc:
            raise EstimatorUnavailableError(
                "scikit-learn is required to fit the RandomForest estimator."
            ) from exc
        estimator = RandomForestClassifier(
            n_estimators=RANDOM_FOREST_TREES,
            random_state=request.random_state,
            class_weight="balanced",
            n_jobs=1,
        )

    features = request.dataset.feature_matrix
    codes = request.dataset.label_codes
    estimator.fit(features, codes)
    present_codes = tuple(int(code) for code in np.unique(codes))
    aligned = _AlignedEstimator(estimator, present_codes)
    model_config = _model_configuration(estimator, random_state=request.random_state)
    versions = _runtime_versions()
    trained_at = datetime.now(timezone.utc)
    run = build_training_run(
        request,
        trained_at=trained_at,
        model_config=model_config,
        versions=versions,
    )

    from src.inference import ArtifactMetadata, ModelArtifact, ModelClassifier

    artifact = ModelArtifact(
        estimator=aligned,
        metadata=ArtifactMetadata(
            model_name=request.model_name,
            version=request.version,
            feature_order=request.feature_order,
            classes=TRAINABLE_ATTACK_TYPES,
            random_state=request.random_state,
            model_config=model_config,
            class_to_index={
                attack_type: label_to_index(attack_type)
                for attack_type in TRAINABLE_ATTACK_TYPES
            },
            training_rows=len(request.dataset),
            split_seed=request.split_seed,
            split_proportions=request.split_proportions,
            source_file_sha256=request.source_file_sha256,
            versions=versions,
        ),
    )
    artifact.validate()
    return ModelClassifier(artifact), run


def summarise_run(run: TrainingRun) -> str:
    """Summarise a training run for a log line.

    Args:
        run: The run to describe.

    Returns:
        str: A one-line summary naming the model, version, rows and classes.
    """
    counts = ", ".join(
        f"{attack_type.value}={count}" for attack_type, count in run.class_counts.items()
    )
    return (
        f"{run.model_name} v{run.version}: {run.rows_trained} row(s) over "
        f"{len(run.feature_order)} feature(s); {counts}"
    )


def assert_decision_range(confidence: float) -> float:
    """Check a confidence is in ``0.0..1.0``.

    Args:
        confidence: The confidence to check.

    Returns:
        float: The value, unchanged.

    Raises:
        ValueError: If it falls outside the range the ``predictions.confidence``
            column accepts.
    """
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(
            f"Confidence {confidence!r} is outside 0.0..1.0, which is the range "
            "the predictions table accepts."
        )
    return confidence