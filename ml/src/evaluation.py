"""Row-level evaluation for research experiments.

The metrics here are computed from one estimator probability row per dataset
row. File-level aggregation and serving fallback rules are deliberately absent:
they belong to deployment behavior, not to a baseline experiment's accuracy
claim.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np
from app.schemas.prediction import AttackType

from src.dataset_validation import (
    IncompleteDatasetError,
    TrainingDataset,
    require_complete_dataset,
)
from src.preprocessing import (
    CLASS_COUNT,
    INDEX_TO_LABEL,
    TRAINABLE_ATTACK_TYPES,
    LabelMappingError,
    label_to_index,
)


class EvaluationDataError(ValueError):
    """Raised when evaluation inputs cannot produce an honest report."""


def assert_evaluation_ready(
    dataset: TrainingDataset, *, allow_incomplete_dataset: bool = False
) -> None:
    """Check that a dataset is complete enough to evaluate.

    Args:
        dataset: Dataset about to be evaluated.
        allow_incomplete_dataset: Explicit opt-in for a partial source load.

    Raises:
        EvaluationDataError: If the dataset was partially loaded without opt-in.
    """
    try:
        require_complete_dataset(
            dataset, allow_incomplete=allow_incomplete_dataset
        )
    except IncompleteDatasetError as exc:
        raise EvaluationDataError(str(exc)) from exc


@runtime_checkable
class RowProbabilisticEstimator(Protocol):
    """The row-level estimator contract evaluation needs."""

    classes_: Any

    def predict_proba(self, features: Any) -> Any:
        """Return one probability row per input row."""
        ...


@dataclass(frozen=True, slots=True)
class ClassMetrics:
    """Precision, recall, F1 and support for one class."""

    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """Row-level metrics over a fixed, ordered class vocabulary."""

    accuracy: float
    macro_f1: float
    weighted_f1: float
    per_class: dict[AttackType, ClassMetrics]
    confusion_matrix: tuple[tuple[int, ...], ...]
    total_rows: int
    class_order: tuple[AttackType, ...] = TRAINABLE_ATTACK_TYPES


def _class_code(value: object) -> int:
    """Map an estimator class label to a Sentinel trainable class code."""
    try:
        if isinstance(value, (int, np.integer)):
            code = int(value)
        else:
            code = label_to_index(value)
    except (LabelMappingError, TypeError, ValueError) as exc:
        raise EvaluationDataError(f"Estimator declares unknown class {value!r}.") from exc
    if not 0 <= code < CLASS_COUNT:
        raise EvaluationDataError(
            f"Estimator class code {code} is outside 0..{CLASS_COUNT - 1}."
        )
    return code


def _declared_codes(estimator: RowProbabilisticEstimator) -> tuple[int, ...]:
    """Return probability-column class codes in estimator column order."""
    declared = getattr(estimator, "classes_", None)
    if declared is None:
        raise EvaluationDataError(
            "The estimator must declare classes_ so probability columns can be "
            "mapped to labels."
        )
    codes = tuple(_class_code(value) for value in declared)
    if len(set(codes)) != len(codes):
        raise EvaluationDataError("The estimator declared duplicate class codes.")
    return codes


def evaluate_estimator(
    estimator: RowProbabilisticEstimator,
    dataset: TrainingDataset,
    *,
    allow_incomplete_dataset: bool = False,
) -> EvaluationReport:
    """Score every dataset row once and return fixed-order classification metrics.

    Args:
        estimator: A row-level probabilistic estimator with ``classes_``.
        dataset: The labeled rows to score.
        allow_incomplete_dataset: Explicit opt-in for a partial source load.

    Returns:
        EvaluationReport: Accuracy, macro/weighted F1, per-class metrics for all
        eight trainable classes, and an 8x8 confusion matrix.

    Raises:
        EvaluationDataError: If the dataset is unusable or probability columns
            cannot be aligned to the fixed class vocabulary.
    """
    try:
        require_complete_dataset(
            dataset, allow_incomplete=allow_incomplete_dataset
        )
    except IncompleteDatasetError as exc:
        raise EvaluationDataError(str(exc)) from exc

    codes = _declared_codes(estimator)
    probabilities = np.asarray(estimator.predict_proba(dataset.feature_matrix), dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[0] != len(dataset):
        raise EvaluationDataError(
            "The estimator returned a probability matrix that does not align with "
            "the evaluation rows."
        )
    if probabilities.shape[1] != len(codes):
        raise EvaluationDataError(
            f"The estimator returned {probabilities.shape[1]} probability column(s) "
            f"for {len(codes)} declared class(es)."
        )
    if not np.isfinite(probabilities).all():
        raise EvaluationDataError("The estimator returned non-finite probabilities.")

    true_codes = np.asarray(dataset.label_codes, dtype=np.int64)
    predicted_codes = np.asarray(codes, dtype=np.int64)[
        np.argmax(probabilities, axis=1)
    ]

    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_recall_fscore_support,
    )

    labels = np.arange(CLASS_COUNT, dtype=np.int64)
    precision, recall, f1, support = precision_recall_fscore_support(
        true_codes,
        predicted_codes,
        labels=labels,
        zero_division=0,
    )
    matrix = confusion_matrix(true_codes, predicted_codes, labels=labels)
    per_class = {
        INDEX_TO_LABEL[code]: ClassMetrics(
            precision=float(precision[code]),
            recall=float(recall[code]),
            f1=float(f1[code]),
            support=int(support[code]),
        )
        for code in range(CLASS_COUNT)
    }
    return EvaluationReport(
        accuracy=float(accuracy_score(true_codes, predicted_codes)),
        macro_f1=float(
            f1_score(
                true_codes,
                predicted_codes,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        weighted_f1=float(
            f1_score(
                true_codes,
                predicted_codes,
                labels=labels,
                average="weighted",
                zero_division=0,
            )
        ),
        per_class=per_class,
        confusion_matrix=tuple(
            tuple(int(value) for value in row) for row in matrix
        ),
        total_rows=int(len(dataset)),
    )


__all__ = [
    "ClassMetrics",
    "EvaluationDataError",
    "EvaluationReport",
    "RowProbabilisticEstimator",
    "assert_evaluation_ready",
    "evaluate_estimator",
]
