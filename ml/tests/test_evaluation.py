"""Evaluation must refuse a partial dataset unless explicitly allowed."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from app.schemas.prediction import AttackType

from src.dataset_validation import (
    DatasetCompleteness,
    IncompleteDatasetError,
    dataset_from_records,
    validate_arrays,
)
from src.evaluation import (
    EvaluationDataError,
    assert_evaluation_ready,
    evaluate_estimator,
)
from src.feature_engineering import feature_names
from src.preprocessing import CLASS_COUNT, TRAINABLE_ATTACK_TYPES, label_to_index


def _dataset(*, complete: bool) -> "object":
    """Return a two-class dataset with the requested completeness record."""
    width = len(feature_names())
    completeness = DatasetCompleteness(complete=complete)
    if not complete:
        completeness = DatasetCompleteness(
            complete=False,
            truncated_paths=(Path("day1.csv"),),
            reasons=("day1.csv exceeded the backend parser row cap and was truncated.",),
        )
    return dataset_from_records(
        [
            ((1.0,) * width, AttackType.BENIGN),
            ((2.0,) * width, AttackType.DOS),
        ],
        completeness=completeness,
    )


def test_complete_dataset_is_evaluation_ready() -> None:
    """A complete source load needs no opt-in."""
    assert_evaluation_ready(_dataset(complete=True))


def test_incomplete_dataset_is_refused_by_default() -> None:
    """Evaluation must not report metrics over a capped view of the source."""
    with pytest.raises(EvaluationDataError) as excinfo:
        assert_evaluation_ready(_dataset(complete=False))

    assert "allow_incomplete_dataset=True" in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, IncompleteDatasetError)


def test_explicit_incomplete_dataset_opt_in_allows_evaluation() -> None:
    """The same named opt-in as training must permit an incomplete evaluation."""
    assert_evaluation_ready(
        _dataset(complete=False), allow_incomplete_dataset=True
    )


class ProbabilityEstimator:
    """A row-level estimator double returning stated probabilities."""

    def __init__(
        self, rows: list[list[float]], classes: tuple[AttackType, ...]
    ) -> None:
        self.classes_ = classes
        self.rows = rows

    def predict_proba(self, features: object) -> np.ndarray:
        return np.asarray(self.rows, dtype=float)


def _one_hot(code: int) -> list[float]:
    row = [0.0] * CLASS_COUNT
    row[code] = 1.0
    return row


def _row_evaluation_dataset() -> object:
    width = len(feature_names())
    benign = label_to_index(AttackType.BENIGN)
    dos = label_to_index(AttackType.DOS)
    return dataset_from_records(
        [
            ((1.0,) * width, AttackType.BENIGN),
            ((2.0,) * width, AttackType.DOS),
            ((3.0,) * width, AttackType.BENIGN),
            ((4.0,) * width, AttackType.DOS),
        ]
    )


def test_row_evaluation_reports_all_required_metrics() -> None:
    """Metrics must be row-level, fixed-order and explicit about zero division."""
    benign = label_to_index(AttackType.BENIGN)
    dos = label_to_index(AttackType.DOS)
    estimator = ProbabilityEstimator(
        [_one_hot(benign), _one_hot(dos), _one_hot(dos), _one_hot(benign)],
        TRAINABLE_ATTACK_TYPES,
    )

    report = evaluate_estimator(estimator, _row_evaluation_dataset())

    assert report.total_rows == 4
    assert report.class_order == TRAINABLE_ATTACK_TYPES
    assert report.accuracy == pytest.approx(0.5)
    assert report.macro_f1 == pytest.approx(0.125)
    assert report.weighted_f1 == pytest.approx(0.5)
    assert set(report.per_class) == set(TRAINABLE_ATTACK_TYPES)
    assert report.per_class[AttackType.BENIGN].precision == pytest.approx(0.5)
    assert report.per_class[AttackType.BENIGN].recall == pytest.approx(0.5)
    assert report.per_class[AttackType.BENIGN].f1 == pytest.approx(0.5)
    assert report.per_class[AttackType.BENIGN].support == 2
    assert len(report.confusion_matrix) == CLASS_COUNT
    assert all(len(row) == CLASS_COUNT for row in report.confusion_matrix)
    assert report.confusion_matrix[benign][benign] == 1
    assert report.confusion_matrix[benign][dos] == 1
    assert report.confusion_matrix[dos][benign] == 1
    assert report.confusion_matrix[dos][dos] == 1


def test_row_evaluation_zero_division_is_reported_as_zero() -> None:
    """A class with no predictions or support must not raise or invent a score."""
    benign = label_to_index(AttackType.BENIGN)
    width = len(feature_names())
    dataset = validate_arrays(
        np.array([[(1.0,) * width]], dtype=float).reshape(1, width),
        np.array([benign], dtype=np.uint8),
        feature_names(),
        require_class_coverage=False,
    )
    estimator = ProbabilityEstimator([_one_hot(benign)], TRAINABLE_ATTACK_TYPES)

    report = evaluate_estimator(estimator, dataset)

    for attack_type in TRAINABLE_ATTACK_TYPES:
        if attack_type is AttackType.BENIGN:
            continue
        metrics = report.per_class[attack_type]
        assert (metrics.precision, metrics.recall, metrics.f1, metrics.support) == (
            0.0,
            0.0,
            0.0,
            0,
        )


def test_row_evaluation_rejects_misaligned_probability_columns() -> None:
    """Column counts must match the estimator's declared class mapping."""
    estimator = ProbabilityEstimator(
        [[1.0, 0.0, 0.0]] * 4, (AttackType.BENIGN, AttackType.DOS)
    )

    with pytest.raises(EvaluationDataError):
        evaluate_estimator(estimator, _row_evaluation_dataset())
