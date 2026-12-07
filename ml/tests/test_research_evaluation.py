"""Research evaluation must be validation-only, complete, and auditable."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pytest
from app.schemas.prediction import AttackType

from src.dataset_validation import dataset_from_records
from src.feature_engineering import feature_names
from src.preprocessing import CLASS_COUNT, TRAINABLE_ATTACK_TYPES
from src.research_evaluation import (
    ResearchEvaluationError,
    _compute_research_metrics,
    _write_outputs,
    verify_fit_isolation,
)


@dataclass(frozen=True, slots=True)
class _FakeSplit:
    arrays: Mapping[str, np.ndarray]

    def rows(self, name: str) -> np.ndarray:
        return self.arrays[name]


@dataclass(frozen=True, slots=True)
class _FakeCache:
    split: _FakeSplit


@dataclass(frozen=True, slots=True)
class _FakeMetadata:
    training_rows: int


@dataclass(frozen=True, slots=True)
class _FakeArtifact:
    metadata: _FakeMetadata


def _report(train: int, validation: int, test: int) -> dict[str, Any]:
    return {
        "split_report": {
            "row_counts": {"train": train, "validation": validation, "test": test}
        },
        "training_metadata": {"rows_trained": train},
        "validation_rows": validation,
    }


class IdentityEstimator:
    """Return one fixed probability row per class in declaration order."""

    def __init__(self) -> None:
        self.classes_ = TRAINABLE_ATTACK_TYPES

    def predict_proba(self, features: object) -> np.ndarray:
        size = np.asarray(features).shape[0]
        rows = np.zeros((size, CLASS_COUNT), dtype=float)
        rows[np.arange(size), np.arange(size) % CLASS_COUNT] = 1.0
        return rows


def test_fit_isolation_accepts_disjoint_train_only_fit() -> None:
    """Matching counts and zero overlaps must pass the audit."""
    arrays = {
        "train": np.arange(6, dtype=np.int64),
        "validation": np.arange(6, 8, dtype=np.int64),
        "test": np.arange(8, 10, dtype=np.int64),
    }
    result = verify_fit_isolation(
        _FakeCache(_FakeSplit(arrays)), _report(6, 2, 2), _FakeArtifact(_FakeMetadata(6))
    )
    assert result["consistent"] is True
    assert result["observed_split_rows"] == {"train": 6, "validation": 2, "test": 2}
    assert result["test_rows_used_for_fit"] == 0
    assert result["test_rows_scored_for_research"] == 0


def test_fit_isolation_refuses_validation_rows_in_fit() -> None:
    """Any overlap between train and validation must stop research reporting."""
    arrays = {
        "train": np.arange(6, dtype=np.int64),
        "validation": np.arange(4, 8, dtype=np.int64),
        "test": np.arange(8, 10, dtype=np.int64),
    }
    with pytest.raises(ResearchEvaluationError, match="does not reconcile"):
        verify_fit_isolation(
            _FakeCache(_FakeSplit(arrays)),
            _report(6, 4, 2),
            _FakeArtifact(_FakeMetadata(6)),
        )


def test_research_metrics_cover_all_classes_and_write_labelled_tables(tmp_path: Path) -> None:
    """Perfect probabilities must produce complete, internally consistent tables."""
    width = len(feature_names())
    records = [
        ((float(code + 1),) * width, attack_type)
        for code, attack_type in enumerate(TRAINABLE_ATTACK_TYPES)
    ]
    dataset = dataset_from_records(records)
    metrics = _compute_research_metrics(
        IdentityEstimator(), dataset, seed=42, repeats=2
    )

    assert metrics["rows"] == CLASS_COUNT
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["weighted_f1"] == 1.0
    assert [item["class"] for item in metrics["per_class"]] == [
        item.value for item in TRAINABLE_ATTACK_TYPES
    ]
    assert all(item["false_negative_rate"] == 0.0 for item in metrics["per_class"])
    assert metrics["ranking"]["roc_auc_ovr_macro"] == 1.0
    assert metrics["ranking"]["pr_auc_macro"] == 1.0
    assert list(metrics["confusion_matrix"]["class_order"]) == [
        item.value for item in TRAINABLE_ATTACK_TYPES
    ]
    assert len(metrics["permutation_importance"]["features"]) == width

    paths = _write_outputs(tmp_path, {"metrics": metrics})
    assert paths["report"].is_file()
    assert paths["per_class"].is_file()
    assert paths["confusion_matrix"].is_file()
    assert paths["permutation_importance"].is_file()
    assert paths["per_class"].read_text(encoding="utf-8").startswith("class,precision")
    assert paths["confusion_matrix"].read_text(encoding="utf-8").splitlines()[0] == (
        "true\\predicted,Benign,DoS,DDoS,PortScan,Bot,BruteForce,WebAttack,"
        "Infiltration,row_total"
    )


def test_ranking_is_skipped_when_a_class_has_no_negatives() -> None:
    """A binary AUC is undefined when a class is present in every validation row."""
    width = len(feature_names())
    dataset = dataset_from_records(
        [((1.0,) * width, AttackType.BENIGN), ((2.0,) * width, AttackType.DOS)]
    )
    metrics = _compute_research_metrics(
        IdentityEstimator(), dataset, seed=42, repeats=2
    )
    assert metrics["ranking"]["all_classes_have_both_outcomes"] is False
    assert metrics["ranking"]["roc_auc_ovr_macro"] is None
