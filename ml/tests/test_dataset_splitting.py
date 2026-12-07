"""Leakage-aware split tests.

A split is unsafe if it drops rows, repeats rows, or lets the same feature vector
appear in more than one partition. These tests treat the group, not the row, as
the unit that must stay intact, and check that the report can prove it.
"""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest
from app.schemas.prediction import AttackType

from src.dataset_splitting import (
    DEFAULT_PROPORTIONS,
    SPLIT_NAMES,
    SplitConfigurationError,
    SplitInputError,
    SplitValidationError,
    assert_no_group_crossing,
    describe_split,
    split_dataset,
)
from src.data_loader import DatasetFormat, load_dataset_file
from src.dataset_validation import (
    EmptyDatasetError,
    TrainingDataset,
    dataset_from_records,
)
from src.feature_engineering import feature_names
from src.preprocessing import TRAINABLE_ATTACK_TYPES


def _vector(value: float = 0.0, *, first: float | None = None) -> tuple[float, ...]:
    """Return a valid five-feature vector."""
    values = [value for _ in feature_names()]
    if first is not None:
        values[0] = first
    return tuple(values)


def _dataset(
    records: Sequence[tuple[tuple[float, ...], AttackType]],
) -> TrainingDataset:
    """Return a validated dataset from explicit records."""
    return dataset_from_records(list(records))


def _repeated_groups(
    specs: Sequence[tuple[float, int, AttackType]],
) -> list[tuple[tuple[float, ...], AttackType]]:
    """Expand (first feature, row count, label) specs into explicit records."""
    records: list[tuple[tuple[float, ...], AttackType]] = []
    for value, count, label in specs:
        records.extend((_vector(first=value), label) for _ in range(count))
    return records


def test_same_seed_produces_identical_split() -> None:
    """Repeated calls with the same seed must return identical partitions."""
    dataset = _dataset(
        [(_vector(first=float(index)), AttackType.BENIGN if index % 3 else AttackType.DOS)
         for index in range(60)]
    )
    first = split_dataset(dataset, seed=17)
    second = split_dataset(dataset, seed=17)
    for name in SPLIT_NAMES:
        np.testing.assert_array_equal(first.indices[name], second.indices[name])
    assert first.report == second.report


def test_different_seeds_change_group_order_but_not_row_set() -> None:
    """Changing the seed may reorder groups but must still partition all rows."""
    dataset = _dataset(
        [(_vector(first=float(index)), AttackType.BENIGN if index % 2 else AttackType.BOT)
         for index in range(80)]
    )
    first = split_dataset(dataset, seed=1)
    second = split_dataset(dataset, seed=999)
    for result in (first, second):
        np.testing.assert_array_equal(
            np.sort(np.concatenate([result.indices[name] for name in SPLIT_NAMES])),
            np.arange(len(dataset)),
        )
        assert_no_group_crossing(result)


def test_every_source_row_is_assigned_exactly_once() -> None:
    """A split must be a strict partition, even with duplicate vectors."""
    dataset = _dataset(
        [
            (_vector(1.0), AttackType.BENIGN),
            (_vector(1.0), AttackType.BENIGN),
            (_vector(2.0), AttackType.DOS),
            (_vector(2.0), AttackType.BENIGN),
            (_vector(3.0), AttackType.DOS),
            (_vector(3.0), AttackType.DOS),
        ]
    )
    result = split_dataset(dataset, seed=42)
    assigned = np.concatenate([result.indices[name] for name in SPLIT_NAMES])
    np.testing.assert_array_equal(np.sort(assigned), np.arange(len(dataset)))


def test_identical_feature_vectors_never_cross_splits() -> None:
    """Exact five-feature-vector duplicates stay in one split."""
    dataset = _dataset(
        [(_vector(first=float(index % 4)), AttackType.BENIGN if index % 2 else AttackType.DOS)
         for index in range(40)]
    )
    result = split_dataset(dataset, seed=3)
    split_for_row = np.empty(len(dataset), dtype=np.int64)
    for split_index, name in enumerate(SPLIT_NAMES):
        split_for_row[result.indices[name]] = split_index
    for group in np.unique(result.group_ids):
        rows = np.flatnonzero(result.group_ids == group)
        assert np.unique(split_for_row[rows]).size == 1


def test_conflicting_label_group_stays_intact_and_is_reported() -> None:
    """A vector carrying two labels is assigned once with both labels counted."""
    records: list[tuple[tuple[float, ...], AttackType]] = [
        (_vector(first=999.0), AttackType.BENIGN),
        (_vector(first=999.0), AttackType.WEB_ATTACK),
    ]
    records.extend(
        (_vector(first=float(index)), AttackType.BENIGN if index % 2 else AttackType.DOS)
        for index in range(60)
    )
    dataset = _dataset(records)
    result = split_dataset(dataset, seed=8)
    conflicting_rows = np.flatnonzero(result.group_ids == result.group_ids[0])
    splits = [
        name
        for name in SPLIT_NAMES
        if np.intersect1d(result.indices[name], conflicting_rows).size > 0
    ]
    assert len(splits) == 1
    assert result.report.conflicting_label_groups == 1
    assert sum(result.report.conflicting_label_group_counts.values()) == 1


def test_class_counts_and_rates_are_reported() -> None:
    """Per-split class counts must reconcile with the source dataset."""
    dataset = _dataset(
        [(_vector(first=float(index)), AttackType.BENIGN if index % 2 else AttackType.DOS)
         for index in range(120)]
    )
    result = split_dataset(dataset, seed=21)
    for attack_type, expected in dataset.class_counts.items():
        actual = sum(
            result.report.class_counts[name][attack_type] for name in SPLIT_NAMES
        )
        assert actual == expected
    assert "seed=21" in describe_split(result.report)


def test_row_counts_are_close_to_requested_proportions() -> None:
    """Many independent groups should be divisible near 70/15/15."""
    dataset = _dataset(
        [(_vector(first=float(index)), AttackType.BENIGN if index % 2 else AttackType.BOT)
         for index in range(300)]
    )
    result = split_dataset(dataset, seed=42)
    for name, target in zip(SPLIT_NAMES, (0.70, 0.15, 0.15)):
        assert abs(result.report.row_counts[name] / len(dataset) - target) <= 0.04


def test_rare_class_is_spread_when_distinct_groups_exist() -> None:
    """Rare-class groups get allocation priority so support is not accidental."""
    records: list[tuple[tuple[float, ...], AttackType]] = [
        (_vector(first=float(index + 100)), AttackType.BENIGN)
        for index in range(80)
    ]
    records.extend(
        (_vector(first=float(index + 1)), AttackType.INFILTRATION)
        for index in range(9)
    )
    result = split_dataset(dataset=_dataset(records), seed=13)
    supporting = [
        name
        for name in SPLIT_NAMES
        if result.report.class_counts[name][AttackType.INFILTRATION] > 0
    ]
    assert len(supporting) >= 2


def test_missing_eight_class_coverage_is_reported_not_hidden() -> None:
    """Synthetic data cannot claim eight-class support in every split."""
    dataset = _dataset(
        [(_vector(first=float(index)), AttackType.BENIGN if index % 2 else AttackType.DOS)
         for index in range(30)]
    )
    result = split_dataset(dataset, seed=5)
    assert result.report.all_eight_classes_covered is False
    assert AttackType.INFILTRATION in result.report.missing_classes_by_split["train"]
    assert any("infiltration" in warning.lower() for warning in result.report.warnings)


@pytest.mark.parametrize(
    "proportions",
    [
        {"train": 0.70, "validation": 0.15, "test": 0.14},
        {"train": 0.0, "validation": 0.50, "test": 0.50},
        {"train": 0.70, "validation": 0.30},
        {"train": float("nan"), "validation": 0.15, "test": 0.15},
    ],
)
def test_invalid_proportions_are_refused(proportions: dict[str, float]) -> None:
    """Bad split configurations must fail before any group is assigned."""
    dataset = _dataset(
        [(_vector(first=1.0), AttackType.BENIGN), (_vector(first=2.0), AttackType.DOS)]
    )
    with pytest.raises(SplitConfigurationError):
        split_dataset(dataset, proportions=proportions)


def test_empty_dataset_is_refused() -> None:
    """An empty dataset has no groups and must be refused."""
    empty = TrainingDataset(
        _features=np.empty((0, len(feature_names())), dtype=np.float32),
        _codes=np.empty(0, dtype=np.uint8),
        feature_order=feature_names(),
    )
    with pytest.raises(EmptyDatasetError):
        split_dataset(empty)


@pytest.mark.parametrize(
    ("features", "codes"),
    [
        (np.array([[np.inf, 1, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=np.float32), np.array([0, 1], dtype=np.uint8)),
        (np.ones((2, len(feature_names())), dtype=np.float32), np.array([0, 255], dtype=np.uint8)),
        (np.ones((2, len(feature_names())), dtype=np.float32), np.array([0], dtype=np.uint8)),
    ],
)
def test_invalid_dataset_arrays_are_refused(
    features: np.ndarray, codes: np.ndarray
) -> None:
    """Non-finite features and misaligned label codes cannot be split."""
    invalid = TrainingDataset(
        _features=features,
        _codes=codes,
        feature_order=feature_names(),
    )
    with pytest.raises(SplitInputError):
        split_dataset(invalid)


def test_tampered_split_is_rejected_by_validation() -> None:
    """The standalone guard catches a row moved across a split boundary."""
    dataset = _dataset(
        [(_vector(1.0), AttackType.BENIGN), (_vector(1.0), AttackType.DOS)]
        + [(_vector(first=float(index)), AttackType.BENIGN) for index in range(20)]
    )
    result = split_dataset(dataset, seed=31)
    train = result.indices["train"]
    test = result.indices["test"]
    if train.size and test.size:
        moved = replace(
            result,
            indices={
                "train": train[1:] if train.size > 1 else train,
                "validation": result.indices["validation"],
                "test": np.concatenate((test, train[:1])),
            },
        )
        with pytest.raises(SplitValidationError):
            assert_no_group_crossing(moved)


def test_exact_source_vectors_are_not_rounded_before_grouping() -> None:
    """Distinct float64 vectors that share a float32 value stay separate."""
    near = _vector(first=1.0 + 1e-8)
    base = _vector(first=1.0)
    assert np.float32(near[0]) == np.float32(base[0])
    records: list[tuple[tuple[float, ...], AttackType]] = [
        (base, AttackType.BENIGN),
        (near, AttackType.DOS),
    ]
    records.extend(
        (_vector(first=float(index + 10)), AttackType.BENIGN)
        for index in range(20)
    )
    dataset = _dataset(records)
    result = split_dataset(dataset, seed=11)
    assert result.report.grouping_key == "float64_source"
    assert result.report.total_groups == len(records)
    assert dataset.feature_matrix[0, 0] == dataset.feature_matrix[1, 0]


def test_conflicting_group_keeps_both_labels_in_its_split() -> None:
    """Conflicting rows stay together without collapsing either class label."""
    conflict = _vector(first=999.0)
    records: list[tuple[tuple[float, ...], AttackType]] = [
        (conflict, AttackType.INFILTRATION),
        (conflict, AttackType.BOT),
    ]
    records.extend(
        (_vector(first=float(index)), AttackType.BENIGN if index % 2 else AttackType.DOS)
        for index in range(60)
    )
    result = split_dataset(_dataset(records), seed=8)
    conflict_group = result.group_ids[0]
    conflict_rows = np.flatnonzero(result.group_ids == conflict_group)
    supporting = [
        name
        for name in SPLIT_NAMES
        if np.intersect1d(result.indices[name], conflict_rows).size == conflict_rows.size
    ]
    assert len(supporting) == 1
    for name in SPLIT_NAMES:
        expected = 1 if name == supporting[0] else 0
        assert result.report.class_counts[name][AttackType.INFILTRATION] == expected
        assert result.report.class_counts[name][AttackType.BOT] == expected


def test_cic_loader_retains_exact_vectors_for_grouping(tmp_path: Path) -> None:
    """The CIC streaming loader must not lose group identity to float32 storage."""
    path = tmp_path / "exact_vectors.csv"
    header = (
        "Flow Duration",
        "Total Fwd Packets",
        "Total Backward Packets",
        "Total Length of Fwd Packets",
        "Total Length of Bwd Packets",
        "Average Packet Size",
        "Flow Packets/s",
        "Label",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerow(["1", 1, 1, 10, 20, 5, 2, "BENIGN"])
        writer.writerow(["1.00000001", 1, 1, 10, 20, 5, 2, "DoS Hulk"])

    loaded = load_dataset_file(path, dataset_format=DatasetFormat.CIC_IDS2017)
    result = split_dataset(loaded.dataset, seed=2)
    assert result.report.grouping_key == "float64_source"
    assert result.report.total_groups == 2


def test_guard_rejects_out_of_range_row_index() -> None:
    """A split index outside the source dataset is invalid even if counts match."""
    dataset = _dataset(
        [(_vector(1.0), AttackType.BENIGN), (_vector(2.0), AttackType.DOS)]
    )
    result = split_dataset(dataset, seed=1)
    indices = {name: values.copy() for name, values in result.indices.items()}
    indices["train"][0] = len(dataset)
    moved = replace(result, indices=indices)
    with pytest.raises(SplitValidationError):
        assert_no_group_crossing(moved)


def test_top_heavy_groups_keep_common_classes_in_every_split() -> None:
    """Large common-class groups must not starve validation and test.

    The audit's rarity-first order let rare singleton groups and large benign
    groups fill the held-out row budgets before common attack groups were seen.
    Size-first ordering with a stronger class-deficit term keeps these classes
    represented in all three splits.
    """
    specs: list[tuple[float, int, AttackType]] = []
    specs.extend((1000.0 + index, 1, AttackType.INFILTRATION) for index in range(12))
    specs.extend((200.0 + index, 40, AttackType.BENIGN) for index in range(6))
    specs.extend((300.0 + index, 80, AttackType.DOS) for index in range(3))
    specs.extend((400.0 + index, 1, AttackType.DOS) for index in range(18))
    dataset = _dataset(_repeated_groups(specs))

    result = split_dataset(dataset, seed=7)

    assert_no_group_crossing(result)
    assigned = np.concatenate([result.indices[name] for name in SPLIT_NAMES])
    np.testing.assert_array_equal(np.sort(assigned), np.arange(len(dataset)))
    for label in (AttackType.BENIGN, AttackType.DOS, AttackType.INFILTRATION):
        counts = [result.report.class_counts[name][label] for name in SPLIT_NAMES]
        assert all(count > 0 for count in counts), (label, counts)


def test_all_eight_classes_cover_every_split_when_groups_exist() -> None:
    """All eight classes must appear in all splits when groups make it feasible."""
    specs: list[tuple[float, int, AttackType]] = []
    for code, label in enumerate(TRAINABLE_ATTACK_TYPES):
        specs.extend(
            (1000.0 + code * 10 + index, 1, label) for index in range(6)
        )
    specs.extend(
        [
            (5000.0, 40, AttackType.DOS),
            (5001.0, 40, AttackType.PORT_SCAN),
            (5002.0, 40, AttackType.BENIGN),
        ]
    )
    dataset = _dataset(_repeated_groups(specs))

    result = split_dataset(dataset, seed=13)

    assert result.report.all_eight_classes_covered is True
    for label in TRAINABLE_ATTACK_TYPES:
        counts = [result.report.class_counts[name][label] for name in SPLIT_NAMES]
        assert all(count > 0 for count in counts), (label, counts)
    assert_no_group_crossing(result)


def test_repeated_assignments_include_metadata_relevant_statistics() -> None:
    """The same seed must reproduce group assignment and the whole report."""
    dataset = _dataset(
        _repeated_groups(
            [
                (1.0, 20, AttackType.BENIGN),
                (2.0, 10, AttackType.DOS),
                (3.0, 5, AttackType.PORT_SCAN),
            ]
        )
    )

    first = split_dataset(dataset, seed=17)
    second = split_dataset(dataset, seed=17)

    assert np.array_equal(first.group_assignment, second.group_assignment)
    assert np.array_equal(first.group_ids, second.group_ids)
    assert first.report == second.report


def test_top_heavy_split_preserves_every_row_and_conflicting_label() -> None:
    """Conflicting rows keep both labels while every source row is assigned once."""
    records: list[tuple[tuple[float, ...], AttackType]] = [
        (_vector(first=999.0), AttackType.BENIGN),
        (_vector(first=999.0), AttackType.DOS),
    ]
    records.extend(
        _repeated_groups(
            [
                (10.0, 30, AttackType.BENIGN),
                (11.0, 20, AttackType.DOS),
                (12.0, 10, AttackType.PORT_SCAN),
                (13.0, 5, AttackType.INFILTRATION),
            ]
        )
    )
    dataset = _dataset(records)

    result = split_dataset(dataset, seed=23)

    assigned = np.concatenate([result.indices[name] for name in SPLIT_NAMES])
    np.testing.assert_array_equal(np.sort(assigned), np.arange(len(dataset)))
    assert result.report.conflicting_label_groups == 1
    assert sum(result.report.conflicting_label_group_counts.values()) == 1
    for label, expected in dataset.class_counts.items():
        actual = sum(result.report.class_counts[name][label] for name in SPLIT_NAMES)
        assert actual == expected
    assert_no_group_crossing(result)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_non_finite_source_vectors_are_refused(bad_value: float) -> None:
    """A non-finite group key must be refused before it can create groups."""
    features = np.ones((3, len(feature_names())), dtype=np.float32)
    codes = np.array([0, 1, 0], dtype=np.uint8)
    source = np.asarray(features, dtype=np.float64).copy()
    source[0, 0] = bad_value
    invalid = TrainingDataset(
        _features=features,
        _codes=codes,
        feature_order=feature_names(),
        _source_vectors=source,
    )

    with pytest.raises(SplitInputError, match="finite"):
        split_dataset(invalid)


def test_signed_zero_vectors_are_canonicalized_into_one_group() -> None:
    """``-0.0`` and ``+0.0`` are one numeric vector, not two group keys."""
    records = [
        (_vector(), AttackType.BENIGN),
        (_vector(first=-0.0), AttackType.DOS),
    ]
    dataset = _dataset(records)
    assert bool(np.signbit(dataset.source_vectors).any())

    result = split_dataset(dataset, seed=3)

    assert result.report.total_groups == 1
    assert np.unique(result.group_ids).size == 1
    split_sizes = [result.indices[name].size for name in SPLIT_NAMES]
    assert sum(split_sizes) == len(dataset)
    assert split_sizes.count(len(dataset)) == 1
    assert "canonicalized" in result.report.implementation_metadata["signed_zero_policy"]
    assert_no_group_crossing(result)


def test_report_records_reproducibility_metadata() -> None:
    """The report must carry the inputs needed to audit a split."""
    dataset = _dataset(
        _repeated_groups(
            [
                (1.0, 20, AttackType.BENIGN),
                (2.0, 10, AttackType.DOS),
                (3.0, 5, AttackType.PORT_SCAN),
            ]
        )
    )

    report = split_dataset(dataset, seed=29).report

    assert report.random_seed == 29
    assert report.proportions == DEFAULT_PROPORTIONS
    assert report.total_rows == len(dataset)
    for label, count in dataset.class_counts.items():
        assert report.dataset_class_counts[label] == count
    assert sum(report.dataset_class_counts.values()) == len(dataset)
    assert report.source_file_order == ()
    assert report.source_file_paths == ()
    assert report.source_file_sha256 == ()
    assert report.grouping_key == "float64_source"
    assert report.grouping_precision == "float64"
    assert report.implementation_metadata["numpy_version"]
    assert report.implementation_metadata["row_error_weight"] == 25.0
    assert report.implementation_metadata["class_error_weight"] == 100.0
    assert "size_desc" in str(report.implementation_metadata["group_order"])
