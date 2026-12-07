"""Leakage-aware splitting for validated CIC-IDS2017 training datasets.

Rows with the same canonical five-feature vector are one indivisible group. The
group key is the unrounded source vector when the loader retained it; the float32
training matrix is only a fallback, because two distinct source vectors can round
to the same stored value. A group is never deduplicated and never divided: every
row remains in exactly one split, including rows whose identical vector carries
more than one class label. This is the smallest partition unit that prevents
exact feature-vector overlap between training, validation and test data.

The allocator is deterministic for a given seed. It orders groups largest-first,
then by conflict status, class rarity and a seeded tie-breaker, then greedily
assigns each group to the split whose remaining row and class deficits it best
reduces. Row deficits use weight 25; class deficits use weight 100, so common
classes are represented in every split rather than being consumed by train after
rare groups have filled the held-out partitions. No preprocessing is fitted here
and no rows are discarded.

``-0.0`` and ``+0.0`` are numerically equal feature values, so vectors are
canonicalized to ``+0.0`` before grouping. Source vectors are checked for
finiteness before they can form a group key; a non-finite value would otherwise
create misleading or non-comparable groups.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Final

import numpy as np
from app.schemas.prediction import AttackType

from src.config import RANDOM_STATE
from src.dataset_validation import (
    DatasetValidationError,
    EmptyDatasetError,
    TrainingDataset,
)
from src.feature_engineering import feature_names
from src.preprocessing import CLASS_COUNT, TRAINABLE_ATTACK_TYPES

SPLIT_NAMES: Final[tuple[str, ...]] = ("train", "validation", "test")

DEFAULT_PROPORTIONS: Final[Mapping[str, float]] = {
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15,
}

ROW_ERROR_WEIGHT: Final[float] = 25.0
CLASS_ERROR_WEIGHT: Final[float] = 100.0

ALLOCATOR_VERSION: Final[str] = "size-first-deficit-v2"
GROUP_ORDER: Final[str] = "size_desc,conflict_desc,rarity_desc,seeded_jitter"
SIGNED_ZERO_POLICY: Final[str] = "-0.0 and +0.0 are numerically equal and canonicalized to +0.0 before grouping"
GROUP_IDENTITY_POLICY: Final[str] = "exact numerical equality after canonicalization to the grouping precision"
COVERAGE_REPAIR_POLICY: Final[str] = (
    "deterministic smallest-group moves for missing split/class support"
)


class SplitName(StrEnum):
    """The three partitions produced by :func:`split_dataset`."""

    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


class SplitInputError(DatasetValidationError):
    """Raised when a dataset cannot be split safely."""


class SplitConfigurationError(ValueError):
    """Raised when split proportions are invalid."""


class SplitValidationError(RuntimeError):
    """Raised when a computed split violates its own contract."""


@dataclass(frozen=True, slots=True)
class SplitReport:
    """Everything needed to reproduce and audit one split.

    Attributes:
        random_seed: Seed used for deterministic group tie-breaking.
        proportions: Requested row proportions by split.
        total_rows: Rows in the source dataset.
        dataset_class_counts: Rows of every trainable class in the source dataset.
        source_file_order: Source file names in dataset row order.
        source_file_paths: Resolved source file paths in dataset row order.
        source_file_sha256: Source file name to SHA-256 hex digest.
        total_groups: Distinct canonical feature-vector groups.
        row_counts: Assigned rows by split.
        group_counts: Assigned feature-vector groups by split.
        conflicting_label_groups: Groups whose rows carry multiple classes.
        conflicting_label_group_counts: Conflicting groups assigned to each split.
        class_counts: Rows of every trainable class assigned to each split.
        missing_classes_by_split: Trainable classes absent from each split.
        all_eight_classes_covered: Whether every split has all eight classes.
        grouping_key: Source of the vectors used as group identity.
        grouping_precision: Numeric precision of the group key.
        implementation_metadata: Version, ordering, weights and canonicalization
            rules needed to reproduce the split.
        warnings: Human-readable limitations of this split.
    """

    random_seed: int
    proportions: dict[str, float]
    total_rows: int
    dataset_class_counts: dict[AttackType, int]
    source_file_order: tuple[str, ...]
    source_file_paths: tuple[str, ...]
    source_file_sha256: tuple[tuple[str, str], ...]
    total_groups: int
    row_counts: dict[str, int]
    group_counts: dict[str, int]
    conflicting_label_groups: int
    conflicting_label_group_counts: dict[str, int]
    class_counts: dict[str, dict[AttackType, int]]
    missing_classes_by_split: dict[str, tuple[AttackType, ...]]
    all_eight_classes_covered: bool
    grouping_key: str
    grouping_precision: str
    implementation_metadata: dict[str, str | float]
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DatasetSplit:
    """Indices partition with the audit metadata that produced it.

    Attributes:
        indices: Original dataset row indices assigned to each split.
        report: Reproducibility and distribution report.
        group_ids: Source row to feature-vector group id.
        group_assignment: Feature-vector group id to split index.
    """

    indices: dict[str, np.ndarray]
    report: SplitReport
    group_ids: np.ndarray = field(repr=False)
    group_assignment: np.ndarray = field(repr=False)

    def rows(self, split: SplitName | str) -> np.ndarray:
        """Return a copy of the row indices for one split."""
        return np.array(self.indices[SplitName(split).value], copy=True)


def _normalize_proportions(
    proportions: Mapping[SplitName | str, float],
) -> dict[str, float]:
    """Validate and normalize requested split proportions."""
    provided = {SplitName(name).value: float(value) for name, value in proportions.items()}
    if set(provided) != set(SPLIT_NAMES):
        raise SplitConfigurationError(
            f"Proportions must name exactly {list(SPLIT_NAMES)}, got {sorted(provided)}."
        )
    if any(not math.isfinite(value) or value <= 0 for value in provided.values()):
        raise SplitConfigurationError("All split proportions must be finite and positive.")
    total = sum(provided.values())
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise SplitConfigurationError(
            f"Split proportions must sum to 1.0, got {total:.12f}."
        )
    return {name: provided[name] for name in SPLIT_NAMES}


def _validate_dataset(dataset: TrainingDataset) -> None:
    """Refuse datasets whose arrays cannot be split honestly."""
    if len(dataset) == 0:
        raise EmptyDatasetError("An empty dataset cannot be split.")
    if dataset.feature_order != feature_names():
        raise SplitInputError(
            f"The dataset feature order {dataset.feature_order} does not match "
            f"the canonical order {feature_names()}."
        )
    features = np.asarray(dataset.feature_matrix)
    codes = np.asarray(dataset.label_codes)
    if features.ndim != 2 or features.shape[1] != len(feature_names()):
        raise SplitInputError(f"The feature matrix has invalid shape {features.shape}.")
    if codes.ndim != 1 or codes.shape[0] != features.shape[0]:
        raise SplitInputError("The label vector does not align with the feature matrix.")
    if not np.isfinite(features).all():
        raise SplitInputError("Feature values must all be finite before splitting.")
    if dataset.has_exact_source_vectors:
        source = np.asarray(dataset.source_vectors)
        if source.ndim != 2 or source.shape != features.shape:
            raise SplitInputError(
                f"Exact source vectors have shape {source.shape}; expected "
                f"{features.shape}."
            )
        numeric = np.issubdtype(source.dtype, np.integer) or np.issubdtype(
            source.dtype, np.floating
        )
        if not numeric:
            raise SplitInputError("Exact source vectors must be numeric.")
        if not np.isfinite(source).all():
            raise SplitInputError(
                "Exact source vectors must all be finite before grouping."
            )
        try:
            canonical = np.asarray(source, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise SplitInputError(
                "Exact source vectors cannot be represented as float64."
            ) from exc
        if not np.isfinite(canonical).all():
            raise SplitInputError(
                "Exact source vectors are not finite after float64 canonicalization."
            )
    if not np.issubdtype(codes.dtype, np.integer):
        raise SplitInputError("Label codes must be integers.")
    if ((codes < 0) | (codes >= CLASS_COUNT)).any():
        raise SplitInputError("Label codes fall outside the trainable vocabulary.")


def _canonical_group_vectors(vectors: np.ndarray, *, dtype: np.dtype) -> np.ndarray:
    """Cast vectors to the grouping precision and canonicalize signed zero."""
    try:
        canonical = np.asarray(vectors, dtype=dtype)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SplitInputError(
            f"Feature vectors cannot be represented as {dtype.name}."
        ) from exc
    if not np.isfinite(canonical).all():
        raise SplitInputError(f"Feature vectors are not finite as {dtype.name}.")
    return np.where(canonical == 0.0, 0.0, canonical)


def _group_rows(
    dataset: TrainingDataset,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Build exact canonical-vector groups and their class distributions."""
    if dataset.has_exact_source_vectors:
        vectors = _canonical_group_vectors(
            dataset.source_vectors, dtype=np.dtype(np.float64)
        )
        grouping_key = "float64_source"
    else:
        vectors = _canonical_group_vectors(
            dataset.feature_matrix, dtype=np.dtype(np.float32)
        )
        grouping_key = "float32_stored"
    _, group_ids = np.unique(vectors, axis=0, return_inverse=True)
    group_ids = np.asarray(group_ids, dtype=np.int64)
    group_count = int(group_ids.max()) + 1
    sizes = np.bincount(group_ids, minlength=group_count).astype(np.int64)
    codes = np.asarray(dataset.label_codes, dtype=np.int64)
    flat = group_ids * CLASS_COUNT + codes
    label_counts = np.bincount(
        flat, minlength=group_count * CLASS_COUNT
    ).reshape(group_count, CLASS_COUNT)
    return group_ids, sizes, label_counts, grouping_key


def _repair_class_coverage(
    assignment: np.ndarray,
    sizes: np.ndarray,
    label_counts: np.ndarray,
    assigned_rows: np.ndarray,
    assigned_classes: np.ndarray,
    assigned_groups: np.ndarray,
    support_counts: np.ndarray,
) -> None:
    """Move whole groups to cover classes missing from a split, when feasible.

    A group is movable only if its donor split keeps another group for every
    label the group carries. Among movable groups, the smallest canonical group
    id wins, so the repair is deterministic and minimally disturbs row balance.
    """
    for split in range(len(SPLIT_NAMES)):
        for code in range(CLASS_COUNT):
            if support_counts[split, code] > 0:
                continue
            donors = [
                donor
                for donor in range(len(SPLIT_NAMES))
                if donor != split and support_counts[donor, code] > 1
            ]
            donors.sort(key=lambda donor: (-support_counts[donor, code], -assigned_rows[donor], donor))
            for donor in donors:
                candidates = np.flatnonzero(
                    (assignment == donor) & (label_counts[:, code] > 0)
                )
                if candidates.size == 0:
                    continue
                candidates = candidates[np.lexsort((candidates, sizes[candidates]))]
                chosen = -1
                for group in candidates:
                    group_codes = np.flatnonzero(label_counts[group] > 0)
                    if np.all(support_counts[donor, group_codes] > 1):
                        chosen = int(group)
                        break
                if chosen < 0:
                    continue

                group_codes = np.flatnonzero(label_counts[chosen] > 0)
                assignment[chosen] = split
                assigned_rows[donor] -= float(sizes[chosen])
                assigned_rows[split] += float(sizes[chosen])
                assigned_classes[donor] -= label_counts[chosen]
                assigned_classes[split] += label_counts[chosen]
                assigned_groups[donor] -= 1
                assigned_groups[split] += 1
                support_counts[donor, group_codes] -= 1
                support_counts[split, group_codes] += 1
                break


def _allocate_groups(
    sizes: np.ndarray,
    label_counts: np.ndarray,
    proportions: Mapping[str, float],
    seed: int,
) -> np.ndarray:
    """Assign whole groups largest-first using deterministic deficit minimization.

    Rarity and conflict status break size ties, and the seeded jitter is the
    final tie-breaker, so the ordering is stable for a fixed seed and dataset.
    A final repair pass moves the smallest eligible group to any split/class
    pair still missing support, provided the donor split retains coverage.
    """
    group_count = int(sizes.shape[0])
    assignment = np.empty(group_count, dtype=np.int64)
    total_rows = float(sizes.sum())
    class_totals = label_counts.sum(axis=0).astype(float)
    target_rows = np.array([proportions[name] for name in SPLIT_NAMES], dtype=float) * total_rows
    target_classes = (
        np.array([proportions[name] for name in SPLIT_NAMES], dtype=float)[:, None]
        * class_totals[None, :]
    )
    assigned_rows = np.zeros(len(SPLIT_NAMES), dtype=float)
    assigned_classes = np.zeros((len(SPLIT_NAMES), CLASS_COUNT), dtype=float)
    assigned_groups = np.zeros(len(SPLIT_NAMES), dtype=np.int64)
    support_counts = np.zeros((len(SPLIT_NAMES), CLASS_COUNT), dtype=np.int64)

    distinct = (label_counts > 0).sum(axis=1)
    conflicting = distinct > 1
    rarity = np.zeros(group_count, dtype=float)
    for code in range(CLASS_COUNT):
        if class_totals[code] > 0:
            rarity += (label_counts[:, code] > 0).astype(float) / math.sqrt(
                class_totals[code]
            )

    rng = np.random.default_rng(seed)
    jitter = rng.random(group_count)
    order = np.lexsort((jitter, -rarity, -conflicting.astype(np.int64), -sizes))

    eye = np.eye(len(SPLIT_NAMES), dtype=float)
    row_scale = total_rows * total_rows
    for position, group in enumerate(order):
        group_codes = np.flatnonzero(label_counts[group] > 0)
        if group_count >= len(SPLIT_NAMES) and assigned_groups.min() == 0:
            best = int(np.argmin(assigned_groups))
        else:
            group_labels = label_counts[group]
            present_codes = group_codes
            old_row = assigned_rows - target_rows
            candidate_rows = old_row[:, None] + eye * float(sizes[group])
            delta_row = (
                (candidate_rows**2 - old_row[:, None] ** 2).sum(axis=0) / row_scale
            )
            delta_class = np.zeros(len(SPLIT_NAMES), dtype=float)
            if present_codes.size:
                old_class = assigned_classes - target_classes
                for code in present_codes:
                    old = old_class[:, code, None]
                    candidate = old + eye * float(group_labels[code])
                    delta_class += (
                        (candidate**2 - old**2).sum(axis=0) / class_totals[code] ** 2
                    )
                delta_class /= present_codes.size
            scores = ROW_ERROR_WEIGHT * delta_row + CLASS_ERROR_WEIGHT * delta_class
            minimum = scores.min()
            candidates = np.flatnonzero(np.isclose(scores, minimum))
            best = min(
                (int(index) for index in candidates),
                key=lambda index: (
                    int(assigned_rows[index]),
                    int(assigned_groups[index]),
                    index,
                ),
            )
        assignment[group] = best
        assigned_rows[best] += float(sizes[group])
        assigned_classes[best] += label_counts[group]
        assigned_groups[best] += 1
        support_counts[best, group_codes] += 1
        if position + 1 == group_count:
            break
    _repair_class_coverage(
        assignment,
        sizes,
        label_counts,
        assigned_rows,
        assigned_classes,
        assigned_groups,
        support_counts,
    )
    return assignment


def _class_counts_by_split(
    assignment: np.ndarray,
    group_ids: np.ndarray,
    codes: np.ndarray,
) -> np.ndarray:
    """Count every source row's class in its assigned split."""
    split_for_row = assignment[group_ids]
    flat = split_for_row * CLASS_COUNT + codes
    return np.bincount(
        flat, minlength=len(SPLIT_NAMES) * CLASS_COUNT
    ).reshape(len(SPLIT_NAMES), CLASS_COUNT)


def assert_no_group_crossing(split: DatasetSplit) -> None:
    """Check that rows, groups and splits form a strict partition."""
    total_rows = int(split.report.total_rows)
    indices = [np.asarray(split.indices[name], dtype=np.int64) for name in SPLIT_NAMES]
    for items in indices:
        if items.ndim != 1:
            raise SplitValidationError("Split indices must be one-dimensional.")
        if items.size and (int(items.min()) < 0 or int(items.max()) >= total_rows):
            raise SplitValidationError("A split index is outside the source dataset.")
    sizes = [int(items.size) for items in indices]
    if sum(sizes) != total_rows:
        raise SplitValidationError("The split does not account for every source row.")
    stacked = np.concatenate(indices) if indices[0].size else np.empty(0, dtype=np.int64)
    if stacked.size != np.unique(stacked).size:
        raise SplitValidationError("A source row appears in more than one split.")

    split_for_row = np.empty(total_rows, dtype=np.int64)
    for split_index, items in enumerate(indices):
        split_for_row[items] = split_index

    group_ids = np.asarray(split.group_ids, dtype=np.int64)
    group_assignment = np.asarray(split.group_assignment, dtype=np.int64)
    if group_ids.ndim != 1 or group_ids.shape[0] != total_rows:
        raise SplitValidationError("Group ids do not align with source rows.")
    if group_assignment.ndim != 1:
        raise SplitValidationError("Group assignments must be one-dimensional.")
    if group_ids.size and (
        int(group_ids.min()) < 0 or int(group_ids.max()) >= group_assignment.size
    ):
        raise SplitValidationError("A group id is outside the assignment table.")
    group_count = int(group_assignment.shape[0])
    group_sizes = np.bincount(group_ids, minlength=group_count)
    if np.any(group_sizes == 0):
        raise SplitValidationError("A feature-vector group has no source rows.")

    group_split = np.full(group_count, -1, dtype=np.int64)
    for row, group in enumerate(group_ids):
        split_index = int(split_for_row[row])
        if group_split[group] == -1:
            group_split[group] = split_index
        elif group_split[group] != split_index:
            raise SplitValidationError(
                f"Feature-vector group {int(group)} appears in more than one split."
            )
    if not np.array_equal(group_split, group_assignment):
        raise SplitValidationError("Group assignments do not match the row indices.")


def split_dataset(
    dataset: TrainingDataset,
    *,
    seed: int = RANDOM_STATE,
    proportions: Mapping[SplitName | str, float] = DEFAULT_PROPORTIONS,
) -> DatasetSplit:
    """Split a validated dataset by exact five-feature-vector group.

    Args:
        dataset: A validated training dataset.
        seed: Deterministic tie-breaking seed.
        proportions: Positive row proportions for train, validation and test.

    Returns:
        DatasetSplit: Row indices and a complete audit report. Every source row
        appears exactly once; duplicate vectors stay together.
    """
    _validate_dataset(dataset)
    normalized = _normalize_proportions(proportions)
    group_ids, sizes, label_counts, grouping_key = _group_rows(dataset)
    assignment = _allocate_groups(sizes, label_counts, normalized, seed)

    split_for_row = assignment[group_ids]
    indices = {
        name: np.flatnonzero(split_for_row == index).astype(np.int64)
        for index, name in enumerate(SPLIT_NAMES)
    }
    codes = np.asarray(dataset.label_codes, dtype=np.int64)
    class_matrix = _class_counts_by_split(assignment, group_ids, codes)
    distinct = (label_counts > 0).sum(axis=1)
    conflicting = distinct > 1

    source_files = dataset.source_files
    source_class_counts = np.bincount(codes, minlength=CLASS_COUNT)
    grouping_precision = "float64" if grouping_key == "float64_source" else "float32"
    implementation_metadata: dict[str, str | float] = {
        "allocator_version": ALLOCATOR_VERSION,
        "numpy_version": str(np.__version__),
        "group_order": GROUP_ORDER,
        "row_error_weight": ROW_ERROR_WEIGHT,
        "class_error_weight": CLASS_ERROR_WEIGHT,
        "group_identity_policy": GROUP_IDENTITY_POLICY,
        "coverage_repair_policy": COVERAGE_REPAIR_POLICY,
        "signed_zero_policy": SIGNED_ZERO_POLICY,
    }

    class_counts: dict[str, dict[AttackType, int]] = {}
    missing_classes: dict[str, tuple[AttackType, ...]] = {}
    warnings: list[str] = []
    for index, name in enumerate(SPLIT_NAMES):
        class_counts[name] = {
            attack_type: int(class_matrix[index, code])
            for code, attack_type in enumerate(TRAINABLE_ATTACK_TYPES)
        }
        missing = tuple(
            attack_type
            for attack_type in TRAINABLE_ATTACK_TYPES
            if class_counts[name][attack_type] == 0
        )
        missing_classes[name] = missing
        if missing:
            warnings.append(
                f"{name} split is missing: " + ", ".join(item.value for item in missing)
            )

    report = SplitReport(
        random_seed=int(seed),
        proportions=dict(normalized),
        total_rows=int(len(dataset)),
        dataset_class_counts={
            attack_type: int(source_class_counts[code])
            for code, attack_type in enumerate(TRAINABLE_ATTACK_TYPES)
        },
        source_file_order=tuple(item.name for item in source_files),
        source_file_paths=tuple(item.path for item in source_files),
        source_file_sha256=tuple((item.name, item.sha256) for item in source_files),
        total_groups=int(sizes.shape[0]),
        row_counts={name: int(indices[name].size) for name in SPLIT_NAMES},
        group_counts={
            name: int(np.count_nonzero(assignment == index))
            for index, name in enumerate(SPLIT_NAMES)
        },
        conflicting_label_groups=int(np.count_nonzero(conflicting)),
        conflicting_label_group_counts={
            name: int(np.count_nonzero(assignment[conflicting] == index))
            for index, name in enumerate(SPLIT_NAMES)
        },
        class_counts=class_counts,
        missing_classes_by_split=missing_classes,
        all_eight_classes_covered=all(not missing for missing in missing_classes.values()),
        grouping_key=grouping_key,
        grouping_precision=grouping_precision,
        implementation_metadata=implementation_metadata,
        warnings=tuple(warnings),
    )
    result = DatasetSplit(
        indices=indices,
        report=report,
        group_ids=group_ids,
        group_assignment=assignment,
    )
    assert_no_group_crossing(result)
    return result


def describe_split(report: SplitReport) -> str:
    """Return a one-line audit string for a split report."""
    rows = ", ".join(f"{name}={report.row_counts[name]}" for name in SPLIT_NAMES)
    return (
        f"seed={report.random_seed}, rows[{rows}], groups="
        f"{report.total_groups}, conflicting_groups="
        f"{report.conflicting_label_groups}, all_classes="
        f"{report.all_eight_classes_covered}"
    )
