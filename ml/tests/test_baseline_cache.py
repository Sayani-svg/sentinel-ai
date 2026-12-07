"""Tests for the lossless disk-backed baseline cache."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Final, Sequence

import numpy as np

from src.baseline_cache import ensure_baseline_cache
from src.data_loader import DatasetFormat, load_dataset_file
from src.dataset_splitting import (
    DEFAULT_PROPORTIONS,
    SPLIT_NAMES,
    assert_no_group_crossing,
    split_dataset,
)
from src.feature_engineering import feature_names

CIC_HEADER: Final[tuple[str, ...]] = (
    "Label",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Average Packet Size",
    "Flow Packets/s",
)

CIC_LABELS: Final[tuple[str, ...]] = (
    "BENIGN",
    "DoS Hulk",
    "DDoS",
    "PortScan",
    "Bot",
    "Brute Force",
    "Web Attack - XSS",
    "Infiltration",
)


def _write_files(root: Path) -> tuple[Path, ...]:
    """Write two CIC-shaped files with all eight classes and exact source values."""
    paths: list[Path] = []
    for file_index in range(2):
        path = root / "dataset" / f"day_{file_index}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(CIC_HEADER)
            for class_index, label in enumerate(CIC_LABELS):
                for row_index in range(4):
                    flow = float(1000 * (file_index + 1) + 100 * class_index + row_index) + 0.12345678901234568
                    fwd_bytes = float(100 + class_index)
                    bwd_bytes = float(200 + row_index)
                    writer.writerow(
                        [
                            label,
                            repr(flow),
                            "2",
                            "3",
                            repr(fwd_bytes),
                            repr(bwd_bytes),
                            "25",
                            "4",
                        ]
                    )
        paths.append(path)
    return tuple(paths)


def _memory_arrays(
    files: Sequence[Path],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load the same source files in memory to compare against the cache."""
    feature_blocks: list[np.ndarray] = []
    code_blocks: list[np.ndarray] = []
    source_blocks: list[np.ndarray] = []
    for path in files:
        loaded = load_dataset_file(
            path, dataset_format=DatasetFormat.CIC_IDS2017
        )
        feature_blocks.append(loaded.dataset.feature_matrix)
        code_blocks.append(loaded.dataset.label_codes)
        source_blocks.append(loaded.dataset.source_vectors)
    return (
        np.concatenate(feature_blocks, axis=0),
        np.concatenate(code_blocks, axis=0),
        np.concatenate(source_blocks, axis=0),
    )


def _source_hashes(files: Sequence[Path]) -> tuple[str, ...]:
    """Return source SHA-256 digests in file order."""
    return tuple(hashlib.sha256(path.read_bytes()).hexdigest() for path in files)


def test_cache_round_trip_preserves_rows_schema_and_sources(tmp_path: Path) -> None:
    """Reused cache arrays and metadata must match the original source files."""
    files = _write_files(tmp_path)
    cache_dir = tmp_path / "cache" / "cic_baseline_cache"
    expected_features, expected_codes, expected_sources = _memory_arrays(files)

    cache = ensure_baseline_cache(files, cache_dir)
    try:
        assert cache.created is True
        assert cache.metadata.rows == len(expected_codes)
        assert cache.metadata.feature_order == feature_names()
        assert cache.dataset.feature_order == feature_names()
        assert cache.dataset.source_vectors.dtype == np.dtype(np.float64)
        np.testing.assert_array_equal(cache.dataset.feature_matrix, expected_features)
        np.testing.assert_array_equal(cache.dataset.label_codes, expected_codes)
        np.testing.assert_array_equal(cache.dataset.source_vectors, expected_sources)
        assert tuple(item.sha256 for item in cache.metadata.source_files) == _source_hashes(
            files
        )
    finally:
        cache.close()

    reused = ensure_baseline_cache(files, cache_dir)
    try:
        assert reused.created is False
        np.testing.assert_array_equal(reused.dataset.feature_matrix, expected_features)
        np.testing.assert_array_equal(reused.dataset.label_codes, expected_codes)
        np.testing.assert_array_equal(reused.dataset.source_vectors, expected_sources)
    finally:
        reused.close()


def test_cache_rows_labels_and_source_vectors_stay_aligned(tmp_path: Path) -> None:
    """Exact source vectors must remain aligned with features and label codes."""
    files = _write_files(tmp_path)
    expected_features, expected_codes, expected_sources = _memory_arrays(files)
    cache = ensure_baseline_cache(files, tmp_path / "cache")
    try:
        for index in range(cache.metadata.rows):
            np.testing.assert_array_equal(
                cache.dataset.feature_matrix[index], expected_features[index]
            )
            assert cache.dataset.label_codes[index] == expected_codes[index]
            np.testing.assert_array_equal(
                cache.dataset.source_vectors[index], expected_sources[index]
            )
    finally:
        cache.close()


def test_source_hash_change_invalidates_and_rebuilds_cache(tmp_path: Path) -> None:
    """A changed source file must force a fresh cache with the new hash."""
    files = _write_files(tmp_path)
    cache_dir = tmp_path / "cache"
    original = ensure_baseline_cache(files, cache_dir)
    try:
        original_hashes = tuple(
            item.sha256 for item in original.metadata.source_files
        )
    finally:
        original.close()

    with files[0].open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "BENIGN",
                "999.12345678901234568",
                "2",
                "3",
                "100",
                "200",
                "25",
                "4",
            ]
        )

    rebuilt = ensure_baseline_cache(files, cache_dir)
    try:
        assert rebuilt.created is True
        assert tuple(item.sha256 for item in rebuilt.metadata.source_files) == _source_hashes(
            files
        )
        assert tuple(item.sha256 for item in rebuilt.metadata.source_files) != original_hashes
        assert rebuilt.metadata.rows == 65
    finally:
        rebuilt.close()


def test_incomplete_cache_is_recovered(tmp_path: Path) -> None:
    """A missing array file must be rebuilt instead of reused."""
    files = _write_files(tmp_path)
    cache_dir = tmp_path / "cache"
    first = ensure_baseline_cache(files, cache_dir)
    expected_rows = first.metadata.rows
    first.close()
    (cache_dir / "labels.dat").unlink()

    recovered = ensure_baseline_cache(files, cache_dir)
    try:
        assert recovered.created is True
        assert recovered.metadata.rows == expected_rows
        assert (cache_dir / "labels.dat").is_file()
        np.testing.assert_array_equal(
            recovered.dataset.label_codes,
            np.concatenate(
                [
                    load_dataset_file(path, dataset_format=DatasetFormat.CIC_IDS2017).dataset.label_codes
                    for path in files
                ]
            ),
        )
    finally:
        recovered.close()


def test_cached_split_matches_recomputed_split(tmp_path: Path) -> None:
    """Cached seed-42 assignments must equal a fresh split of the cached data."""
    files = _write_files(tmp_path)
    cache = ensure_baseline_cache(files, tmp_path / "cache")
    try:
        recomputed = split_dataset(
            cache.dataset, seed=42, proportions=DEFAULT_PROPORTIONS
        )
        assert_no_group_crossing(recomputed)
        for name in SPLIT_NAMES:
            np.testing.assert_array_equal(
                cache.split.indices[name], recomputed.indices[name]
            )
        np.testing.assert_array_equal(cache.split.group_ids, recomputed.group_ids)
        np.testing.assert_array_equal(
            cache.split.group_assignment, recomputed.group_assignment
        )
        assert cache.split.report == recomputed.report
        assert cache.metadata.split_report == recomputed.report
    finally:
        cache.close()
