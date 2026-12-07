"""Lossless disk-backed cache for the reproducible CIC-IDS2017 baseline."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Final

import numpy as np
from app.schemas.prediction import AttackType

from src.config import PATHS, RANDOM_STATE
from src.data_loader import DatasetFormat, _source_identity, load_dataset_file
from src.dataset_splitting import (
    ALLOCATOR_VERSION,
    DEFAULT_PROPORTIONS,
    SPLIT_NAMES,
    DatasetSplit,
    SplitReport,
    assert_no_group_crossing,
    split_dataset,
)
from src.dataset_validation import (
    DatasetCompleteness,
    DatasetStorage,
    SourceFileIdentity,
    TrainingDataset,
    close_memmap,
)
from src.feature_engineering import feature_names
from src.preprocessing import CLASS_COUNT, INDEX_TO_LABEL

CACHE_VERSION: Final[str] = "cic-baseline-cache-v1"
CACHE_DIRNAME: Final[str] = "cic_baseline_cache"
METADATA_FILENAME: Final[str] = "metadata.json"
COPY_CHUNK_ROWS: Final[int] = 100_000
FEATURES_ARRAY: Final[str] = "features"
LABELS_ARRAY: Final[str] = "labels"
SOURCE_VECTORS_ARRAY: Final[str] = "source_vectors"
GROUP_IDS_ARRAY: Final[str] = "group_ids"
GROUP_ASSIGNMENT_ARRAY: Final[str] = "group_assignment"


class BaselineCacheError(RuntimeError):
    """Raised when a baseline cache cannot be built, verified or opened."""


class BaselineCacheInvalidation(BaselineCacheError):
    """Raised when an existing cache no longer matches its cache contract."""


@dataclass(frozen=True, slots=True)
class CacheArray:
    """Identity and on-disk layout of one memory-mapped array."""

    filename: str
    dtype: str
    shape: tuple[int, ...]
    sha256: str
    byte_count: int


@dataclass(frozen=True, slots=True)
class CacheMetadata:
    """Everything required to verify and reuse a baseline cache."""

    cache_version: str
    feature_order: tuple[str, ...]
    rows: int
    rows_seen: int
    source_files: tuple[SourceFileIdentity, ...]
    seed: int
    proportions: dict[str, float]
    split_report: SplitReport
    labels: tuple[AttackType, ...]
    class_counts: dict[AttackType, int]
    completeness: DatasetCompleteness
    exclusion_counts: dict[str, int]
    arrays: dict[str, CacheArray]
    grouping_key: str
    created_at: str
    creation_duration_seconds: float
    total_bytes: int


@dataclass(frozen=True, slots=True)
class BaselineCache:
    """A verified, read-only disk-backed dataset and its exact split."""

    directory: Path
    metadata: CacheMetadata
    dataset: TrainingDataset
    split: DatasetSplit
    created: bool
    load_duration_seconds: float
    _arrays: tuple[np.ndarray, ...] = field(repr=False)

    @property
    def size_bytes(self) -> int:
        """Return the total size of the cached arrays and metadata."""
        return self.metadata.total_bytes

    def close(self) -> None:
        """Close all memory maps owned by this cache object."""
        for array in self._arrays:
            close_memmap(array)


def _jsonable(value: Any) -> Any:
    """Convert cache metadata into JSON-native values."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(_jsonable(key)): _jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_jsonable(item) for item in value]
    return value


def _sha256_file(path: Path) -> str:
    """Hash one file without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomically(path: Path, payload: Mapping[str, Any]) -> None:
    """Publish one JSON metadata file through a temporary sibling file."""
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with temporary.open("wb") as handle:
            handle.write(
                (json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n").encode(
                    "utf-8"
                )
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _decode_completeness(payload: Mapping[str, Any]) -> DatasetCompleteness:
    """Rebuild a completeness record from metadata."""
    return DatasetCompleteness(
        complete=bool(payload["complete"]),
        truncated_paths=tuple(Path(item) for item in payload["truncated_paths"]),
        reasons=tuple(str(item) for item in payload["reasons"]),
    )


def _decode_source_files(payload: Sequence[Mapping[str, Any]]) -> tuple[SourceFileIdentity, ...]:
    """Rebuild source-file identities from metadata."""
    return tuple(
        SourceFileIdentity(
            name=str(item["name"]), path=str(item["path"]), sha256=str(item["sha256"])
        )
        for item in payload
    )


def _decode_split_report(payload: Mapping[str, Any]) -> SplitReport:
    """Rebuild a split report from metadata without losing enum-valued keys."""
    return SplitReport(
        random_seed=int(payload["random_seed"]),
        proportions={name: float(value) for name, value in payload["proportions"].items()},
        total_rows=int(payload["total_rows"]),
        dataset_class_counts={
            AttackType(name): int(count)
            for name, count in payload["dataset_class_counts"].items()
        },
        source_file_order=tuple(str(item) for item in payload["source_file_order"]),
        source_file_paths=tuple(str(item) for item in payload["source_file_paths"]),
        source_file_sha256=tuple(
            (str(name), str(digest)) for name, digest in payload["source_file_sha256"]
        ),
        total_groups=int(payload["total_groups"]),
        row_counts={name: int(count) for name, count in payload["row_counts"].items()},
        group_counts={name: int(count) for name, count in payload["group_counts"].items()},
        conflicting_label_groups=int(payload["conflicting_label_groups"]),
        conflicting_label_group_counts={
            name: int(count)
            for name, count in payload["conflicting_label_group_counts"].items()
        },
        class_counts={
            name: {
                AttackType(label): int(count)
                for label, count in counts.items()
            }
            for name, counts in payload["class_counts"].items()
        },
        missing_classes_by_split={
            name: tuple(AttackType(label) for label in labels)
            for name, labels in payload["missing_classes_by_split"].items()
        },
        all_eight_classes_covered=bool(payload["all_eight_classes_covered"]),
        grouping_key=str(payload["grouping_key"]),
        grouping_precision=str(payload["grouping_precision"]),
        implementation_metadata={
            name: value
            for name, value in payload["implementation_metadata"].items()
        },
        warnings=tuple(str(item) for item in payload["warnings"]),
    )


def _decode_metadata(payload: Mapping[str, Any]) -> CacheMetadata:
    """Rebuild cache metadata from its JSON spelling."""
    arrays = {
        name: CacheArray(
            filename=str(item["filename"]),
            dtype=str(item["dtype"]),
            shape=tuple(int(part) for part in item["shape"]),
            sha256=str(item["sha256"]),
            byte_count=int(item["byte_count"]),
        )
        for name, item in payload["arrays"].items()
    }
    return CacheMetadata(
        cache_version=str(payload["cache_version"]),
        feature_order=tuple(str(item) for item in payload["feature_order"]),
        rows=int(payload["rows"]),
        rows_seen=int(payload["rows_seen"]),
        source_files=_decode_source_files(payload["source_files"]),
        seed=int(payload["seed"]),
        proportions={
            name: float(value) for name, value in payload["proportions"].items()
        },
        split_report=_decode_split_report(payload["split_report"]),
        labels=tuple(AttackType(item) for item in payload["labels"]),
        class_counts={
            AttackType(label): int(count)
            for label, count in payload["class_counts"].items()
        },
        completeness=_decode_completeness(payload["completeness"]),
        exclusion_counts={
            str(name): int(count) for name, count in payload["exclusion_counts"].items()
        },
        arrays=arrays,
        grouping_key=str(payload["grouping_key"]),
        created_at=str(payload["created_at"]),
        creation_duration_seconds=float(payload["creation_duration_seconds"]),
        total_bytes=int(payload["total_bytes"]),
    )


def _normalize_proportions(proportions: Mapping[str, float]) -> dict[str, float]:
    """Return split proportions in the canonical split order."""
    return {name: float(proportions[name]) for name in SPLIT_NAMES}


def _create_memmap(path: Path, dtype: np.dtype, shape: tuple[int, ...]) -> np.memmap:
    """Create one raw memory-mapped array at a staging path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return np.memmap(path, mode="w+", dtype=dtype, shape=shape)


def _array_cache_spec(
    name: str, path: Path, array: np.ndarray, digest: str
) -> CacheArray:
    """Describe one published array file."""
    shape = tuple(int(part) for part in array.shape)
    byte_count = int(array.dtype.itemsize) * int(np.prod(shape, dtype=np.int64))
    return CacheArray(
        filename=path.name,
        dtype=str(np.dtype(array.dtype)),
        shape=shape,
        sha256=digest,
        byte_count=byte_count,
    )


def _validate_combined_arrays(
    features: np.ndarray, labels: np.ndarray, source_vectors: np.ndarray
) -> dict[AttackType, int]:
    """Check aligned arrays, finiteness and exact eight-class coverage."""
    if features.shape != source_vectors.shape:
        raise BaselineCacheError(
            f"Feature shape {features.shape} and source-vector shape "
            f"{source_vectors.shape} disagree."
        )
    if labels.shape != (features.shape[0],):
        raise BaselineCacheError(
            f"Label shape {labels.shape} does not match {features.shape[0]} rows."
        )
    if not np.isfinite(features).all():
        raise BaselineCacheError("Cached features contain a non-finite value.")
    if source_vectors.dtype != np.dtype(np.float64):
        raise BaselineCacheError(
            f"Source vectors must stay float64, got {source_vectors.dtype}."
        )
    if not np.isfinite(source_vectors).all():
        raise BaselineCacheError("Cached source vectors contain a non-finite value.")
    if ((labels < 0) | (labels >= CLASS_COUNT)).any():
        raise BaselineCacheError("A cached label code is outside the class vocabulary.")
    frequency = np.bincount(labels, minlength=CLASS_COUNT)
    if int(np.count_nonzero(frequency)) != CLASS_COUNT:
        missing = tuple(
            INDEX_TO_LABEL[code].value
            for code in range(CLASS_COUNT)
            if frequency[code] == 0
        )
        raise BaselineCacheError(
            "The combined CIC dataset does not cover all eight trainable classes; "
            f"missing: {', '.join(missing)}."
        )
    return {
        INDEX_TO_LABEL[code]: int(frequency[code])
        for code in range(CLASS_COUNT)
    }


def _remove_path(path: Path) -> None:
    """Remove a file or directory tree."""
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    else:
        path.unlink(missing_ok=True)


def _publish_cache(staging: Path, final: Path) -> Path:
    """Publish a completed staging directory atomically."""
    final.parent.mkdir(parents=True, exist_ok=True)
    backup: Path | None = None
    if final.exists():
        backup = final.parent / f".{final.name}.backup-{time.time_ns()}"
        final.rename(backup)
    try:
        staging.rename(final)
    except BaseException:
        if backup is not None and backup.exists() and not final.exists():
            backup.rename(final)
        raise
    if backup is not None:
        _remove_path(backup)
    return final


def _map_array(directory: Path, spec: CacheArray) -> np.memmap:
    """Open one verified cache array as a read-only memory map."""
    array = np.memmap(
        directory / spec.filename,
        mode="r",
        dtype=np.dtype(spec.dtype),
        shape=tuple(spec.shape),
    )
    array.flags.writeable = False
    return array


def _open_cache(
    directory: Path,
    metadata: CacheMetadata,
    *,
    load_duration_seconds: float,
    created: bool = False,
) -> BaselineCache:
    """Open a verified cache as a dataset and split."""
    opened: list[np.ndarray] = []
    try:
        features = _map_array(directory, metadata.arrays[FEATURES_ARRAY])
        opened.append(features)
        labels = _map_array(directory, metadata.arrays[LABELS_ARRAY])
        opened.append(labels)
        source_vectors = _map_array(directory, metadata.arrays[SOURCE_VECTORS_ARRAY])
        opened.append(source_vectors)
        dataset = TrainingDataset(
            _features=features,
            _codes=labels,
            feature_order=metadata.feature_order,
            _source_vectors=source_vectors,
            completeness=metadata.completeness,
            _labels=metadata.labels,
            _counts=metadata.class_counts,
            storage=DatasetStorage.DISK,
            storage_paths=tuple(
                directory / metadata.arrays[name].filename
                for name in (FEATURES_ARRAY, LABELS_ARRAY, SOURCE_VECTORS_ARRAY)
            ),
            cleanup_paths=(),
            source_files=metadata.source_files,
        )
        indices: dict[str, np.ndarray] = {}
        for name in SPLIT_NAMES:
            array = _map_array(directory, metadata.arrays[f"split.{name}"])
            opened.append(array)
            indices[name] = array
        group_ids = _map_array(directory, metadata.arrays[GROUP_IDS_ARRAY])
        opened.append(group_ids)
        group_assignment = _map_array(
            directory, metadata.arrays[GROUP_ASSIGNMENT_ARRAY]
        )
        opened.append(group_assignment)
        split = DatasetSplit(
            indices=indices,
            report=metadata.split_report,
            group_ids=group_ids,
            group_assignment=group_assignment,
        )
        assert_no_group_crossing(split)
        return BaselineCache(
            directory=directory,
            metadata=metadata,
            dataset=dataset,
            split=split,
            created=created,
            load_duration_seconds=load_duration_seconds,
            _arrays=tuple(opened),
        )
    except BaseException:
        for array in opened:
            close_memmap(array)
        raise


def _verify_cache(
    directory: Path,
    files: Sequence[Path],
    *,
    seed: int,
    proportions: Mapping[str, float],
) -> CacheMetadata:
    """Verify cache identity, schema, row counts, hashes and array integrity."""
    metadata_path = directory / METADATA_FILENAME
    if not metadata_path.is_file():
        raise BaselineCacheInvalidation(f"Cache metadata is missing: {metadata_path}")
    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata = _decode_metadata(payload)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise BaselineCacheInvalidation(f"Cache metadata is unreadable: {exc}") from exc

    if metadata.cache_version != CACHE_VERSION:
        raise BaselineCacheInvalidation(
            f"Cache version {metadata.cache_version!r} is not {CACHE_VERSION!r}."
        )
    if metadata.feature_order != tuple(feature_names()):
        raise BaselineCacheInvalidation("Cache feature schema has changed.")
    expected_proportions = _normalize_proportions(proportions)
    if metadata.seed != seed or metadata.proportions != expected_proportions:
        raise BaselineCacheInvalidation("Cache split seed or proportions have changed.")
    if metadata.split_report.implementation_metadata.get("allocator_version") != ALLOCATOR_VERSION:
        raise BaselineCacheInvalidation("Split allocator implementation has changed.")
    expected_identities = tuple(_source_identity(path) for path in files)
    if metadata.source_files != expected_identities:
        raise BaselineCacheInvalidation("One or more source-file hashes have changed.")
    if metadata.rows <= 0:
        raise BaselineCacheInvalidation("Cached row count is not positive.")
    if sum(metadata.split_report.row_counts.values()) != metadata.rows:
        raise BaselineCacheInvalidation("Cached split row counts do not reconcile.")
    if metadata.split_report.total_rows != metadata.rows:
        raise BaselineCacheInvalidation("Cached split report row count does not reconcile.")

    expected_shapes = {
        FEATURES_ARRAY: (metadata.rows, len(metadata.feature_order)),
        LABELS_ARRAY: (metadata.rows,),
        SOURCE_VECTORS_ARRAY: (metadata.rows, len(metadata.feature_order)),
        GROUP_IDS_ARRAY: (metadata.rows,),
        GROUP_ASSIGNMENT_ARRAY: (metadata.split_report.total_groups,),
    }
    for name, count in metadata.split_report.row_counts.items():
        expected_shapes[f"split.{name}"] = (count,)
    if set(metadata.arrays) != set(expected_shapes):
        raise BaselineCacheInvalidation("Cached array set does not match its metadata.")
    for name, shape in expected_shapes.items():
        spec = metadata.arrays[name]
        path = directory / spec.filename
        if spec.shape != shape:
            raise BaselineCacheInvalidation(f"Cached array {name} has the wrong shape.")
        if not path.is_file():
            raise BaselineCacheInvalidation(f"Cached array file is missing: {path}")
        if path.stat().st_size != spec.byte_count:
            raise BaselineCacheInvalidation(f"Cached array file size changed: {path}")
        if _sha256_file(path) != spec.sha256:
            raise BaselineCacheInvalidation(f"Cached array file hash changed: {path}")
    return metadata


def _create_cache(
    files: Sequence[Path],
    directory: Path,
    *,
    seed: int,
    proportions: Mapping[str, float],
) -> BaselineCache:
    """Build and publish a lossless cache from the complete CIC source files."""
    started = time.perf_counter()
    parent = directory.parent
    parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{directory.name}.", suffix=".tmp", dir=parent)
    )
    open_arrays: list[np.ndarray] = []
    loaded_items: list[Any] = []
    try:
        source_dir = staging / "sources"
        exclusion_dir = staging / "exclusions"
        source_files: list[SourceFileIdentity] = []
        completeness_items: list[DatasetCompleteness] = []
        exclusion_counts: dict[str, int] = {}
        rows_seen = 0
        rows = 0
        width = len(feature_names())
        for index, path in enumerate(files):
            item = load_dataset_file(
                path,
                dataset_format=DatasetFormat.CIC_IDS2017,
                storage=DatasetStorage.DISK,
                storage_dir=source_dir,
                exclusions_path=exclusion_dir / f"{index}_{path.stem}.jsonl",
            )
            loaded_items.append(item)
            source = item.dataset
            if source.feature_order != tuple(feature_names()):
                raise BaselineCacheError(
                    f"{path.name} does not use the canonical feature schema."
                )
            if source.source_vectors.dtype != np.dtype(np.float64):
                raise BaselineCacheError(f"{path.name} lost float64 source vectors.")
            source_files.extend(source.source_files)
            completeness_items.append(source.completeness)
            for code, count in item.exclusion_counts.items():
                key = code.value if isinstance(code, Enum) else str(code)
                exclusion_counts[key] = exclusion_counts.get(key, 0) + int(count)
            rows_seen += int(item.rows_seen)
            rows += len(source)

        combined_features = _create_memmap(
            staging / f"{FEATURES_ARRAY}.dat", np.dtype(np.float32), (rows, width)
        )
        open_arrays.append(combined_features)
        combined_labels = _create_memmap(
            staging / f"{LABELS_ARRAY}.dat", np.dtype(np.uint8), (rows,)
        )
        open_arrays.append(combined_labels)
        combined_source_vectors = _create_memmap(
            staging / f"{SOURCE_VECTORS_ARRAY}.dat", np.dtype(np.float64), (rows, width)
        )
        open_arrays.append(combined_source_vectors)

        offset = 0
        for item in loaded_items:
            source = item.dataset
            size = len(source)
            for start in range(0, size, COPY_CHUNK_ROWS):
                end = min(start + COPY_CHUNK_ROWS, size)
                destination = offset + start
                destination_end = offset + end
                combined_features[destination:destination_end] = source.feature_matrix[
                    start:end
                ]
                combined_labels[destination:destination_end] = source.label_codes[
                    start:end
                ]
                combined_source_vectors[destination:destination_end] = (
                    source.source_vectors[start:end]
                )
            offset += size
            source.cleanup()
        loaded_items.clear()

        class_counts = _validate_combined_arrays(
            combined_features, combined_labels, combined_source_vectors
        )
        labels = tuple(
            INDEX_TO_LABEL[code]
            for code in range(CLASS_COUNT)
            if class_counts[INDEX_TO_LABEL[code]]
        )
        dataset = TrainingDataset(
            _features=combined_features,
            _codes=combined_labels,
            feature_order=tuple(feature_names()),
            _source_vectors=combined_source_vectors,
            completeness=DatasetCompleteness.merge(completeness_items),
            _labels=labels,
            _counts=class_counts,
            storage=DatasetStorage.DISK,
            storage_paths=(),
            cleanup_paths=(),
            source_files=tuple(source_files),
        )
        split = split_dataset(dataset, seed=seed, proportions=proportions)
        assert_no_group_crossing(split)
        split_arrays: dict[str, np.ndarray] = {}
        for name in SPLIT_NAMES:
            array = _create_memmap(
                staging / f"split.{name}.dat",
                np.dtype(np.int64),
                (int(split.indices[name].size),),
            )
            open_arrays.append(array)
            array[:] = split.indices[name]
            split_arrays[name] = array
        group_ids_array = _create_memmap(
            staging / "group_ids.dat",
            np.dtype(np.int64),
            (int(split.group_ids.size),),
        )
        open_arrays.append(group_ids_array)
        group_ids_array[:] = split.group_ids
        group_assignment_array = _create_memmap(
            staging / "group_assignment.dat",
            np.dtype(np.int64),
            (int(split.group_assignment.size),),
        )
        open_arrays.append(group_assignment_array)
        group_assignment_array[:] = split.group_assignment

        for array in open_arrays:
            array.flush()
            array.flags.writeable = False
        published_arrays = {
            FEATURES_ARRAY: combined_features,
            LABELS_ARRAY: combined_labels,
            SOURCE_VECTORS_ARRAY: combined_source_vectors,
            GROUP_IDS_ARRAY: group_ids_array,
            GROUP_ASSIGNMENT_ARRAY: group_assignment_array,
            **{f"split.{name}": array for name, array in split_arrays.items()},
        }
        array_metadata = {
            name: _array_cache_spec(
                name, staging / f"{name}.dat", array, _sha256_file(staging / f"{name}.dat")
            )
            for name, array in published_arrays.items()
        }
        for array in open_arrays:
            close_memmap(array)
        open_arrays.clear()

        metadata = CacheMetadata(
            cache_version=CACHE_VERSION,
            feature_order=tuple(feature_names()),
            rows=rows,
            rows_seen=rows_seen,
            source_files=tuple(source_files),
            seed=int(seed),
            proportions=_normalize_proportions(proportions),
            split_report=split.report,
            labels=labels,
            class_counts=class_counts,
            completeness=DatasetCompleteness.merge(completeness_items),
            exclusion_counts=exclusion_counts,
            arrays=array_metadata,
            grouping_key=split.report.grouping_key,
            created_at=datetime.now(timezone.utc).isoformat(),
            creation_duration_seconds=time.perf_counter() - started,
            total_bytes=int(sum(spec.byte_count for spec in array_metadata.values())),
        )
        _write_json_atomically(staging / METADATA_FILENAME, _jsonable(asdict(metadata)))
        published = _publish_cache(staging, directory)
        load_started = time.perf_counter()
        verified = _verify_cache(published, files, seed=seed, proportions=proportions)
        return _open_cache(
            published,
            verified,
            load_duration_seconds=time.perf_counter() - load_started,
            created=True,
        )
    except BaseException:
        for item in loaded_items:
            item.dataset.cleanup()
        for array in open_arrays:
            close_memmap(array)
        _remove_path(staging)
        raise


def ensure_baseline_cache(
    files: Sequence[Path],
    directory: Path | None = None,
    *,
    seed: int = RANDOM_STATE,
    proportions: Mapping[str, float] = DEFAULT_PROPORTIONS,
) -> BaselineCache:
    """Return a verified baseline cache, rebuilding it when reuse is unsafe."""
    target = PATHS.ml_dir / "cache" / CACHE_DIRNAME if directory is None else directory
    try:
        metadata = _verify_cache(target, files, seed=seed, proportions=proportions)
        load_started = time.perf_counter()
        return _open_cache(
            target, metadata, load_duration_seconds=time.perf_counter() - load_started
        )
    except Exception:
        return _create_cache(files, target, seed=seed, proportions=proportions)
