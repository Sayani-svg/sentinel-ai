"""Reproducible Random Forest baseline runner.

The runner deliberately stops at validation. The test partition is created by
the splitter for audit purposes, but its rows are never materialized, scored or
used for model selection here.
"""

from __future__ import annotations

import ctypes
import json
import platform
import time
from collections.abc import Mapping
from ctypes import wintypes
from dataclasses import asdict, is_dataclass, replace
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Final

import numpy as np

from src.baseline_cache import ensure_baseline_cache
from src.config import PATHS, RANDOM_FOREST_MODEL, RANDOM_STATE
from src.dataset_splitting import DEFAULT_PROPORTIONS, assert_no_group_crossing
from src.dataset_validation import subset_dataset
from src.evaluation import evaluate_estimator
from src.model_export import load_artifact, save_artifact
from src.model_training import TrainingRequest, train_classifier

SEED: Final[int] = RANDOM_STATE
EXPECTED_CIC_FILE_COUNT: Final[int] = 8
ARTIFACT_FILENAME: Final[str] = "rf_baseline.pkl"
REPORT_FILENAME: Final[str] = "rf_baseline_validation_report.json"
PREDICTION_CHECK_ROWS: Final[int] = 64


class BaselineRunnerError(RuntimeError):
    """Raised when the baseline inputs cannot be assembled safely."""


def _cic_files() -> tuple[Path, ...]:
    """Return the eight CIC-IDS2017 CSV files in deterministic name order."""
    candidates = (
        PATHS.dataset_dir / "MachineLearningCVE",
        PATHS.dataset_dir,
    )
    for directory in candidates:
        files = tuple(sorted(directory.glob("*.csv")))
        if len(files) == EXPECTED_CIC_FILE_COUNT:
            return files
    raise BaselineRunnerError(
        f"Expected exactly {EXPECTED_CIC_FILE_COUNT} CIC-IDS2017 CSV files in one "
        f"of {[str(path) for path in candidates]}; refusing to guess a subset."
    )


def _jsonable(value: Any) -> Any:
    """Convert audit objects into JSON-native values."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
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


def _verify_saved_artifact(
    artifact_path: Path, estimator: Any, validation: Any
) -> bool:
    """Check that a reloaded artifact returns identical validation probabilities."""
    features = validation.feature_matrix[:PREDICTION_CHECK_ROWS]
    expected = np.asarray(estimator.predict_proba(features), dtype=float)
    loaded = load_artifact(artifact_path)
    actual = np.asarray(loaded.estimator.predict_proba(features), dtype=float)
    np.testing.assert_array_equal(actual, expected)
    return True


class _ProcessMemoryCounters(ctypes.Structure):
    """Windows process memory counters used for the peak-RSS report."""

    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _peak_memory_bytes() -> int | None:
    """Return process peak resident memory when the platform can report it."""
    if platform.system() == "Windows":
        get_current_process = ctypes.windll.kernel32.GetCurrentProcess
        get_current_process.restype = wintypes.HANDLE
        get_process_memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_process_memory_info.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        get_process_memory_info.restype = wintypes.BOOL
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        ok = get_process_memory_info(
            get_current_process(), ctypes.byref(counters), counters.cb
        )
        return int(counters.PeakWorkingSetSize) if ok else None
    try:
        import resource
    except ImportError:
        return None
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value * 1024 if platform.system() == "Linux" else value


def run_baseline() -> dict[str, Any]:
    """Train and validate the fixed Random Forest baseline, returning a report."""
    started = time.perf_counter()
    files = _cic_files()
    cache_started = time.perf_counter()
    cache = ensure_baseline_cache(
        files, seed=SEED, proportions=DEFAULT_PROPORTIONS
    )
    cache_duration = time.perf_counter() - cache_started
    print(
        f"baseline: cache {'built' if cache.created else 'reused'} "
        f"rows={cache.metadata.rows} size_bytes={cache.size_bytes} "
        f"duration={cache_duration:.1f}s",
        flush=True,
    )
    dataset = cache.dataset
    split = cache.split
    assert_no_group_crossing(split)

    train_rows = split.rows("train")
    validation_rows = split.rows("validation")
    train = replace(
        subset_dataset(dataset, train_rows), _source_vectors=None
    )
    validation = replace(
        subset_dataset(dataset, validation_rows), _source_vectors=None
    )
    del train_rows, validation_rows
    cache.close()
    print(
        f"baseline: train={len(train)} validation={len(validation)} "
        f"groups={split.report.total_groups}",
        flush=True,
    )

    request = TrainingRequest(
        dataset=train,
        model_name=RANDOM_FOREST_MODEL,
        random_state=SEED,
        split_seed=split.report.random_seed,
        split_proportions=dict(split.report.proportions),
        source_file_sha256=split.report.source_file_sha256,
    )
    print("baseline: fitting RandomForest", flush=True)
    fit_started = time.perf_counter()
    classifier, run = train_classifier(request)
    training_duration = time.perf_counter() - fit_started
    estimator = classifier.artifact.estimator
    print(f"baseline: fit complete in {training_duration:.1f}s", flush=True)

    save_started = time.perf_counter()
    artifact_path = save_artifact(
        classifier.artifact, PATHS.model_dir / ARTIFACT_FILENAME
    )
    save_duration = time.perf_counter() - save_started

    verification_started = time.perf_counter()
    prediction_consistency = _verify_saved_artifact(artifact_path, estimator, validation)
    verification_duration = time.perf_counter() - verification_started

    evaluation_started = time.perf_counter()
    metrics = evaluate_estimator(estimator, validation)
    evaluation_duration = time.perf_counter() - evaluation_started

    report_path = PATHS.outputs_dir / REPORT_FILENAME
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "experiment": "random_forest_baseline",
        "model_name": RANDOM_FOREST_MODEL,
        "seed": SEED,
        "source_file_paths": files,
        "cache": {
            "directory": cache.directory,
            "created": cache.created,
            "cache_version": cache.metadata.cache_version,
            "size_bytes": cache.size_bytes,
            "rows": cache.metadata.rows,
            "source_files": cache.metadata.source_files,
            "exclusion_counts": cache.metadata.exclusion_counts,
            "arrays": cache.metadata.arrays,
            "creation_duration_seconds": cache.metadata.creation_duration_seconds,
            "load_duration_seconds": cache.load_duration_seconds,
            "build_or_load_duration_seconds": cache_duration,
        },
        "split_report": split.report,
        "training_metadata": run,
        "artifact_metadata": classifier.artifact.metadata,
        "validation_metrics": metrics,
        "validation_rows": len(validation),
        "test_partition_used": False,
        "prediction_consistency": prediction_consistency,
        "artifact_path": artifact_path,
        "report_path": report_path,
        "training_duration_seconds": training_duration,
        "peak_memory_bytes": _peak_memory_bytes(),
        "save_duration_seconds": save_duration,
        "verification_duration_seconds": verification_duration,
        "evaluation_duration_seconds": evaluation_duration,
        "total_duration_seconds": time.perf_counter() - started,
        "resource_notes": (
            "n_jobs=1",
            "no downsampling",
            "no synthetic rows",
            "no hyperparameter tuning",
            "float64 source vectors preserved in disk-backed cache",
        ),
    }
    report_path.write_text(
        json.dumps(_jsonable(report), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    """Run the baseline and print a short JSON summary."""
    report = run_baseline()
    summary = {
        "artifact_path": report["artifact_path"],
        "report_path": report["report_path"],
        "training_duration_seconds": report["training_duration_seconds"],
        "cache_size_bytes": report["cache"]["size_bytes"],
        "peak_memory_bytes": report["peak_memory_bytes"],
        "validation_accuracy": report["validation_metrics"].accuracy,
        "validation_macro_f1": report["validation_metrics"].macro_f1,
        "validation_weighted_f1": report["validation_metrics"].weighted_f1,
        "prediction_consistency": report["prediction_consistency"],
        "test_partition_used": report["test_partition_used"],
    }
    print(json.dumps(_jsonable(summary), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
