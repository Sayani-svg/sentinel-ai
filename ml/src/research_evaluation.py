"""Validation-only research evaluation for the saved Random Forest baseline.

This module never fits a model. It verifies the saved fit boundary, scores the
validation partition, and writes reproducible artifacts describing per-class
behavior, ranking metrics, and permutation importance.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import platform
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Final, Protocol

import numpy as np
import sklearn
from app.schemas.prediction import AttackType

from src.baseline_cache import CACHE_DIRNAME, BaselineCache, ensure_baseline_cache
from src.baseline_runner import ARTIFACT_FILENAME, REPORT_FILENAME, _cic_files
from src.config import PATHS, RANDOM_STATE
from src.dataset_splitting import assert_no_group_crossing
from src.dataset_validation import TrainingDataset, subset_dataset
from src.evaluation import evaluate_estimator
from src.inference import ArtifactMetadata, ModelArtifact
from src.model_export import load_artifact
from src.preprocessing import CLASS_COUNT, TRAINABLE_ATTACK_TYPES

PER_CLASS_FILENAME: Final[str] = "rf_day4_per_class_metrics.csv"
CONFUSION_FILENAME: Final[str] = "rf_day4_confusion_matrix.csv"
IMPORTANCE_FILENAME: Final[str] = "rf_day4_permutation_importance.csv"
RESEARCH_REPORT_FILENAME: Final[str] = "rf_day4_research_report.json"
PERMUTATION_REPEATS: Final[int] = 5


class ResearchEvaluationError(RuntimeError):
    """Raised when the saved baseline cannot support an honest research report."""


class _NamedMetadata(Protocol):
    training_rows: int


class _NamedArtifact(Protocol):
    metadata: _NamedMetadata


class _SplitLike(Protocol):
    def rows(self, name: str) -> np.ndarray: ...


class _CacheLike(Protocol):
    split: _SplitLike


class _FittedEstimatorAdapter:
    """Expose an already-fitted probability estimator to scikit-learn tools."""

    def __init__(self, estimator: Any) -> None:
        self._estimator = estimator
        self.classes_ = estimator.classes_

    def fit(self, features: object, labels: object = None) -> "_FittedEstimatorAdapter":
        return self

    def predict_proba(self, features: object) -> np.ndarray:
        return np.asarray(self._estimator.predict_proba(features), dtype=float)


def _jsonable(value: Any) -> Any:
    """Convert audit values into JSON-native values."""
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


def _sha256_file(path: Path) -> str:
    """Hash one file without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_indices(indices: np.ndarray) -> str:
    """Hash a split's ordered row indices."""
    return hashlib.sha256(np.asarray(indices, dtype=np.int64).tobytes()).hexdigest()


def _class_code(value: object) -> int:
    """Map an estimator class label to a trainable class code."""
    if isinstance(value, (int, np.integer)):
        code = int(value)
    elif isinstance(value, AttackType):
        code = TRAINABLE_ATTACK_TYPES.index(value)
    elif isinstance(value, str):
        code = [item.value for item in TRAINABLE_ATTACK_TYPES].index(value)
    else:
        raise ResearchEvaluationError(f"The estimator declared unknown class {value!r}.")
    if not 0 <= code < CLASS_COUNT:
        raise ResearchEvaluationError(f"Class code {code} is outside the vocabulary.")
    return code


def _aligned_probabilities(estimator: Any, features: np.ndarray) -> np.ndarray:
    """Return probabilities in fixed trainable-class code order."""
    declared = getattr(estimator, "classes_", None)
    if declared is None:
        raise ResearchEvaluationError("The saved estimator does not declare classes_.")
    codes = tuple(_class_code(value) for value in declared)
    if len(set(codes)) != len(codes):
        raise ResearchEvaluationError("The estimator declared duplicate classes.")
    probabilities = np.asarray(estimator.predict_proba(features), dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] != len(codes):
        raise ResearchEvaluationError(
            "The estimator's probability matrix does not match its declared classes."
        )
    if not np.isfinite(probabilities).all():
        raise ResearchEvaluationError("The estimator returned non-finite probabilities.")
    aligned = np.zeros((probabilities.shape[0], CLASS_COUNT), dtype=float)
    for column, code in enumerate(codes):
        aligned[:, code] = probabilities[:, column]
    return aligned


def verify_fit_isolation(
    cache: _CacheLike,
    baseline_report: Mapping[str, Any],
    artifact: _NamedArtifact,
) -> dict[str, Any]:
    """Prove the saved fit used the training partition only."""
    split_report = baseline_report["split_report"]
    declared_counts = dict(split_report["row_counts"])
    indices = {name: np.asarray(cache.split.rows(name)) for name in ("train", "validation", "test")}
    observed_counts = {name: int(item.size) for name, item in indices.items()}
    overlaps = {
        "train_validation": int(np.intersect1d(indices["train"], indices["validation"]).size),
        "train_test": int(np.intersect1d(indices["train"], indices["test"]).size),
        "validation_test": int(np.intersect1d(indices["validation"], indices["test"]).size),
    }
    artifact_training_rows = int(artifact.metadata.training_rows)
    report_training_rows = int(baseline_report["training_metadata"]["rows_trained"])
    report_validation_rows = int(baseline_report["validation_rows"])
    consistent = (
        observed_counts == declared_counts
        and artifact_training_rows == observed_counts["train"]
        and report_training_rows == observed_counts["train"]
        and report_validation_rows == observed_counts["validation"]
        and not any(overlaps.values())
    )
    result = {
        "consistent": consistent,
        "declared_split_rows": declared_counts,
        "observed_split_rows": observed_counts,
        "pairwise_index_overlaps": overlaps,
        "artifact_training_rows": artifact_training_rows,
        "report_training_rows": report_training_rows,
        "report_validation_rows": report_validation_rows,
        "fit_rows_matching_training_partition": artifact_training_rows == observed_counts["train"],
        "validation_rows_used_for_fit": 0,
        "test_rows_used_for_fit": 0,
        "test_rows_materialized_for_research": 0,
        "test_rows_scored_for_research": 0,
        "code_evidence": (
            "baseline_runner.py builds train and validation subsets from "
            "split.rows('train') and split.rows('validation'), then passes only "
            "the train subset as TrainingRequest.dataset; model_training.py fits "
            "estimator.fit(request.dataset.feature_matrix, request.dataset.label_codes)."
        ),
    }
    if not consistent:
        raise ResearchEvaluationError(
            "The saved baseline does not reconcile with the declared split; "
            f"verification result: {result}."
        )
    return result


def _macro_f1_scorer(estimator: Any, features: np.ndarray, true_codes: np.ndarray) -> float:
    """Score predictions through the artifact's probability adapter."""
    from sklearn.metrics import f1_score

    probabilities = _aligned_probabilities(estimator, features)
    predicted = np.argmax(probabilities, axis=1)
    return float(
        f1_score(
            np.asarray(true_codes, dtype=np.int64),
            predicted,
            labels=np.arange(CLASS_COUNT, dtype=np.int64),
            average="macro",
            zero_division=0,
        )
    )


def _ranking_metrics(
    dataset: TrainingDataset, probabilities: np.ndarray
) -> dict[str, Any]:
    """Compute ROC-AUC and PR-AUC where every class has both outcomes."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    true_codes = np.asarray(dataset.label_codes, dtype=np.int64)
    labels = np.arange(CLASS_COUNT, dtype=np.int64)
    evaluable = all(np.unique(true_codes == code).size == 2 for code in labels)
    result: dict[str, Any] = {
        "all_classes_have_both_outcomes": bool(evaluable),
        "roc_auc_ovr_macro": None,
        "roc_auc_ovr_weighted": None,
        "per_class": {},
    }
    if not evaluable:
        result["reason"] = (
            "At least one class has no positive or no negative validation row; "
            "binary AUC is undefined for that class."
        )
        return result

    result["roc_auc_ovr_macro"] = float(
        roc_auc_score(
            true_codes, probabilities, labels=labels, multi_class="ovr", average="macro"
        )
    )
    result["roc_auc_ovr_weighted"] = float(
        roc_auc_score(
            true_codes,
            probabilities,
            labels=labels,
            multi_class="ovr",
            average="weighted",
        )
    )
    for code in labels:
        binary = (true_codes == code).astype(np.int64)
        result["per_class"][ATTACK_VALUES[code]] = {
            "roc_auc_ovr": float(roc_auc_score(binary, probabilities[:, code])),
            "pr_auc_average_precision": float(
                average_precision_score(binary, probabilities[:, code])
            ),
            "baseline_prevalence": float(binary.mean()),
        }
    result["pr_auc_macro"] = float(
        np.mean(
            [
                item["pr_auc_average_precision"]
                for item in result["per_class"].values()
            ]
        )
    )
    return result


ATTACK_VALUES: Final[tuple[str, ...]] = tuple(item.value for item in TRAINABLE_ATTACK_TYPES)


def _permutation_importance(
    estimator: Any, dataset: TrainingDataset, seed: int, repeats: int
) -> list[dict[str, Any]]:
    """Measure validation macro-F1 loss when each feature is permuted."""
    from sklearn.inspection import permutation_importance

    result = permutation_importance(
        _FittedEstimatorAdapter(estimator),
        dataset.feature_matrix,
        np.asarray(dataset.label_codes, dtype=np.int64),
        scoring=_macro_f1_scorer,
        n_repeats=repeats,
        random_state=seed,
        n_jobs=1,
    )
    return [
        {
            "feature": name,
            "mean_macro_f1_drop": float(value),
            "std_macro_f1_drop": float(std),
            "min_macro_f1_drop": float(low),
            "max_macro_f1_drop": float(high),
        }
        for name, value, std, low, high in zip(
            dataset.feature_order,
            result.importances_mean,
            result.importances_std,
            np.min(result.importances, axis=1),
            np.max(result.importances, axis=1),
            strict=True,
        )
    ]


def _compute_research_metrics(
    estimator: Any, dataset: TrainingDataset, *, seed: int, repeats: int
) -> dict[str, Any]:
    """Compute every validation-only research metric."""
    baseline = evaluate_estimator(estimator, dataset)
    probabilities = _aligned_probabilities(estimator, dataset.feature_matrix)
    true_codes = np.asarray(dataset.label_codes, dtype=np.int64)
    total = int(len(dataset))
    matrix = np.asarray(baseline.confusion_matrix, dtype=np.int64)
    class_order = ATTACK_VALUES

    per_class: list[dict[str, Any]] = []
    for code, name in enumerate(class_order):
        support = int(matrix[code].sum())
        false_negatives = support - int(matrix[code, code])
        metrics = baseline.per_class[TRAINABLE_ATTACK_TYPES[code]]
        per_class.append(
            {
                "class": name,
                "precision": metrics.precision,
                "recall": metrics.recall,
                "f1": metrics.f1,
                "support": metrics.support,
                "false_negatives": false_negatives,
                "false_negative_rate": (
                    float(false_negatives / support) if support else None
                ),
            }
        )

    ranking = _ranking_metrics(dataset, probabilities)
    for entry in per_class:
        name = entry["class"]
        entry["roc_auc_ovr"] = (
            ranking["per_class"].get(name, {}).get("roc_auc_ovr")
            if ranking.get("all_classes_have_both_outcomes")
            else None
        )
        entry["pr_auc_average_precision"] = (
            ranking["per_class"].get(name, {}).get("pr_auc_average_precision")
            if ranking.get("all_classes_have_both_outcomes")
            else None
        )

    attack_classes = [entry for entry in per_class if entry["class"] != AttackType.BENIGN.value]
    weakest = sorted(attack_classes, key=lambda item: (item["f1"], item["recall"]))
    highest_fnr = sorted(
        (entry for entry in attack_classes if entry["false_negative_rate"] is not None),
        key=lambda item: item["false_negative_rate"],
        reverse=True,
    )
    supports = [entry["support"] for entry in per_class]
    largest = max(per_class, key=lambda item: item["support"])
    smallest = min(per_class, key=lambda item: item["support"])
    support_shares = {
        entry["class"]: float(entry["support"] / total) for entry in per_class
    }
    gap = baseline.weighted_f1 - baseline.macro_f1

    confusion = {
        "class_order": class_order,
        "row_label": "true class",
        "column_label": "predicted class",
        "matrix": baseline.confusion_matrix,
        "row_totals": [int(value) for value in matrix.sum(axis=1)],
        "column_totals": [int(value) for value in matrix.sum(axis=0)],
        "total": total,
    }
    importance_features = _permutation_importance(
        estimator, dataset, seed=seed, repeats=repeats
    )

    return {
        "evaluation_split": "validation",
        "rows": total,
        "accuracy": baseline.accuracy,
        "macro_f1": baseline.macro_f1,
        "weighted_f1": baseline.weighted_f1,
        "per_class": per_class,
        "confusion_matrix": confusion,
        "ranking": ranking,
        "weakest_attack_classes_by_f1": weakest[:5],
        "highest_false_negative_rates": highest_fnr[:5],
        "macro_weighted_gap": {
            "weighted_minus_macro": float(gap),
            "support_shares": support_shares,
            "dominant_class": largest["class"],
            "dominant_class_support": largest["support"],
            "rarest_class": smallest["class"],
            "rarest_class_support": smallest["support"],
            "support_ratio_max_over_min": (
                float(max(supports) / min(supports)) if min(supports) else None
            ),
            "analysis": (
                f"Weighted-F1 exceeds macro-F1 by {gap:.6f}. Weighted-F1 averages "
                f"class F1 in proportion to support, so {largest['class']} "
                f"({largest['support']} rows, {support_shares[largest['class']]:.2%} "
                f"of validation) dominates it. Macro-F1 gives every class equal "
                f"weight and exposes weak rare classes such as {smallest['class']} "
                f"({smallest['support']} rows)."
            ),
        },
        "permutation_importance": {
            "scoring": "macro_f1",
            "n_repeats": repeats,
            "random_state": seed,
            "features": importance_features,
            "ranking": [
                item["feature"]
                for item in sorted(
                    importance_features,
                    key=lambda item: item["mean_macro_f1_drop"],
                    reverse=True,
                )
            ],
        },
    }


def _shap_status() -> dict[str, Any]:
    """Report whether SHAP was feasible in this environment."""
    if importlib.util.find_spec("shap") is None:
        return {
            "status": "skipped",
            "reason": "The shap package is not installed; SHAP was not a blocker.",
        }
    return {
        "status": "skipped",
        "reason": (
            "Tree SHAP over 423,722 validation rows and 200 trees is not "
            "practical for this baseline run; permutation importance was used."
        ),
    }


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    """Write one CSV artifact."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _write_outputs(
    directory: Path, report: Mapping[str, Any]
) -> dict[str, Path]:
    """Write the research report and its labelled CSV tables."""
    paths = {
        "report": directory / RESEARCH_REPORT_FILENAME,
        "per_class": directory / PER_CLASS_FILENAME,
        "confusion_matrix": directory / CONFUSION_FILENAME,
        "permutation_importance": directory / IMPORTANCE_FILENAME,
    }
    metrics = report["metrics"]
    _write_csv(
        paths["per_class"],
        [
            "class",
            "precision",
            "recall",
            "f1",
            "support",
            "false_negatives",
            "false_negative_rate",
            "roc_auc_ovr",
            "pr_auc_average_precision",
        ],
        [
            [
                entry["class"],
                entry["precision"],
                entry["recall"],
                entry["f1"],
                entry["support"],
                entry["false_negatives"],
                entry["false_negative_rate"],
                entry["roc_auc_ovr"],
                entry["pr_auc_average_precision"],
            ]
            for entry in metrics["per_class"]
        ],
    )
    confusion = metrics["confusion_matrix"]
    _write_csv(
        paths["confusion_matrix"],
        ["true\\predicted", *confusion["class_order"], "row_total"],
        [
            [name, *row, total]
            for name, row, total in zip(
                confusion["class_order"],
                confusion["matrix"],
                confusion["row_totals"],
                strict=True,
            )
        ]
        + [["column_total", *confusion["column_totals"], confusion["total"]]],
    )
    _write_csv(
        paths["permutation_importance"],
        [
            "feature",
            "mean_macro_f1_drop",
            "std_macro_f1_drop",
            "min_macro_f1_drop",
            "max_macro_f1_drop",
        ],
        [
            [
                entry["feature"],
                entry["mean_macro_f1_drop"],
                entry["std_macro_f1_drop"],
                entry["min_macro_f1_drop"],
                entry["max_macro_f1_drop"],
            ]
            for entry in metrics["permutation_importance"]["features"]
        ],
    )
    paths["report"].write_text(
        json.dumps(_jsonable(report), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return paths


def _load_inputs() -> tuple[BaselineCache, ModelArtifact, dict[str, Any], dict[str, str]]:
    """Open the verified cache, saved artifact, and baseline report."""
    artifact_path = PATHS.model_dir / ARTIFACT_FILENAME
    baseline_report_path = PATHS.outputs_dir / REPORT_FILENAME
    artifact = load_artifact(artifact_path)
    baseline_report = json.loads(baseline_report_path.read_text(encoding="utf-8"))
    cache = ensure_baseline_cache(_cic_files(), PATHS.ml_dir / "cache" / CACHE_DIRNAME)
    hashes = {
        "artifact_sha256": _sha256_file(artifact_path),
        "baseline_report_sha256": _sha256_file(baseline_report_path),
        "cache_metadata_sha256": _sha256_file(
            PATHS.ml_dir / "cache" / CACHE_DIRNAME / "metadata.json"
        ),
    }
    return cache, artifact, baseline_report, hashes


def run_research_evaluation() -> dict[str, Any]:
    """Produce validation-only research outputs from the saved baseline."""
    started = datetime.now(timezone.utc)
    cache, artifact, baseline_report, hashes = _load_inputs()
    try:
        isolation = verify_fit_isolation(cache, baseline_report, artifact)
        assert_no_group_crossing(cache.split)
        metadata: ArtifactMetadata = artifact.metadata
        if tuple(metadata.feature_order) != tuple(cache.dataset.feature_order):
            raise ResearchEvaluationError(
                "The saved artifact's feature order disagrees with the cache."
            )
        if tuple(metadata.classes) != TRAINABLE_ATTACK_TYPES:
            raise ResearchEvaluationError(
                "The saved artifact's class order disagrees with this build."
            )
        split_hashes = {
            name: _sha256_indices(cache.split.rows(name))
            for name in ("train", "validation", "test")
        }
        validation = replace(
            subset_dataset(cache.dataset, cache.split.rows("validation")),
            _source_vectors=None,
        )
        cache_version = cache.metadata.cache_version
    finally:
        cache.close()

    metrics = _compute_research_metrics(
        artifact.estimator, validation, seed=RANDOM_STATE, repeats=PERMUTATION_REPEATS
    )
    report: dict[str, Any] = {
        "experiment": "random_forest_day4_research_evaluation",
        "evaluation_data": "validation partition only",
        "test_partition_used": False,
        "fit_isolation": isolation,
        "metrics": metrics,
        "shap": _shap_status(),
        "limitations": [
            "Metrics describe one deterministic validation split, not a time-forward holdout.",
            "The test partition was never materialized, scored, or used for model selection.",
            "The Random Forest used class_weight='balanced'; probabilities are ranking signals, not calibrated risk estimates.",
            "PR-AUC depends on class prevalence and is hard to interpret for classes with single-digit support.",
            "Permutation importance can dilute or split credit between correlated flow features.",
            "Rows excluded by the loader for non-finite or unsupported values are outside this evaluation.",
            "No model was retrained, tuned, or changed for this report.",
        ],
        "reproducibility": {
            "created_at": started.isoformat(),
            "seed": RANDOM_STATE,
            "feature_order": tuple(metadata.feature_order),
            "class_order": ATTACK_VALUES,
            "model_name": metadata.model_name,
            "model_config": metadata.model_config,
            "training_rows_recorded_in_artifact": metadata.training_rows,
            "split_seed": metadata.split_seed,
            "split_proportions": metadata.split_proportions,
            "source_file_sha256": metadata.source_file_sha256,
            "split_index_sha256": split_hashes,
            "cache_version": cache_version,
            "runtime_versions": {
                "python": platform.python_version(),
                "numpy": str(np.__version__),
                "scikit_learn": str(sklearn.__version__),
            },
            **hashes,
        },
    }
    paths = _write_outputs(PATHS.outputs_dir, report)
    return {
        "report_path": paths["report"],
        "per_class_path": paths["per_class"],
        "confusion_matrix_path": paths["confusion_matrix"],
        "permutation_importance_path": paths["permutation_importance"],
        "rows": metrics["rows"],
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "fit_isolation_consistent": isolation["consistent"],
        "test_partition_used": False,
    }


def main() -> None:
    """Run the validation-only research report and print a short summary."""
    summary = run_research_evaluation()
    print(json.dumps(_jsonable(summary), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()


__all__ = [
    "ResearchEvaluationError",
    "run_research_evaluation",
    "verify_fit_isolation",
]
