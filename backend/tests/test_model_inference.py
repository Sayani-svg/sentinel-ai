"""Tests for validated artifact serving behind the prediction endpoint."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.dependencies import get_db
from app.core.security import create_access_token, hash_password
from app.main import create_app
from app.models.prediction import Prediction
from app.models.uploaded_log import UploadedLog
from app.models.user import User
from app.schemas.prediction import AttackType, PredictionRequest, Severity
from app.schemas.upload import UploadStatus
from app.schemas.user import UserRole
from app.services import model_inference_service
from app.services.model_inference_service import (
    CONFIDENCE_CAVEAT,
    ModelArtifactError,
    ModelFeatureError,
    ModelPredictionError,
    LoadedArtifact,
    load_active_artifact,
    predict_from_artifact,
)
from app.services.prediction_service import (
    DetectionInput,
    DetectionRecord,
    detect_attack,
)
from src.feature_engineering import feature_names
from src.inference import ArtifactMetadata
from src.model_export import save_artifact
from src.preprocessing import TRAINABLE_ATTACK_TYPES
from tests.synthetic_artifacts import (
    SYNTHETIC_DOMINANT_PROBABILITY,
    SYNTHETIC_MODEL_NAME,
    SYNTHETIC_MODEL_VERSION,
    FixedEstimator,
    make_artifact,
    make_detection_input,
)

PREDICT_URL = "/api/v1/predict"
VALID_PASSWORD = "correct-horse-battery-staple"

MODEL_CSV = "\n".join(
    [
        "Flow Duration,Total Fwd Packets,Total Backward Packets,Total Length of Fwd Packets,Total Length of Bwd Packets,Average Packet Size,Flow Packets/s,Label",
        "12000,3,2,500,600,220,400,BENIGN",
        "13000,4,1,520,580,210,420,BENIGN",
        "",
    ]
)

MISSING_FEATURES_CSV = "Flow Duration\n12000\n13000\n"

#: The real production artifact is ~400 MB and is intentionally not committed, so
#: this test runs only where an operator has provisioned it. Every other test in
#: this module builds a small synthetic artifact instead.
_REAL_ARTIFACT: Path = get_settings().ACTIVE_MODEL_PATH
requires_real_artifact = pytest.mark.skipif(
    not _REAL_ARTIFACT.is_file(),
    reason=f"Production model artifact is not present at {_REAL_ARTIFACT}",
)


def seed_user(engine: Engine, *, role: str) -> int:
    with Session(bind=engine) as db:
        user = User(
            name="Ada Lovelace",
            email=f"{role.lower()}@example.com",
            password_hash=hash_password(VALID_PASSWORD),
            role=role,
            created_at=datetime.now(timezone.utc),
        )
        db.add(user)
        db.commit()
        return int(user.id)


def bearer(user_id: int) -> dict[str, str]:
    return {"Authorization": f"Bearer {create_access_token(subject=str(user_id))}"}


def store_upload(
    db: Session, *, csv_text: str, upload_dir: Path, uploaded_by: int, name: str
) -> UploadedLog:
    upload_dir.mkdir(parents=True, exist_ok=True)
    stored = upload_dir / name
    stored.write_text(csv_text, encoding="utf-8")
    upload = UploadedLog(
        filename=name,
        file_path=str(stored),
        upload_status=UploadStatus.COMPLETED.value,
        uploaded_by=uploaded_by,
        created_at=datetime.now(timezone.utc),
    )
    db.add(upload)
    db.commit()
    db.refresh(upload)
    return upload


def make_client(
    engine: Engine, tmp_path: Path, *, allow_fallback: bool = True
) -> tuple[TestClient, Settings]:
    upload_dir = tmp_path / "uploads"
    settings = get_settings().model_copy(
        update={"UPLOAD_DIR": upload_dir, "ALLOW_RULES_FALLBACK": allow_fallback}
    )
    application = create_app(settings)

    def override_get_db() -> Iterator[Session]:
        db = Session(bind=engine, expire_on_commit=False)
        try:
            yield db
        finally:
            db.close()

    application.dependency_overrides[get_db] = override_get_db
    application.dependency_overrides[get_settings] = lambda: settings
    return TestClient(application), settings


def post_predict(client: TestClient, upload_id: int, user_id: int):
    return client.post(
        PREDICT_URL,
        json={"upload_id": upload_id},
        headers=bearer(user_id),
    )


def test_active_model_settings_point_to_the_verified_artifact() -> None:
    settings = get_settings()
    assert settings.ACTIVE_MODEL_PATH.name == "rf_baseline.pkl"
    assert settings.ACTIVE_MODEL_SHA256 == (
        "d2519e0d3c4d0d6044ecf1c51c8f31661f5a39612e77a9cb2d5a3678be18d321"
    )
    assert settings.ALLOW_RULES_FALLBACK is True
    assert PredictionRequest(upload_id=1).upload_id == 1


@requires_real_artifact
def test_verified_artifact_loads_with_the_expected_contract() -> None:
    """The provisioned production artifact matches the configured contract.

    This is the only test that reads the real ~400 MB artifact. CI does not carry
    the file, so the test skips there; a deployment operator can run it locally or
    on the host where the artifact is mounted to confirm the digest and contract.
    """
    settings = get_settings()
    loaded = load_active_artifact(settings)

    assert loaded.path.name == "rf_baseline.pkl"
    assert loaded.artifact.metadata.feature_order == feature_names()
    assert loaded.artifact.metadata.classes == TRAINABLE_ATTACK_TYPES
    assert len(loaded.sha256) == 64
    if settings.ACTIVE_MODEL_SHA256:
        assert loaded.sha256 == settings.ACTIVE_MODEL_SHA256.strip().lower()


def test_a_wrong_artifact_digest_is_refused(tmp_path: Path) -> None:
    artifact = make_artifact(AttackType.DOS)
    path = save_artifact(artifact, tmp_path / "artifact.pkl")
    settings = get_settings().model_copy(
        update={"ACTIVE_MODEL_PATH": path, "ACTIVE_MODEL_SHA256": "0" * 64}
    )

    with pytest.raises(ModelArtifactError, match="expected"):
        load_active_artifact(settings)


def test_a_matching_digest_is_accepted(tmp_path: Path) -> None:
    artifact = make_artifact(AttackType.DOS)
    path = save_artifact(artifact, tmp_path / "artifact.pkl")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    settings = get_settings().model_copy(
        update={"ACTIVE_MODEL_PATH": path, "ACTIVE_MODEL_SHA256": digest}
    )

    loaded = load_active_artifact(settings)

    assert loaded.sha256 == digest
    assert loaded.artifact.metadata.model_name == SYNTHETIC_MODEL_NAME


@pytest.mark.parametrize("target", TRAINABLE_ATTACK_TYPES)
def test_artifact_predicts_every_supported_class(target: AttackType) -> None:
    detection, details = predict_from_artifact(
        make_detection_input(), make_artifact(target)
    )

    assert detection.attack_type is target
    assert detection.severity in {severity.value for severity in Severity}
    assert details.prediction_source == "model"
    assert details.model_status == "loaded"
    assert details.class_probabilities is not None
    assert details.class_probabilities[target.value] == pytest.approx(
        SYNTHETIC_DOMINANT_PROBABILITY
    )
    assert set(details.class_probabilities) == {item.value for item in TRAINABLE_ATTACK_TYPES}
    assert details.confidence_caveat == CONFIDENCE_CAVEAT


def test_a_reordered_feature_contract_is_refused() -> None:
    metadata = ArtifactMetadata(
        model_name=SYNTHETIC_MODEL_NAME,
        version=SYNTHETIC_MODEL_VERSION,
        feature_order=tuple(reversed(feature_names())),
        classes=TRAINABLE_ATTACK_TYPES,
    )
    artifact = SimpleNamespace(
        metadata=metadata, estimator=FixedEstimator(0)
    )

    with pytest.raises(ModelArtifactError):
        predict_from_artifact(make_detection_input(), artifact)


def test_missing_model_features_are_refused() -> None:
    incomplete = DetectionInput(
        records=(DetectionRecord(features={"flow_duration": 12000.0}),)
    )

    with pytest.raises(ModelFeatureError):
        predict_from_artifact(incomplete, make_artifact(AttackType.DOS))


def test_an_invalid_probability_shape_is_refused() -> None:
    artifact = make_artifact(AttackType.DOS, columns=3)

    with pytest.raises(ModelPredictionError):
        predict_from_artifact(make_detection_input(), artifact)


def test_file_labels_do_not_change_a_detection() -> None:
    labelled = DetectionInput(
        records=tuple(replace(record, label="BENIGN") for record in make_detection_input().records)
    )

    assert detect_attack(make_detection_input()) == detect_attack(labelled)


def test_endpoint_reports_a_model_decision(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _settings = make_client(engine, tmp_path)
    user_id = seed_user(engine, role=UserRole.ANALYST.value)
    with Session(bind=engine) as db:
        upload = store_upload(
            db,
            csv_text=MODEL_CSV,
            upload_dir=tmp_path / "uploads",
            uploaded_by=user_id,
            name="model.csv",
        )
    loaded = LoadedArtifact(
        artifact=make_artifact(AttackType.DOS),
        path=Path("rf_fake.pkl"),
        sha256="abc123",
    )
    monkeypatch.setattr(
        model_inference_service, "load_active_artifact", lambda settings: loaded
    )

    response = post_predict(client, upload.id, user_id)

    assert response.status_code == 201
    body = response.json()
    assert body["prediction_source"] == "model"
    assert body["model_status"] == "loaded"
    assert body["model_name"] == SYNTHETIC_MODEL_NAME
    assert body["model_version"] == SYNTHETIC_MODEL_VERSION
    assert body["model_artifact"] == "rf_fake.pkl"
    assert body["model_sha256"] == "abc123"
    assert body["attack_type"] == "DoS"
    assert body["class_probabilities"]["DoS"] == pytest.approx(
        SYNTHETIC_DOMINANT_PROBABILITY
    )
    assert len(body["class_probabilities"]) == 8
    assert body["confidence_caveat"] == CONFIDENCE_CAVEAT
    assert body["fallback_reason"] is None
    with Session(bind=engine) as db:
        stored = list(db.scalars(select(Prediction)))
    assert len(stored) == 1
    assert stored[0].attack_type == "DoS"


def test_endpoint_reports_an_explicit_rules_fallback(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _settings = make_client(engine, tmp_path)
    user_id = seed_user(engine, role=UserRole.ANALYST.value)
    with Session(bind=engine) as db:
        upload = store_upload(
            db,
            csv_text=MODEL_CSV,
            upload_dir=tmp_path / "uploads",
            uploaded_by=user_id,
            name="fallback.csv",
        )

    def unavailable(settings: Settings) -> LoadedArtifact:
        raise ModelArtifactError("model missing")

    monkeypatch.setattr(model_inference_service, "load_active_artifact", unavailable)

    response = post_predict(client, upload.id, user_id)

    assert response.status_code == 201
    body = response.json()
    assert body["prediction_source"] == "rules_fallback"
    assert body["model_status"] == "unavailable"
    assert "model missing" in body["fallback_reason"]
    assert body["model_name"] is None
    assert body["class_probabilities"] is None
    assert body["attack_type"] == "Benign"


def test_endpoint_refuses_a_model_required_fallback(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _settings = make_client(engine, tmp_path, allow_fallback=False)
    user_id = seed_user(engine, role=UserRole.ANALYST.value)
    with Session(bind=engine) as db:
        upload = store_upload(
            db,
            csv_text=MODEL_CSV,
            upload_dir=tmp_path / "uploads",
            uploaded_by=user_id,
            name="required.csv",
        )

    def unavailable(settings: Settings) -> LoadedArtifact:
        raise ModelArtifactError("model missing")

    monkeypatch.setattr(model_inference_service, "load_active_artifact", unavailable)

    response = post_predict(client, upload.id, user_id)

    assert response.status_code == 503
    with Session(bind=engine) as db:
        assert list(db.scalars(select(Prediction))) == []


def test_endpoint_refuses_a_log_without_model_features(
    engine: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _settings = make_client(engine, tmp_path)
    user_id = seed_user(engine, role=UserRole.ANALYST.value)
    with Session(bind=engine) as db:
        upload = store_upload(
            db,
            csv_text=MISSING_FEATURES_CSV,
            upload_dir=tmp_path / "uploads",
            uploaded_by=user_id,
            name="incomplete.csv",
        )
    loaded = LoadedArtifact(
        artifact=make_artifact(AttackType.DOS),
        path=Path("rf_fake.pkl"),
        sha256="abc123",
    )
    monkeypatch.setattr(
        model_inference_service, "load_active_artifact", lambda settings: loaded
    )

    response = post_predict(client, upload.id, user_id)

    assert response.status_code == 422
    with Session(bind=engine) as db:
        assert list(db.scalars(select(Prediction))) == []
