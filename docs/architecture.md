# Architecture

## Request flow

1. A client uploads a CSV/JSON log file to `POST /api/v1/upload/logs`.
   The upload service validates the extension and size, sanitizes the filename,
   and writes the file under `UPLOAD_DIR`.
2. `POST /api/v1/predict` loads the stored upload, parses it into canonical
   `DetectionRecord`s, and asks the model-serving service for a classification.
3. `model_inference_service` loads and verifies `ACTIVE_MODEL_PATH` against the
   artifact contract and `ACTIVE_MODEL_SHA256`. On success it scores the feature
   matrix and returns `prediction_source="model"`. On failure it either falls
   back to the deterministic rule detector (`prediction_source="rules_fallback"`)
   or returns HTTP 503 when `ALLOW_RULES_FALLBACK=false`.
4. The prediction row is written to PostgreSQL, together with audit entries for
   security-sensitive actions.

The response always states its provenance: model name/version/artifact/SHA-256,
class probabilities, `model_status`, and any fallback reason.

## Backend layout

| Module | Responsibility |
| --- | --- |
| `app/main.py` | Application factory, router mounting, middleware. |
| `app/core/config.py` | Pydantic settings loaded from the environment. |
| `app/core/dependencies.py` | Auth and database dependencies, role guards. |
| `app/services/upload_service.py` | Upload validation and storage. |
| `app/services/log_parser.py` | CSV/JSON parsing into records. |
| `app/services/prediction_service.py` | Feature mapping, rules detector, persistence. |
| `app/services/model_inference_service.py` | Artifact loading, verification, model scoring. |
| `app/services/admin_service.py` | First-admin bootstrap and audited role changes. |
| `app/database/` | Engine/session factory and declarative base. |
| `alembic/` | Schema migrations. |

## Machine learning package

`ml/src` is imported by the backend for feature engineering, inference, and
artifact export. It intentionally imports `app.schemas.prediction` and
`app.services.prediction_service` so training and serving share one feature
order and class vocabulary. The backend adds `<repository>/ml` to `sys.path` when
the model service is imported.

The committed research outputs under `ml/outputs/` are surfaced by the dashboard;
`frontend/src/data/` carries vendored snapshots so the frontend build does not
read outside its own root.

## Data and artifacts

- Dataset files (`ml/dataset/`) and trained artifacts (`ml/models/*.pkl`) are not
  committed.
- `uploads/`, `reports/`, and `logs/` are runtime directories and are ignored.
- PostgreSQL is the only persistent data store; hosted deployments need a
  persistent disk for uploads/reports/logs (see [deployment](deployment.md)).
