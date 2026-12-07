# sentinel-ai

AI-powered Security Operations Center using Machine Learning.

Sentinel AI classifies network flow logs with a validated scikit-learn artifact,
stores predictions and audit events in PostgreSQL, and presents a role-aware
React dashboard. When the model artifact is unavailable it can fall back to a
deterministic rule-based detector and says so explicitly in every response.

## Repository layout

| Path | Purpose |
| --- | --- |
| `backend/` | FastAPI service, SQLAlchemy models, Alembic migrations, tests. |
| `frontend/` | React + Vite dashboard, Vitest tests. |
| `ml/` | Training, evaluation, and serving package plus research outputs. |
| `docs/` | Architecture, installation, and deployment notes. |

## Local development

Backend (from `backend/`):

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; use source .venv/bin/activate on Unix
pip install -r requirements.txt
cp ../.env.example .env       # then fill in DATABASE_URL and SECRET_KEY
alembic upgrade head
uvicorn app.main:app --reload --port 8000
```

Frontend (from `frontend/`):

```bash
npm ci
npm run dev
```

The Vite dev server proxies `/api` to `http://127.0.0.1:8000`. For a production
build, set `VITE_API_BASE_URL` to the backend origin; when it is unset the client
keeps the relative `/api/v1` root.

## Tests

```bash
python -m pytest backend/tests -q -rs
python -m pytest ml/tests -q
cd frontend && npm test && npm run build
```

The ~400 MB production model artifact is not committed. Unit and service tests
build a small synthetic artifact instead, and the real-artifact integration test
skips automatically when `ml/models/rf_baseline.pkl` is absent.

## Documentation

- [Deployment](docs/deployment.md): Vercel, Render, PostgreSQL, CORS, model
  artifact provisioning, hash verification, and persistent storage.
- [Installation](docs/installation.md)
- [Architecture](docs/architecture.md)

## Configuration

Copy [`.env.example`](.env.example) to `.env` and replace the placeholders. The
`.env` file is git-ignored; never commit real secrets.
