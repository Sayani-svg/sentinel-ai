# Installation

## Prerequisites

- Python 3.12
- Node.js 20+ and npm
- PostgreSQL 14+ (development can use a local instance)
- The trained model artifact at `ml/models/rf_baseline.pkl` if you need real model
  predictions. It is not committed; without it the backend uses the explicit
  rules fallback unless `ALLOW_RULES_FALLBACK=false`.

## Backend

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate
# Unix:    source .venv/bin/activate
pip install -r requirements.txt
```

Create `backend/.env` (or export the variables) from the repository-root
`.env.example`. `DATABASE_URL` must be a PostgreSQL URL and `SECRET_KEY` is
required. Then create the schema:

```bash
alembic upgrade head
```

Start the service:

```bash
uvicorn app.main:app --reload --port 8000
```

## Frontend

```bash
cd frontend
npm ci
npm run dev
```

The dev server listens on port 3000 and proxies `/api` to
`http://127.0.0.1:8000`. For a production build set `VITE_API_BASE_URL` to the
backend origin, then run `npm run build`.

## Machine learning tooling

The ML package imports backend modules, so run its tests from the repository root:

```bash
pip install -r backend/requirements.txt
python -m pytest ml/tests -q
```

Dataset files and trained artifacts are git-ignored. See
[deployment](deployment.md) for how to provision the artifact in a hosted
environment.

## Tests

```bash
python -m pytest backend/tests -q -rs
python -m pytest ml/tests -q
cd frontend && npm test
```

The SQLite-backed backend tests need no database server. PostgreSQL integration
tests are opt-in with `SENTINEL_RUN_POSTGRES_TESTS=1` and a loopback
`SENTINEL_TEST_DATABASE_URL`. The real model-artifact integration test skips when
the artifact is absent.
