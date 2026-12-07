# Deployment guide

This document describes how to deploy Sentinel AI to Vercel (frontend) and
Render (backend + PostgreSQL). **The repository does not currently include a
`render.yaml`, `Procfile`, or production Dockerfile, so Render is not configured
for you.** The steps below are the intended configuration, not an automated
setup.

## Architecture

| Component | Host | Notes |
| --- | --- | --- |
| Frontend (React + Vite) | Vercel | Static SPA, built from `frontend/`. |
| Backend (FastAPI) | Render web service | Runs from the repository root so `backend/` and `ml/` are both present. |
| Database | Render PostgreSQL (or any managed PostgreSQL) | Required; the app validates a PostgreSQL URL at startup. |
| Model artifact | Persistent disk or build-time download | `ml/models/rf_baseline.pkl` is ~400 MB and is not committed. |

## Frontend: Vercel

1. Import the repository into Vercel.
2. Set **Root Directory** to `frontend`.
3. Build command: `npm ci && npm run build`
4. Output directory: `dist`
5. Add the required environment variable:

   | Variable | Required | Example value | Meaning |
   | --- | --- | --- | --- |
   | `VITE_API_BASE_URL` | Yes (production) | `https://<your-backend>.onrender.com` | Backend origin. The client appends `/api/v1`. A value that already ends in `/api/v1` is used as-is. |

`frontend/vercel.json` rewrites unknown paths to `index.html` so direct
navigation to routes such as `/detection` or `/research` works with
`react-router-dom`. Do not put a specific deployment URL in the repository; set
it in the Vercel project.

When `VITE_API_BASE_URL` is unset, the client keeps the relative `/api/v1` root.
That is what the Vite dev server proxies to `http://127.0.0.1:8000` and what the
Vitest suite exercises.

The research reports are committed as snapshots under `frontend/src/data/` so a
Vercel build with Root Directory `frontend` does not need to read `../ml/outputs`.
Refresh the snapshots after regenerating the reports:

```bash
cd frontend
npm run sync:research-data
```

## Backend: Render

These are manual steps. They are not encoded in the repository.

1. Create a PostgreSQL instance and copy its connection URL.
2. Create a **Web Service** from the repository.
3. Recommended settings:
   - **Root Directory:** repository root (so both `backend/` and `ml/` ship).
   - **Build command:** `pip install -r backend/requirements.txt`
   - **Start command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT --app-dir backend`
4. Set environment variables from `.env.example`. At minimum:
   `ENVIRONMENT=production`, `DATABASE_URL`, `SECRET_KEY`, `ALLOWED_ORIGINS`,
   `ACTIVE_MODEL_PATH`, and `ACTIVE_MODEL_SHA256`.
5. Attach a persistent disk and point `UPLOAD_DIR`, `REPORT_DIR`, and `LOG_DIR`
   at it. Without a disk, Render web-service storage is ephemeral.

`ENVIRONMENT=production` enforces `DEBUG=false`, `ALLOW_ALL_ORIGINS=false`, and a
`SECRET_KEY` of at least 32 characters.

The backend imports the ML package from `<repository>/ml` (resolved relative to
`backend/app/services/model_inference_service.py`). Deploying only `backend/`
without `ml/` will make the model unavailable.

## PostgreSQL

- Development: a local PostgreSQL instance, for example
  `postgresql+psycopg2://sentinel:change-me@localhost:5432/sentinel`.
- Production: the URL Render provides, typically `postgresql://...`.
- The settings validator accepts `postgresql`, `postgresql+psycopg2`,
  `postgresql+asyncpg`, and `postgres` schemes and requires a host. If your
  provider requires TLS and does not include it, append `?sslmode=require`.
- Apply schema migrations once per environment, from `backend/`:

  ```bash
  alembic upgrade head
  ```

  Migrations are never run automatically by the application or this repository.

## CORS

Set `ALLOWED_ORIGINS` to the exact frontend origin (comma-separated for
multiple), for example `https://<your-vercel-project>.vercel.app`. The default
is local development only. Keep `ALLOW_ALL_ORIGINS=false` in production; the
settings validator rejects `true` when `ENVIRONMENT=production`.

## Model artifact provisioning and hash verification

The prediction endpoint serves `ACTIVE_MODEL_PATH` only when:

- the file exists and is readable;
- it passes the artifact contract (canonical feature order and class list);
- its SHA-256 equals `ACTIVE_MODEL_SHA256`.

Provision the artifact by one of these means:

- upload it to the Render persistent disk and set `ACTIVE_MODEL_PATH` to that
  path, or
- download it during the build from object storage you control.

The artifact is not in Git (`.gitignore` excludes `ml/models/*.pkl`). If it is
missing or fails verification, prediction falls back to the rule-based detector
when `ALLOW_RULES_FALLBACK=true`; otherwise it returns HTTP 503. Confirm the
digest on the deployed host with:

```bash
python -c "import hashlib, pathlib; p=pathlib.Path('<ACTIVE_MODEL_PATH>'); print(hashlib.sha256(p.read_bytes()).hexdigest())"
```

Run the real-artifact integration test where the file is present:

```bash
python -m pytest backend/tests/test_model_inference.py -q
```

It skips automatically when the artifact is absent.

## Persistent upload and report storage

Uploaded logs and generated reports are written to `UPLOAD_DIR` and `REPORT_DIR`.
On Render these directories are ephemeral unless a persistent disk is mounted.
Mount a disk and set both variables to subdirectories of the mount path.

## Verification checklist

- Frontend: `npm ci && npm run build && npm test` in `frontend/`.
- Backend tests: `python -m pytest backend/tests -q -rs`.
- ML tests: `python -m pytest ml/tests -q`.
- PostgreSQL tests are opt-in via `SENTINEL_RUN_POSTGRES_TESTS=1` and
  `SENTINEL_TEST_DATABASE_URL`; they are not part of the default local run.
- CI (`.github/workflows/ci.yml`) runs the SQLite-backed backend suite and the ML
  suite without the production artifact.

## Known gaps

- No `render.yaml`, `Procfile`, or production Dockerfile is committed.
- No automatic artifact download is configured.
- No persistent disk is configured automatically.
- The PostgreSQL integration job requires repository CI secrets
  `CI_POSTGRES_PASSWORD` and `CI_SECRET_KEY`.
