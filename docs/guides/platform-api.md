# Skin Cancer AI Platform API Guide (`/api/v1`)

The **`backend/`** service wraps verified components from `skin_cancer_pipeline/` in a production-ready **FastAPI + SQLAlchemy 2.x + Alembic + PostgreSQL + Redis + Celery + Nginx** developer and research platform.

> **Research Disclaimer:** All model predictions and evaluation endpoints are strictly for **academic research and educational integration** and are **not** certified for clinical diagnosis.

---

## 1. Local Quickstart (Development / SQLite)

From the repository root using your active Python `3.11+` virtual environment:

```bash
pip install -r backend/requirements.txt
pip install --no-deps -e .
cd backend
alembic upgrade head
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs:
- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **ReDoc:** `http://127.0.0.1:8000/redoc`
- **OpenAPI JSON:** `http://127.0.0.1:8000/openapi.json`

---

## 2. Authentication & API Keys

Private endpoints accept either a short-lived JWT Bearer access token or a cryptographic API key (`skc_live_...`):

```bash
# 1. Register a developer or researcher account
curl -X POST http://127.0.0.1:8000/api/v1/auth/register \
  -H "Content-Type: application/json" \
  -d '{"email":"dev@example.org","password":"StrongPassword!2026","full_name":"Dev User","role":"developer"}'

# 2. Login to obtain access_token + refresh_token
curl -X POST http://127.0.0.1:8000/api/v1/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email":"dev@example.org","password":"StrongPassword!2026"}'

# 3. Create an API key (full secret returned ONCE; only HMAC-SHA256 hash is persisted)
curl -X POST http://127.0.0.1:8000/api/v1/api-keys \
  -H "Authorization: Bearer <ACCESS_TOKEN>" \
  -H "Content-Type: application/json" \
  -d '{"name":"integration-client","expires_in_days":90}'

# 4. Call classification with your API key
curl -X POST http://127.0.0.1:8000/api/v1/predictions/classify \
  -H "Authorization: Bearer <YOUR_API_KEY>" \
  -F "image=@../skin cancer checker/1.png"
```

---

## 3. Rate Limits, Quotas & Billing Webhooks

- Every authenticated API response includes `X-RateLimit-Limit`, `X-RateLimit-Remaining`, `X-RateLimit-Reset`, and `X-Request-ID`.
- Exceeding per-minute rate limits, concurrent limits, or monthly subscription quotas returns **HTTP `429`** with `Retry-After`.
- Paid plan upgrades require HMAC-SHA256 signed gateway webhooks (`POST /api/v1/subscriptions/webhooks/{provider}` with `X-Webhook-Signature`); client checkout intents stay `pending` until verified.

---

## 4. Docker Compose Production Stack

Copy `backend/.env.example` to `backend/.env` and replace all `REPLACE_WITH_*` and `CHANGE_ME_*` secrets before booting:

```bash
cd backend
cp .env.example .env
docker compose up --build -d
```

Services started cleanly:
- `postgres` (`postgres:16-alpine`) — primary database with automatic Alembic migrations on API startup
- `redis` (`redis:7-alpine`) — atomic sliding-window rate limiting + concurrency + Celery broker/backend
- `api` (Uvicorn + FastAPI on port `8000`) — `/api/v1/health/ready` healthcheck
- `worker` (Celery worker executing background optimization jobs)
- `nginx` (reverse proxy on port `8080`, `16m` upload ceiling)
