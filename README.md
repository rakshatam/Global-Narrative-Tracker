# Global Narrative Tracker

Global Narrative Tracker is a lightweight OSINT news aggregation, stance classification, and narrative clustering system built with **FastAPI**, **ONNX Runtime** (zero PyTorch dependency), **SQLite (WAL)**, **LanceDB**, and **Next.js 16**.

---

## Architecture & Request Flow

```text
Browser (Next.js App Router UI)
   │  /api/* (same-origin)
   ▼
Next.js Route Handler Proxy (frontend/src/app/api/[...path]/route.ts)
   │  Allowlisted paths, <=64 KB body cap, forwards HttpOnly cookie / X-API-Key
   ▼
FastAPI Backend (backend/app/main.py)
   ├── Security Layer (app/security.py)
   │     ├── Scrypt password verification + HMAC-SHA256 HttpOnly session cookies
   │     ├── Constant-time API key / Bearer verification (AUTH_MODE=auto|enforced)
   │     ├── Per-IP sliding-window rate limiter + 64 KB body cap + security headers
   ├── OSINT Aggregator (app/osint_fetcher.py)
   │     ├── Concurrent discovery: Bing News HTML (24h/7d & newest), Bing RSS,
   │     │   cached Global Wire RSS (BBC/Al Jazeera/NYT/CNBC/NPR/Guardian), GDELT 2.0
   │     ├── SSRF guard: http/https only, ports 80/443 only, DNS/IP private-range block
   │     └── Structured parser: JSON-LD articleBody/datePublished, <article>, <p>, snippets
   ├── ONNX NLP Pipeline (app/nlp_pipeline.py)
   │     ├── Embeddings: sentence-transformers/all-MiniLM-L6-v2 INT8 ONNX (384-dim)
   │     ├── Summarization: Embedding-based Extractive MMR (lambda=0.72, 0 extra weights)
   │     └── Topic-Aware Stance: Xenova/nli-deberta-v3-xsmall INT8 ONNX or Bi-Encoder
   ├── Narrative Clustering (app/narrative_clusterer.py)
   │     └── Vectorized NumPy cosine similarity (>0.60) + packed uint32 SimHash LSH
   └── Dual Storage (app/storage.py)
         ├── SQLite (WAL mode, ordered by published_at DESC)
         └── LanceDB (384-dim vector store for /api/search_offline)
```

---

## Repository Structure

```text
.
├── .env.example                       # Environment template (no real secrets)
├── .github/workflows/ci.yml           # Dockerless CI: Ruff, Pytest, ONNX RSS budget, Next.js build
├── run_local.ps1                      # Windows local launcher (no Docker)
├── docker-compose.yml                 # Optional 3-service stack (nginx, backend, frontend)
├── nginx.conf                         # Reverse proxy with rate limits and security headers
├── backend/
│   ├── Dockerfile                     # Non-root python:3.12-slim image (ML_PROFILE=nano default)
│   ├── pyproject.toml                 # Ruff & Pytest configuration
│   ├── requirements.txt               # Core ONNX runtime stack (no PyTorch)
│   ├── requirements-dev.txt           # Test & lint dependencies (pytest, ruff)
│   ├── app/
│   │   ├── main.py                    # FastAPI app factory, lifespan, middleware, endpoints
│   │   ├── config.py                  # Environment-driven pydantic Settings
│   │   ├── security.py                # Scrypt hashing, HMAC sessions, API key auth, rate limiter
│   │   ├── osint_fetcher.py           # Multi-source OSINT fetcher, SSRF guard, metadata parser
│   │   ├── nlp_pipeline.py            # Lazy ONNX Runtime embeddings, MMR summary, stance
│   │   ├── narrative_clusterer.py     # Cosine similarity + seeded SimHash LSH clusterer
│   │   ├── storage.py                 # SQLite WAL CRUD & LanceDB merge-upsert operations
│   │   └── scheduled_ingest.py        # CLI/cron batch ingestion & SQLite retention pruning
│   └── tests/                         # Unit, security, OSINT, API, and ONNX smoke tests
└── frontend/
    ├── next.config.ts                 # Standalone Next.js output config
    └── src/app/
        ├── layout.tsx                 # Root layout and metadata
        ├── page.tsx                   # Dashboard UI + conditional login gate + Recharts
        └── api/[...path]/route.ts     # Allowlisted runtime proxy to backend
```

---

## NLP Profiles & Measured Benchmarks

All models run via `onnxruntime` on CPU (`ORT_THREADS=1`, `OMP_NUM_THREADS=1`, single worker `--workers 1`) without PyTorch:

| Profile | Embeddings | Summarizer | Stance Model | Pure ML Speed (9 articles) | Memory Observed |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `nano` | `all-MiniLM-L6-v2` INT8 ONNX (`23 MB`) | Extractive MMR (`0 MB`) | MiniLM Bi-Encoder (`0 MB` extra) | `0.138s` (`15.4 ms/art`, `65.0 art/s`) | `224.8 MB` RSS (in pytest smoke test) |
| `balanced` | `all-MiniLM-L6-v2` INT8 ONNX (`23 MB`) | Extractive MMR (`0 MB`) | `Xenova/nli-deberta-v3-xsmall` INT8 ONNX (`87 MB`) | `0.788s` (`87.5 ms/art`, `11.4 art/s`) | `140 MB` idle; `436.5 MB` smoke; `670.6 MB` peak during 15-article live scrape |

### HTTP Throughput (Single Uvicorn Worker, Local Loopback)
Measured via closed-loop VU ramps, open-loop constant-arrival-rate drivers, and spike bursts:
- **`GET /api/feed` (SQLite WAL)**: Saturated at **450–460 RPS** (`100–200` VUs, `0%` errors); sustained **398.8 RPS** open-loop with `p95 = 47.6 ms`, `p99 = 54.3 ms`.
- **`POST /api/search_offline` (MiniLM ONNX + LanceDB + Clustering + SQLite)**: Saturated at **244–286 RPS** (`15–60` VUs, `0%` errors); optimal `p99 < 100 ms` up to **~15 concurrent users** (`286.2 RPS`, `p95 = 68.2 ms`, `p99 = 77.1 ms`). Cold first ML inference takes `~834 ms` due to lazy model initialization.

---

## Authentication & Security Controls

1. **Authentication Modes (`AUTH_MODE`)**:
   - `auto` *(default)*: Requires credentials whenever `API_KEY`, `AUTH_PASSWORD`, or `AUTH_PASSWORD_HASH` is set; leaves local dev open otherwise.
   - `enforced`: Fails startup (`RuntimeError`) unless credentials are configured. Recommended for any network-exposed deployment.
   - `disabled`: Explicitly disables auth checks (tests/isolated local use only).
2. **Password & Session Auth**:
   - Passwords are verified in constant time against salted `scrypt` hashes (`AUTH_PASSWORD_HASH`, generated via `python -m app.security --hash-password`) or `AUTH_PASSWORD`.
   - `POST /api/auth/login` sets an `HttpOnly`, `SameSite=Lax` cookie (`gnt_session`) signed with `HMAC-SHA256` (`SESSION_SECRET`).
   - Machine clients may authenticate via `X-API-Key` or `Authorization: Bearer <API_KEY>`.
   - When auth is active, `/api/feed`, `/api/stats`, `/api/search`, `/api/search_offline`, `/api/clear`, `/api/lancedb/*`, `/cluster/query`, and `/metrics` all require authentication; `/docs` is disabled.
3. **Abuse & Injection Protections**:
   - **Rate Limiting**: Per-IP sliding window (`10/min` on `/api/auth/login`, `15/min` on `/api/search`, `180–300/min` on other endpoints; `X-Forwarded-For` trusted only if `TRUST_PROXY_HEADERS=true`).
   - **SSRF Guard**: Restricts outbound fetching to `http`/`https` on ports `80`/`443`, validates DNS resolution before connecting and across redirects (`max=3`), rejects private/loopback/link-local/reserved IPs, restricts MIME types, and caps response reads at `1.5 MB`.
   - **Payload & Header Hardening**: `64 KB` max JSON request body (`413`), strict Pydantic input bounds (`topic` 2–120 chars, `max_results` 1–30), `nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Cache-Control: no-store`, and strict Next.js proxy route allowlist.

---

## API Reference

| Method & Path | Auth Required | Purpose |
| :--- | :--- | :--- |
| `GET /health` | No | Liveness, active ML profile, auth flag, and process RSS MB |
| `GET /api/auth/status` | No | Current authentication requirement and session status |
| `POST /api/auth/login` | No | Authenticate with username/password; sets `gnt_session` cookie |
| `POST /api/auth/logout` | No | Clear `gnt_session` cookie |
| `GET /api/feed` | Yes *(when enabled)* | Fetch latest 50 articles ordered by `published_at DESC` |
| `GET /api/stats` | Yes *(when enabled)* | Process RSS MB, cluster metrics, SQLite & LanceDB row counts |
| `POST /api/search` | Yes *(when enabled)* | Live multi-source OSINT scrape + summarization + stance + clustering |
| `POST /api/search_offline` | Yes *(when enabled)* | Cosine semantic search (`>=0.35`) over stored LanceDB vectors |
| `POST /api/clear` | Yes *(when enabled)* | Clear live SQLite feed and in-memory cluster state (preserves LanceDB) |
| `GET /api/lancedb/stats` | Yes *(when enabled)* | Total vector count persisted in LanceDB |
| `POST /api/lancedb/clear` | Yes *(when enabled)* | Drop and recreate the LanceDB `articles` table |

---

## Local Development (Without Docker)

### Quick Launch (Windows)
```powershell
.\run_local.ps1
# Or ultra-low-RAM profile:
.\run_local.ps1 -Profile nano
```

### Manual Setup

**1. Backend (Python 3.10+)**
```powershell
cd backend
python -m pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

To enable password auth locally:
```powershell
cd backend
$env:AUTH_MODE = "enforced"
$env:AUTH_USERNAME = "admin"
$env:AUTH_PASSWORD_HASH = (python -m app.security --hash-password)
$env:SESSION_SECRET = "replace-with-64-char-random-hex"
uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

**2. Frontend (Node 20+)**
```powershell
cd frontend
npm ci
$env:BACKEND_URL = "http://127.0.0.1:8000"
npm run dev
```

---

## Testing & CI/CD

### Backend Tests & Linting
```powershell
pip install -r backend/requirements-dev.txt
ruff check --config backend/pyproject.toml backend/
pytest backend/tests -v
```

Run the real ONNX inference + `<450 MB` RSS budget smoke test:
```powershell
$env:RUN_ML_SMOKE = "1"
pytest backend/tests/test_ml_smoke.py -v -s
```

### Frontend Checks
```powershell
cd frontend
npx tsc --noEmit
npm run lint
npm run build
```

GitHub Actions (`.github/workflows/ci.yml`) runs all backend lint/unit/security/OSINT/API tests across Python `3.10` and `3.12`, the cached ONNX `<450 MB` RAM smoke test, and the Next.js TypeScript/ESLint/build checks without Docker.

---

## Deployment Notes (Free Hosting Tiers)

- **Frontend (Vercel Hobby)**: Deploy `frontend/` and set `BACKEND_URL` to the backend origin. Keep `BACKEND_API_KEY` empty if using per-user `gnt_session` login, or set it to match `API_KEY` for single-tenant server-to-server proxying.
- **Backend (`512 MB` RAM tiers such as Render Free / Koyeb Free)**:
  - Install `backend/requirements.txt` and start with `uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1`.
  - **Use `ML_PROFILE=nano`** (default in `backend/Dockerfile`). `ML_PROFILE=balanced` can spike above `512 MB` (`~671 MB` observed during a full 15-article concurrent scrape).
  - Set `AUTH_MODE=enforced`, `COOKIE_SECURE=true`, `TRUST_PROXY_HEADERS=true`, `SESSION_SECRET`, `AUTH_PASSWORD_HASH` / `API_KEY`, `ALLOWED_ORIGINS=https://<your-frontend-domain>`, `ORT_THREADS=1`, and `OMP_NUM_THREADS=1`.
  - Free-tier local disks are ephemeral across container sleeps/redeploys; configure `LANCEDB_URI` to external object storage (e.g., S3/R2) if long-term vector persistence is required across restarts.
