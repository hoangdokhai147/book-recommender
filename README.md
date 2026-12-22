# Semantic Book Recommender

[![CI](https://github.com/hoangdokhai147/book-recommender/actions/workflows/ci.yml/badge.svg)](https://github.com/hoangdokhai147/book-recommender/actions/workflows/ci.yml)

**Live demo:** https://book-recommender-wy1i.onrender.com — on a free tier, so the first request after an idle period takes a few seconds to warm up.

A Semantic Book Recommender System that uses advanced Natural Language Processing (NLP) to find books based on plot, meaning, and emotional tone rather than just keywords. It is a `FastAPI` backend on PostgreSQL with `pgvector`. It started as a local Gradio + ChromaDB prototype, kept at the git tag `prototype-final`.

## Features

- **Semantic Search**: Find books by describing them in your own words (e.g., *"A heartwarming story about a dog"*).
- **Emotional tone**: Re-rank recommendations toward a tone while keeping them on topic:
    - 😃 Happy
    - 😢 Sad
    - 😲 Surprising
    - 😨 Suspenseful/Fear
    - 😠 Angry
- **Category filter**: Fiction, Nonfiction, Children's Fiction or Children's Nonfiction, applied inside the vector search so a small category still returns a full page.
- **Similar books**: Books closest in meaning to one you already know.
- **Sign in with Google**: Save books and read back (or erase) everything the app has recorded about you. No passwords are stored, and no account is needed to search.
- **Runs locally**: one `make bootstrap`, no external API; embeddings are computed by an open model.

## Architecture

- **PostgreSQL + pgvector**: one database for the catalog (books, authors, categories, emotion scores) and the 384-dim embeddings.
- **SQLAlchemy 2.0 + Alembic**: typed models and versioned migrations.
- **fastembed (ONNX Runtime)**: the `all-MiniLM-L6-v2` model for text embeddings, without PyTorch. The same embedder serves queries (API) and books (pipeline).
- **FastAPI**: the read-only backend API (routers → services → repositories → models). The embedding model is loaded once at startup.
- **Server-rendered pages**: Jinja2 templates served by the same app, calling the same services as the JSON API rather than fetching from it. One `app.js` handles the save button; with JavaScript off, every page still works.
- **Accounts**: Google OAuth 2.0 (authorization code), and a session in a signed cookie — no session table, so no database read per request. The trade-off is that a session cannot be revoked server-side before it expires.
- **Recommendation**: embed the query → exact cosine search over the 50 nearest books in pgvector (category filter in SQL) → re-rank by `0.5 · similarity + 0.5 · tone score`, both min-max normalized.

## Prerequisites

- [Docker](https://docs.docker.com/get-docker/) with Compose v2, **running** (Postgres + pgvector)
- [uv](https://docs.astral.sh/uv/) (installs Python 3.12 and the dependencies)
- `make` and `git`

## Quick start

```bash
git clone https://github.com/hoangdokhai147/book-recommender.git
cd book-recommender
make bootstrap
```

`make bootstrap` takes an empty machine to a database ready to query:

| Step | Command | What it does |
|---|---|---|
| `sync` | `uv sync` | Creates `.venv/` with the versions pinned in `uv.lock` |
| `db` | `docker compose up -d --wait` | Starts Postgres 17 + pgvector; also creates `book_recommender_test` |
| `migrate` | `alembic upgrade head` | Creates the schema |
| `seed` | `python -m backend.pipeline.seed` | Loads 5,197 books, 3,569 authors, 4 categories and emotion scores from `data/processed/books_with_emotions.csv` |
| `embed` | `python -m backend.pipeline.embed` | Embeds every book with `all-MiniLM-L6-v2` (ONNX) into pgvector, about 2 minutes on CPU |

About 2–3 minutes on an Apple M-series laptop, plus a one-time model download (~90 MB) on the first run.
Every step is idempotent: running `make bootstrap` again changes nothing and takes a few seconds.
Run `make` to list all targets.

Configuration is optional: the defaults match `compose.yaml`. To change them (for example the port), copy `.env.example` to `.env`.

To start over from an empty database: `docker compose down -v && make bootstrap`.

## Usage

- **Web app:** `make api`, then open `http://127.0.0.1:8000/`.

    | Page | What it does |
    |---|---|
    | `/` | Search, with the category and tone filters |
    | `/saved` | The books you saved (sign-in required) |
    | `/history` | Everything recorded about you, and a button to erase it (sign-in required) |

    Signing in needs a Google OAuth client; without one the app still runs and `/auth/google/login` answers `503`. See `.env.example`.

- **Backend API:** the interactive docs are at `http://127.0.0.1:8000/api/docs`.

    The JSON API lives under `/api`; `/auth` and `/health` stay at the root, the first because its redirect URI is registered with Google and the second because the uptime monitor pings it.

    The catalog is read-only: it is written only by the pipeline (`make seed`, `make embed`), so a fix to the data goes into the source CSV and is reproduced by re-running it.

    | Endpoint | Description |
    |---|---|
    | `GET /health` | `200 {"status": "ok"}`, or `503` when the database is unreachable |
    | `GET /api/categories` | All categories with their `book_count` |
    | `GET /api/books` | Paginated list: `limit` (1–100, default 20), `offset`, `category_id`, `q` (case-insensitive title search). Returns `{items, total, limit, offset}`, ordered by title |
    | `GET /api/books/{id}` | Book detail: authors in order, category, description, emotion scores (`null` if not computed) |
    | `GET /api/recommendations` | `q` (1–500 characters, required), `category_id`, `tone` (`Happy`, `Surprising`, `Angry`, `Suspenseful`, `Sad`), `limit` (1–50, default 16). Returns `[{book, similarity, score}]`, best first. `similarity` is the cosine similarity; `score` ranks within this result only |
    | `GET /api/books/{id}/similar` | `limit` (1–50, default 8). Books closest to this book's stored embedding, itself excluded: `[{book, similarity}]`. `404` if the book or its embedding is missing |

    These need a signed-in session; without one they answer `401`:

    | Endpoint | Description |
    |---|---|
    | `GET /api/me` | The signed-in account: `{id, email, display_name}` |
    | `GET /api/favorites` | Saved books, newest first: `{items, total, limit, offset}` |
    | `POST /api/favorites/{book_id}` | Save a book. `204`, and saving twice is not an error. `404` if the book does not exist |
    | `DELETE /api/favorites/{book_id}` | Unsave a book. `204`, whether or not it was saved |
    | `GET /api/me/history` | Recorded events, newest first: sign-ins, searches (with the query text), and saves |
    | `DELETE /api/me/history` | Erase it: `{"deleted": n}`. The rows are deleted, not anonymised |

    Searching is recorded for signed-in and anonymous visitors alike, which is what the notice on the search page says; an anonymous search is stored without a user, as evaluation data.

    Errors use FastAPI's `{"detail": ...}` shape: `404` for an unknown book, `422` for invalid parameters, `401` without a session, `429` when rate-limited, `500` without internal details.

    The API loads `all-MiniLM-L6-v2` at startup (about 1 s once downloaded; the process uses about 300 MB of RAM). The model files are cached in `FASTEMBED_CACHE_PATH` (default: a temporary directory).

## Development

```bash
make test    # pytest; needs the database (tests use book_recommender_test only)
make lint    # ruff check + format check (what CI runs)
make format  # auto-fix lint and formatting
```

CI (`.github/workflows/ci.yml`) runs `make lint`, the test suite against a pgvector service, and a Docker build with a smoke test on every pull request and push to `main`. The slow tests stay local.

```bash
uv run pytest -m slow                      # also run the slow tests (real model, full catalog)
uv run python scripts/evaluate.py          # offline quality metrics (data/eval/) via RecommendationService
uv add <package>                 # add a runtime dependency
uv add --group <group> <package> # add to a dependency group
```

Dependency groups (see `pyproject.toml`):
- default (`uv sync`): core runtime (includes fastembed) + `dev` (pytest, ruff)
- notebooks: `uv sync --group notebooks` (torch, transformers, sentence-transformers, plotting, Jupyter kernel; LangChain + Chroma for `vector-search.ipynb`)

## Deployment

The live demo runs on free tiers in the Singapore region:

- **[Render](https://render.com)** builds the `Dockerfile` and runs the API as a web service (0.1 CPU, 512 MB). The image bakes in the ONNX model, so a cold start needs no network. On startup the container runs `alembic upgrade head`, then `uvicorn`.
- **[Neon](https://neon.com)** hosts Postgres + pgvector. Compute is pinned to 0.25 CU and scales to zero after 5 minutes idle.

The catalog is seeded and embedded once from a laptop against the Neon database; the app itself writes only user data.

Beyond the database URL, a deployment needs `SESSION_SECRET` (a value of its own, not the one used in development) and the three `GOOGLE_*` variables, with the redirect URI registered in the Google console. Identifying the caller behind the platform's proxies needs no variable on the host: the image sets `PROXY_HOPS=2`, the number of entries Render appends to `X-Forwarded-For`.

Two health endpoints keep the free tiers honest. `/health` is a readiness check that runs `SELECT 1`. `/health/live` is a liveness check that touches nothing, so an uptime pinger can keep the web service awake without ever waking the database — which lets the database sleep and stay inside Neon's monthly compute quota.

Measured from Vietnam (client-side, so network to Singapore is included):

| Endpoint | p50 | p95 |
|---|---|---|
| `/api/recommendations` (embeds the query) | ~1.1 s | ~1.5 s |
| `/api/books`, `/api/books/{id}/similar` (no embedding) | ~250–290 ms | ~450–780 ms |
| Cold start (first request after the database sleeps) | ~3 s | — |

On 0.1 CPU the query embedding is the bottleneck (~1 s); the database and re-ranking are a small fraction. Concurrent `/recommendations` requests queue on the single shared CPU, so under load latency grows roughly linearly. This is a demo sizing for ~100 users, not a throughput target; the fix when needed is a larger instance, not a code change.

## Security

What a demo on a free tier can reasonably do, and what it deliberately does not:

- **Response headers** on every response, a 404 and a static file included: a `Content-Security-Policy` of `default-src 'self'` (covers from `books.google.com` are the one exception), `X-Frame-Options: DENY`, `nosniff`, a referrer policy, and HSTS when served over HTTPS. No `unsafe-inline`: the templates carry no inline script or style. The API documentation pages are served without a CSP, because Swagger UI loads its assets from a CDN and runs inline scripts — they are a developer tool, and exempting them beats loosening the policy everywhere.
- **CSRF**: the session cookie is `SameSite=Lax`, which already withholds it from a cross-site POST. The forms also carry a per-session token, as a second layer that does not depend on one cookie attribute being honoured, and that fails closed for any form added later. Searching is a `GET` and records an event, so a cross-site link can add one row to a signed-in visitor's own history — the accepted cost of recording searches at all.
- **Rate limiting**, in two layers, in this process's memory (one instance, so no shared store). Both guard only the expensive path — an embedding plus a vector scan — and refuse with `429` and a `Retry-After`:

  - **60 searches per minute for the whole instance.** This is the layer that actually protects it: it reads nothing from the request, so nothing a caller sends can move it. It sits well above what real traffic needs.
  - **15 searches per minute per caller**, for fairness, so one visitor cannot spend everyone else's budget. The caller is read from `X-Forwarded-For` by position: Render appends two entries of its own, so `PROXY_HOPS=2` (set in the `Dockerfile`) and the caller is the third entry from the right. Padding the header does not defeat this — Render appends *after* what the caller wrote, so a forged entry lands to the left and counting from the right walks past it. What stays weak is the count: if Render appends a different number of entries, this keys on one of its hops and every visitor shares it, which is why the global cap is the layer that carries the load.

  Three stronger-looking readings of that header were written first and all three were wrong in production. Taking the **first** entry let anyone reset their own limit with one header, because Render appends rather than replaces. Taking the **last** keyed on an internal hop that changes per request: the limit vanished, and honest visitors were sometimes refused instead. Letting **uvicorn** resolve it (`FORWARDED_ALLOW_IPS` with the private ranges, so its middleware walks from the right and stops at the first entry outside them) failed too — one of Render's own hops is a *public* address, so the walk stopped on the proxy. Only then did measuring the chain, twice, show what it is: `[caller, public hop, private hop]`.

  Counting positions is a weak rule and it is treated as one. The request log carries `xff_shape` and `client_addr_kind` — the kinds of those addresses, never the addresses — and the app logs a warning the first time the trailing shape stops matching what was measured, so the day Render changes its chain is loud rather than silent.
- **Not done, on purpose**: no server-side session revocation, no account deletion, no per-user quotas, and no real answer to a distributed flood. The global cap keeps the instance up under one, but it keeps it up by refusing everyone's searches; serving real visitors through a flood needs a CDN in front, which a free tier does not have.

## Project Structure

```text
book_recommender/
├── Makefile                # make bootstrap / db / migrate / seed / embed / test / api
├── compose.yaml            # Postgres 17 + pgvector (dev and test databases)
├── alembic.ini, migration/ # Database migrations
├── backend/
│   ├── main.py             # FastAPI app: routers, error handler, model loaded at startup
│   ├── api/endpoints/      # health, auth, categories, books, recommendations, favorites, me
│   ├── services/           # Recommendation: embed, search, tone re-ranking
│   ├── ml/embedder.py      # Embedding model behind a small interface (shared model name)
│   ├── repositories/       # SQL queries (no HTTP)
│   ├── schemas/            # Pydantic response models
│   ├── core/               # Settings, logging, tones, Google OAuth, security headers + CSRF, rate limiter
│   ├── web/                # Jinja2 templates, CSS and JS for the pages
│   ├── db/                 # Engine, session, declarative base
│   ├── models/             # SQLAlchemy models: books, authors, categories, emotions, embeddings, users
│   ├── pipeline/           # Offline jobs: seed (CSV -> Postgres), embed (-> pgvector)
│   └── evaluation.py       # Offline quality metrics (used by scripts/evaluate.py)
├── scripts/evaluate.py     # Eval CLI on the hand-labelled queries
├── notebooks/              # Research: data cleaning, categories, emotions, first vector search
├── tests/                  # unit/ (no DB) and integration/ (Postgres)
└── data/
    ├── processed/          # Cleaned CSV (source of truth for seed)
    └── eval/               # Hand-labelled queries and judgments
```
