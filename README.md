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
- **Runs locally**: one `make bootstrap`, no external API; embeddings are computed by an open model.

## Architecture

- **PostgreSQL + pgvector**: one database for the catalog (books, authors, categories, emotion scores) and the 384-dim embeddings.
- **SQLAlchemy 2.0 + Alembic**: typed models and versioned migrations.
- **fastembed (ONNX Runtime)**: the `all-MiniLM-L6-v2` model for text embeddings, without PyTorch. The same embedder serves queries (API) and books (pipeline).
- **FastAPI**: the read-only backend API (routers → services → repositories → models). The embedding model is loaded once at startup.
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

- **Backend API:** `make api`, then open `http://127.0.0.1:8000/api/docs` for the interactive docs.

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

    Errors use FastAPI's `{"detail": ...}` shape: `404` for an unknown book, `422` for invalid parameters, `500` without internal details.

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

The catalog is seeded and embedded once from a laptop against the Neon database; the app itself is read-only.

Two health endpoints keep the free tiers honest. `/health` is a readiness check that runs `SELECT 1`. `/health/live` is a liveness check that touches nothing, so an uptime pinger can keep the web service awake without ever waking the database — which lets the database sleep and stay inside Neon's monthly compute quota.

Measured from Vietnam (client-side, so network to Singapore is included):

| Endpoint | p50 | p95 |
|---|---|---|
| `/api/recommendations` (embeds the query) | ~1.1 s | ~1.5 s |
| `/api/books`, `/api/books/{id}/similar` (no embedding) | ~250–290 ms | ~450–780 ms |
| Cold start (first request after the database sleeps) | ~3 s | — |

On 0.1 CPU the query embedding is the bottleneck (~1 s); the database and re-ranking are a small fraction. Concurrent `/recommendations` requests queue on the single shared CPU, so under load latency grows roughly linearly. This is a demo sizing for ~100 users, not a throughput target; the fix when needed is a larger instance, not a code change.

## Project Structure

```text
book_recommender/
├── Makefile                # make bootstrap / db / migrate / seed / embed / test / api
├── compose.yaml            # Postgres 17 + pgvector (dev and test databases)
├── alembic.ini, migration/ # Database migrations
├── backend/
│   ├── main.py             # FastAPI app: routers, error handler, model loaded at startup
│   ├── api/endpoints/      # health, categories, books, recommendations
│   ├── services/           # Recommendation: embed, search, tone re-ranking
│   ├── ml/embedder.py      # Embedding model behind a small interface (shared model name)
│   ├── repositories/       # SQL queries (no HTTP)
│   ├── schemas/            # Pydantic response models
│   ├── core/               # Settings from env / .env; tones and their emotion columns
│   ├── db/                 # Engine, session, declarative base
│   ├── models/             # SQLAlchemy models: books, authors, categories, emotions, embeddings
│   ├── pipeline/           # Offline jobs: seed (CSV -> Postgres), embed (-> pgvector)
│   └── evaluation.py       # Offline quality metrics (used by scripts/evaluate.py)
├── scripts/evaluate.py     # Eval CLI on the hand-labelled queries
├── notebooks/              # Research: data cleaning, categories, emotions, first vector search
├── tests/                  # unit/ (no DB) and integration/ (Postgres)
└── data/
    ├── processed/          # Cleaned CSV (source of truth for seed)
    └── eval/               # Hand-labelled queries and judgments
```
