# Semantic Book Recommender

A Semantic Book Recommender System that uses advanced Natural Language Processing (NLP) to find books based on plot, meaning, and emotional tone rather than just keywords. It is moving from a local prototype (`Gradio` + `ChromaDB`) to a web app built on `FastAPI` and PostgreSQL with `pgvector`.

## Features

- **Semantic Search**: Find books by describing them in your own words (e.g., *"A heartwarming story about a dog"*).
- **Emotion Filtering**: Filter recommendations by emotional tone:
    - 😃 Happy
    - 😢 Sad
    - 😲 Surprising
    - 😨 Suspenseful/Fear
    - 😠 Angry
- **Hybrid Filtering**: Combine semantic search with traditional category filters (Fiction, Mystery, etc.).
- **Interactive UI**: Clean, glassmorphism-styled dashboard built with Gradio.
- **Local & Privacy First**: Runs entirely locally using HuggingFace embeddings and ChromaDB.

## Architecture

- **PostgreSQL + pgvector**: one database for the catalog (books, authors, categories, emotion scores) and the 384-dim embeddings.
- **SQLAlchemy 2.0 + Alembic**: typed models and versioned migrations.
- **sentence-transformers**: the `all-MiniLM-L6-v2` model for text embeddings.
- **FastAPI**: the read-only backend API (routers → repositories → models).
- **Prototype**: Gradio UI + ChromaDB via LangChain, kept until the API serves recommendations.

## Prerequisites

- [Docker](https://docs.docker.com/get-docker/) with Compose v2, **running** (Postgres + pgvector)
- [uv](https://docs.astral.sh/uv/) (installs Python 3.12 and the dependencies)
- `make` and `git`

## Quick start

```bash
git clone https://github.com/Do-Khai/book-recommender.git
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
| `embed` | `python -m backend.pipeline.embed` | Embeds every book with `all-MiniLM-L6-v2` into pgvector |

About 40 s on an Apple M-series laptop, plus a one-time model download (~90 MB) on the first run.
Every step is idempotent: running `make bootstrap` again changes nothing and takes about 12 s.
Run `make` to list all targets.

Configuration is optional: the defaults match `compose.yaml`. To change them (for example the port), copy `.env.example` to `.env`.

To start over from an empty database: `docker compose down -v && make bootstrap`.

## Usage

- **Backend API:** `make api`, then open `http://127.0.0.1:8000/docs` for the interactive docs.

    The API is read-only: the catalog is written only by the pipeline (`make seed`, `make embed`), so a fix to the data goes into the source CSV and is reproduced by re-running it.

    | Endpoint | Description |
    |---|---|
    | `GET /health` | `200 {"status": "ok"}`, or `503` when the database is unreachable |
    | `GET /categories` | All categories with their `book_count` |
    | `GET /books` | Paginated list: `limit` (1–100, default 20), `offset`, `category_id`, `q` (case-insensitive title search). Returns `{items, total, limit, offset}`, ordered by title |
    | `GET /books/{id}` | Book detail: authors in order, category, description, emotion scores (`null` if not computed) |

    Errors use FastAPI's `{"detail": ...}` shape: `404` for an unknown book, `422` for invalid parameters, `500` without internal details.
    Recommendations are not served yet (next phase).
- **Gradio prototype** (Chroma, being replaced by the API):
    ```bash
    uv run python scripts/build_vector_db.py   # once: builds data/chroma_db_data/
    uv run python app.py                       # http://127.0.0.1:7860
    ```

## Development

```bash
make test    # pytest; needs the database (tests use book_recommender_test only)
make lint    # ruff
uv run pytest -m slow                      # also run the slow tests (real model, Chroma)
uv run python scripts/evaluate.py          # offline quality metrics (data/eval/)
uv run python scripts/check_embedding_parity.py  # compare pgvector with Chroma
uv add <package>                 # add a runtime dependency
uv add --group <group> <package> # add to a dependency group
```

Dependency groups (see `pyproject.toml`):
- default (`uv sync`): core runtime + `dev` (pytest, ruff) + `pipeline` (sentence-transformers, torch: offline jobs) + `prototype` (Gradio, Chroma, LangChain)
- notebooks: `uv sync --group notebooks` (transformers, plotting, Jupyter kernel)

## Project Structure

```text
book_recommender/
├── Makefile                # make bootstrap / db / migrate / seed / embed / test / api
├── compose.yaml            # Postgres 17 + pgvector (dev and test databases)
├── alembic.ini, migration/ # Database migrations
├── backend/
│   ├── main.py             # FastAPI app: routers, error handler
│   ├── api/endpoints/      # health, categories, books
│   ├── repositories/       # SQL queries (no HTTP)
│   ├── schemas/            # Pydantic response models
│   ├── core/config.py      # Settings from env / .env (DATABASE_URL)
│   ├── db/                 # Engine, session, declarative base
│   ├── models/             # SQLAlchemy models: books, authors, categories, emotions, embeddings
│   └── pipeline/           # Offline jobs: seed (CSV -> Postgres), embed (-> pgvector)
├── app.py                  # Gradio prototype
├── src/                    # Prototype recommender (Chroma) + evaluation helpers
├── scripts/                # build_vector_db, evaluate, check_embedding_parity
├── tests/                  # unit/ (no DB) and integration/ (Postgres)
└── data/
    ├── processed/          # Cleaned CSV (source of truth for seed)
    ├── eval/               # Hand-labelled queries and judgments
    └── chroma_db_data/     # Prototype vector store (generated, not committed)
```
