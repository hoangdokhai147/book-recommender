# Semantic Book Recommender

A Semantic Book Recommender System that uses advanced Natural Language Processing (NLP) to find books based on plot, meaning, and emotional tone rather than just keywords. Leveraging `Gradio` for the user interface and `ChromaDB` for the vector database.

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

This project is built as a modular Python package:
- **LangChain**: Orchestrates the data flow and vector operations.
- **ChromaDB**: High-performance open-source vector database for semantic retrieval.
- **HuggingFace**: Provides the `all-MiniLM-L6-v2` model for generating text embeddings.
- **Gradio**: Powers the frontend user interface.

## Prerequisites

- [uv](https://docs.astral.sh/uv/) (manages Python and dependencies)
- Python 3.12 (uv installs it automatically if missing)
- `git`

## Installation

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/Do-Khai/book-recommender.git
    cd book-recommender
    ```

2.  **Create the environment and install dependencies**:
    ```bash
    uv sync
    ```
    This creates `.venv/` with the exact versions pinned in `uv.lock`.
    Dependency groups (see `pyproject.toml`):
    - default (`uv sync`): core runtime + `prototype` (Gradio, Chroma, LangChain) + `dev` (pytest, ruff)
    - notebooks: `uv sync --group notebooks` (transformers, torch, plotting, Jupyter kernel)

## Setup

Before running the application, you must build the vector database. This process converts all book descriptions into mathematical vectors and saves them to disk so the app loads instantly.

Run the build script:
```bash
uv run python scripts/build_vector_db.py
```
*Note: This may take a few minutes depending on your computer's speed.*

## Usage

1.  **Start the Gradio app**:
    ```bash
    uv run python app.py
    ```
    Then open the URL shown in the terminal (usually `http://127.0.0.1:7860`).

2.  **Explore**:
    - Enter a query like *"detective solves a cold case"*.
    - Select a Tone (e.g., *Suspenseful*).
    - Click **Find recommendations**.

3.  **Backend API (in development)**:
    ```bash
    uv run alembic upgrade head
    uv run uvicorn backend.main:app --reload
    ```
    API docs at `http://127.0.0.1:8000/docs`.

## Development

```bash
uv run pytest          # run tests
uv run ruff check .    # lint
uv add <package>                 # add a runtime dependency
uv add --group <group> <package> # add to a dependency group
```

## Project Structure

```text
book_recommender/
├── app.py                  # Main application entry point
├── pyproject.toml          # Project metadata & dependency groups
├── uv.lock                 # Exact pinned versions (commit this)
├── scripts/
│   └── build_vector_db.py  # Script to generate vector embeddings
├── src/
│   ├── config.py           # Configuration settings
│   ├── data_loader.py      # Data ingestion logic
│   ├── my_chroma.py        # Vector database wrapper
│   └── recommender.py      # Core recommendation engine
└── data/
    ├── processed/          # Cleaned CSV and text files
    └── chroma_db_data/     # Persistent Vector Database (generated)
```
