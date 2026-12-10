"""Measure recommendation quality on the hand-labelled query set.

Usage (from the repo root):
    uv run python scripts/evaluate.py                # report metrics
    uv run python scripts/evaluate.py --save FILE    # also write results as JSON
    uv run python scripts/evaluate.py --engine service --lam 0.5
        # RecommendationService on the dev database (pgvector) instead of the
        # Chroma prototype; --lam sets the tone weight

If some returned books have no label yet, they are appended to
data/eval/judgments.csv with an empty 'relevant' cell and the script stops.
"""

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src import data_loader, evaluation  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parents[1] / "data" / "eval"


def prototype_recommender(catalog) -> evaluation.Recommend:
    from src import my_chroma
    from src.recommender import BookRecommender

    recommender = BookRecommender(my_chroma.load_db(), catalog)

    def recommend(query, category, tone, k):
        recs = recommender.retrieve_recommendations(
            query, category, tone, final_top_k=k
        )
        return recs["isbn13"].tolist()

    return recommend


def service_recommender(tone_lambda: float) -> evaluation.Recommend:
    from sqlalchemy import select
    from sqlalchemy.orm import Session

    from backend.core.tones import Tone
    from backend.db.session import engine
    from backend.ml.embedder import SentenceTransformerEmbedder
    from backend.models.category import Category
    from backend.services.recommendation import RecommendationService

    session = Session(engine)
    category_ids = dict(session.execute(select(Category.name, Category.id)).all())
    service = RecommendationService(
        session, SentenceTransformerEmbedder(), tone_lambda=tone_lambda
    )

    def recommend(query, category, tone, k):
        ranked = service.recommend(
            query,
            category_id=category_ids[category] if category else None,
            tone=Tone(tone) if tone else None,
            limit=k,
        )
        return [int(item.book.isbn13) for item in ranked]

    return recommend


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--save", type=Path, help="write summary + per-query JSON")
    parser.add_argument(
        "--engine", choices=["prototype", "service"], default="prototype"
    )
    parser.add_argument(
        "--lam", type=float, help="tone weight for --engine service (default: API's)"
    )
    args = parser.parse_args()
    if args.lam is not None and args.engine != "service":
        parser.error("--lam needs --engine service")

    queries = evaluation.load_queries(EVAL_DIR / "queries.csv")
    judgments_path = EVAL_DIR / "judgments.csv"
    judgments = evaluation.load_judgments(judgments_path)

    # Titles, snippets and emotion scores come from the CSV, which seeded the DB.
    catalog = data_loader.load_books_data()
    if args.engine == "service":
        from backend.services.recommendation import TONE_LAMBDA

        tone_lambda = TONE_LAMBDA if args.lam is None else args.lam
        recommend = service_recommender(tone_lambda)
    else:
        recommend = prototype_recommender(catalog)

    results = evaluation.run_queries(queries, recommend)
    judgments, missing = evaluation.add_unjudged(results, judgments, catalog)
    if missing:
        evaluation.save_judgments(judgments, judgments_path)
        print(f"{missing} returned books have no label yet.")
        print(f"Fill the 'relevant' column (1/0) in {judgments_path}, then rerun.")
        return 1

    per_query = evaluation.score(queries, results, judgments, catalog, recommend)
    summary = per_query.mean().round(3)  # tone_delta: NaN rows are skipped
    print(per_query.round(3).to_string())
    print(f"\nMean over {len(per_query)} queries:\n{summary.to_string()}")

    if args.save:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        report = {
            "date": date.today().isoformat(),
            "git_commit": commit,
            "engine": args.engine,
            "tone_lambda": tone_lambda if args.engine == "service" else None,
            "n_queries": len(per_query),
            # to_json turns NaN (no tone queries) into null, which is valid JSON
            "summary": json.loads(summary.to_json()),
            "per_query": json.loads(
                per_query.round(3).reset_index().to_json(orient="records")
            ),
        }
        args.save.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nSaved to {args.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
