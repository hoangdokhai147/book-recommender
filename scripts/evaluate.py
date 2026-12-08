"""Measure recommendation quality on the hand-labelled query set.

Usage (from the repo root):
    uv run python scripts/evaluate.py                # report metrics
    uv run python scripts/evaluate.py --save FILE    # also write results as JSON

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

from src import data_loader, evaluation, my_chroma  # noqa: E402
from src.recommender import BookRecommender  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parents[1] / "data" / "eval"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--save", type=Path, help="write summary + per-query JSON")
    args = parser.parse_args()

    queries = evaluation.load_queries(EVAL_DIR / "queries.csv")
    judgments_path = EVAL_DIR / "judgments.csv"
    judgments = evaluation.load_judgments(judgments_path)

    catalog = data_loader.load_books_data()
    recommender = BookRecommender(my_chroma.load_db(), catalog)

    def recommend(query, category, tone, k):
        recs = recommender.retrieve_recommendations(
            query, category, tone, final_top_k=k
        )
        return recs["isbn13"].tolist()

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
