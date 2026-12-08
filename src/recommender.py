import pandas as pd
from . import config


class BookRecommender:
    def __init__(self, db, books_df):
        self.db = db
        self.books = books_df

    def retrieve_recommendations(
        self,
        query: str,
        category: str = None,
        tone: str = None,
        initial_top_k: int = 50,
        final_top_k: int = 16,
    ) -> pd.DataFrame:
        recommendations = self.db.similarity_search(query, k=initial_top_k)
        isbn13_list = [
            int(recommendation.page_content.strip('"').split()[0])
            for recommendation in recommendations
        ]
        # Inner merge keeps the order of the left keys (similarity order) and
        # drops ISBNs missing from the catalog. dict.fromkeys de-duplicates
        # while keeping the first (most similar) occurrence.
        candidates = pd.DataFrame({"isbn13": list(dict.fromkeys(isbn13_list))})
        books_recs = candidates.merge(self.books, on="isbn13", how="inner").head(
            final_top_k
        )

        if category and category != "All":
            books_recs = books_recs[books_recs["simple_categories"] == category].head(
                final_top_k
            )
        else:
            books_recs = books_recs.head(final_top_k)

        if tone:
            tone_map = {
                "Happy": "happy",
                "Surprising": "surprise",
                "Angry": "anger",
                "Suspenseful": "fear",
                "Disgusted": "disgust",
                "Sad": "sadness",
            }
            if tone in tone_map:
                col = tone_map[tone]
                # Ensure the column exists to avoid errors
                if col in books_recs.columns:
                    books_recs.sort_values(by=col, ascending=False, inplace=True)

        return books_recs

    def format_for_gradio(self, recommendations_df):
        results = []
        for _, row in recommendations_df.iterrows():
            description = str(row["description"])
            truncate_description_split = description.split()
            truncate_description = " ".join(truncate_description_split[:30]) + "..."

            authors_split = str(row["authors"]).split(";")
            if len(authors_split) == 2:
                authors_str = f"{authors_split[0]} and {authors_split[1]}"
            elif len(authors_split) > 2:
                authors_str = " ".join(authors_split[:-1]) + " and " + authors_split[-1]
            else:
                authors_str = str(row["authors"])

            caption = f"{row['title']} by {authors_str}: {truncate_description}"
            results.append((row["large_thumbnail"], caption))
        return results
