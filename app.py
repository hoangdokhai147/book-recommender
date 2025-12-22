import gradio as gr
from dotenv import load_dotenv
from src import data_loader, my_chroma
from src.recommender import BookRecommender

load_dotenv()

# Load Data and Model
try:
    books = data_loader.load_books_data()
    db_books = my_chroma.load_db()
    recommender = BookRecommender(db_books, books)
except Exception as e:
    print(f"Error loading system: {e}")
    print("Did you run 'python scripts/build_vector_db.py' to build the database?")
    raise e


def recommend_books(query: str, category: str = None, tone: str = None):
    recommendations = recommender.retrieve_recommendations(query, category, tone)
    return recommender.format_for_gradio(recommendations)


# UI Setup
categories = ["All"] + sorted(books["simple_categories"].unique())
tones = ["All"] + ["Happy", "Surprising", "Angry", "Suspenseful", "Sad"]

with gr.Blocks() as dashboard:
    gr.Markdown("# Semantic book recommender")

    with gr.Row():
        user_query = gr.Textbox(
            label="Please enter a description of a book:",
            placeholder="e.g., A story about forgiveness",
        )
        category_dropdown = gr.Dropdown(
            choices=categories, label="Select a category:", value="All"
        )
        tone_dropdown = gr.Dropdown(
            choices=tones, label="Select an emotional tone:", value="All"
        )
        submit_button = gr.Button("Find recommendations")

    gr.Markdown("## Recommendations")
    output = gr.Gallery(label="Recommended books", columns=8, rows=2)

    submit_button.click(
        fn=recommend_books,
        inputs=[user_query, category_dropdown, tone_dropdown],
        outputs=output,
    )

if __name__ == "__main__":
    dashboard.launch(theme=gr.themes.Glass())
