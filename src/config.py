import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
DB_DIR = os.path.join(BASE_DIR, "data", "chroma_db_data")

# Files
BOOKS_FILE = os.path.join(DATA_DIR, "books_with_emotions.csv")
TAGGED_DESC_FILE = os.path.join(DATA_DIR, "tagged_description.txt")

# Model
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
