import sys
import os

# Add the project root to the python path so we can import src
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data_loader, my_chroma, config


def main():
    print("Loading raw documents...")
    raw_docs = data_loader.load_raw_documents()
    print(f"Loaded {len(raw_docs)} documents.")

    print(f"Building Vector Database from {config.EMBEDDING_MODEL_NAME}...")
    print(f"Saving to {config.DB_DIR}...")
    my_chroma.build_db(raw_docs)
    print("Success! Vector Database built and persisted.")


if __name__ == "__main__":
    main()
