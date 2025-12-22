import os
import shutil
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import CharacterTextSplitter
from . import config


def get_embeddings():
    return HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL_NAME)


def build_db(raw_documents):
    """
    Split documents, generate embeddings, and save the ChromaDB to disk.
    WARNING: Deletes existing DB at DB_DIR if it exists to rebuild fresh.
    """
    if os.path.exists(config.DB_DIR):
        shutil.rmtree(config.DB_DIR)

    text_splitter = CharacterTextSplitter(chunk_size=0, chunk_overlap=0, separator="\n")
    documents = text_splitter.split_documents(raw_documents)

    db = Chroma.from_documents(
        documents=documents, embedding=get_embeddings(), persist_directory=config.DB_DIR
    )
    return db


def load_db():
    """
    Load the existing ChromaDB from disk.
    """
    if not os.path.exists(config.DB_DIR):
        raise FileNotFoundError(
            f"Vector Database not found at {config.DB_DIR}. Please run the build script first."
        )

    db = Chroma(persist_directory=config.DB_DIR, embedding_function=get_embeddings())
    return db
