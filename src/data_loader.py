import pandas as pd
import numpy as np
from langchain_community.document_loaders import TextLoader
from . import config


def load_books_data():
    """
    Load and process the books DataFrame.
    """
    books = pd.read_csv(config.BOOKS_FILE)
    books["large_thumbnail"] = books["thumbnail"] + "&fife=w800"
    books["large_thumbnail"] = np.where(
        books["large_thumbnail"].isna(),
        "cover-not-found.jpg",
        books["large_thumbnail"],
    )
    return books


def load_raw_documents():
    """
    Load raw text documents for embedding.
    """
    loader = TextLoader(config.TAGGED_DESC_FILE)
    return loader.load()
