"""Embedding helpers.

We embed text manually (rather than letting the vector DB do it invisibly) so
the pipeline is transparent: you can explain every step in an interview.
"""
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from src import config


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    """Load the embedding model once and cache it (loading is expensive)."""
    return SentenceTransformer(config.EMBEDDING_MODEL)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Turn a list of strings into a list of vectors."""
    model = get_model()
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return embeddings.tolist()


def embed_query(text: str) -> list[float]:
    """Embed a single query string."""
    return embed_texts([text])[0]
