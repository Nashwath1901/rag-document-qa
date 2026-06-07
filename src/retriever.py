"""Retrieval phase: question -> embedding -> nearest chunks.

Note the separation of concerns: this file knows nothing about the LLM. Its
only job is to find the most relevant chunks. That separation is worth pointing
out in an interview.
"""
from src import config
from src.embeddings import embed_query
from src.ingest import get_collection


def retrieve(question: str, top_k: int = config.TOP_K) -> list[dict]:
    """Return the top_k most relevant chunks for a question.

    Each result carries its source filename, page number, and distance score
    so the answer can be cited and audited.
    """
    collection = get_collection()
    query_embedding = embed_query(question)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )

    # Chroma returns a list per query; we only sent one query, so index [0].
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    distances = results["distances"][0]

    chunks = []
    for doc, meta, dist in zip(docs, metas, distances):
        chunks.append(
            {
                "text": doc,
                "source": meta.get("source", "unknown"),
                "page": meta.get("page", "?"),
                "distance": dist,
            }
        )
    return chunks
