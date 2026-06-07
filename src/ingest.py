"""Ingestion phase: PDF -> text -> chunks -> embeddings -> vector store.

This runs once per document. The retrieval phase (retriever.py) then queries
whatever this produced.
"""
import os
import uuid

import chromadb
from pypdf import PdfReader

from src import config
from src.embeddings import embed_texts


def extract_pages(pdf_path: str) -> list[tuple[int, str]]:
    """Return a list of (page_number, text) tuples. Pages are 1-indexed.

    We keep page numbers because they become the citation metadata later.
    """
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((i, text))
    return pages


def chunk_text(
    text: str,
    chunk_size: int = config.CHUNK_SIZE,
    overlap: int = config.CHUNK_OVERLAP,
) -> list[str]:
    """Split text into fixed-size overlapping windows.

    Overlap ensures a sentence sitting on a chunk boundary still appears whole
    in at least one chunk, which protects retrieval quality.
    """
    text = " ".join(text.split())  # normalize whitespace
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    step = chunk_size - overlap
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        start += step
    return chunks


def get_collection():
    """Open (or create) the persistent Chroma collection."""
    client = chromadb.PersistentClient(path=config.PERSIST_DIR)
    return client.get_or_create_collection(name=config.COLLECTION_NAME)


def ingest_pdf(pdf_path: str) -> int:
    """Extract -> chunk -> embed -> store. Returns the number of chunks added."""
    filename = os.path.basename(pdf_path)
    pages = extract_pages(pdf_path)

    documents: list[str] = []
    metadatas: list[dict] = []
    ids: list[str] = []

    for page_num, page_text in pages:
        for chunk in chunk_text(page_text):
            documents.append(chunk)
            metadatas.append({"source": filename, "page": page_num})
            ids.append(str(uuid.uuid4()))

    if not documents:
        return 0

    embeddings = embed_texts(documents)
    collection = get_collection()
    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )
    return len(documents)
