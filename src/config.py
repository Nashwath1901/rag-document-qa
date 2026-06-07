"""Central configuration.

Every tunable knob lives here on purpose. In an interview you can point to
this file and explain *why* each value is what it is — that's the judgment
they're testing for.
"""
import os

from dotenv import load_dotenv

load_dotenv()

# --- Chunking ---------------------------------------------------------------
# Too small -> chunks lose context. Too large -> retrieval gets noisy and you
# waste tokens. ~1000 chars is a reasonable middle ground for prose documents.
CHUNK_SIZE = 1000        # characters per chunk
CHUNK_OVERLAP = 150      # overlap so a sentence split across a boundary survives

# --- Embeddings -------------------------------------------------------------
# Local model: free, runs offline after first download, no data leaves the box.
# Trade-off vs. a paid API embedding: slightly lower quality, but zero cost and
# full privacy. That trade-off is a great thing to articulate out loud.
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# --- Retrieval --------------------------------------------------------------
# How many chunks to pull per question. More = more context but more noise/cost.
TOP_K = 4

# --- Vector store -----------------------------------------------------------
PERSIST_DIR = "vector_db"      # Chroma persists here so it survives restarts
COLLECTION_NAME = "documents"

# --- LLM --------------------------------------------------------------------
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
# Swap to a cheaper/faster model if you like. Check current model names at
# https://docs.claude.com/en/docs/about-claude/models
LLM_MODEL = "claude-sonnet-4-6"
MAX_TOKENS = 1024
