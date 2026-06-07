"""Generation phase: retrieved chunks + question -> grounded answer.

This is where hallucination control lives. The system prompt forces the model
to answer ONLY from the retrieved context and to admit when it can't.
"""
import anthropic

from src import config
from src.retriever import retrieve

SYSTEM_PROMPT = (
    "You are a precise document assistant. Answer the user's question using ONLY "
    "the provided context. If the answer is not in the context, reply exactly: "
    "\"I couldn't find this in the document.\" Do not use outside knowledge. "
    "When you use a piece of context, cite it by its [number]."
)


def build_context(chunks: list[dict]) -> str:
    """Format retrieved chunks into a numbered context block for the prompt."""
    blocks = []
    for i, c in enumerate(chunks, start=1):
        header = f"[{i}] (Source: {c['source']}, page {c['page']})"
        blocks.append(f"{header}\n{c['text']}")
    return "\n\n".join(blocks)


def answer_question(question: str) -> tuple[str, list[dict]]:
    """Full RAG step: retrieve -> ground -> generate.

    Returns (answer_text, retrieved_chunks) so the caller can show citations.
    """
    chunks = retrieve(question)
    if not chunks:
        return "No documents have been ingested yet.", []

    context = build_context(chunks)
    user_prompt = f"Context:\n{context}\n\nQuestion: {question}"

    if not config.ANTHROPIC_API_KEY:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key."
        )

    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
    response = client.messages.create(
        model=config.LLM_MODEL,
        max_tokens=config.MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )
    answer = response.content[0].text
    return answer, chunks
