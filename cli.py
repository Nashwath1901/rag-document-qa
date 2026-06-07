"""Command-line demo of the same pipeline, no UI required.

This is the "Stage 1" version: useful for proving the RAG core works and for
quick testing. Run from the project root.

Usage:
    python cli.py ingest path/to/file.pdf
    python cli.py ask "your question here"
"""
import sys

from src.ingest import ingest_pdf
from src.qa_chain import answer_question


def main() -> None:
    if len(sys.argv) < 3:
        print(__doc__)
        return

    command = sys.argv[1]

    if command == "ingest":
        n = ingest_pdf(sys.argv[2])
        print(f"Ingested {n} chunks from {sys.argv[2]}")

    elif command == "ask":
        answer, chunks = answer_question(sys.argv[2])
        print("\nAnswer:\n", answer)
        print("\nSources:")
        for i, c in enumerate(chunks, start=1):
            print(f"  [{i}] {c['source']} p.{c['page']} (distance {c['distance']:.3f})")

    else:
        print(__doc__)


if __name__ == "__main__":
    main()
