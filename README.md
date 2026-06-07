# 📄 Document Q&A Agent (RAG)

Ask questions about your own PDFs — policies, manuals, research papers — and get
answers **grounded in the source text, with citations you can verify.**

This is a Retrieval-Augmented Generation (RAG) system: instead of sending a
whole document to a language model, it retrieves only the handful of passages
relevant to your question and asks the model to answer using just those. That
keeps answers accurate, cheap, and traceable.

---

## The problem it solves

Large documents are slow to search and easy to misread. A new employee asking
"what's the refund window?" shouldn't have to read a 60-page policy PDF. But you
also can't just paste the whole document into an LLM — it hits context limits,
costs money per token, and the model tends to hallucinate when buried in
irrelevant text.

RAG fixes this by retrieving the *right* paragraphs first, then answering from
them. The citation feature means every answer can be checked against the source,
which is what makes the system trustworthy enough to actually use.

---

## How it works

The system has two independent phases.

```mermaid
flowchart TD
    subgraph Ingestion["Ingestion (once per document)"]
        A[PDF] --> B[Extract text per page]
        B --> C[Split into overlapping chunks]
        C --> D[Embed each chunk]
        D --> E[(Vector store + metadata)]
    end

    subgraph Retrieval["Retrieval (per question)"]
        Q[Question] --> R[Embed question]
        R --> S[Find nearest chunks]
        E --> S
        S --> T[Build grounded prompt]
        T --> U[LLM generates answer]
        U --> V[Answer + citations]
    end
```

**Ingestion** extracts text from each PDF page, splits it into overlapping
chunks, converts each chunk into an embedding (a vector), and stores the vectors
plus their source/page metadata in a vector database.

**Retrieval** embeds your question, finds the most similar chunks by vector
distance, packs them into a prompt with explicit grounding instructions, and has
the LLM answer using only that context.

---

## Tech stack and why

| Component | Choice | Why |
|---|---|---|
| PDF parsing | `pypdf` | Lightweight, no system dependencies |
| Chunking | Fixed-size + overlap | Simple, predictable, easy to reason about |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) | Local, free, private — no API cost |
| Vector store | `Chroma` (persistent) | Easy to use and survives restarts |
| LLM | Anthropic API | Grounded generation with strong instruction-following |
| UI | `Streamlit` | Fast to build a usable demo |

---

## Setup

```bash
# 1. Clone and enter the repo
git clone <your-repo-url>
cd rag-document-qa

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your API key
cp .env.example .env             # then edit .env and paste your key
```

## Run

**Web app:**

```bash
streamlit run app.py
```

Upload PDFs in the sidebar, click **Ingest**, then ask questions.

**Command line:**

```bash
python cli.py ingest path/to/document.pdf
python cli.py ask "What is the refund policy?"
```

---

## Key design decisions

These are the deliberate choices behind the system — and the questions an
interviewer is most likely to dig into.

- **Chunk size (1000 chars) and overlap (150 chars).** Smaller chunks lose
  surrounding context; larger ones add noise and waste tokens. Overlap means a
  sentence sitting on a boundary still appears whole in at least one chunk.
- **Local embeddings over a paid API.** Zero cost, runs offline, and no data
  leaves the machine. The trade-off is slightly lower embedding quality than a
  top-tier paid model — a conscious choice for a privacy-friendly, free system.
- **Top-k = 4.** A balance between giving the model enough context and not
  drowning the answer in marginally-relevant chunks.
- **Forced grounding.** The system prompt instructs the model to answer *only*
  from retrieved context and to say "I couldn't find this in the document"
  otherwise. This is the primary defense against hallucination.
- **Citations as a first-class feature.** Every chunk carries its source file
  and page number, surfaced with each answer so it can be audited.

---

## Limitations and future work

Being honest about where this breaks is part of the design.

- **Retrieval quality caps everything.** If the right chunk isn't retrieved, no
  LLM can answer correctly. The biggest single improvement would be adding a
  **re-ranker** on top of vector search.
- **Naive chunking.** Fixed-size windows can cut mid-sentence. Semantic or
  layout-aware chunking would improve relevance.
- **No conversation memory.** Each question is answered independently; follow-up
  questions ("and what about for members?") aren't yet context-aware.
- **Scanned PDFs.** Image-only PDFs need an OCR step before ingestion.
- **No evaluation harness.** A proper version would measure retrieval precision
  and answer faithfulness on a labeled question set.

---

## Project structure

```
rag-document-qa/
├── app.py              # Streamlit UI
├── cli.py              # Command-line demo
├── requirements.txt
├── .env.example
└── src/
    ├── config.py       # All tunable settings, with rationale
    ├── embeddings.py   # Local embedding model + helpers
    ├── ingest.py       # PDF -> chunks -> embeddings -> vector store
    ├── retriever.py    # Question -> nearest chunks
    └── qa_chain.py     # Chunks + question -> grounded answer
```
